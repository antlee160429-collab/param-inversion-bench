"""Baseline 0 — the deliberately naive recogniser.

Each family gets one heuristic, no learning, no model:

  const   -> median value
  grad    -> axis with the larger range of row/column means; lo/hi from the ends
  checker -> median run length along a row and a column
  stripes -> period from the 1-D FFT of the middle row/column; duty from its mean
  radial  -> furthest pixel that reaches 255 from the centre
  sine    -> period from FFT along the varying axis; amplitude from peak-to-peak;
             phase from correlation with sin and cos

It exists so the scoring harness has something to score: whatever number it gets
is the "you must beat this by more than noise" line. It is expected to be weak.

    python bench/baseline0.py --out /tmp/base0.jsonl
"""
import argparse, json, sys
import numpy as np

N = 256
yy, xx = np.mgrid[0:N, 0:N]


def _axis(img):
    """Which axis the image varies along (larger spread of the 1-D means)."""
    return "x" if np.std(img.mean(0)) >= np.std(img.mean(1)) else "y"


def _runs(line):
    d = np.diff(np.concatenate([[1], (np.diff(line) != 0).astype(int), [1]]))
    starts = np.where(d == 1)[0]; ends = np.where(d == -1)[0]
    return [e - s for s, e in zip(starts, ends)]


def _period(line):
    f = np.abs(np.fft.rfft(line - line.mean()))
    f[0] = 0
    k = int(np.argmax(f))
    return (N / k) if k else float(N)


def estimate(img, fam):
    img = img.astype(np.float32)
    base = fam.split("-")[0]
    axis = fam.split("-")[1] if "-" in fam else None

    if base == "const":
        return {"r": "const", "c": float(np.median(img))}

    if base == "grad":
        ax = axis or _axis(img)
        means = img.mean(0) if ax == "x" else img.mean(1)
        return {"r": "grad", "axis": ax, "lo": float(means[:4].mean()), "hi": float(means[-4:].mean())}

    if base == "checker":
        r = np.median(_runs(img[N // 2] > 128)) if img[N // 2].max() > 10 else 1
        c = np.median(_runs(img[:, N // 2] > 128))
        return {"r": "checker", "size": float(np.median([r, c]))}

    if base == "stripes":
        ax = axis or _axis(img)
        line = img[N // 2] if ax == "x" else img[:, N // 2]
        p = _period(line)
        duty = line.mean() / 255.0
        on = duty * p
        return {"r": "stripes", "axis": ax, "period": float(round(p)), "on": float(on)}

    if base == "radial":
        r = np.sqrt((xx - 128.0) ** 2 + (yy - 128.0) ** 2)
        hit = (img >= 250) & (r < 160)
        rmax = float(r[hit].max()) if hit.any() else float(r[img > img.mean()].max())
        return {"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": rmax}

    if base == "sine":
        ax = axis or _axis(img)
        line = (img.mean(0) if ax == "x" else img.mean(1)).astype(np.float64)
        p = _period(line)
        amp = (line.max() - line.min()) / 2.0
        t = np.arange(N)
        basis = [np.sin(2 * np.pi * t / p), np.cos(2 * np.pi * t / p)]
        A = np.stack([basis[0], basis[1]], 1)
        coef, *_ = np.linalg.lstsq(A, line - line.mean(), rcond=None)
        phase = float(np.arctan2(coef[1], coef[0])) % (2 * np.pi)
        return {"r": "sine", "axis": ax, "amp": float(amp), "period": float(p), "phase": phase}

    raise ValueError(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_baseline0.jsonl")
    ap.add_argument("--per-seed", type=int, default=4)
    a = ap.parse_args()
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from corpus import random_spec, decode, fam as famof

    rows = []
    fams = ["const", "grad-x", "grad-y", "checker", "stripes-x", "stripes-y",
            "radial", "sine-x", "sine-y"]
    for seed in (3, 11, 23):
        rng = np.random.default_rng(seed)
        for f in fams:
            for k in range(a.per_seed):
                spec = random_spec(f, rng)
                img = decode(spec)
                pred = estimate(img, famof(spec))
                rows.append({"id": f"{f}-s{seed}-{k}", "family": famof(spec),
                             "truth": spec, "pred": pred})
    with open(a.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"{len(rows)} images -> {a.out}")


if __name__ == "__main__":
    main()
