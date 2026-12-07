# -*- coding: utf-8 -*-
"""Validation on a real photograph (not the synthetic corpus).

The bit-depth study in `docs/bit-depth.md` was measured on generated images.
This script re-tests its load-bearing claims on a real 8-bit photograph, so the
conclusion is not an artefact of a generator that happens to make very tidy
ramps.

Image: 256x256 crop of `grace_hopper.jpg` (US Navy, public domain), the sample
photograph shipped with scikit-image / matplotlib.  Crop is the window with the
best linearity along x in that image: mean residual 7.8 gray levels.

What the real image changed
---------------------------
Two things the synthetic corpus could not show:

  * `grad`'s monotonicity prefilter rejects a photograph outright — real
    projections are noisy, so the estimator never even runs its exact search.
  * The int64 overflow is **content dependent**.  A mid-gray photograph does
    not overflow at 24 bits; a bright one does.  The threshold is about 0.71 of
    full scale (RMS), not "24 bits" by itself.

Claims
------
A  A lossless 8->16 promotion (x257) changes nothing.
B  Sum-of-squares overflow is brightness dependent; the trap needs bright content.
C  Exact grid replay cannot fire on a photograph; the estimator is least squares.
D  Sub-quantum motion (alpha = 0.37 gray) is invisible at 8 bits, readable at 16.
E  Floor bias is half a quantum at any depth.

    python validation/validate_real.py
"""
import json, os, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
from bitdepth import SF, q_gray                      # noqa: E402
from estimators import estimate                      # noqa: E402

IMG = os.path.join(HERE, "real_256.png")
N = 256
FAMS = ["const", "grad-x", "grad-y", "checker", "stripes-x", "stripes-y",
        "radial", "sine-x", "sine-y"]


def load():
    return np.asarray(Image.open(IMG).convert("L")).astype(np.float64)


def floor_to(g, bits):
    L = int(2 ** bits - 1)
    return np.clip(np.floor(g / 255.0 * L), 0, L).astype(
        np.uint8 if bits <= 8 else (np.uint16 if bits <= 16 else np.uint32))


def promote(g8):
    return (g8.astype(np.uint32) * 257).astype(np.uint16)


def grad_loose(img, axis):
    """Least squares with no monotonicity gate, plus an honest try at exact replay."""
    W = float(img.max())
    v = (img.mean(axis=0) if axis == "x" else img.mean(axis=1)).astype(np.float64)
    xs = np.arange(N, dtype=np.float64)
    a = float(((xs - xs.mean()) * (v - v.mean())).sum() / ((xs - xs.mean()) ** 2).sum())
    b = float(v.mean() - a * xs.mean())
    c0, c1 = int(round(b + 0.5)), int(round(a * (N - 1) + b + 0.5))
    exact = False
    for dl in (0, -1, 1):
        for dh in (0, -1, 1):
            l2, h2 = c0 + dl, c1 + dh
            if not (0 <= l2 <= W and 0 <= h2 <= W) or h2 <= l2:
                continue
            if np.array_equal(np.floor(xs * (h2 - l2) / (N - 1) + l2), v):
                exact = True
    return {"lo": b + 0.5, "hi": a * (N - 1) + b + 0.5, "exact": exact}


def main():
    g = load()
    out = {}

    # ---- A: lossless promotion is a no-op --------------------------------
    g8 = floor_to(g, 8)
    g16_lossless = promote(g8)
    diffs = {}
    for f in FAMS:
        a = estimate(f, g8, 8); b = estimate(f, g16_lossless, 16)
        if a is None and b is None:
            diffs[f] = "both None (same)"; continue
        if a is None or b is None:
            diffs[f] = "one None (regression)"; continue
        diffs[f] = round(max(abs(float(a[k]) - float(b[k])) for k in a if k in b and k != "phase"), 6)
    same = all((v == "both None (same)") or isinstance(v, float) and v < 1e-9 for v in diffs.values())
    print("A  lossless 8->16 (x257): max |dparam| per family")
    for k, v in diffs.items():
        print(f"     {k:10s} {v}")
    print(f"   -> {'PASS' if same else 'FAIL'}: bit depth stores information, it does not create any\n")
    out["A_lossless_promote"] = {"diff": {k: str(v) for k, v in diffs.items()}, "pass": bool(same)}

    # ---- B: overflow is brightness dependent ----------------------------
    int64_max = 2 ** 63 - 1
    thr = np.sqrt(int64_max / (N * N))            # max per-sample value before Σg² wraps
    frac = thr / float(2 ** 24 - 1)
    bright = g * 1.15                             # a brighter exposure of the same scene
    rows = {}
    brighter = np.clip(g * 1.5, 0, 255)           # a bright scene: sky, window, white field
    for name, base in (("as shot (mean %.0f)" % g.mean(), g),
                       ("+15%% exposure (mean %.0f)" % bright.mean(), bright),
                       ("x1.5 exposure (mean %.0f)" % brighter.mean(), brighter)):
        g24 = floor_to(base, 24)
        ssq = float(np.dot(g24.ravel().astype(np.float64), g24.ravel().astype(np.float64)))
        wrapped = int(np.int64(round(ssq))) if ssq < int64_max else \
            int(np.int64(round(ssq - 2 ** 64)))       # what a signed wrap leaves behind
        rows[name] = {"sum_sq": ssq, "overflow": bool(ssq > int64_max), "wrapped_int64": wrapped}
        print(f"B  {name}: Σg² = {ssq:.3e}  overflow={ssq > int64_max}")
        if ssq > int64_max:
            p = g24.astype(np.float64)
            direct = float(np.sum((g24.astype(np.float64) - p) ** 2))
            print(f"      direct Σ(g-p)² for an exact model = {direct:.0f}   "
                  f"but a wrapped int64 igsq = {wrapped}")
        # why: the floor is made of pixels, so the max is 16.7M
        print(f"      (per-sample ceiling {thr:.3e} = {frac:.2%} of full scale)")
    print("   -> 24 bits alone is not the trigger: bright content is. "
          "Do not test the trap on a mid-gray photo.\n")
    out["B_overflow_brightness"] = {"int64_max": int(int64_max),
                                    "per_sample_ceiling": float(thr),
                                    "fraction_of_full_scale": float(frac),
                                    "cases": rows}

    # ---- C: exact replay cannot fire on a photograph --------------------
    res = grad_loose(g8, "x")
    span = float(g.mean(0).max() - g.mean(0).min())
    print(f"C  grad on the real crop: lo={res['lo']:.3f} hi={res['hi']:.3f}, "
          f"exact={res['exact']} (projection span {span:.1f} gray levels)")
    print("   -> a photograph is not a nine-family model; no integer pair reproduces it, "
          "so the answer is least squares and the 0.0000 rows belong to the corpus only\n")
    out["C_no_exact_on_real"] = {"lo": round(res["lo"], 4), "hi": round(res["hi"], 4),
                                 "exact": bool(res["exact"]), "projection_span": round(span, 2)}

    # ---- D: injected sub-quantum motion --------------------------------
    alpha = 0.37
    y = g + alpha
    g8_applied = floor_to(y, 8)
    g16_applied = floor_to(y, 16)
    seen8 = float(g8_applied.mean() - g8.mean())
    seen16 = float((g16_applied.mean() - promote(g8).mean()) / SF(16))
    print(f"D  injected alpha = {alpha} gray")
    print(f"     8-bit reader:  {seen8:+.5f}  (error {abs(seen8 - alpha):.5f} = "
          f"{abs(seen8 - alpha) / q_gray(8):.1f} quanta)")
    print(f"     16-bit reader: {seen16:+.5f}  (error {abs(seen16 - alpha):.5f} = "
          f"{abs(seen16 - alpha) / q_gray(16):.2f} quanta)")
    print("   -> sub-quantum motion is a storage problem, not a precision problem\n")
    out["D_sub_quantum"] = {"alpha": alpha, "seen_8bit": round(seen8, 6),
                            "seen_16bit": round(seen16, 6),
                            "err_8bit": round(abs(seen8 - alpha), 6),
                            "err_16bit": round(abs(seen16 - alpha), 6)}

    # ---- E: floor bias is half a quantum at any depth ------------------
    # E1: a ramp.  Because the phases sweep the unit interval, the bias averages
    #     to -0.5 — in QUANTA, at every depth.  (floor - y) is already in quanta.
    ramp = np.linspace(7.3, 247.6, N)[None, :].repeat(N, 0)
    bias = {}
    for bits in (8, 16, 24):
        L = float(2 ** bits - 1)
        bias[bits] = round(float((np.floor(ramp / 255.0 * L) - ramp / 255.0 * L).mean()), 3)
    print("E  ramp, mean(floor(y)-y) in quanta: " +
          ", ".join(f"{b}bit {bias[b]:.3f}" for b in bias))
    print("   -> −0.5 at every depth, always in quanta: half a STEP, not half a gray level")

    # E2: one fixed phase, one flat image.  Here the bias is the phase itself, and
    #     measured in gray levels it shrinks with depth — which is exactly why the
    #     "+0.5 gray level" correction overshoots by 128x at 16 bits.
    flat = np.full((N, N), 128.37)
    ph = {}
    for bits in (8, 16, 24):
        L = float(2 ** bits - 1)
        ph[bits] = round(float((np.floor(flat / 255.0 * L) - flat / 255.0 * L).mean()) / SF(bits), 6)
    print("E  flat value 128.37, bias in GRAY LEVELS: " +
          ", ".join(f"{b}bit {ph[b]:.6f}" for b in ph))
    print("   -> the −0.5 quanta rule is a *ramp* property; on flat content the bias is the "
          "phase, and in gray levels it shrinks 1/SF\n")
    out["E_floor_bias"] = {"ramp_quanta": {str(k): v for k, v in bias.items()},
                           "flat_gray_levels": {str(k): v for k, v in ph.items()}}

    with open(os.path.join(HERE, "results_validation.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("written validation/results_validation.json")


if __name__ == "__main__":
    main()
