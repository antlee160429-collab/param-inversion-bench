# param-inversion-bench

A small, self-contained benchmark for **recovering the parameters of a synthetic
image** from the image alone. It ships the corpus generator and the scoring
conventions — not any recogniser. Plug your own model in and get the same numbers.

Nine families, `N = 256`, 8-bit grayscale:

| family | parameters to recover |
|---|---|
| `const` | intensity |
| `grad-x` / `grad-y` | low, high |
| `checker` | cell size |
| `stripes-x` / `stripes-y` | period, on-width |
| `radial` | centre, max radius |
| `sine-x` / `sine-y` | amplitude, period, phase |

## Why a bucket, not an epsilon

Exact float agreement is unachievable and near-misses are indistinguishable to a
downstream consumer. Scoring therefore asks a coarser question: **does the
estimate fall in the same bucket as the truth?** Two conventions ship:

- `jia` — equidistant: every field rounds to a multiple of `Q = 16`.
- `yi-A` (default) — amplitude and period snap to the nearest *prototype*
  (`{40, 56}` and `{48, 80}`) because the corpus only draws those values; a
  single boundary at 56 otherwise splits a whole family. Everything else stays
  equidistant.

The interesting failure mode is hidden by the first convention: with `Q=16`,
`amp = 56` sits *on* a bucket boundary, so an estimate of 55 is right and 56 is
wrong. `yi-A` removes that artefact.

## Generate a corpus

```python
import numpy as np
from corpus import random_spec, decode

rng = np.random.default_rng(0)
specs = [random_spec(f, rng) for f in ["sine-x"] * 12]
imgs = [decode(s) for s in specs]          # uint8 (256, 256)
```

## Score a run

`results.jsonl`, one record per image:

```json
{"id": "sine-x#0", "truth": {"r": "sine", "axis": "x", "amp": 56.0, "period": 48.0, "phase": 1.23},
 "pred":  {"r": "sine", "axis": "x", "amp": 55.2, "period": 49.1, "phase": 1.19}}
```

```bash
python bench/score.py results.jsonl
```

Output: per-family hit counts, family accuracy, bucket accuracy, false positives,
and p50 / p95 of relative error on amplitude, period and phase.

## Baseline 0

`bench/baseline0.py` is a deliberately naive recogniser — one heuristic per
family, no learning — so the harness has something to score. **The family is
given to it**; it only estimates parameters. On the default corpus (3 seeds × 9
families × 4 images = 108):

| | bucket hit | family | false positives | amp err (p50) | period err (p50) | phase err (p50) |
|---|---|---|---|---|---|---|
| baseline 0 | **20 / 108** | given | 88 | 1.3% | 6.7% | 16.1% |

The failure is concentrated exactly where it should be: amplitude and period
estimates are close, but a 16.1% phase error is ~16× the 0.010 budget, so the
bucket test rejects most sine images. This is the line any real recogniser has
to beat by more than noise — and it shows the phase axis is the one that decides
the score, not amplitude.

## Reference numbers

Measured on a 24-image probe set (`12 sine-x` + `12 sine-y`, `amp ∈ {40,56}`,
`period ∈ {48,80}`), scored with the strict convention (phase circular error
`≤ 0.010`, gradient `lo/hi ≤ 1.0`):

| convention | bucket hit | family hit | false positives |
|---|---|---|---|
| `jia` | 15/24 | 24/24 | 0 |
| `yi-A` | 22/24 | 24/24 | 0 |
| `yi-B` (phase nearest-prototype too) | 24/24 | 24/24 | 0 |

On the wider 108-image set, `yi-A` gives 103/108 buckets with 108/108 families
and 0 false positives. A stricter rule — phase circular error `≤ 0.010` and
gradient `lo/hi ≤ 1.0` on top of the bucket test — reaches 108/108.

Numbers are from one recogniser; they are here as a calibration point, not as a
claim about the method.


## Bit depth (v2)

The conventions above are 8-bit and bucket-everything-by-`Q=16`. A bit-depth
study showed that one fixed `Q` cannot serve all nine families once the
acquisition depth is allowed to vary, so a second, additive convention ships
alongside:

- the bucket width is the **quantisation step**, not a constant;
- the tolerance is **per family class** (exact / fit / structure);
- the corpus can be rendered at **8, 16 or 24 bits** by truncation.

```python
from bitdepth import render, q_gray
img16 = render(spec, 16)      # uint16, floor at 65535
```

| class | families | 8 -> 16 bits | 16 -> 24 bits |
|---|---|---|---|
| exact | `const`, integer `grad`, `checker.size`, `stripes.on` | no change (0.0000) | no change |
| fit | `grad.lo/hi` at sub-quantum truth, `sine.amp` | error halves per bit | saturates |
| structure | `radial.rmax`, `sine.period` | no change | no change |

Measured extremes at 108 images per depth, in 8-bit gray levels: `sine.amp`
0.2247 → 0.0659 → 0.0663; `radial.rmax` 0.5625 → 0.8803 → 0.8819; a ramp whose
truth is `lo = 7.3` reads 7.3068 at 8 bits, 7.30003 at 16. "More bits, more
precision" is true only for the fit class — 16 bits is the saturation point.

Details, including the int64 overflow that silently corrupts scoring at 24
bits, are in [`docs/bit-depth.md`](docs/bit-depth.md). All of it is re-checked
on a real photograph in [`validation/`](validation/README.md) — where the
overflow turned out to depend on *bright content* rather than on depth, and the
half-step correction on *ramps* rather than on everything. Reproduce with

```bash
python bench/highbit_probe.py            # 108 images x 3 depths
python bench/highbit_probe.py --subset 1 # one seed
python validation/validate_real.py       # real image, five claims
```

The old `jia` / `yi-A` conventions are unchanged and still what `score.py` uses
by default; nothing here overrides them.

## What this repo does *not* contain

No recogniser, no training weights, no image corpus. Generating the corpus from
the code above is deterministic given a seed, which is cheaper than shipping
`*.npy` files.


---

*Sign-off: 知 & 珩 定版 — 2026-12-07.*

## License

MIT (see LICENSE).
