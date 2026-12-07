# Bit depth: what more bits do and do not buy

This note records one measurement and the rule it supports. Numbers are in
`results/bitdepth.json`; reproduce with `python bench/highbit_probe.py`.

Everything is reported in **8-bit gray levels**, so 8-, 16- and 24-bit columns
are comparable. One quantum is `q(b) = 255/(2**b - 1)`: 1.0, 0.00389, 1.5e-5.

## The measurement

108 images per depth (3 seeds × 9 families × 4), same estimators throughout.

| field | 8-bit | 16-bit | 24-bit | class |
|---|---:|---:|---:|---|
| `const.c` | 0.0000 | 0.0000 | 0.0000 | exact |
| `grad.lo / hi` | 0.0000 | 0.0000 | 0.0000 | exact |
| `checker.size` | 0.0000 | 0.0000 | 0.0000 | pixel geometry |
| `stripes.on` | 0.0000 | 0.0000 | 0.0000 | pixel geometry |
| `radial.rmax` | 0.5625 | 0.8803 | 0.8819 | structure |
| `sine.amp` | 0.2247 | 0.0659 | 0.0663 | fit |
| `sine.period` | 0.3706 | 0.3706 | 0.3706 | structure |

Sub-quantum truth (`lo = 7.3`, `hi = 247.6`), i.e. a value an 8-bit acquisition
cannot even represent:

| depth | `lo` | error |
|---|---:|---:|
| 8-bit | 7.30682 | 0.0068 |
| 16-bit | 7.30003 | 3e-5 |
| 24-bit | 7.30000 | <1e-6 |

## Three classes, not one

**Exact.** `const`, integer-valued `grad`, and pixel geometry (cell size, stripe
width). The truth sits on the quantisation grid, so an estimator that *replays*
the grid — search the integer pair whose truncated line equals every pixel —
recovers it exactly. Bit depth only decides whether the truth *can* sit on that
grid. Going from 8 to 16 bits buys nothing here; going from 16 to 24 buys
nothing either. Error is 0 at all three, and it is 0 for a structural reason.

**Fit.** The two ends of a ramp, and sine amplitude. These are continuous, and
the estimator has to interpolate. Precision scales as `1/SF`, i.e. **each extra
bit halves the error** — that is the only place bit depth genuinely pays.
Observed: `amp` 0.2247 → 0.0659 (8→16 bits, 3.4×, not the ideal 256×, because
the estimator's own bias dominates well before the quantum does), and the
sub-quantum ramp 0.0068 → 3e-5.

**Structure.** Radial radius, sine period, sine phase. These are limited by the
estimator's geometry — half a bin on the radial profile, the number of periods
that fit in a 256-pixel window — and not by quantisation at all. 0.88 and 0.37
are *identical* at 16 and 24 bits. More bits here buy literally nothing.

## Saturation point

16 bits is where the curve flattens: 16 vs 24 differ by 3e-5 on the fit
families and by nothing at all on the structural ones. The only field that keeps
improving is the ramp at sub-quantum truth, because it is a pure fit.

Consequence for a downstream consumer: **16 bits is "more precision, same cost";
24 bits is "more cost, no more precision."** Measured throughput of the same
recogniser on the same machine: 631 / 655 / 177 images per second at
8 / 16 / 24 bits.

## Two traps

**1. Units.** A recogniser that works in image units (`0..W`) must divide by
`SF = (2**b-1)/255` before comparing with a gray-level truth — and must *not*
divide fields that are pixel lengths. `radial.rmax` is a length: decode maps
radius to intensity via `d*W/rmax`, so scaling `rmax` with the bit depth
rescales the image wrongly. Mixing the two directions is the fastest way to
produce numbers that look plausible and are wrong.

**2. Integer width.** Sums of squares are the usual scoring shortcut, and they
overflow quietly:

```
Σ g²  = 65536 · (2**b - 1)²
      = 4.3e9   at 8 bits    (fine)
      = 2.8e14  at 16 bits   (fine)
      = 1.84e19 at 24 bits   (int64 stops at 9.22e18)
```

At 24 bits the algebraic score wraps. The symptom is memorable: **the model
reproduces the image exactly (SSE = 0, zero mismatched pixels) and the score
comes out at −3 dB.** Either compute `Σ(g-p)²` directly in float64, or drop
the closed-form score at high depth. Do not trust a bit-depth table that has a
negative PSNR in it.

## What this does *not* claim

The zero-error rows are a property of *exact-replay* on a truth that sits on
grid; they are not evidence that the estimator is clever. `radial` at 0.88 gray
levels is a warning, not a badge: no extra bit will move it, and it is further
from its quantum at 24 bits than the fit families are at 16.
