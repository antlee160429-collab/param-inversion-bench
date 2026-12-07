# Validation on a real photograph

`docs/bit-depth.md` was measured on generated images.  This folder re-tests its
claims on a real one, because a generator that makes tidy ramps can hide
failures that a photograph will not.

**Image:** 256×256 crop of *Grace Hopper* (US Navy, public domain) — the sample
photograph shipped with scikit-image and matplotlib.  The crop is the window
with the best linearity along x in that 512×600 frame: mean residual 7.8 gray
levels, range 0–253.

```bash
python validation/validate_real.py      # needs numpy + Pillow
```

Everything below is the actual output; `results_validation.json` holds the same
numbers.

## A — A lossless 8→16 promotion changes nothing

`img16 = img8 * 257` is exact, and every estimator returns the same value:

```
const 0.0   checker 0.0   stripes-x 0.0   stripes-y 0.0
radial 0.0  sine-x 0.0    sine-y 0.0      grad-x/y: no estimate on a photo (see C)
```

**Pass.** Bit depth stores information. It does not create any. Any workflow
that "converts 8-bit data to 16-bit to get more precision" is buying storage,
not signal.

## B — The sum-of-squares overflow is *content dependent*

24 bits is not by itself the trigger. `Σg²` wraps when the per-sample value
exceeds

```
sqrt((2^63 - 1) / 65536) = 1.186e7  =  70.71 % of the 24-bit full scale
```

| scene | mean level | Σg² | overflow |
|---|---:|---:|---|
| as shot | 124 | 5.04e18 | no |
| +15 % exposure | 143 | 6.64e18 | no |
| ×1.5 exposure | 182 | **1.06e19** | **yes** |

So the trap is about **bright content**, not about the depth alone. Testing it
on a mid-gray photograph would have declared the trap nonexistent — which is
exactly what happened on the first run of this script, and is why the ×1.5 case
is in it.

## C — Exact grid replay cannot fire on a photograph

```
grad on the real crop: lo=122.117  hi=127.390  exact=False   (projection span 44.0)
```

A photograph is not a nine-family model, so no integer pair reproduces it, and
the estimator stays in least-squares mode. **This is the boundary of the 0.0000
rows** in `docs/bit-depth.md`: they belong to the corpus, where the truth is on
the grid by construction. On real content the honest error is the fit error,
not zero.

The run also surfaced a smaller fact: `grad`'s monotonicity prefilter rejects a
photograph outright (a noisy projection is not monotone), so on real content the
estimator never even reaches its exact search.

## D — Sub-quantum motion: invisible at 8 bits, readable at 16

Inject a known shift `α = 0.37` gray levels and read it back:

| reader | sees | error |
|---|---:|---:|
| 8-bit | +0.00000 | **0.37000** (0.4 quantum) |
| 16-bit | +0.36965 | 0.00035 (0.09 quantum) |

**Sub-quantum motion is a storage problem, not a precision problem.** No
estimator can recover motion that the acquisition already rounded away; and an
estimator with 16-bit data does not need to be clever to see it.

## E — The half-step bias is a ramp property, and it is in *quanta*

Ramp (`lo=7.3, hi=247.6`), mean of `floor(y) − y`, already in quanta:

```
8-bit −0.501     16-bit −0.498     24-bit −0.502
```

**−0.5 at every depth, always in quanta.** It is half a *step*, not half a gray
level — which is why the familiar "+0.5 gray level" correction works at 8 bits
and overshoots by 128× at 16.

But that −0.5 is a property of *swept phases*. A single flat value does not
behave that way — measured in gray levels it shrinks with depth:

```
flat 128.37:   8-bit −0.370000     16-bit −0.000350     24-bit −0.000006
```

So a correction borrowed from ramps and applied to flat content gets the sign
right and the size wrong. Both cases are now stated separately in
`docs/bit-depth.md`.

## Net

Three of the five claims survived contact with a real image unchanged (A, D,
and the ramp half of E). Two needed sharpening: the overflow became **bright
content** rather than "24 bits", and the half-step rule became **ramp-only**. The
corpus numbers stand; their scope got smaller, which is the useful direction.

---

*Sign-off: 知 & 珩 定版 — 2026-12-07.*
