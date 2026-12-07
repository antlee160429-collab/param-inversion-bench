# -*- coding: utf-8 -*-
"""
Bit depth: rendering at any grid, and the quantum that grid implies.

The corpus in `corpus.py` is 8-bit.  This module generalises it to b bits
without touching the geometry: the continuous model is computed exactly as in
`corpus.decode`, then truncated (floor, not round) at `L = 2**b - 1`, which is
what a real acquisition path does.

    q(b) = 255 / (2**b - 1)     # one quantum, expressed in 8-bit gray levels

8-bit -> q = 1.0
16-bit -> q = 0.00389
24-bit -> q = 1.5e-5

`SF(b) = (2**b-1)/255` is the other direction: 1 gray level = SF quanta.  Any
estimator that works in image units (0..W) must be divided by SF before it is
compared with a truth expressed in gray levels.  Mixing these two directions is
the single most common way to get nonsense out of a bit-depth change.
"""
import numpy as np
from corpus import xx, yy, N

SF = lambda b: (2.0 ** b - 1.0) / 255.0
q_gray = lambda b: 255.0 / (2.0 ** b - 1.0)


def render(spec, bits):
    """Continuous model, then floor at L.  Returns uint dtype for the grid."""
    L = int(2 ** bits - 1)
    s = SF(bits)
    r = spec["r"]
    if r == "const":
        g = np.full((N, N), float(spec["c"]))
    elif r == "grad":
        ax = xx if spec["axis"] == "x" else yy
        g = ax * (spec["hi"] - spec["lo"]) / (N - 1) + spec["lo"]
    elif r == "checker":
        g = (((xx // spec["size"]) + (yy // spec["size"])) % 2) * 255.0
    elif r == "stripes":
        ax = xx if spec["axis"] == "x" else yy
        g = np.where((ax % spec["period"]) < spec["on"], 255.0, 0.0)
    elif r == "radial":
        d = np.sqrt((xx - spec["cx"]) ** 2 + (yy - spec["cy"]) ** 2)
        g = np.clip(d * 255.0 / spec["rmax"], 0, 255)
    elif r == "sine":
        ax = xx if spec["axis"] == "x" else yy
        g = np.clip(128 + spec["amp"] * np.sin(2 * np.pi * ax / spec["period"] + spec["phase"]),
                    0, 255)
    else:
        raise ValueError(r)
    return np.clip(np.floor(g * s), 0, L).astype(np.uint8 if bits <= 8 else
                                                 (np.uint16 if bits <= 16 else np.uint32))


def bits_from_step(step):
    """Quantisation step (in gray levels) -> bit depth."""
    return 8 if step < 2 else (6 if step < 10 else (4 if step < 27 else (3 if step < 60 else 2)))


def tol(family, bits):
    """Tolerance for this family at this depth.

    Three classes, and they are *not* symmetric:

      exact      const / grad (integer truth) / pixel geometry
                 -> one quantum.  The truth sits on the grid, so a recogniser
                    that replays the grid can hit it exactly.
      fit        lo/hi of a ramp, sine amplitude
                 -> the least-squares floor: q / sqrt(12N) is the standard error
                    of a 256-point fit, but the *estimator's* own bias usually
                    dominates well before that.  See docs/bit-depth.md.
      structure  radial radius, sine period, sine phase
                 -> set by the estimator geometry (half a bin, a few periods in
                    the window), independent of bit depth.  Extra bits buy
                    nothing here.
    """
    q = q_gray(bits)
    if family in ("const", "grad", "checker", "stripes"):
        return q
    if family == "radial":
        return 1.0            # half-bin, in gray levels
    if family == "sine":
        return 0.5            # amp fits to ~0.07, period to ~0.37
    return q
