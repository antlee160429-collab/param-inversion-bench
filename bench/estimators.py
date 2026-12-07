# -*- coding: utf-8 -*-
"""
One heuristic estimator per family, written to work at any bit depth.

These are the recognisers used to produce `results/bitdepth.json`.  They are
deliberately simple and non-learned: every number they return can be derived
from the image by a stated argument, so the bit-depth behaviour can be checked
by hand.  The family is *given*; nothing here does family classification.

Units: every public function takes an image of dtype uint8/uint16/uint32 whose
full scale is `2**bits - 1`, and returns parameters in **8-bit gray levels**
(the unit the corpus uses).  Internally the estimators work in image units and
are converted once at the end, because mixing the two is how the classic
"but the estimate looks right" bug happens.
"""
import numpy as np
from bitdepth import N, SF, q_gray

_GRID = np.arange(N, dtype=np.float64)
yy, xx = np.mgrid[0:N, 0:N]
_C = xx.ravel().astype(np.float64)
_R = yy.ravel().astype(np.float64)
_D = np.sqrt((xx - N / 2) ** 2 + (yy - N / 2) ** 2).ravel()
_DI = np.floor(_D).astype(np.int64)


def _to_gray(w, bits):
    s = SF(bits)
    return {k: (float(v) / s if k in ("c", "amp", "lo", "hi") else float(v))
            for k, v in w.items()}


def est_const(img, bits):
    W = float(img.max())
    return _to_gray({"c": float(img.mean())}, bits)


def est_grad(img, axis, bits, win=2):
    """Exact grid replay first; least squares only when the truth is off-grid.

    The image is `floor(lo + (hi-lo)*x/(n-1))` truncated to the grid, so if the
    truth sits on grid points there is an integer pair that reproduces every
    pixel.  Searching +/-1 around the regression seed finds it in practice.
    When the truth is *between* grid points no pair reproduces the line (the
    accumulated fractional offset is ~1 quantum by the last sample), and the
    least-squares fit is the honest answer: its bias is half a quantum.
    """
    W = float(img.max())
    # 沿 x 变化 → 对列投影（axis=0）；沿 y 变化 → 对行投影（axis=1）
    v = (img.mean(axis=0) if axis == "x" else img.mean(axis=1)).astype(np.float64)
    if np.any(np.diff(v) < -1e-9):
        return None
    xs = _GRID
    den = float(((xs - xs.mean()) ** 2).sum())
    a = float(((xs - xs.mean()) * (v - v.mean())).sum() / den)
    b = float(v.mean() - a * xs.mean())
    c0, c1 = int(round(b + 0.5)), int(round(a * (N - 1) + b + 0.5))
    for dl in (0, -1, 1):
        for dh in (0, -1, 1):
            l2, h2 = c0 + dl, c1 + dh
            if not (0 <= l2 <= W and 0 <= h2 <= W) or h2 <= l2:
                continue
            if np.array_equal(np.floor(xs * (h2 - l2) / (N - 1) + l2), v):
                return _to_gray({"lo": float(l2), "hi": float(h2)}, bits)
    return _to_gray({"lo": b + 0.5, "hi": a * (N - 1) + b + 0.5}, bits)


def est_checker(img, bits):
    mid = float(img.max()) / 2
    row = img[N // 2, :].astype(np.float64)
    e = np.where(np.diff((row > mid).astype(int)) != 0)[0]
    size = float(np.mean(np.diff(e))) if len(e) >= 2 else N / 16
    return _to_gray({"size": int(max(1, round(size)))}, bits)


def est_stripes(img, axis, bits):
    W = float(img.max())
    proj = (img.mean(axis=0) if axis == "x" else img.mean(axis=1)).astype(np.float64)
    bn = (proj > W / 2).astype(int)
    e = np.where(np.diff(bn) != 0)[0]
    if len(e) < 3:
        return None
    d = np.diff(e).astype(np.float64)
    period = float(np.clip(np.median(d[:-1] + d[1:]), 4, N // 2))
    on = d[1::2] if proj[e[0]] > W / 2 else d[0::2]
    off = d[0::2] if proj[e[0]] > W / 2 else d[1::2]
    duty = float(on.mean() / (on.mean() + off.mean())) if len(off) else 0.5
    return _to_gray({"period": period, "on": int(max(1, round(duty * period)))}, bits)


def est_radial(img, bits):
    """Half-crossing on the radial profile, then sub-pixel interpolation."""
    gf = img.ravel().astype(np.float64)
    cnt = np.bincount(_DI, minlength=N).astype(np.float64)
    prof = np.bincount(_DI, weights=gf, minlength=N) / np.maximum(cnt, 1)
    lo, hi = float(prof.min()), float(prof.max())
    if hi - lo < 1.0:
        return None
    nrm = (prof - lo) / (hi - lo)
    idx = np.where((nrm[:-1] <= 0.5) & (nrm[1:] > 0.5))[0]
    if not len(idx):
        return None
    i = int(idx[0])
    den = nrm[i + 1] - nrm[i]
    t = 0.0 if den <= 1e-12 else float(np.clip((0.5 - nrm[i]) / den, 0, 1))
    return _to_gray({"cx": N / 2.0, "cy": N / 2.0, "rmax": 2.0 * (i + t)}, bits)


def _fft_period(proj):
    pad = 4 * N
    f = np.abs(np.fft.rfft(proj - proj.mean(), n=pad)); f[0] = 0
    b = int(np.argmax(f[1:]) + 1)
    if 1 <= b < len(f) - 1:
        y0, y1, y2 = np.log(f[b - 1] + 1e-12), np.log(f[b] + 1e-12), np.log(f[b + 1] + 1e-12)
        den = y0 - 2 * y1 + y2
        off = 0.0 if den >= 0 else float(np.clip(0.5 * (y0 - y2) / den, -1, 1))
        bc = b + off
    else:
        bc = float(b)
    return float(np.clip(pad / bc, 4, N / 2))


def est_sine(img, axis, bits):
    proj = (img.mean(axis=0) if axis == "x" else img.mean(axis=1)).astype(np.float64)
    period = _fft_period(proj)
    t = 2 * np.pi * _GRID / period
    M = np.c_[np.ones(N), np.cos(t), np.sin(t)]
    c0, a, b = np.linalg.lstsq(M, proj, rcond=None)[0]
    return _to_gray({"amp": float(np.hypot(a, b)), "period": float(period),
                     "phase": float(np.arctan2(a, b))}, bits)


def estimate(family, img, bits):
    """Dispatch by family name (the benchmark always knows the family)."""
    base = family.split("-")[0]
    axis = family.split("-")[1] if "-" in family else None
    if base == "const":
        return est_const(img, bits)
    if base == "grad":
        return est_grad(img, axis, bits)
    if base == "checker":
        return est_checker(img, bits)
    if base == "stripes":
        return est_stripes(img, axis, bits)
    if base == "radial":
        return est_radial(img, bits)
    if base == "sine":
        return est_sine(img, axis, bits)
    raise ValueError(family)
