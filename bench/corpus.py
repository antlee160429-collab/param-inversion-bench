# -*- coding: utf-8 -*-
"""
Parameter-inversion bench · corpus + bucketing conventions
===========================================================
N=256 8-bit grayscale images are generated from a parametric spec (nine
families: const, grad-x/y, checker, stripes-x/y, radial, sine-x/y), then
quantised into "buckets".  A recogniser is scored by whether its estimated
params land in the same bucket as the truth, plus continuous parameter error.

Bucket conventions:
  - jia (equidistant, Q=16): every field rounds to a multiple of 16.
  - yi-A (default): amp/period snap to nearest prototype {40,56}/{48,80},
    everything else equidistant.
"""
import json
import numpy as np

N = 256
yy, xx = np.mgrid[0:N, 0:N]
Q = 16
SEEDS = [3, 11, 23]
K = 4
CAND = ["const", "grad-x", "grad-y", "checker", "stripes-x", "stripes-y",
        "radial", "sine-x", "sine-y"]


def random_spec(f, r):
    if f == "const":
        return {"r": "const", "c": int(r.integers(60, 200))}
    if f == "grad-x":
        return {"r": "grad", "axis": "x", "lo": int(r.integers(0, 40)), "hi": int(r.integers(215, 256))}
    if f == "grad-y":
        return {"r": "grad", "axis": "y", "lo": int(r.integers(0, 40)), "hi": int(r.integers(215, 256))}
    if f == "checker":
        return {"r": "checker", "size": int(r.choice([12, 20, 24]))}
    if f == "stripes-x":
        p = int(r.choice([24, 40, 48])); return {"r": "stripes", "axis": "x", "period": p, "on": int(p / 2 + r.integers(-4, 5))}
    if f == "stripes-y":
        p = int(r.choice([24, 40, 48])); return {"r": "stripes", "axis": "y", "period": p, "on": int(p / 2 + r.integers(-4, 5))}
    if f == "radial":
        return {"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": float(r.choice([80, 100, 115]))}
    if f == "sine-x":
        return {"r": "sine", "axis": "x", "amp": float(r.choice([40, 56])),
                "period": float(r.choice([48, 80])), "phase": float(r.uniform(0, 2 * np.pi))}
    if f == "sine-y":
        return {"r": "sine", "axis": "y", "amp": float(r.choice([40, 56])),
                "period": float(r.choice([48, 80])), "phase": float(r.uniform(0, 2 * np.pi))}


def decode(spec):
    r = spec["r"]
    if r == "const":
        return np.full((N, N), spec["c"], np.uint8)
    if r == "grad":
        ax = xx if spec["axis"] == "x" else yy
        return (ax * (spec["hi"] - spec["lo"]) / (N - 1) + spec["lo"]).astype(np.uint8)
    if r == "checker":
        return ((((xx // spec["size"]) + (yy // spec["size"])) % 2) * 255).astype(np.uint8)
    if r == "stripes":
        ax = xx if spec["axis"] == "x" else yy
        return np.where((ax % spec["period"]) < spec["on"], 255, 0).astype(np.uint8)
    if r == "radial":
        d = np.sqrt((xx - spec["cx"]) ** 2 + (yy - spec["cy"]) ** 2)
        return np.clip(d * 255 / spec["rmax"], 0, 255).astype(np.uint8)
    if r == "sine":
        ax = xx if spec["axis"] == "x" else yy
        return np.clip(128 + spec["amp"] * np.sin(2 * np.pi * ax / spec["period"] + spec["phase"]),
                       0, 255).astype(np.uint8)
    raise ValueError(r)


def fam(spec):
    axis = spec.get("axis")
    return spec["r"] + ("-" + axis if axis in ("x", "y") else "")


BUCKET_FIELDS = {"lo", "hi", "cx", "cy", "rmax", "amp", "period"}


# ---- 桶口径（2026-11-28 起：乙-A 为正式口径，知批；甲保留供对照）----
# 乙-A：amp/period 改为对真值原型集最近邻归类（原型 amp{40,56}、period{48,80}，界放两原型中点）；
#       phase 仍走现行 16 桶。依据 W14（15→22/24）与 W15（全表 96→103、族命中 108/108 不掉、假阳性 0）。
AMP_PROTO = (40.0, 56.0)
PER_PROTO = (48.0, 80.0)


def _nn(v, proto):
    return min(proto, key=lambda p: abs(p - v))


def bucket_jia(spec, q=Q):
    """甲 · 现行等距 Q=16 口径（保留作对照）。"""
    out = dict(spec)
    for f in BUCKET_FIELDS:
        if f in out:
            out[f] = round(out[f] / q) * q
    if "phase" in out:
        ph = (out["phase"] % (2 * np.pi)) / (2 * np.pi) * 255
        out["phase"] = round(ph / q) * q
    return out


def bucket(spec, q=Q):
    """乙-A · 正式口径：amp/period 原型最近邻，其余同甲。"""
    out = dict(spec)
    for f in BUCKET_FIELDS:
        if f in out:
            out[f] = round(out[f] / q) * q
    if spec.get("r") == "sine":
        out["amp"] = _nn(spec["amp"], AMP_PROTO)
        out["period"] = _nn(spec["period"], PER_PROTO)
    if "phase" in out:
        ph = (out["phase"] % (2 * np.pi)) / (2 * np.pi) * 255
        out["phase"] = round(ph / q) * q
    return out


def bucket_hit(a, b):
    return json.dumps(bucket(a), sort_keys=True) == json.dumps(bucket(b), sort_keys=True)


def param_err(truth, hat):
    r = truth["r"]
    sub = {}
    if r == "sine":
        dph = abs(hat["phase"] - truth["phase"])
        dph = min(dph, 2 * np.pi - dph)
        sub["period"] = abs(hat["period"] - truth["period"]) / truth["period"]
        sub["amp"] = abs(hat["amp"] - truth["amp"]) / truth["amp"]
        sub["phase"] = dph / (2 * np.pi)
        return max(sub.values()), sub
    raise ValueError(r)
