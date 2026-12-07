# -*- coding: utf-8 -*-
"""How far does bit depth actually buy accuracy?

Runs the corpus at 8, 16 and 24 bits, estimates each family with
`estimators.estimate`, and reports the largest absolute error per field.
Everything is expressed in 8-bit gray levels, so the three columns are directly
comparable; `q_gray(bits)` gives the quantum each column is judged against.

    python bench/highbit_probe.py            # full 108 images per depth
    python bench/highbit_probe.py --subset 1  # one seed, quick check
"""
import json, os, sys, argparse
import numpy as np
from corpus import random_spec, SEEDS, CAND, fam
from bitdepth import render, q_gray, q_gray as q
from estimators import estimate

K = 4
FIELDS = {"grad": ["lo", "hi"], "const": ["c"], "checker": ["size"],
          "stripes": ["on"], "radial": ["rmax"], "sine": ["amp", "period"]}


def run(bits, seeds):
    errs = {}
    for sd in seeds:
        rng = np.random.default_rng(sd)
        for f in CAND:
            for _ in range(K):
                spec = random_spec(f, rng)
                img = render(spec, bits)
                got = estimate(f, img, bits)
                if got is None:
                    continue
                for k in FIELDS[spec["r"]]:
                    e = abs(float(got[k]) - float(spec[k]))
                    errs.setdefault(f"{spec['r']}.{k}", []).append(e)
    return {k: max(v) for k, v in errs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=0,
                    help="use only the first N seeds (0 = all three)")
    ap.add_argument("--json", default=None, help="write the table to this path")
    a = ap.parse_args()
    seeds = SEEDS[:a.subset] if a.subset else SEEDS
    n = len(seeds) * len(CAND) * K

    print(f"{n} images per depth, errors in 8-bit gray levels\n")
    out = {}
    for bits in (8, 16, 24):
        e = run(bits, seeds)
        out[str(bits)] = {k: round(v, 6) for k, v in e.items()}
        print(f"{bits:>2}-bit   q = {q(bits):.5f}")
        for r in ("const", "grad", "checker", "stripes", "radial", "sine"):
            cols = [f"{k.split('.')[1]}={v:.4f}" for k, v in sorted(e.items()) if k.startswith(r + ".")]
            print(f"   {r:8s} " + "  ".join(cols))
        print()

    # sub-gray-level truth: 8-bit acquisition truncates 7.3 to 7; 16-bit keeps it
    print("sub-quantum truth (lo=7.3, hi=247.6):")
    out["sub"] = {}
    for bits in (8, 16, 24):
        spec = {"r": "grad", "axis": "x", "lo": 7.3, "hi": 247.6}
        got = estimate("grad-x", render(spec, bits), bits)
        e = (abs(got["lo"] - 7.3), abs(got["hi"] - 247.6))
        print(f"   {bits:>2}-bit  lo={got['lo']:.5f} hi={got['hi']:.5f}   "
              f"err={e[0]:.5f}/{e[1]:.5f} gray = {e[0] / q(bits):.2f}/{e[1] / q(bits):.2f} quanta")
        out["sub"][str(bits)] = {"lo": round(got["lo"], 6), "hi": round(got["hi"], 6),
                                 "err": [round(e[0], 6), round(e[1], 6)]}
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
