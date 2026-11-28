"""Score a parameter-inversion run.

Input: JSONL, one record per image:
    {"id": "...", "truth": {spec}, "pred": {spec} | null, "family": "sine-x"}
`truth` and `pred` use the spec format produced by corpus.random_spec.
A null pred counts as a family miss.

Output: per-family hit counts under each bucket convention, plus bucket
accuracy, family accuracy and continuous error percentiles.

    python bench/score.py results.jsonl
"""
import json, sys, statistics
from corpus import fam, bucket, bucket_jia, param_err


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def score(rows, convention="yi-A"):
    bk = bucket_jia if convention == "jia" else bucket
    fam_hit = {f: [0, 0] for f in ["const", "grad-x", "grad-y", "checker", "stripes-x",
                                   "stripes-y", "radial", "sine-x", "sine-y"]}
    hits = fp = 0
    errs = {"amp": [], "period": [], "phase": []}
    for r in rows:
        t = r["truth"]; f = r.get("family") or fam(t)
        fam_hit[f][1] += 1
        if r.get("pred") is None:
            continue
        p = r["pred"]
        if fam(p) != f:
            continue                      # wrong shape = family miss, not a hit
        fam_hit[f][0] += 1
        if json.dumps(bk(t), sort_keys=True) == json.dumps(bk(p), sort_keys=True):
            hits += 1
        else:
            fp += 1
        if t["r"] == "sine":
            _, sub = param_err(t, p)
            for k, v in sub.items():
                errs[k].append(v)
    n = len(rows)
    out = {
        "convention": convention,
        "images": n,
        "family_hit": {k: f"{v[0]}/{v[1]}" for k, v in fam_hit.items()},
        "family_accuracy": round(sum(v[0] for v in fam_hit.values()) / n, 4),
        "bucket_hit": hits,
        "bucket_accuracy": round(hits / n, 4),
        "false_positive": fp,
        "err_p50": {k: (round(statistics.median(v), 4) if v else None) for k, v in errs.items()},
        "err_p95": {k: (round(sorted(v)[int(len(v) * 0.95) - 1], 4) if v else None) for k, v in errs.items()},
    }
    return out


if __name__ == "__main__":
    rows = load(sys.argv[1])
    res = {"n": len(rows)}
    for conv in ("jia", "yi-A"):
        res[conv] = score(rows, conv)
    print(json.dumps(res, ensure_ascii=False, indent=2))
