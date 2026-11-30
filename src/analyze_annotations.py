"""Combine two raters' completed ratings_template.csv files with key_PRIVATE.csv -> per-arm means, weighted kappa, paired comparison.
  python analyze_annotations.py --r1 rater1.csv --r2 rater2.csv --key key_PRIVATE.csv --out annotation_results.json
Prints aggregate numbers only (safe to publish)."""
import argparse, csv, json
from collections import defaultdict
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--r1", required=True); ap.add_argument("--r2", required=True); ap.add_argument("--key", required=True); ap.add_argument("--out", default="annotation_results.json")
a = ap.parse_args()
rd = lambda f: {r["code"]: r for r in csv.DictReader(open(f, encoding="utf-8-sig"))}
r1, r2, key = rd(a.r1), rd(a.r2), rd(a.key)
DIMS = ["correctness_1to5", "completeness_1to5", "evidence_support_1to5", "language_1to5"]
def wkappa(x, y, k=5, quad=True):
    x, y = np.array(x) - 1, np.array(y) - 1
    O = np.zeros((k, k)); [O.__setitem__((i, j), O[i, j] + 1) for i, j in zip(x, y)]
    E = np.outer(O.sum(1), O.sum(0)) / O.sum(); W = np.array([[((i - j) ** 2 if quad else abs(i - j)) / (k - 1) ** (2 if quad else 1) for j in range(k)] for i in range(k)])
    return 1 - (W * O).sum() / (W * E).sum()
def boot(v, n=10000, s=0):
    v = np.asarray(v, float); g = np.random.default_rng(s); m = g.choice(v, (n, len(v))).mean(1); return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
out = {"n_codes": len(key), "kappa_quadratic": {}, "mean": defaultdict(dict), "paired": {}}
codes = [c for c in key if c in r1 and c in r2 and all(r1[c][d] and r2[c][d] for d in DIMS)]
out["n_rated_by_both"] = len(codes)
for d in DIMS:
    out["kappa_quadratic"][d] = float(wkappa([int(r1[c][d]) for c in codes], [int(r2[c][d]) for c in codes]))
score = defaultdict(lambda: defaultdict(dict))   # dim -> arm -> item -> mean of raters
for c in codes:
    for d in DIMS: score[d][key[c]["arm"]][key[c]["item"]] = (int(r1[c][d]) + int(r2[c][d])) / 2
for d in DIMS:
    for arm, v in score[d].items(): out["mean"][d][arm] = boot(list(v.values()))
    arms = sorted(score[d])
    if len(arms) == 2:
        common = sorted(set(score[d][arms[0]]) & set(score[d][arms[1]])); diff = [score[d][arms[1]][i] - score[d][arms[0]][i] for i in common]
        out["paired"][d] = {"contrast": f"{arms[1]} - {arms[0]}", "n": len(diff), "mean_diff_ci": boot(diff)}
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))
