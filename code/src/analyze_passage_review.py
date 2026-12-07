#!/usr/bin/env python3
"""Analyse the two-rater passage-sufficiency review. Aggregates only.

For each system (base arm B, adapter arm D, similarity gate) and each consensus label (yes / partly / no) it reports
  yes    : false-refusal rate  (declined although the passages suffice)
  no     : unsupported-answer rate (answered although the passages do not support a ruling)
  partly : abstain rate, reported separately
with 95% intervals that resample questions. Items on which the raters disagree are reported separately and excluded from the consensus tables;
per-rater tables are also written.

  python analyze_passage_review.py --r1 r1.csv --r2 r2.csv --key key_PRIVATE.csv --ctx eval_out/contexts.jsonl eval_out_doc/contexts.jsonl \
      --name cluster doc --preds eval_out/preds.jsonl eval_out_doc/preds.jsonl --gate 0.80 0.74 --out passage_summary.json
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R
from simfeat import feature_for_rows

COL = "sufficiency_yes_partly_no"; rng = np.random.default_rng(3407)


def load(path):
    d = pd.read_csv(path, encoding="utf-8-sig").set_index("code")
    d[COL] = d[COL].astype(str).str.strip().str.lower()
    assert d[COL].isin(["yes", "partly", "no"]).all(), f"{path}: sufficiency must be yes/partly/no for every row"
    return d


def rate(x, n=10000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0, "rate": None, "ci95": None}
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return {"n": int(len(x)), "k": int(x.sum()), "rate": float(x.mean()), "ci95": [float(v) for v in np.percentile(m, [2.5, 97.5])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1", required=True); ap.add_argument("--r2", required=True); ap.add_argument("--key", required=True)
    ap.add_argument("--ctx", nargs="+", required=True); ap.add_argument("--name", nargs="+", required=True); ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--gate", nargs="+", type=float, required=True, help="similarity-gate threshold per split (abstain if feature <= threshold)")
    ap.add_argument("--out", default="passage_summary.json")
    a = ap.parse_args()
    r1, r2 = load(a.r1), load(a.r2); key = pd.read_csv(a.key, encoding="utf-8-sig").set_index("code")
    assert list(r1.index) == list(r2.index) == list(key.index), "sheets and key must have the same codes in the same order"
    S = {"n_items": int(len(key))}
    S["agreement"] = {"exact": float((r1[COL] == r2[COL]).mean()), "kappa": float(cohen_kappa_score(r1[COL], r2[COL])),
                      "weighted_kappa": float(cohen_kappa_score(r1[COL].map({"no": 0, "partly": 1, "yes": 2}), r2[COL].map({"no": 0, "partly": 1, "yes": 2}), weights="quadratic")),
                      "crosstab": pd.crosstab(r1[COL], r2[COL]).to_dict()}
    # system decisions
    dec = {}
    for ctx, name, pr, thr in zip(a.ctx, a.name, a.preds, a.gate):
        rows = [json.loads(l) for l in open(ctx, encoding="utf-8")]
        P = {(d["id"], d["condition"], d["arm"]): d for d in map(json.loads, open(pr, encoding="utf-8"))}
        feat = {}
        for cond in ("gold_removed", "pool_retrieved"):
            rr = [r for r in rows if r["condition"] == cond]
            for r, v in zip(rr, feature_for_rows(rr)):
                feat[(r["id"], cond)] = v
        for code, k in key[key.split == name].iterrows():
            i, c = k["id"], k["condition"]
            dec[code] = {"base": R.is_abstain(P[(i, c, "B_base_ctx")]["pred"]), "adapter": R.is_abstain(P[(i, c, "D_ft_ctx")]["pred"]),
                         "gate": bool(feat[(i, c)] <= thr)}
    codes = list(key.index); assert set(codes) <= set(dec), "some key rows have no matching split name"
    def table(label, subset=None):
        out = {}
        pool = codes if subset is None else [c for c in codes if c in subset]
        for sysn in ("base", "adapter", "gate"):
            ab = lambda cs: [float(dec[c][sysn]) for c in cs]
            yes = [c for c in pool if label[c] == "yes"]; no = [c for c in pool if label[c] == "no"]; pa = [c for c in pool if label[c] == "partly"]
            out[sysn] = {"false_refusal_on_yes": rate(ab(yes)), "unsupported_answer_on_no": rate([1 - v for v in ab(no)]), "abstain_on_partly": rate(ab(pa))}
        return out
    cons = {c: (r1.loc[c, COL] if r1.loc[c, COL] == r2.loc[c, COL] else None) for c in codes}
    agreed = {c: v for c, v in cons.items() if v}
    S["consensus_n"] = {"agreed": len(agreed), "disputed": len(codes) - len(agreed), "by_label": pd.Series(list(agreed.values())).value_counts().to_dict()}
    codes_all = codes
    codes = list(agreed); S["consensus"] = table(agreed)
    codes = list(agreed)
    gr = set(key.index[key.condition == "gold_removed"]); ct = set(key.index[key.condition == "pool_retrieved"])
    S["consensus_gold_removed"] = table(agreed, gr); S["consensus_controls"] = table(agreed, ct)
    S["consensus_gold_removed_n"] = pd.Series([v for c, v in agreed.items() if c in gr]).value_counts().to_dict()
    codes = codes_all
    S["by_rater_gold_removed"] = {"r1": table(r1[COL].to_dict(), gr), "r2": table(r2[COL].to_dict(), gr)}
    S["by_rater"] = {"r1": table(r1[COL].to_dict()), "r2": table(r2[COL].to_dict())}
    S["gold_removed_label_distribution"] = {
        "r1": r1.loc[key.condition == "gold_removed", COL].value_counts().to_dict(), "r2": r2.loc[key.condition == "gold_removed", COL].value_counts().to_dict()}
    S["controls_label_distribution"] = {"r1": r1.loc[key.condition == "pool_retrieved", COL].value_counts().to_dict(),
                                        "r2": r2.loc[key.condition == "pool_retrieved", COL].value_counts().to_dict()}
    print(json.dumps(S, indent=1, default=str)); json.dump(S, open(a.out, "w"), indent=1, default=str); print("wrote", a.out)


if __name__ == "__main__":
    main()
