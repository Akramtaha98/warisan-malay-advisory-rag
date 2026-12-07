"""Analyse expert ratings (v2). Aggregates only; prints no DBP text.

Inputs : two completed rating CSVs (same codes), the private key (code,item,arm),
         optionally the completed answerability sheet.
Rules  : a row with empty scores is an ABSTENTION (kept, not dropped).
Outputs: tables to stdout and --out JSON.
Usage  : python analyze_annotations.py --r1 rater1.csv --r2 rater2.csv --key key_PRIVATE.csv \
                [--answer answerability.csv] [--out ratings_summary.json] [--boot 10000]
"""
import argparse, json
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score

DIMS = ["correctness_1to5", "completeness_1to5", "evidence_support_1to5", "language_1to5"]
YN = "should_have_abstained_Y_N"
rng = np.random.default_rng(3407)


def load(path, key):
    d = pd.read_csv(path, encoding="utf-8-sig").set_index("code")
    d["arm"] = key["arm"]
    d["item"] = key["item"].str.split("|").str[0]
    d["cond"] = key["item"].str.split("|").str[1]
    d["abstained"] = d[DIMS].isna().all(axis=1)
    partial = d[DIMS].isna().any(axis=1) & ~d["abstained"]
    assert not partial.any(), f"{path}: rows with some but not all scores: {list(d.index[partial])[:5]}"
    d[YN] = d[YN].astype(str).str.strip().str.upper().str[0]
    assert d[YN].isin(["Y", "N"]).all(), f"{path}: bad {YN} values"
    return d


def boot_ci(x, n):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    m = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def cluster_boot(df, col, n):
    """Mean of `col` over answered rows, resampling QUESTIONS (items) with all raters' rows kept together."""
    d = df[df[col].notna()]
    if d.empty:
        return (np.nan, np.nan, np.nan)
    g = d.groupby("item")[col].agg(["sum", "count"])
    sums, cnt = g["sum"].values.astype(float), g["count"].values.astype(float)
    idx = rng.integers(0, len(g), (n, len(g)))
    m = sums[idx].sum(1) / cnt[idx].sum(1)
    return sums.sum() / cnt.sum(), *np.percentile(m, [2.5, 97.5])


def qwk(x, y):
    return cohen_kappa_score(x.astype(int), y.astype(int), weights="quadratic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1", required=True); ap.add_argument("--r2", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--answer")
    ap.add_argument("--out", default="ratings_summary.json"); ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    key = pd.read_csv(a.key, encoding="utf-8-sig").set_index("code")
    r1, r2 = load(a.r1, key), load(a.r2, key)
    assert list(r1.index) == list(r2.index), "raters have different codes/order"
    S = {}

    # 1. Agreement
    both = ~r1.abstained & ~r2.abstained
    S["n_rows"] = len(r1); S["n_scored_by_both"] = int(both.sum())
    S["abstain_agreement"] = float((r1.abstained == r2.abstained).mean())
    S["abstain_kappa"] = float(cohen_kappa_score(r1.abstained, r2.abstained))
    S["should_abstain_agreement"] = float((r1[YN] == r2[YN]).mean())
    S["should_abstain_kappa"] = float(cohen_kappa_score(r1[YN], r2[YN]))
    S["should_abstain_Y_rate"] = {"r1": float((r1[YN] == "Y").mean()), "r2": float((r2[YN] == "Y").mean())}
    S["score_agreement"] = {}
    for c in DIMS:
        x, y = r1.loc[both, c], r2.loc[both, c]
        S["score_agreement"][c] = {"exact": float((x == y).mean()), "within1": float(((x - y).abs() <= 1).mean()),
                                   "spearman": float(x.corr(y, method="spearman")), "weighted_kappa": float(qwk(x, y)),
                                   "ceiling_share_5": float(((x == 5) & (y == 5)).mean())}
    print("== Agreement"); print(json.dumps({k: v for k, v in S.items() if k != "score_agreement"}, indent=1))
    print(pd.DataFrame(S["score_agreement"]).T.round(2).to_string())

    # 2. Scores by condition x arm (answered rows only), abstention rate, mean of the two raters
    rows = []
    for (cond, arm), g in pd.concat({"r1": r1, "r2": r2}, names=["rater"]).groupby(["cond", "arm"]):
        rec = {"cond": cond, "arm": arm, "n_per_rater": int(len(g) / 2)}
        rec["abstain_rate"] = float(g.abstained.mean()); rec["answer_coverage"] = 1 - rec["abstain_rate"]
        for c in DIMS:
            m, lo, hi = cluster_boot(g, c, a.boot)
            rec[c] = f"{m:.2f} [{lo:.2f},{hi:.2f}]" if not np.isnan(m) else "n/a"
            rec[c + "_n"] = int(g[c].notna().sum() / 2)
        rows.append(rec)
    T = pd.DataFrame(rows); S["by_cond_arm"] = rows
    print("\n== Scores on answered rows (pooled over raters; bootstrap resamples questions, both raters kept together)")
    print(T[["cond", "arm", "n_per_rater", "abstain_rate", "answer_coverage"] + DIMS].to_string(index=False))
    print("(scored rows per cell: see *_n in JSON; cells with <5 scored rows are descriptive only)")

    # 3. Was abstaining right? (per rater, abstained x should_have_abstained)
    S["abstention_vs_should"] = {}
    for n, d in (("r1", r1), ("r2", r2)):
        g = d[d.cond == "gold_removed"]
        S["abstention_vs_should"][n] = {}
        for arm, h in g.groupby("arm"):
            ct = pd.crosstab(h.abstained, h[YN]).reindex(index=[False, True], columns=["N", "Y"], fill_value=0)
            ab = h[h.abstained]
            S["abstention_vs_should"][n][arm] = {
                "abstained": int(len(ab)), "abstained_but_answerable(N)": int((ab[YN] == "N").sum()),
                "over_abstention_share": float((ab[YN] == "N").mean()) if len(ab) else None,
                "answered": int((~h.abstained).sum()), "answered_but_should_abstain(Y)": int(((~h.abstained) & (h[YN] == "Y")).sum())}
    print("\n== Gold-removed: abstention vs expert 'should have abstained'")
    print(json.dumps(S["abstention_vs_should"], indent=1))

    # 4. Rater-sensitivity: headline over-abstention using either rater, and both-must-say-N / either-says-N
    g1, g2 = r1[(r1.cond == "gold_removed") & (r1.arm == "D_ft_ctx") & r1.abstained], r2.loc[r1[(r1.cond == "gold_removed") & (r1.arm == "D_ft_ctx") & r1.abstained].index]
    if len(g1):
        S["ft_gold_removed_overabstention"] = {"r1_N": float((g1[YN] == "N").mean()), "r2_N": float((g2[YN] == "N").mean()),
                                               "both_N": float(((g1[YN] == "N") & (g2[YN] == "N")).mean()),
                                               "either_N": float(((g1[YN] == "N") | (g2[YN] == "N")).mean()), "n": int(len(g1))}
        it = g1["item"].values; ok = lambda d: (d[YN].values == "N").astype(float)
        a1, a2 = ok(g1), ok(g2); ix = rng.integers(0, len(it), (a.boot, len(it)))
        S["ft_gold_removed_overabstention"]["ci95_items"] = {
            "r1_N": list(np.percentile(a1[ix].mean(1), [2.5, 97.5])), "r2_N": list(np.percentile(a2[ix].mean(1), [2.5, 97.5])),
            "mean_of_raters": list(np.percentile(((a1 + a2) / 2)[ix].mean(1), [2.5, 97.5]))}
        print("\n== Fine-tuned abstentions on gold-removed judged answerable by an expert:", json.dumps(S["ft_gold_removed_overabstention"]))

    # 5. Answerability sheet
    if a.answer:
        s = pd.read_csv(a.answer, encoding="utf-8-sig")
        s.columns = ["split", "id", "ft_answered", "question", "shown_references", "withheld_gold_answer", "ft_answer", "answerable", "correct", "notes"][: len(s.columns)]
        for c in ("answerable", "correct"):
            s[c] = s[c].astype(str).str.strip().str.lower()
        assert s.answerable.isin(["yes", "partly", "no"]).all(), "bad answerable values"
        assert (s.loc[s.ft_answered == 0, "correct"] == "na").all(), "ft_answered=0 rows must be 'na'"
        out = {"n": int(len(s)), "by_ft_answered": pd.crosstab(s.ft_answered, s.answerable).to_dict(),
               "answerable_share_among_declined": {k: float(v) for k, v in s[s.ft_answered == 0].answerable.value_counts(normalize=True).items()},
               "correctness_of_given_answers": s[s.ft_answered == 1].correct.value_counts().to_dict(),
               "by_split": pd.crosstab(s.split, s.answerable).to_dict()}
        out["declined_not_strictly_unanswerable"] = float((s[s.ft_answered == 0].answerable != "no").mean())
        S["answerability"] = out
        print("\n== Answerability sheet (single rater)"); print(json.dumps(out, indent=1))

    json.dump(S, open(a.out, "w"), indent=1, default=str)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
