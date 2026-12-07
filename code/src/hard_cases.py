import argparse, json, re, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.feature_extraction.text import TfidfVectorizer
from run_eval import is_abstain

def refs(u):
    return re.findall(r"\nSoalan: (.*?)\nJawapan:", "\n" + u.rsplit("\n\nSoalan:\n", 1)[0], flags=re.S)

ap = argparse.ArgumentParser(); ap.add_argument("--preds", required=True); ap.add_argument("--ctx", required=True); ap.add_argument("--name", default="")
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.ctx, encoding="utf-8")]
vec = TfidfVectorizer(preprocessor=lambda t: re.sub(r"\W+", " ", t.lower()).strip(), ngram_range=(1, 2), sublinear_tf=True)
vec.fit([r["question"] for r in rows] + [x for r in rows for x in refs(r["user"])])
sim = {}
for r in rows:
    xs = refs(r["user"]); q = vec.transform([r["question"]])
    sim[(r["id"], r["condition"])] = max((float((q @ vec.transform([x]).T).toarray()[0, 0]) for x in xs), default=0.0)
meta = {(r["id"], r["condition"]): r for r in rows}
P = [json.loads(l) for l in open(a.preds)]
def rate(arm, cond, sel):
    it = [p for p in P if p["arm"] == arm and p["condition"] == cond and sel(sim[(p["id"], cond)], meta[(p["id"], cond)])]
    return len(it), (np.mean([is_abstain(p["pred"]) for p in it]) if it else float("nan"))
print(f"== {a.name}: abstention rate (strict phrase list) by max question-similarity of the shown references")
for cond in ("gold_removed", "oracle", "pool_retrieved"):
    s = np.array([v for (i, c), v in sim.items() if c == cond]); qs = np.quantile(s, [0, .25, .5, .75, 1.0]); qs[-1] += 1e-9
    for k in range(4):
        sel = lambda v, m, lo=qs[k], hi=qs[k + 1]: lo <= v < hi
        for arm in ("B_base_ctx", "D_ft_ctx"):
            n, r = rate(arm, cond, sel)
            print(f"{cond:14s} quartile {k + 1} (sim {qs[k]:.2f}-{qs[k + 1]:.2f}) {arm:10s} n={n:3d} abstain {r:.2f}")
print("-- pool_retrieved: gold record is the top reference (rank 1) vs lower ranked (rank>1)")
for lab, sel in (("gold_rank==1", lambda v, m: m["gold_rank"] == 1), ("gold_rank>1 ", lambda v, m: m["gold_rank"] > 1)):
    for arm in ("B_base_ctx", "D_ft_ctx"):
        n, r = rate(arm, "pool_retrieved", sel); print(f"{lab} {arm:10s} n={n:3d} abstain {r:.2f}")
