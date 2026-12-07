#!/usr/bin/env python3
"""Does fine-tuning add anything to abstention beyond a retrieval-similarity threshold?
Feature = max TF-IDF cosine between the question and the QUESTIONS of the references shown in its context (CPU only, no model).
Positives = items that should abstain (gold_removed + oos); negatives = oracle + pool_retrieved.  Prints AUC and the best-threshold P/R/F1
(threshold picked on the same data, so it is an optimistic upper bound for this baseline; also reports 5-fold CV F1).
  python threshold_baseline.py --ctx ~/eval_out/contexts.jsonl ~/eval_out_doc/contexts.jsonl --name cluster doc
"""
import argparse, json, re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

def refs(u):
    body = u.rsplit("\n\nSoalan:\n", 1)[0]
    return re.findall(r"\nSoalan: (.*?)\nJawapan:", "\n" + body, flags=re.S)

def prf(y, p):
    P, R, F, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0); return P, R, F

ap = argparse.ArgumentParser(); ap.add_argument("--ctx", nargs="+", required=True); ap.add_argument("--name", nargs="+", required=True)
a = ap.parse_args()
for path, name in zip(a.ctx, a.name):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rows = [r for r in rows if r["condition"] in ("oracle", "pool_retrieved", "gold_removed", "oos")]
    Q = [r["question"] for r in rows]; R = [refs(r["user"]) for r in rows]
    vec = TfidfVectorizer(preprocessor=lambda t: re.sub(r"\W+", " ", t.lower()).strip(), ngram_range=(1, 2), sublinear_tf=True)
    vec.fit(Q + [x for rs in R for x in rs])
    s = np.array([max((float((vec.transform([q]) @ vec.transform([x]).T).toarray()[0, 0]) for x in rs), default=0.0) for q, rs in zip(Q, R)])
    y = np.array([int(r["should_abstain"]) for r in rows]); score = -s          # low similarity -> abstain
    ths = np.unique(s); f1s = [prf(y, (s <= t).astype(int))[2] for t in ths]; t0 = ths[int(np.argmax(f1s))]
    P, R_, F = prf(y, (s <= t0).astype(int))
    cv = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(s, y):
        tt = np.unique(s[tr]); b = tt[int(np.argmax([prf(y[tr], (s[tr] <= t).astype(int))[2] for t in tt]))]
        cv.append(prf(y[te], (s[te] <= b).astype(int))[2])
    print(f"== {name}: n={len(rows)} positives={int(y.sum())} | AUC {roc_auc_score(y, score):.3f} | best-threshold {t0:.2f}: P {P:.2f} R {R_:.2f} F1 {F:.2f} | 5-fold CV F1 {np.mean(cv):.2f}")
