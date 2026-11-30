"""Retrieval baselines and the answer-copy baseline (no generator involved).

For every evaluation item in contexts.jsonl it ranks the knowledge base with dense BGE-M3, BM25 and their reciprocal-rank
fusion (optionally followed by BGE-Reranker-v2-M3), under two regimes:
  full      the whole collection, gold record included       (what the deployed 'pool_retrieved' condition does)
  filtered  gold record and its near-duplicates removed       (what 'gold_removed' does: dense >= dup_th or question TF-IDF >= lex_th)
and reports Recall@{1,3,6}, MRR (full only) and the chrF / token-F1 of simply returning the top-1 retrieved ANSWER
as the system output ('answer-copy'). The answer-copy score is the number the generated arms must beat to claim they add value.

  python retrieval_baselines.py --export ~/warisan_export --ctx eval_out/contexts.jsonl --out eval_out/baselines.json [--rerank]
"""
import argparse, csv, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R


def bm25_scores(docs, queries, k1=1.5, b=0.75):
    from sklearn.feature_extraction.text import CountVectorizer
    import re
    tok = lambda t: re.findall(r"\w+", t.lower())
    cv = CountVectorizer(tokenizer=tok, lowercase=False, token_pattern=None)
    X = cv.fit_transform(docs).tocsc().astype("float32")
    N = X.shape[0]; dl = np.asarray(X.sum(axis=1)).ravel(); avg = dl.mean()
    df = np.asarray((X > 0).sum(axis=0)).ravel(); idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype("float32")
    Xr = X.tocsr(); out = np.zeros((len(queries), N), dtype="float32")
    for qi, q in enumerate(queries):
        for t in set(tok(q)):
            j = cv.vocabulary_.get(t)
            if j is None:
                continue
            col = X[:, j]; rows, tf = col.nonzero()[0], col.data
            out[qi, rows] += idf[j] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[rows] / avg))
    return out


def rrf(rank_lists, k=60):
    sc = {}
    for rl in rank_lists:
        for r, d in enumerate(rl):
            sc[d] = sc.get(d, 0.0) + 1.0 / (k + r + 1)
    return [d for d, _ in sorted(sc.items(), key=lambda x: -x[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True); ap.add_argument("--ctx", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pool-name", default="bge_m3_atomic"); ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--depth", type=int, default=30); ap.add_argument("--dup-th", type=float, default=0.90); ap.add_argument("--lex-th", type=float, default=0.80)
    ap.add_argument("--emb-cache", default=None)
    a = ap.parse_args()
    rows = [r for r in map(json.loads, open(a.ctx)) if r["condition"] == "pool_retrieved"]
    at = list(csv.DictReader(open(os.path.join(a.export, f"dbp_khidmatnasihat_{a.pool_name}.csv"), encoding="utf-8-sig")))
    docs = [R.parse_doc(r["document"]) for r in at]; text = [r["document"] for r in at]
    idx = {r["id"]: i for i, r in enumerate(at)}
    embed = R.bge_embedder()
    cache = a.emb_cache or os.path.join(os.path.dirname(a.ctx), f"recomputed_{a.pool_name}_embeddings.npy")
    A = np.load(cache) if os.path.exists(cache) else np.concatenate([embed(text[i:i + 512]) for i in range(0, len(text), 512)])
    A = R.unit(A.astype("float32")); assert len(A) == len(at)
    XL = R.lex_matrix([d[1] for d in docs])
    gold_i = np.array([idx[r["id"]] for r in rows]); qs = [r["question"] for r in rows]
    Q = R.unit(embed(qs)); dense = Q @ A.T; bm = bm25_scores(text, qs)
    reranker = None
    if a.rerank:
        from FlagEmbedding import FlagReranker
        reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
    res = {}
    for regime in ("full", "filtered"):
        acc = {m: {"rank": [], "chrf": [], "f1": []} for m in ("dense", "bm25", "hybrid_rrf") + (("hybrid_rerank",) if reranker else ())}
        for r, g in enumerate(gold_i):
            allow = np.ones(len(at), bool)
            if regime == "filtered":
                lex = np.asarray((XL[g] @ XL.T).todense()).ravel(); dd = A[g] @ A.T
                allow = ~((dd >= a.dup_th) | (lex >= a.lex_th)); allow[g] = False
            ranked = {}
            for m, s in (("dense", dense[r]), ("bm25", bm[r])):
                s = np.where(allow, s, -1e9); ranked[m] = list(np.argsort(-s)[:a.depth])
            ranked["hybrid_rrf"] = rrf([ranked["dense"], ranked["bm25"]])[:a.depth]
            if reranker:
                cand = ranked["hybrid_rrf"]
                sc = reranker.compute_score([[qs[r], docs[c][1] + "\n" + docs[c][2]] for c in cand], normalize=True)
                ranked["hybrid_rerank"] = [cand[i] for i in np.argsort(-np.asarray(sc))]
            for m, lst in ranked.items():
                rk = (lst.index(g) + 1) if g in lst else 10 ** 6
                top = lst[0]; pred = docs[top][2]; gold = rows[r]["gold"]
                acc[m]["rank"].append(rk); acc[m]["chrf"].append(R.chrf(pred, gold)); acc[m]["f1"].append(100 * R.f1(pred, gold))
        for m, v in acc.items():
            rk = np.array(v["rank"]); cb = R.boot(v["chrf"]); fb = R.boot(v["f1"])
            res[f"{regime}|{m}"] = {"n": len(rk), **({f"recall@{x}": float((rk <= x).mean()) for x in (1, 3, 6)} | {"mrr": float((1 / rk).mean())} if regime == "full" else {}),
                                    "answer_copy_chrf": {"mean": cb[0], "lo": cb[1], "hi": cb[2]}, "answer_copy_f1": {"mean": fb[0], "lo": fb[1], "hi": fb[2]}}
            print(f"{regime:9s}{m:14s} n={len(rk)} " + (f"R@1={res[f'{regime}|{m}']['recall@1']:.3f} R@3={res[f'{regime}|{m}']['recall@3']:.3f} MRR={res[f'{regime}|{m}']['mrr']:.3f} " if regime == "full" else "")
                  + f"answer-copy chrF={cb[0]:.1f} [{cb[1]:.1f},{cb[2]:.1f}] F1={fb[0]:.1f}")
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
