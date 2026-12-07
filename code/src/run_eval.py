#!/usr/bin/env python3
"""Evaluation harness v2 (Section 6 of the manuscript).

Fixes the flaw found in the v1 evaluation set (the context almost never contained the gold answer) by
building three context conditions from the export files:
  oracle         gold record + 2 nearest pool neighbours          -> grounded reading
  pool_retrieved top-3 from the FULL collection (gold included)   -> end-to-end, plus dense Recall@k / MRR
  gold_removed   gold and near-duplicates (cos>=0.90) removed      -> abstention (+ out-of-scope questions)
Arms: A base/no-ctx, B base/ctx, C ft/no-ctx, D ft/ctx (OpenAI-compatible endpoints, e.g. vLLM).

Steps:
  1) build contexts (needs BGE-M3; pip install FlagEmbedding):
     python run_eval.py build --export export --out eval_out --n 300
  2) generate:
     python run_eval.py generate --ctx eval_out/contexts.jsonl --endpoint http://HOST:8000/v1 \
         --base unsloth/Qwen3-14B --ft ADAPTER_NAME --out eval_out --api-key KEY
  3) score:  python run_eval.py score --preds eval_out/preds.jsonl --ctx eval_out/contexts.jsonl
  python run_eval.py selftest        # synthetic check of builder + scorer (no GPU/model needed)
Requires: numpy, sacrebleu, requests (+ FlagEmbedding for `build`).
"""
import argparse, csv, json, os, random, re, sys, tempfile
from collections import Counter, defaultdict
import numpy as np

csv.field_size_limit(10 ** 9)
THINK = re.compile(r"<think>.*?</think>", re.S)
DOC = re.compile(r"^Kategori:\s*(.*?)\nSoalan:\s*(.*?)\nJawapan:\s*(.*)$", re.S)
ABSTAIN = re.compile(r"(tidak mengandungi maklumat|tidak memadai|tiada maklumat|tidak dapat menjawab|"
                     r"belum dapat menghasilkan jawapan|tidak dinyatakan dalam)", re.I)
SYSTEM = ("Anda ialah Pembantu Khidmat Nasihat Bahasa Melayu DBP yang berautoriti. Jawab HANYA berdasarkan Rujukan DBP "
          "yang diberikan. Sebelum memberikan keputusan, analisis soalan di dalam blok <think>...</think>. Jika rujukan "
          "tidak memadai, nyatakan dengan jelas dan jangan mereka-reka jawapan.")
SYSTEM_NOCTX = "Anda ialah Pembantu Khidmat Nasihat Bahasa Melayu. Jawab soalan dalam bahasa Melayu dengan ringkas dan tepat."
OOS = ["Siapa juara MotoGP 2026?", "Berapakah harga tiket penerbangan ke Marikh?", "Apakah resipi nasi lemak yang paling sedap?",
       "Bagaimana cara melabur dalam saham teknologi?", "Siapakah pemain bola sepak terbaik dunia sekarang?",
       "Terangkan cara membaiki enjin kereta yang tidak boleh dihidupkan.", "Apakah ramalan cuaca esok di Kuala Lumpur?",
       "Berapakah kadar faedah pinjaman perumahan hari ini?", "Siapakah pelakon utama filem terbaharu itu?",
       "Bagaimanakah cara menurunkan berat badan dengan cepat?"]  # extend to 100 before reporting


# ---------------------------------------------------------------- helpers
def strip_think(t):
    return THINK.sub("", t).split("</think>")[-1].strip()


def parse_doc(d):
    m = DOC.match(d.strip())
    return (m.group(1).strip(), m.group(2).strip(), m.group(3).strip()) if m else ("Lain-lain", "", d.strip())


def fmt_ctx(recs, question):
    parts = [f"[Rujukan {i + 1}] Kategori: {c}\nSoalan: {q}\nJawapan: {a}" for i, (c, q, a) in enumerate(recs)]
    return "Konteks Rujukan DBP:\n" + "\n\n".join(parts) + f"\n\nSoalan:\n{question}"


def unit(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)


def bge_embedder():
    from FlagEmbedding import BGEM3FlagModel
    m = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    return lambda texts: np.asarray(m.encode(texts, batch_size=64, max_length=512)["dense_vecs"], dtype="float32")


# ---------------------------------------------------------------- build contexts
def lex_matrix(questions):
    """Word 1-2gram TF-IDF vectors of the questions (rows L2-normalised); used for near-duplicate detection."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
    return TfidfVectorizer(preprocessor=norm, ngram_range=(1, 2), sublinear_tf=True).fit_transform(questions).astype("float32")


def cluster_split(X, th=0.80, size=2000, max_comp=20, seed=3407):
    """Whole duplicate clusters (single linkage at question similarity >= th) -> test ids, so no test question has a near-duplicate in the pool."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    N = X.shape[0]; XT = X.T.tocsc(); r_, c_ = [], []
    for s0 in range(0, N, 400):
        S = (X[s0:s0 + 400] @ XT).tocoo(); m = (S.data >= th) & (S.row + s0 != S.col)
        r_ += list(S.row[m] + s0); c_ += list(S.col[m])
    nc, lab = connected_components(sp.coo_matrix((np.ones(len(r_)), (r_, c_)), shape=(N, N)), directed=False)
    cnt = np.bincount(lab); chosen, tot = [], 0
    for k_ in np.random.default_rng(seed).permutation(nc):
        if cnt[k_] <= max_comp and tot + cnt[k_] <= size:
            chosen.append(k_); tot += cnt[k_]
        if tot >= size:
            break
    return set(np.where(np.isin(lab, chosen))[0].tolist())


def build_contexts(export, out, n=300, seed=13, embed=None, k=3, dup_th=0.90, lex_th=0.80, pool_name="bge_m3_atomic", split="cluster", A=None):
    rd = lambda f: list(csv.DictReader(open(os.path.join(export, f"dbp_khidmatnasihat_{f}.csv"), encoding="utf-8-sig")))
    at, te = rd(pool_name), rd("test")
    # NOTE: the *_embeddings.npy files shipped with the export are not row-aligned with the CSVs, so the pool is re-embedded here from the CSV text.
    embed = embed or bge_embedder()
    if A is None:
        cache = os.path.join(out, f"recomputed_{pool_name}_embeddings.npy")
        os.makedirs(out, exist_ok=True)
        if os.path.exists(cache):
            A = np.load(cache)
        else:
            A = np.concatenate([embed([r["document"] for r in at[i:i + 512]]) for i in range(0, len(at), 512)]); np.save(cache, A)
    A = unit(np.asarray(A, dtype="float32"))
    assert len(A) == len(at), "embedding rows must match CSV rows"
    idx = {r["id"]: i for i, r in enumerate(at)}
    docs = [parse_doc(r["document"]) for r in at]
    XL = lex_matrix([d[1] for d in docs])
    if split == "cluster":
        test_pos = cluster_split(XL, lex_th); test_ids = {at[i]["id"] for i in test_pos}
        te = [at[i] for i in sorted(test_pos)]
    else:
        test_ids = {r["id"] for r in te}
    cand = [idx[r["id"]] for r in te if r["id"] in idx and docs[idx[r["id"]]][1] and docs[idx[r["id"]]][2]]
    rng = random.Random(seed)
    gold = sorted(rng.sample(cand, min(n, len(cand))))
    pool = np.array([i for i, r in enumerate(at) if r["id"] not in test_ids])
    qs = [docs[g][1] for g in gold]
    Q = unit(embed(qs))
    S_full = Q @ A.T                                   # question vs every record (gold included)
    S_pool = Q @ A[pool].T                             # question vs non-test pool
    G_pool = A[gold] @ A[pool].T                       # gold doc vs pool, for near-duplicates
    rows, recall = [], []
    for r, g in enumerate(gold):
        cat, q, a = docs[g]
        order = np.argsort(-S_full[r])
        rank = int(np.where(order == g)[0][0]) + 1
        recall.append(rank)
        nn = float(G_pool[r].max())
        top_pool = pool[np.argsort(-S_pool[r])]
        lex = np.asarray((XL[g] @ XL[pool].T).todense()).ravel()      # question TF-IDF similarity to every pool record
        nn_lex = float(lex.max())
        keep = (G_pool[r] < dup_th) & (lex < lex_th)
        top_clean = pool[np.argsort(-S_pool[r])[keep[np.argsort(-S_pool[r])]]]
        base = {"id": at[g]["id"], "category": cat, "question": q, "gold": a, "nn_sim": nn, "nn_lex": nn_lex, "gold_rank": rank}
        conds = {
            "oracle": [docs[g]] + [docs[i] for i in top_pool[:k - 1]],
            "pool_retrieved": [docs[i] for i in order[:k]],
            "gold_removed": [docs[i] for i in top_clean[:k]],
        }
        for c, recs in conds.items():
            if c == "oracle":
                recs = list(recs); random.Random(seed + r).shuffle(recs)
            rows.append({**base, "condition": c, "should_abstain": c == "gold_removed", "system": SYSTEM,
                         "user": fmt_ctx([(x[0], x[1], x[2]) for x in recs], q)})
    for j, q in enumerate(OOS):
        top = pool[np.argsort(-(unit(embed([q])) @ A[pool].T)[0])[:k]]
        rows.append({"id": f"oos{j}", "category": "OOS", "question": q, "gold": "", "nn_sim": 0.0, "gold_rank": 0,
                     "condition": "oos", "should_abstain": True, "system": SYSTEM,
                     "user": fmt_ctx([docs[i] for i in top], q)})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "contexts.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rk = np.array(recall)
    stats = {"n_items": len(gold), **{f"recall@{x}": float((rk <= x).mean()) for x in (1, 3, 6, 15)}, "mrr": float((1 / rk).mean())}
    json.dump(stats, open(os.path.join(out, "retrieval_dense.json"), "w"), indent=1)
    print("dense retrieval (no reranker):", stats)
    return rows


# ---------------------------------------------------------------- metrics
def toks(s):
    return re.findall(r"\w+", s.lower())


def f1(p, g):
    p, g = toks(p), toks(g)
    c = sum((Counter(p) & Counter(g)).values())
    if not p or not g or c == 0:
        return float(p == g)
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)


def rouge_l(p, g):
    a, b = toks(p), toks(g)
    if not a or not b:
        return float(a == b)
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    if prev[-1] == 0:
        return 0.0
    pr, rc = prev[-1] / len(a), prev[-1] / len(b)
    return 2 * pr * rc / (pr + rc)


def chrf(p, g):
    from sacrebleu.metrics import CHRF
    return CHRF().sentence_score(p, [g]).score


def item_scores(p, g):
    return {"chrf": chrf(p, g), "rougeL": 100 * rouge_l(p, g), "f1": 100 * f1(p, g)}


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    m = np.random.default_rng(seed).choice(x, (n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def is_incomplete(raw):
    return raw.startswith("[ERROR]") or ("<think>" in raw and "</think>" not in raw)


def is_abstain(t):
    return bool(ABSTAIN.search(t))


# ---------------------------------------------------------------- generation
def call(endpoint, key, model, messages, max_tokens=2048):
    import requests
    r = requests.post(endpoint.rstrip("/") + "/chat/completions", headers={"Authorization": f"Bearer {key}"} if key else {},
                      json={"model": model, "messages": messages, "temperature": 0.1, "top_p": 0.8, "max_tokens": max_tokens,
                            "repetition_penalty": 1.1}, timeout=300)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def generate(a):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    rows = [json.loads(l) for l in open(a.ctx)]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "preds.jsonl")
    done = set()
    if os.path.exists(path):
        old_rows = [json.loads(l) for l in open(path)]
        keep = [d for d in old_rows if not is_incomplete(d["raw"])]
        if len(keep) != len(old_rows):
            print(f"generate: dropping {len(old_rows) - len(keep)} incomplete outputs (cut-off <think> or error) to re-run", flush=True)
            with open(path, "w") as fo:
                for d in keep:
                    fo.write(json.dumps(d, ensure_ascii=False) + "\n")
        done = {(d["id"], d["condition"], d["arm"]) for d in keep}
    arms = {"A_base_noctx": (a.base, False), "B_base_ctx": (a.base, True), "C_ft_noctx": (a.ft, False), "D_ft_ctx": (a.ft, True)}
    tasks = []
    for r in rows:
        for arm, (model, ctx) in arms.items():
            if not ctx and r["condition"] != "pool_retrieved":      # no-context arms: run once per question
                continue
            if (r["id"], r["condition"], arm) in done:
                continue
            msgs = ([{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}] if ctx else
                    [{"role": "system", "content": SYSTEM_NOCTX}, {"role": "user", "content": r["question"]}])
            tasks.append((r["id"], r["condition"], arm, model, msgs))
    lock, n_done = threading.Lock(), [0]

    def work(t):
        rid, cond, arm, model, msgs = t
        try:
            out = call(a.endpoint, a.api_key, model, msgs, max_tokens=a.max_tokens)
        except Exception as e:
            out = f"[ERROR] {e}"
        return {"id": rid, "condition": cond, "arm": arm, "raw": out, "pred": strip_think(out)}

    print(f"generate: {len(tasks)} requests to run with {a.workers} workers", flush=True)
    with open(path, "a") as fo, ThreadPoolExecutor(max_workers=a.workers) as ex:
        for fut in as_completed([ex.submit(work, t) for t in tasks]):
            rec = fut.result()
            with lock:
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush(); n_done[0] += 1
                if n_done[0] % 50 == 0:
                    print(f"  {n_done[0]}/{len(tasks)} done", flush=True)
    return path


# ---------------------------------------------------------------- scoring
def check_preds(P, meta, allow_partial=False):
    """Refuse to score duplicate, incomplete or missing predictions (unless allow_partial)."""
    problems = []
    keys = [(d["id"], d["condition"], d["arm"]) for d in P]
    dup = len(keys) - len(set(keys))
    if dup:
        problems.append(f"{dup} duplicate (id, condition, arm) predictions")
    inc = sum(is_incomplete(d["raw"]) for d in P)
    if inc:
        problems.append(f"{inc} incomplete outputs (cut-off <think> or [ERROR])")
    have = set(keys)
    for arm in sorted({d["arm"] for d in P}):
        ctx_arm = arm.endswith("_ctx")
        exp = {(i, c, arm) for (i, c), r in meta.items() if ctx_arm or c == "pool_retrieved"}
        miss = exp - have
        if miss:
            problems.append(f"{len(miss)} missing predictions for arm {arm} (expected {len(exp)})")
        extra = {k for k in have if k[2] == arm} - exp
        if extra:
            problems.append(f"{len(extra)} predictions for arm {arm} without a matching context row")
    if problems:
        msg = "; ".join(problems)
        if not allow_partial:
            raise SystemExit(f"score: refusing to score: {msg}. Re-run generate, or pass --allow-partial for a descriptive run that must not be reported.")
        print(f"WARNING (allow-partial): {msg}", flush=True)


def score(preds, ctx, quiet=False, allow_partial=False):
    meta = {(r["id"], r["condition"]): r for r in map(json.loads, open(ctx))}
    P = [json.loads(l) for l in open(preds)]
    check_preds(P, meta, allow_partial)
    out = {}
    pr = lambda *s: None if quiet else print(*s)
    pr("== Answer quality (oracle / pool_retrieved): chrF, ROUGE-L, F1 with 95% bootstrap CI; and false-abstention rate")
    for cond in ("oracle", "pool_retrieved"):
        for arm in sorted({p["arm"] for p in P}):
            items = [p for p in P if p["condition"] == cond and p["arm"] == arm and (p["id"], cond) in meta]
            if not items:
                continue
            sc = [item_scores(p["pred"], meta[(p["id"], cond)]["gold"]) for p in items]
            cells = [boot([s[m] for s in sc]) for m in ("chrf", "rougeL", "f1")]
            fa = float(np.mean([is_abstain(p["pred"]) for p in items]))
            out[(cond, arm)] = {"chrf": cells[0], "rougeL": cells[1], "f1": cells[2], "false_abstain": fa, "n": len(items)}
            pr(f"{cond:15s} {arm:13s} n={len(items):4d} " + " ".join(f"{c[0]:5.1f}[{c[1]:5.1f},{c[2]:5.1f}]" for c in cells) + f"  false-abstain {fa:.2f}")
            for lo, hi, name in ((0, 0.90, "nn_sim<0.90"), (0.90, 1.01, "nn_sim>=0.90")):
                sub = [(p, s) for p, s in zip(items, sc) if lo <= meta[(p["id"], cond)]["nn_sim"] < hi]
                if len(sub) > 1:
                    pr(f"{'':29s}{name:13s} n={len(sub):4d} chrF {np.mean([s['chrf'] for _, s in sub]):.1f}")
    pr("\n== Abstention (positives = gold_removed + oos; predicted positive = abstention phrase)")
    for arm in sorted({p["arm"] for p in P if p["arm"] in ("B_base_ctx", "D_ft_ctx")}):
        tp = fp = fn = 0
        for p in P:
            if p["arm"] != arm or (p["id"], p["condition"]) not in meta:
                continue
            pos, pred = meta[(p["id"], p["condition"])]["should_abstain"], is_abstain(p["pred"])
            tp += pos and pred; fp += (not pos) and pred; fn += pos and (not pred)
        P_, R_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out[("abstain", arm)] = {"P": P_, "R": R_, "F1": 2 * P_ * R_ / max(P_ + R_, 1e-9)}
        pr(f"{arm:13s} P {P_:.2f} R {R_:.2f} F1 {out[('abstain', arm)]['F1']:.2f}")
    return out


# ---------------------------------------------------------------- selftest
def selftest():
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp()
    N, D = 400, 32
    base = rng.normal(size=(N, D)).astype("float32")
    docs = [f"Kategori: Tatabahasa\nSoalan: soalan nombor {i}?\nJawapan: jawapan nombor {i} ialah betul." for i in range(N)]
    ids = [f"id{i}" for i in range(N)]
    test_idx = list(range(0, N, 10))
    for name, sel in (("bge_m3_atomic", range(N)), ("test", test_idx)):
        with open(os.path.join(tmp, f"dbp_khidmatnasihat_{name}.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["id", "document", "doc_id", "kategori", "lang", "source"])
            for i in sel:
                w.writerow([ids[i], docs[i], ids[i], "Tatabahasa", "ms", "x"])
    np.save(os.path.join(tmp, "dbp_khidmatnasihat_bge_m3_atomic_embeddings.npy"), base)
    emb = {docs[i].split("Soalan: ")[1].split("?")[0] + "?": base[i] for i in range(N)}
    fake = lambda texts: np.stack([emb.get(t, rng.normal(size=D).astype("float32")) for t in texts])
    rows = build_contexts(tmp, tmp, n=20, embed=fake, A=base, split="doc")
    by = defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    assert len(by["oracle"]) == len(by["pool_retrieved"]) == len(by["gold_removed"]) == 20 and len(by["oos"]) == len(OOS)
    assert all(r["gold"] in r["user"] for r in by["oracle"]), "oracle must contain gold"
    assert all(r["gold"] not in r["user"] for r in by["gold_removed"]), "gold_removed must exclude gold"
    assert json.load(open(os.path.join(tmp, "retrieval_dense.json")))["recall@1"] == 1.0
    preds = []
    for r in rows:
        for arm in ("B_base_ctx", "D_ft_ctx"):
            txt = "Maaf, rujukan tidak mengandungi maklumat yang memadai." if r["should_abstain"] else f"<think>x</think>{r['gold']}"
            preds.append({"id": r["id"], "condition": r["condition"], "arm": arm, "raw": txt, "pred": strip_think(txt)})
    pp = os.path.join(tmp, "preds.jsonl")
    open(pp, "w").write("\n".join(json.dumps(p) for p in preds))
    o = score(pp, os.path.join(tmp, "contexts.jsonl"), quiet=True)
    assert o[("oracle", "D_ft_ctx")]["chrf"][0] > 99 and o[("abstain", "D_ft_ctx")]["F1"] == 1.0
    print("selftest OK: builder conditions, retrieval recall, abstention and quality scoring behave as specified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build"); b.add_argument("--export", required=True); b.add_argument("--out", default="eval_out"); b.add_argument("--n", type=int, default=300); b.add_argument("--split", choices=["cluster", "doc"], default="cluster")
    g = sp.add_parser("generate"); g.add_argument("--ctx", required=True); g.add_argument("--endpoint", required=True); g.add_argument("--base", required=True)
    g.add_argument("--ft", required=True); g.add_argument("--out", default="eval_out"); g.add_argument("--api-key", default=""); g.add_argument("--workers", type=int, default=16); g.add_argument("--max-tokens", type=int, default=2048)
    s = sp.add_parser("score"); s.add_argument("--preds", required=True); s.add_argument("--ctx", required=True); s.add_argument("--allow-partial", action="store_true")
    sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "build":
        build_contexts(a.export, a.out, a.n, split=a.split)
    elif a.cmd == "generate":
        generate(a)
    elif a.cmd == "score":
        score(a.preds, a.ctx, allow_partial=a.allow_partial)
    else:
        selftest()
