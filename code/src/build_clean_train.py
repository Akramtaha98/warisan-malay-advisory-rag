#!/usr/bin/env python3
"""(v2: per-record random generators; the v4 adapters in the paper were built with the earlier shared-generator version, see README.)
Build a CLEAN training set for a new adapter: no evaluation item, no evaluation-test record and no near-duplicate of either is used
as a training target or as an in-prompt reference.  Identifier-only manifests are written; no record text leaves the server.

  python build_clean_train.py --export ~/warisan_export --emb ~/eval_out/recomputed_bge_m3_atomic_embeddings.npy \
         --eval-ctx ~/eval_out/contexts.jsonl ~/eval_out_doc/contexts.jsonl --out ~/train_clean
"""
import argparse, csv, hashlib, json, os, random, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R

SYSTEM = R.SYSTEM
REFUSAL = ("Maaf, rujukan DBP yang diberikan tidak mengandungi maklumat yang memadai untuk menjawab soalan ini dengan tepat. "
           "Sila kemukakan soalan ini kepada Khidmat Nasihat Bahasa DBP atau rujuk Kamus Dewan dan Tatabahasa Dewan.")
ARABIC = re.compile(r"[؀-ۿݐ-ݿ]")
GREET = re.compile(r"^[^\n]{0,200}(terima kasih)[^\n]{0,200}(menghubungi|KNBDBP|Khidmat Nasihat|DBP)[^\n]*\n?", re.I)


def norm_cat(c):
    c = c.strip().lower()
    for k, v in (("tatabahasa", "Tatabahasa"), ("istilah", "Istilah"), ("makna", "Makna"), ("ejaan", "Ejaan"), ("terjemah", "Terjemahan"), ("lain", "Lain-lain")):
        if k in c:
            return v
    return "Lain-lain"


def clean_a(a):
    a = a.replace("\xa0", " ").strip(); a = re.sub(r"^-\s*", "", a); a = GREET.sub("", a, count=1).strip()
    return re.sub(r"\n{3,}", "\n\n", a)


def clean_q(q):
    q = q.replace("\xa0", " ").strip(); q = re.sub(r"^\s*\d+\s*[.)]\s*", "", q)
    return re.sub(r"\s+", " ", q)


def trunc(s, n):
    return s if len(s) <= n else s[: n - 1].rsplit(" ", 1)[0] + " …"


def fmt_ref(n, r):
    return f"[Rujukan {n}] Kategori: {r['cat']}\nSoalan: {trunc(r['q'], 400)}\nJawapan: {trunc(r['a'], 700)}"


def first_sentence(a, n=220):
    return trunc(re.split(r"(?<=[.!?])\s+|\n", a.strip(), maxsplit=1)[0], n)


def think(r, ref_no, refused):
    q = trunc(r["q"], 160)
    if refused:
        return (f"1. Soalan: \"{q}\" (kategori {r['cat']}).\n2. Semakan rujukan: Rujukan 1 hingga 3 membincangkan perkara lain dan tidak menyentuh isu yang ditanya.\n"
                "3. Keputusan: Tiada hukum atau penjelasan DBP dalam rujukan yang boleh dijadikan asas jawapan.\n4. Tindakan: Nyatakan bahawa rujukan tidak memadai dan elakkan membuat andaian.")
    return (f"1. Soalan: \"{q}\" (kategori {r['cat']}).\n2. Semakan rujukan: Rujukan {ref_no} paling hampir dengan soalan ini; rujukan lain kurang berkaitan.\n"
            f"3. Isi utama: {first_sentence(r['a'])}\n4. Rumusan: Jawapan disusun berdasarkan Rujukan {ref_no} tanpa menambah maklumat di luar rujukan.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--eval-ctx", nargs="+", required=True)
    ap.add_argument("--out", default="train_clean"); ap.add_argument("--pool-name", default="bge_m3_atomic")
    ap.add_argument("--max-train", type=int, default=6000); ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--refusal-frac", type=float, default=0.10); ap.add_argument("--lex-th", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=3407); ap.add_argument("--no-refusal", action="store_true", help="ablation: same records and order, no refusal examples")
    a = ap.parse_args(); rnd = random.Random(a.seed)
    if a.no_refusal:
        a.refusal_frac = 0.0
    rd = lambda f: list(csv.DictReader(open(os.path.join(a.export, f"dbp_khidmatnasihat_{f}.csv"), encoding="utf-8-sig")))
    at, te = rd(a.pool_name), rd("test")
    emb = R.unit(np.load(a.emb).astype("float32")); assert len(emb) == len(at), "embedding rows must match CSV rows"
    docs = [R.parse_doc(r["document"]) for r in at]
    XL = R.lex_matrix([d[1] for d in docs])
    # everything either evaluation split could draw from is excluded: the cluster-split test ids, the document-split test ids and the evaluated items
    ex_ids = {at[i]["id"] for i in R.cluster_split(XL, a.lex_th)} | {r["id"] for r in te}
    for f in a.eval_ctx:
        ex_ids |= {json.loads(l)["id"] for l in open(f, encoding="utf-8")}
    ex_pos = np.array([i for i, r in enumerate(at) if r["id"] in ex_ids])
    cand = [i for i, r in enumerate(at) if r["id"] not in ex_ids]
    # drop any remaining record whose question is a near-duplicate of an excluded record
    sim = np.asarray((XL[cand] @ XL[ex_pos].T).max(axis=1).todense()).ravel()
    keep = [i for i, s in zip(cand, sim) if s < a.lex_th]
    print(f"records {len(at)} | excluded ids {len(ex_ids)} | near-duplicates of excluded dropped {len(cand) - len(keep)} | candidate pool {len(keep)}")
    recs = []; seen = set()
    for i in keep:
        cat, q, ans = norm_cat(docs[i][0]), clean_q(docs[i][1]), clean_a(docs[i][2])
        if ARABIC.search(q) or ARABIC.search(ans) or len(q) < 20 or len(ans) < 40 or len(ans) > 1800 or len(q) > 700:
            continue
        key = re.sub(r"\W+", " ", q.lower()).strip()
        if key in seen:
            continue
        seen.add(key); recs.append(dict(idx=i, id=at[i]["id"], cat=cat, q=q, a=ans))
    rnd.shuffle(recs)
    val, train = recs[: a.n_val], recs[a.n_val:]
    print(f"usable {len(recs)} -> val {len(val)} | train pool {len(train)}")
    T = emb[[r["idx"] for r in train]]
    def neighbours(r, k=3):
        s = T @ emb[r["idx"]]; out = []
        for j in np.argsort(-s)[: k + 8]:
            if train[j]["idx"] == r["idx"]:
                continue
            out.append((train[j], float(s[j])))
            if len(out) == k:
                break
        return out
    def rng_for(rid, tag):
        # one independent generator per record and purpose, so changing --refusal-frac cannot change any other example
        return random.Random(int(hashlib.sha256(f"{a.seed}|{rid}|{tag}".encode()).hexdigest()[:16], 16))
    def make(r, refused):
        nb = neighbours(r)
        if refused:
            refs = [n[0] for n in nb[:3]]; ref_no = None
        else:
            refs = [n[0] for n in nb[:2]] + [r]; rng_for(r["id"], "shuffle").shuffle(refs); ref_no = refs.index(r) + 1
        user = "Konteks Rujukan DBP:\n" + "\n\n".join(fmt_ref(i + 1, x) for i, x in enumerate(refs)) + f"\n\nSoalan:\n{r['q']}"
        ans = REFUSAL if refused else r["a"]
        ex = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                           {"role": "assistant", "content": f"<think>\n{think(r, ref_no, refused)}\n</think>\n{ans}"}]}
        return ex, [x["id"] for x in refs]
    def would_refuse(r, allow_refusal):
        nb = neighbours(r)
        return bool(allow_refusal and rng_for(r["id"], "refuse").random() < a.refusal_frac and nb and nb[0][1] < 0.72)
    os.makedirs(a.out, exist_ok=True)
    tr, used, n_ref, refused_ids, kept_ids = [], set(), 0, [], []
    for r in train:
        if len(tr) >= a.max_train:
            break
        ex, ids = make(r, False)                       # length filter always uses the non-refusal form, so the kept set does not depend on --refusal-frac
        if len(ex["messages"][1]["content"]) > 5500:
            continue
        refused = would_refuse(r, True)
        if refused:
            ex, ids = make(r, True)
        tr.append(ex); kept_ids.append(r["id"]); n_ref += refused; used |= set(ids); refused_ids.append(r["id"]) if refused else None
    vl, vused = [], set()
    for r in val:
        ex, ids = make(r, False); vl.append(ex); vused |= set(ids)
    assert not (used & ex_ids), "LEAK: an excluded record appears in a training prompt or target"
    assert not (vused & ex_ids), "LEAK in validation prompts"
    w = lambda name, rows: open(os.path.join(a.out, name), "w", encoding="utf-8").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    w("train_data.jsonl", tr); w("val_data.jsonl", vl)
    open(os.path.join(a.out, "train_ids.txt"), "w").write("\n".join(sorted(kept_ids)) + "\n")
    open(os.path.join(a.out, "refusal_ids.txt"), "w").write("\n".join(sorted(refused_ids)) + "\n")
    open(os.path.join(a.out, "excluded_ids.txt"), "w").write("\n".join(sorted(ex_ids)) + "\n")
    rep = {"train_examples": len(tr), "val_examples": len(vl), "refusal_examples": n_ref, "refusal_share": round(n_ref / max(1, len(tr)), 4),
           "excluded_ids": len(ex_ids), "overlap_train_prompts_with_excluded": len(used & ex_ids),
           "sha256_train": hashlib.sha256(open(os.path.join(a.out, "train_data.jsonl"), "rb").read()).hexdigest(),
           "sha256_val": hashlib.sha256(open(os.path.join(a.out, "val_data.jsonl"), "rb").read()).hexdigest()}
    json.dump(rep, open(os.path.join(a.out, "train_report.json"), "w"), indent=1); print(rep)


if __name__ == "__main__":
    main()
