"""Training/test overlap check for the evaluated adapter.

Compares every evaluation question (cluster and document splits) with the training file the adapter was trained on
(ChatML jsonl produced by build_train_data.py) and writes the ids of evaluation items that were NOT seen in training.

  python check_overlap.py --train PATH/train_data.jsonl [--val PATH/val_data.jsonl] \
      --ctx eval_out/contexts.jsonl eval_out_doc/contexts.jsonl --name cluster doc --out overlap_out

Two exposure levels per evaluation item:
  target : the item's question or answer was a training TARGET (assistant turn, loss computed on it)
  shown  : it appeared only inside the retrieved context of some training prompt (no loss on it)
An item is 'clean' when no match exists at either level.
"""
import argparse, json, os, re

import numpy as np

SPLIT_Q = re.compile(r"\n\nSoalan:\n(.*)$", re.S)
REF = re.compile(r"\[Rujukan \d+\] Kategori: .*?\nSoalan: (.*?)\nJawapan: (.*?)(?=\n\n\[Rujukan \d+\]|\n\nSoalan:\n|$)", re.S)
norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()


def read_train(path):
    targets, shown, think_template, n, refusals = [], [], 0, 0, 0
    for line in open(path, encoding="utf-8"):
        m = json.loads(line)["messages"]
        user, asst = m[1]["content"], m[2]["content"]
        q = SPLIT_Q.search(user)
        ans = asst.split("</think>")[-1].strip()
        think = asst.split("</think>")[0]
        n += 1
        think_template += bool("Semakan rujukan:" in think and ("Rumusan:" in think or "Keputusan:" in think))
        if ans.startswith("Maaf, rujukan DBP"):
            refusals += 1
        else:
            targets.append((q.group(1).strip() if q else "", ans))
        for rq, ra in REF.findall(user):
            shown.append((rq.strip(), ra.strip()))
    return targets, shown, {"n_examples": n, "refusal_examples": refusals, "template_think_share": think_template / max(n, 1)}


def tfidf_max(eval_q, train_q):
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(preprocessor=norm, ngram_range=(1, 2), sublinear_tf=True).fit(list(eval_q) + list(train_q))
    E, T = v.transform(eval_q), v.transform(train_q)
    best = np.zeros(E.shape[0], dtype="float32")
    for s in range(0, E.shape[0], 200):
        S = (E[s:s + 200] @ T.T).tocsr()
        best[s:s + 200] = S.max(axis=1).toarray().ravel()
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val", default=None)
    ap.add_argument("--ctx", nargs="+", required=True); ap.add_argument("--name", nargs="+", required=True)
    ap.add_argument("--out", default="overlap_out"); ap.add_argument("--th", type=float, default=0.80)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    targets, shown, info = read_train(a.train)
    print("training file:", info)
    tq, ta = [norm(q) for q, _ in targets], {norm(x) for _, x in targets}
    sq, sa = [norm(q) for q, _ in shown], {norm(x) for _, x in shown}
    tq_set, sq_set = set(tq), set(sq)
    report = {"train": info}
    for ctx, name in zip(a.ctx, a.name):
        items = [r for r in map(json.loads, open(ctx)) if r["condition"] == "pool_retrieved"]
        ids, eq, eg = [r["id"] for r in items], [r["question"] for r in items], [r["gold"] for r in items]
        nq, ng = [norm(x) for x in eq], [norm(x) for x in eg]
        lex_t = tfidf_max(eq, [q for q, _ in targets]); lex_s = tfidf_max(eq, [q for q, _ in shown])
        rows = []
        for i, rid in enumerate(ids):
            rows.append({"id": rid, "q_exact_target": nq[i] in tq_set, "a_exact_target": ng[i] in ta, "lex_target": float(lex_t[i]),
                         "q_exact_shown": nq[i] in sq_set, "a_exact_shown": ng[i] in sa, "lex_shown": float(lex_s[i])})
        tgt = [r["q_exact_target"] or r["a_exact_target"] or r["lex_target"] >= a.th for r in rows]
        shw = [r["q_exact_shown"] or r["a_exact_shown"] or r["lex_shown"] >= a.th for r in rows]
        clean = [rows[i]["id"] for i in range(len(rows)) if not (tgt[i] or shw[i])]
        clean_t = [rows[i]["id"] for i in range(len(rows)) if not tgt[i]]
        rep = {"n": len(rows), "question_exact_in_targets": int(sum(r["q_exact_target"] for r in rows)),
               "answer_exact_in_targets": int(sum(r["a_exact_target"] for r in rows)),
               f"question_tfidf>={a.th}_to_target": int(sum(r["lex_target"] >= a.th for r in rows)),
               "any_target_overlap": int(sum(tgt)), "any_shown_overlap": int(sum(shw)),
               "clean_ids_strict": len(clean), "clean_ids_target_only": len(clean_t)}
        report[name] = rep
        print(f"\n== {name}: {rep}")
        open(os.path.join(a.out, f"clean_ids_{name}.txt"), "w").write("\n".join(clean) + "\n")
        open(os.path.join(a.out, f"clean_ids_target_only_{name}.txt"), "w").write("\n".join(clean_t) + "\n")
        json.dump(rows, open(os.path.join(a.out, f"overlap_rows_{name}.json"), "w"))
    if a.val:
        vt = [json.loads(l)["messages"][1]["content"] for l in open(a.val, encoding="utf-8")]
        report["val_file_examples"] = len(vt)
    json.dump(report, open(os.path.join(a.out, "overlap_report.json"), "w"), indent=1)
    print("\nwrote", os.path.join(a.out, "overlap_report.json"))


if __name__ == "__main__":
    main()
