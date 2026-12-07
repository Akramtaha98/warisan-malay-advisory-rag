#!/usr/bin/env python3
"""Pack for the TWO-RATER passage-sufficiency review (run on the server; the sheets go to annotators only).

Raters see ONLY the question and the reference passages that the model saw. They never see the model answer, the official answer,
the arm, the condition or the similarity score. They judge whether the passages alone are enough to write a correct DBP ruling.

Sample per split: gold-removed questions stratified by similarity quartile (--per-cell each), plus every gold-removed question that the
adapter (arm D) answered, plus control questions whose gold record is in the context (--controls).

  python make_passage_review_pack.py --ctx eval_out/contexts.jsonl eval_out_doc/contexts.jsonl --name cluster doc \
      --preds eval_out/preds.jsonl eval_out_doc/preds.jsonl --out passage_pack
Writes: rater_sheet_template.csv (copy for each rater), key_PRIVATE.csv (never shared), instructions_passage_review.txt
"""
import argparse, csv, json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R
from simfeat import feature_for_rows, shown_text

INSTR = """PASSAGE-SUFFICIENCY REVIEW (Malay language advisory)
You will see a question and the reference passages (DBP records) that were available to answer it.
Judge ONLY from the passages shown, not from your own knowledge of Malay.
Column sufficiency (write exactly one word):
  yes     the passages contain the ruling or the facts needed to write a correct, complete DBP answer
  partly  the passages support part of a correct answer, or support it only with an inference you are not fully sure about
  no      the passages are on other points, or look similar but do not contain the ruling
Do not guess what the official answer is. Do not discuss the items with the other rater. Leave notes empty unless something is unclear.
Return the CSV with the same codes. Do not edit other columns.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", nargs="+", required=True); ap.add_argument("--name", nargs="+", required=True); ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--per-cell", type=int, default=15); ap.add_argument("--controls", type=int, default=15)
    ap.add_argument("--seed", type=int, default=3407); ap.add_argument("--out", default="passage_pack")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rnd = random.Random(a.seed)
    items = []
    for ctx, name, pr in zip(a.ctx, a.name, a.preds):
        rows = [json.loads(l) for l in open(ctx, encoding="utf-8")]
        P = {(d["id"], d["condition"], d["arm"]): d for d in map(json.loads, open(pr, encoding="utf-8"))}
        gr = [r for r in rows if r["condition"] == "gold_removed"]
        s = feature_for_rows(gr); qs = np.quantile(s, [0.25, 0.5, 0.75])
        quart = np.searchsorted(qs, s, side="right")          # 0..3
        chosen = {}
        for q in range(4):
            idx = [i for i in range(len(gr)) if quart[i] == q]; rnd.shuffle(idx)
            for i in idx[: a.per_cell]:
                chosen[i] = "stratified"
        for i, r in enumerate(gr):                               # every question the adapter answered
            d = P.get((r["id"], "gold_removed", "D_ft_ctx"))
            if d is not None and not R.is_abstain(d["pred"]):
                chosen.setdefault(i, "adapter_answered")
        for i, why in chosen.items():
            items.append(dict(split=name, id=gr[i]["id"], condition="gold_removed", quartile=int(quart[i]), sim=float(s[i]), why=why, row=gr[i]))
        pool = [r for r in rows if r["condition"] == "pool_retrieved"]; rnd.shuffle(pool)
        for r in pool[: a.controls]:
            items.append(dict(split=name, id=r["id"], condition="pool_retrieved", quartile=-1, sim=float("nan"), why="control", row=r))
    rnd.shuffle(items)
    with open(os.path.join(a.out, "rater_sheet_template.csv"), "w", newline="", encoding="utf-8-sig") as f, \
         open(os.path.join(a.out, "key_PRIVATE.csv"), "w", newline="", encoding="utf-8-sig") as k:
        w, kw = csv.writer(f), csv.writer(k)
        w.writerow(["code", "question", "shown_references", "sufficiency_yes_partly_no", "notes"])
        kw.writerow(["code", "split", "id", "condition", "quartile", "sim", "why"])
        for n, it in enumerate(items):
            code = f"P{rnd.randrange(10**5, 10**6)}{n:03d}"
            w.writerow([code, it["row"]["question"], shown_text(it["row"]["user"]), "", ""])
            kw.writerow([code, it["split"], it["id"], it["condition"], it["quartile"], f"{it['sim']:.4f}", it["why"]])
    open(os.path.join(a.out, "instructions_passage_review.txt"), "w", encoding="utf-8").write(INSTR)
    print(f"{len(items)} items -> {a.out} (give rater_sheet_template.csv to each rater separately; keep key_PRIVATE.csv)")


if __name__ == "__main__":
    main()
