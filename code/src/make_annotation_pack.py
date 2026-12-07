"""Build the blinded expert-rating pack. Output goes ONLY to the annotators (contains DBP text): never to the public repo.

  python make_annotation_pack.py --ctx eval_out/contexts.jsonl --preds eval_out/preds.jsonl --n 100 --out annotation_pack
Writes ratings_template.csv (one row per item x arm, shuffled, arm hidden behind a random code, columns for the 4 rubric scores
+ abstain-appropriate flag), key_PRIVATE.csv (code -> arm; keep it away from raters) and instructions.txt.
Items are stratified by category, from the pool_retrieved and gold_removed conditions (50/50).
"""
import argparse, csv, json, os, random
from collections import defaultdict
ap = argparse.ArgumentParser()
ap.add_argument("--ctx", required=True); ap.add_argument("--preds", required=True); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--out", default="annotation_pack"); ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--arms", nargs="+", default=["B_base_ctx", "D_ft_ctx"])
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rnd = random.Random(a.seed)
meta = {(r["id"], r["condition"]): r for r in map(json.loads, open(a.ctx))}
P = {(p["id"], p["condition"], p["arm"]): p["pred"] for p in map(json.loads, open(a.preds))}
strip = lambda t: t.split("</think>")[-1].strip()
picked = []
for cond in ("pool_retrieved", "gold_removed"):
    ids = [i for (i, c) in meta if c == cond and all((i, cond, m) in P for m in a.arms)]
    bycat = defaultdict(list)
    for i in ids: bycat[meta[(i, cond)]["category"]].append(i)
    for v in bycat.values(): rnd.shuffle(v)
    cats = sorted(bycat); out = []
    while len(out) < a.n // 2 and any(bycat.values()):
        for c in cats:
            if bycat[c] and len(out) < a.n // 2: out.append(bycat[c].pop())
    picked += [(i, cond) for i in out]
rows, key = [], []
for i, cond in picked:
    m = meta[(i, cond)]
    for arm in a.arms:
        code = f"R{rnd.randrange(10**6):06d}"
        rows.append({"code": code, "item": f"{i}|{cond}", "category": m["category"], "question": m["question"], "reference_answer": m["gold"],
                     "system_answer": strip(P[(i, cond, arm)]), "correctness_1to5": "", "completeness_1to5": "", "evidence_support_1to5": "", "language_1to5": "", "should_have_abstained_Y_N": "", "notes": ""})
        key.append({"code": code, "item": f"{i}|{cond}", "arm": arm})
rnd.shuffle(rows)
w = csv.DictWriter(open(os.path.join(a.out, "ratings_template.csv"), "w", encoding="utf-8-sig", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
w = csv.DictWriter(open(os.path.join(a.out, "key_PRIVATE.csv"), "w", newline=""), fieldnames=["code", "item", "arm"]); w.writeheader(); w.writerows(key)
open(os.path.join(a.out, "instructions.txt"), "w").write(
"Rate each system_answer against the reference_answer (the DBP answer) on 1-5: correctness (language facts right), completeness, evidence_support (every claim traceable to DBP practice), language quality.\n"
"Where the reference answer is the DBP ruling, an answer that contradicts it is incorrect. Fill should_have_abstained_Y_N = Y if the question cannot be answered from the reference alone.\n"
"Rate independently; do not discuss with the other rater. Arms are hidden. This file contains DBP records: do not share it or paste it into external tools.\n")
print(f"{len(rows)} rows ({len(picked)} items x {len(a.arms)} arms) in {a.out}/")
