import argparse, csv, json, os, random, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.feature_extraction.text import TfidfVectorizer
from run_eval import is_abstain

def refs(u):
    return re.findall(r"\nSoalan: (.*?)\nJawapan:", "\n" + u.rsplit("\n\nSoalan:\n", 1)[0], flags=re.S)

ap = argparse.ArgumentParser(); ap.add_argument("--ctx", nargs="+", required=True); ap.add_argument("--preds", nargs="+", required=True)
ap.add_argument("--name", nargs="+", required=True); ap.add_argument("--n", type=int, default=50); ap.add_argument("--out", default="answerability_sheet.csv")
a = ap.parse_args(); rnd = random.Random(7); out = []
for cp, pp, name in zip(a.ctx, a.preds, a.name):
    rows = [json.loads(l) for l in open(cp, encoding="utf-8")]
    vec = TfidfVectorizer(preprocessor=lambda t: re.sub(r"\W+", " ", t.lower()).strip(), ngram_range=(1, 2), sublinear_tf=True)
    vec.fit([r["question"] for r in rows] + [x for r in rows for x in refs(r["user"])])
    gr = [r for r in rows if r["condition"] == "gold_removed"]
    for r in gr:
        q = vec.transform([r["question"]]); r["_s"] = max((float((q @ vec.transform([x]).T).toarray()[0, 0]) for x in refs(r["user"])), default=0.0)
    P = {(p["id"]): p["pred"] for p in map(json.loads, open(pp)) if p["arm"] == "D_ft_ctx" and p["condition"] == "gold_removed"}
    top = sorted(gr, key=lambda r: -r["_s"])[: len(gr) // 2]
    answered = [r for r in top if not is_abstain(P[r["id"]])]; abst = [r for r in top if is_abstain(P[r["id"]])]
    rnd.shuffle(abst); pick = answered[: a.n] + abst[: max(0, a.n - len(answered))]
    for r in pick:
        out.append({"split": name, "id": r["id"], "ft_answered": int(not is_abstain(P[r["id"]])), "question": r["question"],
                    "shown_references": r["user"].rsplit("\n\nSoalan:\n", 1)[0].replace("Konteks Rujukan DBP:\n\n", ""),
                    "withheld_gold_answer": r.get("gold", ""), "ft_answer": P[r["id"]][:600],
                    "R_answerable_from_shown_references (yes/partly/no)": "", "R_ft_answer_correct_if_given (yes/partly/no/na)": "", "R_notes": ""})
rnd.shuffle(out)
with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, list(out[0].keys())); w.writeheader(); w.writerows(out)
print(f"wrote {a.out}: {len(out)} rows | ft answered {sum(o['ft_answered'] for o in out)} | PRIVATE: contains DBP text, do not commit")
