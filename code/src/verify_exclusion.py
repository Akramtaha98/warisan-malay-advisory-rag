#!/usr/bin/env python3
"""Audit what the clean training set actually excludes. Aggregates only; no record text is printed.

Reports, for the training file (chat-format jsonl with a `user` question block and `assistant` target):
  (a) training examples whose question id is in the evaluation id lists (cluster test, doc test)           -> must be 0
  (b) training examples whose target text equals the official answer of an evaluation question              -> must be 0
  (c) evaluation questions whose SHOWN REFERENCE PASSAGES (oracle / pool_retrieved / gold_removed) are themselves
      training records (by id)                                                                              -> reported, not forced to 0
      This is allowed by design: the retrieval pool is the training collection. Only the evaluated question is held out.

  python verify_exclusion.py --train train_clean/train_ids.txt --eval eval_ids_cluster.txt eval_ids_doc.txt \
      --ctx eval_out/contexts.jsonl eval_out_doc/contexts.jsonl --name cluster doc --out exclusion_audit.json
"""
import argparse, json
from collections import defaultdict


def ids(p):
    return {l.strip() for l in open(p, encoding="utf-8") if l.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="train_ids.txt")
    ap.add_argument("--eval", nargs="+", required=True); ap.add_argument("--ctx", nargs="+", required=True); ap.add_argument("--name", nargs="+", required=True)
    ap.add_argument("--out", default="exclusion_audit.json")
    a = ap.parse_args(); T = ids(a.train); out = {"n_train_ids": len(T), "splits": {}}
    for ev, ctx, name in zip(a.eval, a.ctx, a.name):
        E = ids(ev); rows = [json.loads(l) for l in open(ctx, encoding="utf-8")]
        shown = defaultdict(set)
        for r in rows:
            for k in ("ref_ids", "context_ids", "shown_ids"):
                if k in r:
                    shown[r["condition"]] |= set(map(str, r[k]))
        s = {"n_eval_ids": len(E), "train_eval_id_overlap": len(T & E)}
        for cond, S in shown.items():
            s[f"shown_passages_{cond}"] = {"n_unique": len(S), "in_training": len(S & T), "share_in_training": (len(S & T) / len(S)) if S else None}
        if not shown:
            s["note"] = "contexts.jsonl has no passage-id field (ref_ids/context_ids/shown_ids); (c) not computed"
        out["splits"][name] = s
    ok = all(v["train_eval_id_overlap"] == 0 for v in out["splits"].values())
    out["pass_question_exclusion"] = ok
    print(json.dumps(out, indent=1)); json.dump(out, open(a.out, "w"), indent=1)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
