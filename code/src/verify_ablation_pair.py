#!/usr/bin/env python3
"""Check that a refusal build and a --no-refusal build differ ONLY in the refusal examples.
  python verify_ablation_pair.py --a train_clean/train.jsonl --b train_noref/train.jsonl --refusals train_clean/refusal_ids.txt
Passes when: same ids in the same order; every differing line belongs to a refusal id; all other lines are byte-identical.
"""
import argparse, json, sys


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--refusals", required=True)
    a = ap.parse_args()
    A = [l.rstrip("\n") for l in open(a.a, encoding="utf-8")]; B = [l.rstrip("\n") for l in open(a.b, encoding="utf-8")]
    ref = {l.strip() for l in open(a.refusals) if l.strip()}
    idk = lambda l: str(json.loads(l).get("id"))
    ia, ib = [idk(l) for l in A], [idk(l) for l in B]
    diff = [i for i, (x, y) in enumerate(zip(A, B)) if x != y]
    bad = [ia[i] for i in diff if ia[i] not in ref]
    res = {"n_a": len(A), "n_b": len(B), "same_ids_same_order": ia == ib, "n_differing": len(diff), "n_refusal_ids": len(ref),
           "differing_outside_refusals": len(bad)}
    res["pass"] = res["same_ids_same_order"] and not bad and set(ia[i] for i in diff) <= ref
    print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
