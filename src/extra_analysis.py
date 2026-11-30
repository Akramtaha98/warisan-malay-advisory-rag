"""Extra analyses on top of run_eval.py output: paired bootstrap with Holm correction, gold-removed quality,
per-category table, abstention sensitivity. Usage:
  python extra_analysis.py --preds eval_out/preds.jsonl --ctx eval_out/contexts.jsonl --out eval_out/extra.json
"""
import argparse, json, re
from collections import defaultdict

import numpy as np

import run_eval as R

WIDE = re.compile(r"(tidak (terdapat|ada|menyebut|disebut|menyentuh|membincangkan|mencukupi|menyatakan|menjelaskan|"
                  r"dijelaskan|dinyatakan)|tiada (rujukan|penjelasan|panduan|butiran|jawapan|maklumat)|"
                  r"tidak mengandungi maklumat|tidak memadai|tidak dapat menjawab|belum dapat menghasilkan jawapan)", re.I)


def norm_cat(c):
    t = c.strip().lower()
    for key, name in (("tatabahasa", "Tatabahasa"), ("ejaan", "Ejaan"), ("istilah", "Istilah"), ("makna", "Makna"),
                      ("terjemah", "Terjemahan"), ("lain", "Lain-lain")):
        if key in t:
            return name
    return c.strip()


def paired_boot(d, n=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(min(p, 1.0))


def holm(ps):
    order = np.argsort(ps)
    adj, prev = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        prev = max(prev, (len(ps) - rank) * ps[i])
        adj[i] = min(prev, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True); ap.add_argument("--ctx", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--only-ids", default=None, help="text file of ids to keep (e.g. clean_ids_*.txt from check_overlap.py)")
    a = ap.parse_args()
    keep = set(open(a.only_ids).read().split()) if a.only_ids else None
    meta = {(r["id"], r["condition"]): r for r in map(json.loads, open(a.ctx)) if keep is None or r["id"] in keep or r["condition"] == "oos"}
    P = {(p["id"], p["condition"], p["arm"]): p for p in map(json.loads, open(a.preds)) if keep is None or p["id"] in keep or p["condition"] == "oos"}
    if keep is not None: print(f"restricted to {len(keep)} ids")
    out, say = {}, lambda *s: print(*s, flush=True)
    qs = [m for (i, c), m in meta.items() if c == "pool_retrieved"]
    out["split_check"] = {"n": len(qs), "lex_ge_0.80": int(sum(m.get("nn_lex", 0) >= 0.80 for m in qs)),
                          "dense_ge_0.90": int(sum(m["nn_sim"] >= 0.90 for m in qs))}
    say("== split check (questions whose nearest pool question has TF-IDF cosine >= 0.80; dense >= 0.90):", out["split_check"])
    say("   cluster split => lexical count 0; document split => lexical count > 0")

    # per-item chrF for every (condition, arm); gold_removed is scored against the withheld gold answer
    chrf = defaultdict(dict)
    for (i, c, arm), p in P.items():
        m = meta.get((i, c))
        if m and m["gold"]:
            chrf[(c, arm)][i] = R.chrf(p["pred"], m["gold"])
    say("== mean chrF (95% CI) per condition/arm, incl. gold_removed scored against the withheld gold answer")
    for k in sorted(chrf):
        v = list(chrf[k].values()); b = R.boot(v)
        out["chrf|" + "|".join(k)] = {"mean": b[0], "lo": b[1], "hi": b[2], "n": len(v)}
        say(f"{k[0]:15s}{k[1]:13s} n={len(v):4d} {b[0]:5.1f} [{b[1]:5.1f},{b[2]:5.1f}]")

    # paired contrasts, Holm-corrected within the family
    contrasts = [("pool_retrieved", "B_base_ctx", "pool_retrieved", "A_base_noctx"),
                 ("pool_retrieved", "C_ft_noctx", "pool_retrieved", "A_base_noctx"),
                 ("pool_retrieved", "D_ft_ctx", "pool_retrieved", "C_ft_noctx"),
                 ("pool_retrieved", "D_ft_ctx", "pool_retrieved", "B_base_ctx"),
                 ("oracle", "D_ft_ctx", "oracle", "B_base_ctx"),
                 ("gold_removed", "D_ft_ctx", "gold_removed", "B_base_ctx"),
                 ("gold_removed", "D_ft_ctx", "pool_retrieved", "C_ft_noctx"),
                 ("gold_removed", "B_base_ctx", "pool_retrieved", "A_base_noctx"),
                 ("oracle", "D_ft_ctx", "pool_retrieved", "D_ft_ctx"),
                 ("pool_retrieved", "D_ft_ctx", "gold_removed", "D_ft_ctx")]
    rows = []
    for c1, a1, c2, a2 in contrasts:
        x, y = chrf[(c1, a1)], chrf[(c2, a2)]
        ids = sorted(set(x) & set(y))
        rows.append(((c1, a1, c2, a2), paired_boot([x[i] - y[i] for i in ids]), len(ids)))
    adj = holm([r[1][3] for r in rows])
    say("\n== paired chrF differences (first minus second), bootstrap 95% CI, Holm-adjusted p")
    for (k, (d, lo, hi, p), n), pa in zip(rows, adj):
        out["delta|" + "|".join(k)] = {"diff": d, "lo": lo, "hi": hi, "p": p, "p_holm": pa, "n": n}
        say(f"{k[0]}/{k[1]} - {k[2]}/{k[3]}  n={n}  {d:+5.1f} [{lo:+5.1f},{hi:+5.1f}]  p_holm={pa:.4f}")

    # per-category, pool_retrieved, arms B and D
    say("\n== per category (pool_retrieved): n, B chrF, D chrF, D-B (95% CI), share with nn_sim>=0.90")
    cats = defaultdict(list)
    for i in chrf[("pool_retrieved", "B_base_ctx")]:
        cats[norm_cat(meta[(i, "pool_retrieved")]["category"])].append(i)
    for cat, ids in sorted(cats.items(), key=lambda kv: -len(kv[1])):
        b = [chrf[("pool_retrieved", "B_base_ctx")][i] for i in ids]; d = [chrf[("pool_retrieved", "D_ft_ctx")][i] for i in ids]
        dd = paired_boot(np.array(d) - np.array(b)) if len(ids) > 1 else (float("nan"),) * 4
        share = float(np.mean([meta[(i, "pool_retrieved")]["nn_sim"] >= 0.90 for i in ids]))
        out["cat|" + cat] = {"n": len(ids), "B": float(np.mean(b)), "D": float(np.mean(d)), "diff": dd[0], "lo": dd[1], "hi": dd[2], "dup_share": share}
        say(f"{cat[:28]:28s} n={len(ids):3d} B {np.mean(b):5.1f} D {np.mean(d):5.1f} diff {dd[0]:+5.1f} [{dd[1]:+5.1f},{dd[2]:+5.1f}] dup {share:.2f}")

    # abstention: strict (harness) vs wide phrase list, by condition; length and truncation
    say("\n== abstention rate by condition (strict / wide phrase list) and median answer length (words)")
    for arm in ("B_base_ctx", "D_ft_ctx"):
        for c in ("oracle", "pool_retrieved", "gold_removed", "oos"):
            ps = [p for (i, cc, aa), p in P.items() if cc == c and aa == arm]
            if not ps:
                continue
            s = float(np.mean([R.is_abstain(p["pred"]) for p in ps])); w = float(np.mean([bool(WIDE.search(p["pred"])) for p in ps]))
            ml = float(np.median([len(p["pred"].split()) for p in ps]))
            out[f"abst|{arm}|{c}"] = {"strict": s, "wide": w, "n": len(ps), "median_words": ml}
            say(f"{arm:12s}{c:15s} n={len(ps):4d} strict {s:.3f} wide {w:.3f} median_len {ml:.0f}")
    tp = fn = fp = 0
    for arm in ("B_base_ctx", "D_ft_ctx"):
        tp = fp = fn = 0
        for (i, c, aa), p in P.items():
            if aa != arm:
                continue
            pos, pred = meta[(i, c)]["should_abstain"], bool(WIDE.search(p["pred"]))
            tp += pos and pred; fp += (not pos) and pred; fn += pos and (not pred)
        Pp, Rr = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out[f"abst_wide|{arm}"] = {"P": Pp, "R": Rr, "F1": 2 * Pp * Rr / max(Pp + Rr, 1e-9)}
        say(f"{arm} wide-list abstention: P {Pp:.2f} R {Rr:.2f} F1 {out[f'abst_wide|{arm}']['F1']:.2f}")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
