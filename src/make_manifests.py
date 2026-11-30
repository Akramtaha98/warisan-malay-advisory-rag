"""Write identifier-only split manifests (no DBP text) from an evaluation output folder.
  python src/make_manifests.py --ctx eval_out/contexts.jsonl --name cluster --out manifests"""
import argparse, json, os
ap = argparse.ArgumentParser(); ap.add_argument("--ctx", required=True); ap.add_argument("--name", required=True); ap.add_argument("--out", default="manifests")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
ids = sorted({r["id"] for r in map(json.loads, open(a.ctx)) if r["condition"] == "pool_retrieved"})
open(os.path.join(a.out, f"eval_ids_{a.name}.txt"), "w").write("\n".join(ids) + "\n"); print(len(ids), "ids ->", a.out)
