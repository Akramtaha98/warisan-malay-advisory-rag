#!/usr/bin/env bash
# Run on the H200 from the folder that holds the adapter, the training data and the export. Prints what the paper must state; no DBP text is printed.
set -u
echo "== adapter dirs"; find ~ -maxdepth 4 -name adapter_config.json 2>/dev/null | while read f; do d=$(dirname "$f"); echo "-- $d"; python3 - "$f" <<'P'
import json,sys; c=json.load(open(sys.argv[1])); print({k:c.get(k) for k in ("base_model_name_or_path","r","lora_alpha","target_modules","lora_dropout")})
P
ls -l --time-style=long-iso "$d" | head -8; sha256sum "$d"/adapter_model.safetensors 2>/dev/null; done
echo "== which adapter vLLM serves"; ps aux | grep -E "vllm|lora-modules" | grep -v grep | head -3
echo "== training files (sizes, line counts, checksums)"; find ~ -maxdepth 4 \( -name "train_data*.jsonl" -o -name "val_data*.jsonl" -o -name "*train*.jsonl" \) 2>/dev/null | while read f; do echo "$(wc -l < "$f") lines  $f"; sha256sum "$f"; done
echo "== training logs"; find ~ -maxdepth 4 \( -name "trainer_state.json" -o -name "train*.log" \) 2>/dev/null | head
for t in $(find ~ -maxdepth 5 -name trainer_state.json 2>/dev/null); do python3 - "$t" <<'P'
import json,sys; s=json.load(open(sys.argv[1])); h=s["log_history"]; ev=[x for x in h if "eval_loss" in x]
print(sys.argv[1], "steps", s.get("global_step"), "epochs", s.get("epoch"), "last eval_loss", ev[-1]["eval_loss"] if ev else None)
P
done
echo "== eval inputs"; for f in eval_out*/contexts.jsonl; do echo "$(wc -l < $f) $f"; sha256sum $f; done 2>/dev/null
echo "== export csvs"; sha256sum ~/warisan_export/*.csv 2>/dev/null; wc -l ~/warisan_export/*.csv 2>/dev/null
echo "== software"; python3 -c "import torch,transformers;print('torch',torch.__version__,'transformers',transformers.__version__)"; python3 -c "import vllm;print('vllm',vllm.__version__)" 2>/dev/null
