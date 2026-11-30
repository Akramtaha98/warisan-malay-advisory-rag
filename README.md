# Warisan: Leakage-Aware Evaluation of Retrieval-Augmented LLMs for Malay Advisory QA

Code for the paper **"Leakage-Aware Evaluation of Retrieval-Augmented Language Models for Malay Language Advisory Question Answering"** (Zeyad and Zakaria, 2026).
Center for Artificial Intelligence Technology (CAIT), Faculty of Information Science and Technology (FTSM), Universiti Kebangsaan Malaysia (UKM).

> **Data notice.** The question–answer records are the property of Dewan Bahasa dan Pustaka (DBP) and are **not** distributed here. This repository contains code, prompts, identifier-only split manifests and aggregate results. Anyone who obtains the records from DBP can regenerate every split and table.

---

## Why this repository exists

Language-advisory corpora are internally repetitive: many records answer overlapping questions. A conventional evaluation that retrieves context from the training pool therefore measures something other than grounded reading. This work shows, on the DBP advisory corpus, that:

1. In a conventional "retrieve from the pool" set, the gold answer appears verbatim in the supplied context for only 5 of 300 items.
2. A document-level split leaks: 3.3% of 2,000 held-out records have a near-duplicate question (TF-IDF cosine ≥ 0.80) in the training pool.
3. When the answer record is retrievable, QLoRA fine-tuning of Qwen3-14B raises chrF from 43.5 to 58.3. With that record and its near-duplicates removed, the fine-tuned model scores 36.0, only 4.6 points above the same model with no context.
4. The fine-tuned model almost never abstains (0.3% of gold-removed questions, against 12–19% for the base model).

The repository provides the evaluation harness that produces these measurements.

## Evaluation design

| Element | Definition |
|---|---|
| **Context conditions** | `oracle` (gold record + 2 neighbours), `pool_retrieved` (retrieval over the full collection), `gold_removed` (gold record and near-duplicates removed; plus 10 out-of-scope questions) |
| **Arms** | A base / no context · B base / context · C fine-tuned / no context · D fine-tuned / context |
| **Splits** | Duplicate-cluster-separated (primary) and document-level (secondary) |
| **Metrics** | chrF (primary), ROUGE-L, token F1, abstention precision/recall/F1 (strict and wide phrase lists) |
| **Statistics** | 10,000-resample bootstrap CIs; paired bootstrap with Holm correction over 10 contrasts |

## Repository layout

```
src/
  run_eval.py              build contexts, generate with vLLM/OpenAI-compatible endpoints, score
  extra_analysis.py        paired contrasts, per-category, abstention analysis (supports --only-ids)
  check_overlap.py         training/test overlap check, writes ids of clean evaluation items
  retrieval_baselines.py   dense / BM25 / hybrid(RRF) / rerank, plus the answer-copy baseline
  make_annotation_pack.py  blinded expert-rating pack (annotators only)
  analyze_annotations.py   weighted kappa and per-arm means from two raters
  make_manifests.py        identifier-only split manifests
  fig_conditions.py        main results figure
scripts/provenance.sh      records adapter identity, file sizes, checksums and versions
manifests/                 record identifiers per split (no text)
results/                   aggregate scores only
docs/RUN_ORDER.md          step-by-step run order on the GPU server
```

## Quick start

Requirements: Python 3.10+, a GPU server for BGE-M3 and vLLM, and the DBP export CSV files (obtained from DBP).

```bash
git clone https://github.com/Akramtaha98/warisan-malay-advisory-rag.git
cd warisan-malay-advisory-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Serve the base model and the LoRA adapter with vLLM (OpenAI-compatible, port 8000), then:

```bash
python src/run_eval.py --help            # build contexts, generate all four arms, score
python src/extra_analysis.py --preds eval_out/preds.jsonl --ctx eval_out/contexts.jsonl --out eval_out/extra.json
python src/check_overlap.py --train <train_data.jsonl> --ctx eval_out/contexts.jsonl --name cluster --out overlap_out
python src/retrieval_baselines.py --export <export_dir> --ctx eval_out/contexts.jsonl --out eval_out/baselines.json --rerank
```

The full sequence is in [`docs/RUN_ORDER.md`](docs/RUN_ORDER.md).

## Reproducibility notes

- Seeds: split and sampling seed 3407; context sampling seed 13.
- Generation drops outputs truncated inside `<think>` blocks and re-runs them (max 2,048 tokens).
- The `*_embeddings.npy` files shipped with the export are not row-aligned with the CSVs; the harness re-embeds from text.
- Results come from one adapter, one training seed and automatic metrics. Expert ratings, the retrieval ablation and additional seeds are listed as limitations in the paper.

## Data governance

Do not commit DBP text or anything derived from it (contexts, predictions, training files, embeddings, annotation packs). The `.gitignore` blocks these by default. Only `manifests/*.txt` (identifiers) and `results/*.json` (aggregates) are tracked.

## Citation

```bibtex
@article{zeyad2026leakage,
  title   = {Leakage-Aware Evaluation of Retrieval-Augmented Language Models for Malay Language Advisory Question Answering},
  author  = {Zeyad, Akram Taha and Zakaria, Lailatul Qadri},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Under review}
}
```

## License

Code is released under the MIT License (see `LICENSE`). The DBP records are not covered by this license.

## Contact

Akram Taha Zeyad · akram.t.zeyad@uotechnology.edu.iq
