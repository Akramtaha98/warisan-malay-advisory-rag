<div align="center">

# WaRiSAN

### Leakage-Aware Evaluation of Retrieval-Augmented LLMs for Malay Language Advisory QA

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Model](https://img.shields.io/badge/model-Qwen3--14B%20%2B%20QLoRA-blueviolet)](#evaluation-design)
[![Language](https://img.shields.io/badge/language-Malay-orange)](#why-this-repository-exists)
[![Status](https://img.shields.io/badge/paper-under%20review-lightgrey)](#citation)
[![Data](https://img.shields.io/badge/DBP%20data-not%20included-red)](#data-governance)

**Akram Taha Zeyad** · Lailatul Qadri Zakaria
Center for Artificial Intelligence Technology (CAIT) · Faculty of Information Science and Technology (FTSM) · Universiti Kebangsaan Malaysia (UKM)

</div>

---

> [!IMPORTANT]
> **Data notice.** The question–answer records belong to Dewan Bahasa dan Pustaka (DBP) and are **not distributed** here. This repository contains code, prompts, identifier-only split manifests and aggregate results. Anyone who obtains the records from DBP can regenerate every split and table.

## Contents

- [Why this repository exists](#why-this-repository-exists)
- [Key findings](#key-findings)
- [Evaluation design](#evaluation-design)
- [Pipeline](#pipeline)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Reproducibility](#reproducibility)
- [Data governance](#data-governance)
- [Limitations](#limitations)
- [Citation](#citation)
- [License and contact](#license-and-contact)

## Why this repository exists

Language-advisory corpora are internally repetitive: many records answer overlapping questions. A conventional evaluation that retrieves context from the training pool therefore measures something other than grounded reading. This repository provides a **leakage-aware evaluation harness** that separates three things a single score usually blends:

| Question | How it is isolated |
|---|---|
| Can the model **read** a supplied answer? | `oracle` context |
| Does the **end-to-end system** retrieve and answer? | `pool_retrieved` context |
| Does the model **abstain** when evidence is missing? | `gold_removed` context |

## Key findings

All numbers are from one fine-tuned adapter (single seed) with automatic metrics; see [Limitations](#limitations).

| # | Finding | Evidence |
|---|---|---|
| 1 | Conventional "retrieve from the pool" sets rarely contain the answer | Gold answer verbatim in context for **5 of 300** items |
| 2 | Document-level splits leak | **3.3%** of 2,000 held-out records have a near-duplicate question (TF-IDF cosine ≥ 0.80) |
| 3 | Fine-tuning gains depend on answer availability | chrF **43.5 → 58.3** with the answer record present; fine-tuned model scores **36.0** with it removed, only **4.6** points above the same model with no context |
| 4 | Fine-tuning alone adds little | **+0.1** chrF without context on the cluster split (not significant) |
| 5 | The fine-tuned model does not abstain | **0.3%** of gold-removed questions, against 12–19% for the base model |

## Evaluation design

| Element | Definition |
|---|---|
| **Context conditions** | `oracle` (gold + 2 neighbours) · `pool_retrieved` (full collection) · `gold_removed` (gold and near-duplicates removed, plus 10 out-of-scope questions) |
| **Arms** | **A** base, no context · **B** base, context · **C** fine-tuned, no context · **D** fine-tuned, context |
| **Splits** | Duplicate-cluster-separated (primary) · document-level (secondary) |
| **Metrics** | chrF (primary) · ROUGE-L · token F1 · abstention P/R/F1 (strict and wide phrase lists) |
| **Statistics** | 10,000-resample bootstrap CIs · paired bootstrap with Holm correction over 10 contrasts |

## Pipeline

```mermaid
flowchart LR
    A[DBP export<br/>not distributed] --> B[Cluster split<br/>TF-IDF ≥ 0.80]
    B --> C[Build contexts<br/>oracle / pool / gold-removed]
    C --> D[Generate<br/>arms A-D via vLLM]
    D --> E[Score<br/>chrF, ROUGE-L, F1]
    E --> F[Paired bootstrap<br/>+ Holm]
    C --> G[Retrieval baselines<br/>dense, BM25, hybrid, rerank]
    H[Training file] --> I[Overlap check<br/>clean subset]
    I --> F
```

## Repository layout

```text
.
├── src/
│   ├── run_eval.py              build contexts, generate all arms, score
│   ├── extra_analysis.py        paired contrasts, per-category, abstention (supports --only-ids)
│   ├── check_overlap.py         training/test overlap check, writes clean item ids
│   ├── retrieval_baselines.py   dense / BM25 / hybrid (RRF) / rerank + answer-copy baseline
│   ├── make_annotation_pack.py  blinded expert-rating pack (annotators only)
│   ├── analyze_annotations.py   weighted kappa and per-arm means from two raters
│   ├── make_manifests.py        identifier-only split manifests
│   └── fig_conditions.py        main results figure
├── scripts/provenance.sh        adapter identity, file sizes, checksums, versions
├── manifests/                   record identifiers per split (no text)
├── results/                     aggregate scores only
├── docs/RUN_ORDER.md            step-by-step run order on the GPU server
├── requirements.txt
└── LICENSE
```

## Quick start

**Requirements:** Python 3.10+, a GPU server for BGE-M3 and vLLM, and the DBP export CSV files (obtained from DBP).

```bash
git clone https://github.com/Akramtaha98/warisan-malay-advisory-rag.git
cd warisan-malay-advisory-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Serve the base model and the LoRA adapter with vLLM (OpenAI-compatible endpoint, port 8000), then run:

```bash
# 1. build contexts, generate arms A-D, score
python src/run_eval.py --help

# 2. paired contrasts, per-category and abstention analysis
python src/extra_analysis.py \
  --preds eval_out/preds.jsonl --ctx eval_out/contexts.jsonl --out eval_out/extra.json

# 3. training/test overlap check, then re-run analysis on the clean subset
python src/check_overlap.py --train <train_data.jsonl> \
  --ctx eval_out/contexts.jsonl --name cluster --out overlap_out
python src/extra_analysis.py \
  --preds eval_out/preds.jsonl --ctx eval_out/contexts.jsonl \
  --only-ids overlap_out/clean_ids_cluster.txt --out eval_out/extra_clean.json

# 4. retrieval and answer-copy baselines
python src/retrieval_baselines.py \
  --export <export_dir> --ctx eval_out/contexts.jsonl --out eval_out/baselines.json --rerank
```

The complete sequence, including the expert-annotation step, is in [`docs/RUN_ORDER.md`](docs/RUN_ORDER.md).

## Reproducibility

| Item | Setting |
|---|---|
| Split and sampling seed | 3407 |
| Context sampling seed | 13 |
| Max generation length | 2,048 tokens; outputs truncated inside `<think>` are dropped and re-run |
| Embeddings | BGE-M3, re-computed from CSV text (shipped `*_embeddings.npy` files are not row-aligned) |
| Base model / adapter | Qwen3-14B (4-bit) / rank-32 QLoRA |
| Provenance | `scripts/provenance.sh` records adapter identity, file sizes, SHA-256 checksums and library versions |

## Data governance

Do **not** commit DBP text or anything derived from it: contexts, predictions, training files, embeddings or annotation packs. The `.gitignore` blocks these by default. Only `manifests/*.txt` (identifiers) and `results/*.json` (aggregates) are tracked.

## Limitations

- One adapter, one training seed, one generator family (Qwen3-14B), one decoding configuration.
- Automatic reference-overlap metrics only; expert ratings are specified but not yet collected.
- The adapter may have seen some evaluation items in training; adapter-versus-base differences are upper bounds until the clean-subset analysis is reported.
- Gold-removed unanswerability is assumed from the removal rule and not manually verified, so abstention rates are lower bounds.
- Retrieval components (reranker, query expansion, context threshold) are not ablated.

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

## License and contact

Code is released under the [MIT License](LICENSE). The DBP records are not covered by this license.

**Akram Taha Zeyad** · akram.t.zeyad@uotechnology.edu.iq
