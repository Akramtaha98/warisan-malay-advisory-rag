<div align="center">

# Warisan

### Leakage-Aware Evaluation of Retrieval-Augmented Language Models for Malay Language Advisory Question Answering

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](code/LICENSE)
[![Model](https://img.shields.io/badge/model-Qwen3--14B%20%2B%20QLoRA-blueviolet)](#evaluation-design)
[![Language](https://img.shields.io/badge/language-Malay-orange)](#why-this-repository-exists)
[![Status](https://img.shields.io/badge/paper-submitted%20to%20IEEE%20Access-lightgrey)](#citation)
[![Data](https://img.shields.io/badge/DBP%20data-not%20included-red)](#data-governance)

**Akram Taha Zeyad** ([ORCID 0009-0002-4020-8060](https://orcid.org/0009-0002-4020-8060)) · **Lailatul Qadri Zakaria**
Center for Artificial Intelligence Technology (CAIT) · Faculty of Information Science and Technology (FTSM) · Universiti Kebangsaan Malaysia (UKM)

</div>

---

> [!IMPORTANT]
> **Data notice.** The question-answer records belong to Dewan Bahasa dan Pustaka (DBP) and are **not distributed**. This repository holds code, prompts, identifier-only split manifests and aggregate results. Anyone who obtains the records from DBP can regenerate every split and table.

## Contents

- [Why this repository exists](#why-this-repository-exists)
- [Key findings](#key-findings)
- [Evaluation design](#evaluation-design)
- [Clean training protocol](#clean-training-protocol)
- [Pipeline](#pipeline)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Reproducibility](#reproducibility)
- [Expert ratings](#expert-ratings)
- [Data governance](#data-governance)
- [Limitations](#limitations)
- [Citation](#citation)
- [License and contact](#license-and-contact)

## Why this repository exists

Language-advisory corpora are repetitive: many records answer overlapping questions. A conventional evaluation that retrieves context from the training pool then measures something other than grounded reading, and near-duplicate questions cross a document-level split. This repository provides a **leakage-aware evaluation harness** that separates what a single score usually blends:

| Question | How it is isolated |
|---|---|
| Can the model **read** a supplied answer? | `oracle` context |
| Does the **end-to-end system** retrieve and answer? | `pool_retrieved` context |
| Does the model **abstain** when evidence is missing? | `gold_removed` context (plus 10 out-of-scope questions) |

It also ships two baselines that bound what the benchmark can show: a **retrieve-and-copy** baseline (no generator) and a **one-feature similarity threshold** for abstention.

## Key findings

Clean adapter (all evaluation records and near-duplicates excluded from training), one adapter per configuration, single seed, two 300-question test sets. chrF unless stated.

| # | Finding | Evidence (cluster / document split) |
|---|---|---|
| 1 | Conventional "retrieve from the pool" sets rarely contain the answer, and document-level splits leak | Gold answer verbatim in context for 5 of 300 items; 3.3% of 2,000 held-out records have a near-duplicate question (TF-IDF cosine ≥ 0.80) |
| 2 | With the record in context the fine-tuned model is a faithful extractor | Fine-tuned 99.0 / 99.6 vs base 43.4 / 40.2 (pool-retrieved) |
| 3 | A model-free baseline matches it | Retrieve-and-copy 97-99 on the full index; 27-29 when the gold record is filtered out |
| 4 | Without context, fine-tuning hurts | Fine-tuned 21.7 / 25.2 vs base 31.4 / 32.3 |
| 5 | Abstention is learned from 2.8% refusal examples | Gold-removed abstention 0.957 / 0.967 with them, **0.000 / 0.000** without (strict phrase list) |
| 6 | A similarity threshold separates the constructed conditions | One-feature AUC 0.997 / 0.999 in-sample; 0.977 / 0.996 with question-grouped cross-validation (F1 0.97 / 0.98) |
| 7 | Much of the abstention is over-abstention | Two Malay-language raters judged 71% (R1) and 86% (R2) of the fine-tuned model's gold-removed declines to be on questions an expert could answer; in a single-rater review of 100 items, 61% of declines were not strictly unanswerable from the shown references |

Conclusion: reference-overlap gains on this kind of benchmark measure **answer availability**, and a gold-removed benchmark rewards over-abstention. Report a no-generator baseline, a threshold baseline and an expert answerability check next to any fine-tuned result.

## Evaluation design

| Element | Definition |
|---|---|
| **Context conditions** | `oracle` (gold + 2 neighbours) · `pool_retrieved` (full collection) · `gold_removed` (gold and near-duplicates removed, plus 10 out-of-scope questions) |
| **Arms** | **A** base, no context · **B** base, context · **C** fine-tuned, no context · **D** fine-tuned, context |
| **Splits** | Duplicate-cluster-separated (primary) · document-level (secondary), 300 questions each |
| **Metrics** | chrF (primary) · ROUGE-L · token F1 · abstention P/R/F1 (strict and wide phrase lists) |
| **Statistics** | 10,000-resample bootstrap CIs · paired bootstrap with Holm correction |
| **Expert ratings** | Two raters, 200 rows each, blind to arm; correctness, completeness, evidence support, language (1-5); decline and should-have-abstained judgements |

## Clean training protocol

The training set is built from the `bge_m3_atomic` build (24,480 records) after removing every evaluation id (both splits and both test sets) and every record with TF-IDF similarity ≥ 0.80 to one. Result: 6,000 training and 300 validation examples, 1,500 steps (2 epochs), seed 3407, refusal share 2.8% (168 of 6,000; a refusal target only when the top neighbour similarity is below 0.72). The refusal ablation retrains with identical settings and no refusal examples.

## Pipeline

```mermaid
flowchart LR
    A[DBP export<br/>not distributed] --> B[Cluster split<br/>TF-IDF >= 0.80]
    B --> T[Clean training set<br/>eval ids + near-duplicates removed]
    T --> M[QLoRA adapter<br/>with / without refusals]
    B --> C[Build contexts<br/>oracle / pool / gold-removed]
    C --> D[Generate<br/>arms A-D via vLLM]
    M --> D
    D --> E[Score<br/>chrF, ROUGE-L, F1]
    E --> F[Paired bootstrap<br/>+ Holm]
    C --> G[Baselines<br/>retrieve-and-copy, similarity threshold]
    D --> H[Blinded expert pack<br/>2 raters]
    H --> F
```

## Repository layout

```text
.
├── README.md
├── manuscript/                  IEEE Access LaTeX source, figures and compiled PDF
│   ├── main_ieee.tex  refs.bib  build.sh
│   ├── figures/
│   └── Manuscript_IEEE_Access.pdf
├── submission/                  cover letter
├── code/
│   ├── src/
│   │   ├── run_eval.py              build contexts, generate arms A-D, score
│   │   ├── extra_analysis.py        paired contrasts, per-category, abstention (--only-ids for clean subsets)
│   │   ├── check_overlap.py         training/test overlap check, writes clean item ids
│   │   ├── retrieval_baselines.py   dense / BM25 / hybrid (RRF) / rerank + retrieve-and-copy baseline
│   │   ├── threshold_baseline.py    one-feature TF-IDF similarity gate (AUC, F1, 5-fold CV)
│   │   ├── build_clean_train.py     clean training set + identifier-only manifests
│   │   ├── train_clean_adapter.py   QLoRA fine-tuning of Qwen3-14B (unsloth + trl)
│   │   ├── make_annotation_pack.py  blinded expert-rating pack (annotators only)
│   │   ├── analyze_annotations.py   agreement, scores by condition and arm, over-abstention
│   │   ├── make_manifests.py        identifier-only split manifests
│   │   ├── verify_exclusion.py      audit: eval ids vs training ids; shown passages that are training records (aggregate)
│   │   ├── verify_ablation_pair.py  check a refusal build and a --no-refusal build differ only in refusal examples
│   │   ├── make_passage_review_pack.py  two-rater passage-sufficiency sheets (question + shown passages only)
│   │   ├── analyze_passage_review.py    false refusals / unsupported answers for base, adapter, similarity gate
│   │   ├── simfeat.py  make_figures.py  fig_conditions.py  fig_design.py
│   ├── scripts/provenance.sh        adapter identity, file sizes, checksums, versions
│   ├── docs/rater_instructions_v2.txt
│   ├── requirements.txt  .gitignore  LICENSE
```

The GitHub repository adds `manifests/` (record identifiers per split, no text) and `results/v4/` (aggregate results only).

## Quick start

**Requirements:** Python 3.10+, a GPU server for BGE-M3 and vLLM, and the DBP export files (from DBP).

```bash
git clone https://github.com/Akramtaha98/warisan-malay-advisory-rag.git
cd warisan-malay-advisory-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Serve the base model and adapter with vLLM (OpenAI-compatible endpoint, port 8000), then:

```bash
# 1. build contexts, generate arms A-D, score
python src/run_eval.py --help

# 2. paired contrasts, per-category and abstention analysis
python src/extra_analysis.py --preds eval_out/preds.jsonl --ctx eval_out/contexts.jsonl --out eval_out/extra.json

# 3. training/test overlap check, then the clean subset
python src/check_overlap.py --train <train_data.jsonl> --ctx eval_out/contexts.jsonl --name cluster --out overlap_out
python src/extra_analysis.py --preds eval_out/preds.jsonl --ctx eval_out/contexts.jsonl \
  --only-ids overlap_out/clean_ids_cluster.txt --out eval_out/extra_clean.json

# 4. baselines
python src/retrieval_baselines.py --export <export_dir> --ctx eval_out/contexts.jsonl --out eval_out/baselines.json --rerank
python src/threshold_baseline.py --ctx eval_out/contexts.jsonl eval_out_doc/contexts.jsonl --name cluster doc

# 5. clean retrain (GPU)
python src/build_clean_train.py --export <export_dir> --emb <embeddings.npy> --eval-ctx eval_out/contexts.jsonl eval_out_doc/contexts.jsonl --out train_clean
python src/train_clean_adapter.py --data train_clean --out qwen_dbp_v4_clean

# 6. audits (aggregate output only)
python src/verify_exclusion.py --train train_clean/train_ids.txt --eval manifests/eval_ids_cluster.txt manifests/eval_ids_doc.txt \
  --ctx eval_out/contexts.jsonl eval_out_doc/contexts.jsonl --name cluster doc --out results/v4/exclusion_audit.json
python src/build_clean_train.py ... --no-refusal --out train_noref        # fixed builder: per-record seeds
python src/verify_ablation_pair.py --a train_clean/train.jsonl --b train_noref/train.jsonl --refusals train_clean/refusal_ids.txt

# 7. two-rater passage-sufficiency review (not yet run for the paper)
python src/make_passage_review_pack.py --ctx eval_out/contexts.jsonl eval_out_doc/contexts.jsonl --name cluster doc \
  --preds eval_out/preds.jsonl eval_out_doc/preds.jsonl --out passage_pack
python src/analyze_passage_review.py --r1 r1.csv --r2 r2.csv --key passage_pack/key_PRIVATE.csv --ctx ... --name cluster doc --preds ... --gate <thr_cluster> <thr_doc>
```

`run_eval.py score` rejects missing, duplicate or incomplete predictions (`--allow-partial` to override). The v4 adapters were built before the per-record-seed fix; the paper reports the refusal ablation as a single-seed observed comparison.

## Reproducibility

| Item | Setting |
|---|---|
| Split, training and sampling seed | 3407 (context sampling seed 13) |
| Generation | 2,048-token limit; outputs cut inside `<think>` are regenerated and the scorer refuses to run on them |
| Embeddings | BGE-M3, recomputed from CSV text (shipped `*_embeddings.npy` files are not row-aligned) |
| Base model / adapter | Qwen3-14B (4-bit) / rank-32 QLoRA |
| Adapters | clean adapter SHA-256 `1d79ad31…`; no-refusal adapter SHA-256 `591dbf1e5ee6…`; release tag `v1.0-paper` (results in `results/v4`) |
| Provenance | `scripts/provenance.sh` records adapter identity, checksums and library versions |

The 43-case deployment audit in the paper was run on an earlier adapter (v1-v3, incomplete provenance) and is reported as a qualitative failure taxonomy only.

## Expert ratings

Run the pack and analysis in this order (annotators receive `ratings_template.csv` only; the blinding key stays with the first author):

```bash
python src/make_annotation_pack.py --ctx eval_out/contexts.jsonl --preds eval_out/preds.jsonl --out annotation_pack
python src/analyze_annotations.py --r1 rater1.csv --r2 rater2.csv --key key_PRIVATE.csv \
  --answer answerability.csv --out ratings_summary.json --boot 10000
```

Rows with all four scores empty are treated as declines. Raw rating files and the key are **not** released; only the aggregates in `results/v4/ratings_summary.json` are. The rating pack shows raters the question, the official answer and the system answer, not the references shown to the model; passage-based answerability is checked separately (one rater).

## Data governance

Do **not** commit DBP text or anything derived from it: contexts, predictions, training files, embeddings, rating files or annotation packs. `.gitignore` blocks these by default. Only `manifests/*.txt` (identifiers) and `results/**/*.json|txt` (aggregates) are tracked.

## Limitations

- One generator family (Qwen3-14B), one adapter per configuration, one training seed, one decoding configuration.
- Ratings cover 50 items per condition and model for two raters; agreement on whether to abstain is moderate (κ = 0.63); intervals resample questions with both raters kept together; the answerability review has one rater and a non-random sample (upper half by similarity).
- The refusal share was compared only at 2.8% and 0%.
- Reference-overlap metrics under-credit paraphrase and saturate when the model copies; the abstention detector is phrase-based.
- Similarity is lexical, so paraphrased duplicates are under-detected.
- The retrieval components (reranker, query expansion, context threshold) and the templated reasoning text are not ablated; no Malay-adapted or commercial baseline was run.

## Citation

```bibtex
@article{zeyad2026leakage,
  title   = {Leakage-Aware Evaluation of Retrieval-Augmented Language Models for Malay Language Advisory Question Answering},
  author  = {Zeyad, Akram Taha and Zakaria, Lailatul Qadri},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Submitted}
}
```

## License and contact

Code is released under the [MIT License](code/LICENSE). The DBP records are not covered by it.

**Akram Taha Zeyad** · akram.t.zeyad@uotechnology.edu.iq · [ORCID](https://orcid.org/0009-0002-4020-8060)
