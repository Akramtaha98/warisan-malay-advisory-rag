# Run on the H200 (in this order). No DBP text leaves the server except the annotation pack (annotators only).
1. bash provenance.sh | tee provenance.txt        # adapter identity, training-file sizes + checksums, versions
2. python check_overlap.py --train <train_data.jsonl> --ctx eval_out/contexts.jsonl eval_out_doc/contexts.jsonl --name cluster doc --out overlap_out
3. for s in eval_out eval_out_doc; do python extra_analysis.py --preds $s/preds.jsonl --ctx $s/contexts.jsonl --only-ids overlap_out/clean_ids_${s/eval_out_doc/doc}.txt --out $s/extra_clean.json; done   # (cluster id file = clean_ids_cluster.txt)
4. python retrieval_baselines.py --export ~/warisan_export --ctx eval_out/contexts.jsonl --out eval_out/baselines.json --rerank   # same for eval_out_doc
5. python make_annotation_pack.py --ctx eval_out/contexts.jsonl --preds eval_out/preds.jsonl --n 100 --out annotation_pack   # give ratings_template.csv to 2 Malay experts separately; keep key_PRIVATE.csv
6. python analyze_annotations.py --r1 rater1.csv --r2 rater2.csv --key annotation_pack/key_PRIVATE.csv
