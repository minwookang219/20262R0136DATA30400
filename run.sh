#!/bin/bash
# Reproduces the full pipeline from the raw files in data/ to the Kaggle CSVs.
# Final submission: outputs/submissions/<STUDENT_ID>_final.csv
set -e
cd "$(dirname "$0")/src"

export DATA_DIR=${DATA_DIR:-../data}
export OUT_DIR=${OUT_DIR:-../outputs}

for f in catalog.json train_gold.json test_queries.json category_taxonomy.txt; do
  [ -f "$DATA_DIR/$f" ] || { echo "Missing $DATA_DIR/$f - put the competition data in data/ (see README)"; exit 1; }
done
export STUDENT_ID=${STUDENT_ID:-2021320315}
K=${K:-50}                          # reranking depth
SELF_TRAIN=${SELF_TRAIN:-1}         # 1: second round with pseudo-labelled test queries (P2c); final submission uses it

# ---------- 1. data
python prepare.py

# ---------- 2. lexical retrieval (P4a TF-IDF baseline, BM25)
python tfidf.py
python make_submission.py --tag tfidf
python bm25.py
python make_submission.py --tag bm25

# ---------- 3. dense retrieval: zero-shot and fine-tuned
python dense.py --tag dense_zs
python make_submission.py --tag dense_zs
python finetune_dense.py --epochs 1 --out "$OUT_DIR/models/dense_ft"
python dense.py --model "$OUT_DIR/models/dense_ft" --tag dense_ft
python make_submission.py --tag dense_ft

# ---------- 4. hybrid retrieval (RRF)
python fuse.py --inputs bm25 dense_ft --tag fused
python make_submission.py --tag fused

# ---------- 5. learning-to-rank reranker
python train_reranker.py --cand_tag fused
python rerank.py --cand_tag fused --K "$K" --tag reranked --val_only     # ablation: no category

# ---------- 6. category model (P2c label embeddings + P5b label GCN + P2c self-training)
python category.py --encoder "$OUT_DIR/models/dense_ft"
python category_boost.py --input fused --out fused_cat --metric_k "$K"
python make_submission.py --tag fused_cat

# ---------- 7. rerank category-aware candidates, then final category re-scoring
python rerank.py --cand_tag fused_cat --K "$K" --tag reranked_cat
python category_boost.py --input reranked_cat --out final_cat --metric_k 10
FINAL=final_cat

# ---------- 8. (optional) self-training round for the bi-encoder (P2c)
if [ "$SELF_TRAIN" = "1" ]; then
  python pseudo_label.py --input reranked_cat --threshold 0.9
  python finetune_dense.py --epochs 2 --pseudo "$OUT_DIR/pseudo/pseudo_test.npz" --out "$OUT_DIR/models/dense_st"
  python dense.py --model "$OUT_DIR/models/dense_st" --tag dense_st
  python fuse.py --inputs bm25 dense_st --tag fused_st
  python category_boost.py --input fused_st --out fused_st_cat --metric_k "$K"
  python rerank.py --cand_tag fused_st_cat --K "$K" --tag reranked_st
  python category_boost.py --input reranked_st --out final_st --metric_k 10
  FINAL=final_st
fi

python make_submission.py --tag "$FINAL" --final
