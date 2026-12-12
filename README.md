# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of one product, the system returns the 10 most likely product IDs
from a 50,000-item catalog (metric: Recall@10).

**Final Kaggle public Recall@10: 0.65736** (`2021320315_final.csv`)

---

## 1. Quick start

```bash
git clone <this repository>
cd 20262R0136DATA30400
pip install -r requirements.txt
# put the four competition files in data/ (see Section 3)
bash run.sh
```

The final submission is written to `outputs/submissions/2021320315_final.csv`.
`run.sh` runs every step from the raw data to this file; no code needs to be modified.

---

## 2. Environment

| Item | Version / setting used |
|---|---|
| Platform | Google Colab |
| GPU | 1 × NVIDIA L4 (24 GB). A GPU with ≥ 16 GB (e.g. T4) also works; reduce batch sizes if memory runs out |
| Python | 3.10+ |
| Packages | see `requirements.txt` (numpy, scipy, scikit-learn, torch ≥ 2.1, transformers ≥ 4.40) |
| Internet | needed once to download the pretrained checkpoints from Hugging Face |

Pretrained checkpoints (downloaded automatically by `transformers`):

- `facebook/contriever` – bi-encoder (unsupervised pre-training on Wikipedia / CCNet; not fine-tuned on Amazon data)
- `google/electra-base-discriminator` – cross-encoder backbone (general-text pre-training only)

No external LLM API is called, and no review text leaves the machine.

---

## 3. Data

Place the competition files in `data/` at the repository root:

```
20262R0136DATA30400/
└── data/
    ├── catalog.json
    ├── train_gold.json
    ├── test_queries.json
    └── category_taxonomy.txt
```

`run.sh` stops with an explanatory message if a file is missing.
To use another location, set `DATA_DIR=/path/to/data bash run.sh`.

---

## 4. What `run.sh` does

| Step | Script | Description | Output tag |
|---|---|---|---|
| 1 | `prepare.py` | build item / query texts; fixed (seed 42) validation split of 2,000 training instances | `prepared.pkl` |
| 2 | `tfidf.py` | TF-IDF + cosine baseline | `tfidf` |
| 2 | `bm25.py` | BM25 (k1 = 1.2, b = 0.75), top-200 | `bm25` |
| 3 | `dense.py` | zero-shot Contriever bi-encoder | `dense_zs` |
| 3 | `finetune_dense.py --epochs 1` | contrastive fine-tuning (InfoNCE, in-batch + BM25 hard negatives) | model `dense_ft` |
| 3 | `dense.py --model dense_ft` | fine-tuned dense retrieval | `dense_ft` |
| 4 | `fuse.py` | reciprocal rank fusion of BM25 + dense, top-100 | `fused` |
| 5 | `train_reranker.py` | cross-encoder, listwise softmax loss (1 gold + 7 hard negatives) | model `reranker` |
| 5 | `rerank.py --val_only` | reranker without category signal (validation ablation) | `reranked` |
| 6 | `category.py` | category classifier: label embeddings + label GCN + self-training | `category/probs.npz` |
| 6 | `category_boost.py` | re-score candidates by category agreement (weight tuned on validation) | `fused_cat` |
| 7 | `rerank.py` + `category_boost.py` | rerank top-50, final category re-scoring | `reranked_cat`, `final_cat` |
| 8 | `pseudo_label.py` | confident test predictions (reranker top-1 prob ≥ 0.9) as pseudo-labels | `pseudo/pseudo_test.npz` |
| 8 | `finetune_dense.py --epochs 2 --pseudo` | re-train bi-encoder on train + pseudo-labelled pairs | model `dense_st` |
| 8 | `dense.py`, `fuse.py`, `category_boost.py`, `rerank.py`, `category_boost.py` | rerun the pipeline with the new bi-encoder | `final_st` |
| 9 | `make_submission.py --tag final_st --final` | write the final Kaggle CSV | `2021320315_final.csv` |

Validation Recall@k is printed after every stage.

**Runtime:** about 3–4 hours on one L4 GPU for the whole script (the reranker and the
self-training round take most of the time).

### Outputs

```
outputs/
├── prepared.pkl              # texts and validation split
├── candidates/               # top-k candidate lists per stage (*_train.npz, *_test.npz) and chosen category weights
├── models/                   # dense_ft, dense_st, reranker
├── category/                 # cached embeddings and category probabilities
├── pseudo/                   # pseudo-labelled test instances
└── submissions/              # Kaggle CSVs (query_id, item_id_1 ... item_id_10)
```

`make_submission.py --tag <tag>` writes a CSV for any intermediate stage
(e.g. `--tag bm25`), which is how the per-method scores in the report were obtained.

---

## 5. Results

| Method | Val R@10 | Kaggle public R@10 |
|---|---|---|
| TF-IDF | 0.266 | 0.2972 |
| BM25 | 0.390 | 0.4174 |
| Dense, zero-shot | 0.348 | 0.3574 |
| Dense, fine-tuned | 0.531 | 0.5323 |
| Hybrid (BM25 + dense, RRF) | 0.585 | 0.5953 |
| + cross-encoder reranker (K = 30) | 0.640 | 0.6536 |
| + category re-scoring, K = 50 | 0.642 | 0.6554 |
| + self-training round (**final**) | 0.641 | **0.6574** |

---

## 6. Reproducibility notes

- All random seeds (Python, NumPy, PyTorch, CUDA) are fixed to 42 (`src/utils.py: set_seed`),
  and cuDNN runs in deterministic mode.
- GPU kernels with fp16 mixed precision can still differ slightly across GPU types and library
  versions, so a rerun may differ from the reported score in the third decimal place.
- If GPU memory is insufficient, the batch sizes can be lowered via command-line options
  (e.g. `finetune_dense.py --batch_size 16`, `train_reranker.py --queries_per_batch 2`,
  `rerank.py --pair_batch 128`); this may change results slightly.

## 7. Repository structure

```
├── README.md
├── requirements.txt
├── run.sh                    # full pipeline
└── src/
    ├── config.py             # paths, seed, student ID, pretrained model names
    ├── utils.py              # seeding, data loading, candidate I/O, Recall@k
    ├── prepare.py
    ├── tfidf.py, bm25.py     # lexical retrieval
    ├── models.py             # bi-encoder and cross-encoder wrappers
    ├── dense.py, finetune_dense.py
    ├── fuse.py               # reciprocal rank fusion
    ├── train_reranker.py, rerank.py
    ├── category.py, category_boost.py
    ├── pseudo_label.py
    └── make_submission.py
```
