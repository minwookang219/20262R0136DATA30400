"""Paths and global settings. Override paths with environment variables if needed."""
import os

SEED = 42

DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT_DIR = os.environ.get("OUT_DIR", "outputs")

CATALOG = os.path.join(DATA_DIR, "catalog.json")
TRAIN = os.path.join(DATA_DIR, "train_gold.json")
TEST = os.path.join(DATA_DIR, "test_queries.json")
TAXONOMY = os.path.join(DATA_DIR, "category_taxonomy.txt")

PREPARED = os.path.join(OUT_DIR, "prepared.pkl")
CAND_DIR = os.path.join(OUT_DIR, "candidates")
MODEL_DIR = os.path.join(OUT_DIR, "models")
SUB_DIR = os.path.join(OUT_DIR, "submissions")

# Held-out part of train_gold.json used for local Recall@10 (never trained on).
VAL_SIZE = int(os.environ.get("VAL_SIZE", 2000))

# Used for the Kaggle file name: <STUDENT_ID>_final.csv
STUDENT_ID = os.environ.get("STUDENT_ID", "2021320315")

# Pretrained checkpoints (pretraining only; verify none was fine-tuned on Amazon data).
DENSE_BASE_MODEL = os.environ.get("DENSE_BASE_MODEL", "facebook/contriever")
RERANK_BASE_MODEL = os.environ.get("RERANK_BASE_MODEL", "google/electra-base-discriminator")
