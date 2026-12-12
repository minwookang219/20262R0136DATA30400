"""Step 1. Read the raw files, build item / query texts and a fixed validation split."""
import os
import pickle
from collections import Counter

import numpy as np

import config
from utils import get_reviews, item_text, load_records, set_seed


def main():
    set_seed()
    os.makedirs(config.OUT_DIR, exist_ok=True)

    catalog = load_records(config.CATALOG)
    item_ids = [str(m["item_id"]) for m in catalog]
    id2idx = {iid: i for i, iid in enumerate(item_ids)}
    item_texts = [item_text(m) for m in catalog]

    train_raw = load_records(config.TRAIN)
    test_raw = load_records(config.TEST)

    train = {
        "qids": [str(r["query_id"]) for r in train_raw],
        "reviews": [get_reviews(r) for r in train_raw],
        "gold": np.array([id2idx[str(r["item_id"])] for r in train_raw], dtype=np.int64),
        "category": [r.get("category_path") for r in train_raw],
    }
    test = {
        "qids": [str(r["query_id"]) for r in test_raw],
        "reviews": [get_reviews(r) for r in test_raw],
    }

    # Fixed validation split (seeded) for local Recall@10.
    rng = np.random.RandomState(config.SEED)
    val_mask = np.zeros(len(train_raw), dtype=bool)
    val_mask[rng.permutation(len(train_raw))[: config.VAL_SIZE]] = True

    data = {"item_ids": item_ids, "item_texts": item_texts,
            "train": train, "test": test, "val_mask": val_mask}
    with open(config.PREPARED, "wb") as f:
        pickle.dump(data, f)

    # --- quick data statistics (useful for the report) ---
    gold_counts = Counter(train["gold"].tolist())
    n_rev = Counter(len(r) for r in train["reviews"] + test["reviews"])
    empty = sum(1 for t in item_texts if not t)
    print(f"catalog items        : {len(item_ids)} (empty text: {empty})")
    print(f"train / val / test   : {len(train_raw) - val_mask.sum()} / {val_mask.sum()} / {len(test_raw)}")
    print(f"unique train items   : {len(gold_counts)} (max queries per item: {max(gold_counts.values())})")
    print(f"reviews per instance : {dict(n_rev)}")
    print(f"avg item text chars  : {np.mean([len(t) for t in item_texts]):.0f}")
    print(f"saved -> {config.PREPARED}")


if __name__ == "__main__":
    main()
