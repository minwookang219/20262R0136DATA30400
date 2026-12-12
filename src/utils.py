"""Shared helpers: seeding, data loading, text building, candidate I/O, evaluation."""
import json
import os
import pickle
import random

import numpy as np

import config


# ---------------------------------------------------------------- seeding
def set_seed(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ---------------------------------------------------------------- loading
def load_records(path):
    """Load a JSON array, a JSON object of records, or JSON Lines."""
    with open(path, encoding="utf-8") as f:
        try:
            obj = json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            return [json.loads(line) for line in f if line.strip()]
    if isinstance(obj, dict):
        # {"id": {...}, ...} or {"data": [...]}
        if len(obj) == 1 and isinstance(next(iter(obj.values())), list):
            return next(iter(obj.values()))
        return [dict(v, item_id=v.get("item_id", k)) if isinstance(v, dict) else v
                for k, v in obj.items()]
    return obj


def _flat(v):
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return " ".join(_flat(x) for x in v)
    if isinstance(v, dict):
        return " ".join(_flat(x) for x in v.values())
    return str(v)


def review_text(r):
    """A review may be a plain string or a dict (e.g. {'title':..., 'text':...})."""
    if isinstance(r, str):
        return r.strip()
    if isinstance(r, dict):
        keys = [k for k in ("title", "summary", "text", "review", "content") if k in r]
        return " ".join(_flat(r[k]) for k in keys).strip() if keys else _flat(r).strip()
    return _flat(r).strip()


def get_reviews(rec):
    for key in ("reviews", "review_texts", "texts", "review"):
        if key in rec:
            v = rec[key]
            return [review_text(x) for x in (v if isinstance(v, list) else [v])]
    raise KeyError(f"No review field found in record keys: {list(rec)}")


def item_text(m):
    """Single text for one product: title | store | features | description."""
    parts = [_flat(m.get(k)).strip() for k in ("title", "store", "features", "description")]
    return " | ".join(p for p in parts if p)


def query_text(reviews, max_chars_per_review=None, sep=" | "):
    """Concatenate the five reviews of one instance into one query."""
    if max_chars_per_review:
        reviews = [r[:max_chars_per_review] for r in reviews]
    return sep.join(reviews)


def load_prepared():
    with open(config.PREPARED, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- candidates
def save_cands(tag, split, cand, score, qidx=None):
    """cand/score: (Q, K) arrays of catalog indices and scores; qidx: rows of the split."""
    os.makedirs(config.CAND_DIR, exist_ok=True)
    if qidx is None:
        qidx = np.arange(len(cand))
    np.savez(os.path.join(config.CAND_DIR, f"{tag}_{split}.npz"),
             cand=np.asarray(cand, dtype=np.int64),
             score=np.asarray(score, dtype=np.float32),
             qidx=np.asarray(qidx, dtype=np.int64))


def load_cands(tag, split):
    z = np.load(os.path.join(config.CAND_DIR, f"{tag}_{split}.npz"))
    return z["cand"], z["score"], z["qidx"]


def topk_rows(S, k):
    """Row-wise top-k of a dense score matrix, sorted descending."""
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    part = np.take_along_axis(S, idx, 1)
    order = np.argsort(-part, axis=1, kind="stable")
    return np.take_along_axis(idx, order, 1), np.take_along_axis(part, order, 1)


# ---------------------------------------------------------------- evaluation
def recall_at_k(cand, gold, k=10):
    cand = np.asarray(cand)[:, :k]
    return float((cand == np.asarray(gold)[:, None]).any(1).mean())


def evaluate_val(tag, data, ks=(10, 50, 100)):
    """Recall@k of a candidate file on the held-out validation queries."""
    cand, _, qidx = load_cands(tag, "train")
    val_rows = np.where(data["val_mask"])[0]
    pos = {q: i for i, q in enumerate(qidx)}
    covered = [q for q in val_rows if q in pos]
    rows = [pos[q] for q in covered]
    gold = data["train"]["gold"][covered]
    res = {f"R@{k}": recall_at_k(cand[rows], gold, k) for k in ks if k <= cand.shape[1]}
    print(f"[val] {tag:>12s} " + "  ".join(f"{k}={v:.4f}" for k, v in res.items()))
    return res
