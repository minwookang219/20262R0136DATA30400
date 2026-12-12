"""Re-score a candidate list with the category classifier.

  new_score = z(base_score) + w * log(P(same category | reviews, item))
  P(same category) = sum_c p(c | reviews) * p(c | item)

z() standardises the base scores per query so one weight works for any
base (RRF scores or reranker logits). w is chosen on the validation queries
by grid search on Recall@metric_k. Candidates outside the scored block
(score <= -1e8, i.e. not reranked) keep their order at the end.
"""
import argparse
import json
import os

import numpy as np

import config
from utils import load_cands, load_prepared, recall_at_k, save_cands, set_seed

EPS = 1e-4


def affinity(cand, q_probs, item_probs, chunk=256):
    out = np.empty(cand.shape, dtype=np.float32)
    for s in range(0, len(cand), chunk):
        P = item_probs[cand[s:s + chunk]]                      # (b, K, C)
        out[s:s + chunk] = np.einsum("bkc,bc->bk", P, q_probs[s:s + chunk])
    return out


def zscore(score):
    valid = score > -1e8
    s = np.where(valid, score, np.nan)
    mu = np.nanmean(s, axis=1, keepdims=True)
    sd = np.nanstd(s, axis=1, keepdims=True) + 1e-6
    return np.where(valid, (score - mu) / sd, 0.0), valid


def rescore(cand, score, aff, w):
    z, valid = zscore(score)
    new = np.where(valid, z + w * np.log(aff + EPS), -1e9).astype(np.float32)
    order = np.argsort(-new, axis=1, kind="stable")
    return np.take_along_axis(cand, order, 1), np.take_along_axis(new, order, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metric_k", type=int, default=10,
                    help="tune w for Recall@metric_k (use the reranker K when boosting retrieval)")
    ap.add_argument("--grid", nargs="+", type=float,
                    default=[0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    args = ap.parse_args()
    set_seed()

    data = load_prepared()
    probs = np.load(os.path.join(config.OUT_DIR, "category", "probs.npz"))
    item_p = probs["items"].astype(np.float32)

    # ---- tune w on validation rows
    cand, score, qidx = load_cands(args.input, "train")
    aff = affinity(cand, probs["train"].astype(np.float32)[qidx], item_p)
    is_val = data["val_mask"][qidx]
    gold = data["train"]["gold"][qidx][is_val]
    results = []
    for w in args.grid:
        c, _ = rescore(cand[is_val], score[is_val], aff[is_val], w)
        results.append((recall_at_k(c, gold, args.metric_k), recall_at_k(c, gold, 10), w))
        print(f"w={w:<5} R@{args.metric_k}={results[-1][0]:.4f}  R@10={results[-1][1]:.4f}")
    best = max(results, key=lambda r: (r[0], r[1], -r[2]))
    w = best[2]
    print(f"[{args.out}] best w={w} (R@{args.metric_k}={best[0]:.4f}, w=0 gives {results[0][0]:.4f})")

    c, s = rescore(cand, score, aff, w)
    save_cands(args.out, "train", c, s, qidx)

    cand, score, qidx = load_cands(args.input, "test")
    aff = affinity(cand, probs["test"].astype(np.float32)[qidx], item_p)
    c, s = rescore(cand, score, aff, w)
    save_cands(args.out, "test", c, s, qidx)

    with open(os.path.join(config.CAND_DIR, f"{args.out}_weight.json"), "w") as f:
        json.dump({"input": args.input, "w": w, "metric_k": args.metric_k,
                   "grid": [{"w": r[2], f"R@{args.metric_k}": r[0], "R@10": r[1]} for r in results]}, f, indent=1)


if __name__ == "__main__":
    main()
