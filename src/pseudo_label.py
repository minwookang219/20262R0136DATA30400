"""Self-training for retrieval (course notebook P2c, applied to matching).

The reranker's softmax over its top-K candidates gives a confidence for its
top-1 item. Test queries whose confidence >= threshold become pseudo-labelled
pairs (reviews -> top-1 item) for a second round of bi-encoder fine-tuning.
Precision/coverage at several thresholds are measured on validation queries.
"""
import argparse
import os

import numpy as np

import config
from utils import load_cands, load_prepared, set_seed


def top1_conf(score):
    valid = score > -1e8
    s = np.where(valid, score, -np.inf)
    s = s - s.max(1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(1, keepdims=True)
    return p[:, 0]  # candidates are sorted, column 0 is the top-1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="reranked_cat", help="file with raw reranker scores")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--out", default=os.path.join(config.OUT_DIR, "pseudo", "pseudo_test.npz"))
    args = ap.parse_args()
    set_seed()
    data = load_prepared()

    cand, score, qidx = load_cands(args.input, "train")
    is_val = data["val_mask"][qidx]
    conf, top1 = top1_conf(score[is_val]), cand[is_val, 0]
    correct = top1 == data["train"]["gold"][qidx][is_val]
    print("threshold | coverage | precision  (validation)")
    for t in sorted({0.5, 0.7, 0.8, 0.9, 0.95, args.threshold}):
        sel = conf >= t
        prec = correct[sel].mean() if sel.any() else float("nan")
        print(f"   {t:<6} |  {sel.mean():.3f}   |  {prec:.3f}")

    cand, score, qidx = load_cands(args.input, "test")
    conf = top1_conf(score)
    sel = conf >= args.threshold
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, rows=qidx[sel], items=cand[sel, 0])
    print(f"test pseudo-labels: {sel.sum()} / {len(sel)} -> {args.out}")


if __name__ == "__main__":
    main()
