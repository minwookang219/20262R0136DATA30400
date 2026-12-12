"""Step 6. Reciprocal Rank Fusion (RRF) of several candidate lists (e.g. BM25 + dense)."""
import argparse
from collections import defaultdict

import numpy as np

from utils import evaluate_val, load_cands, load_prepared, save_cands, set_seed


def rrf(lists, weights, k, topk):
    n = len(lists[0])
    cand = np.zeros((n, topk), dtype=np.int64)
    score = np.zeros((n, topk), dtype=np.float32)
    for i in range(n):
        acc = defaultdict(float)
        for lst, w in zip(lists, weights):
            for rank, c in enumerate(lst[i]):
                acc[int(c)] += w / (k + rank + 1)
        top = sorted(acc.items(), key=lambda x: (-x[1], x[0]))[:topk]
        cand[i, :len(top)] = [c for c, _ in top]
        score[i, :len(top)] = [v for _, v in top]
    return cand, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=["bm25", "dense_ft"])
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--tag", default="fused")
    args = ap.parse_args()
    set_seed()
    weights = args.weights or [1.0] * len(args.inputs)

    data = load_prepared()
    for t in args.inputs:
        evaluate_val(t, data)
    for split in ("train", "test"):
        lists = [load_cands(t, split)[0] for t in args.inputs]
        cand, score = rrf(lists, weights, args.k, args.topk)
        save_cands(args.tag, split, cand, score)
    evaluate_val(args.tag, data)


if __name__ == "__main__":
    main()
