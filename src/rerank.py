"""Step 8. Rerank the top-K fused candidates with the trained cross-encoder.

Scores validation queries (for local Recall@10) and all test queries.
Candidates below K keep their fused order after the reranked block.
"""
import argparse
import os

import numpy as np
import torch

import config
from models import CrossEncoder, autocast, device
from utils import evaluate_val, load_cands, load_prepared, query_text, save_cands, set_seed


@torch.no_grad()
def rerank(model, queries, items, cand, K, max_len, pair_batch):
    model.eval()
    dev = device()
    q_idx = np.repeat(np.arange(len(cand)), K)
    d_idx = cand[:, :K].reshape(-1)
    scores = np.empty(len(d_idx), dtype=np.float32)
    for s in range(0, len(d_idx), pair_batch):
        qs = [queries[i] for i in q_idx[s:s + pair_batch]]
        ds = [items[i] for i in d_idx[s:s + pair_batch]]
        batch = model.tokenize(qs, ds, max_len).to(dev)
        with autocast():
            scores[s:s + pair_batch] = model(batch).float().cpu().numpy()
    scores = scores.reshape(len(cand), K)
    order = np.argsort(-scores, axis=1, kind="stable")
    top = np.take_along_axis(cand[:, :K], order, 1)
    new_cand = np.concatenate([top, cand[:, K:]], axis=1)
    new_score = np.concatenate([np.take_along_axis(scores, order, 1),
                                np.full((len(cand), cand.shape[1] - K), -1e9, np.float32)], 1)
    return new_cand, new_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(config.MODEL_DIR, "reranker"))
    ap.add_argument("--cand_tag", default="fused")
    ap.add_argument("--K", type=int, default=50)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--review_chars", type=int, default=300)
    ap.add_argument("--pair_batch", type=int, default=256)
    ap.add_argument("--tag", default="reranked")
    ap.add_argument("--val_only", action="store_true", help="score validation queries only (fast ablation)")
    args = ap.parse_args()
    set_seed()

    data = load_prepared()
    model = CrossEncoder(args.model).to(device())

    # validation part of train
    cand, _, _ = load_cands(args.cand_tag, "train")
    val_rows = np.where(data["val_mask"])[0]
    q_train = [query_text(r, args.review_chars) for r in data["train"]["reviews"]]
    q_val = [q_train[i] for i in val_rows]
    c, s = rerank(model, q_val, data["item_texts"], cand[val_rows], args.K,
                  args.max_len, args.pair_batch)
    save_cands(args.tag, "train", c, s, qidx=val_rows)
    evaluate_val(args.cand_tag, data)
    evaluate_val(args.tag, data)
    if args.val_only:
        return

    # test
    cand, _, _ = load_cands(args.cand_tag, "test")
    q_test = [query_text(r, args.review_chars) for r in data["test"]["reviews"]]
    c, s = rerank(model, q_test, data["item_texts"], cand, args.K, args.max_len, args.pair_batch)
    save_cands(args.tag, "test", c, s)


if __name__ == "__main__":
    main()
