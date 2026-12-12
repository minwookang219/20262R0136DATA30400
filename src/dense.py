"""Step 3 / 5. Dense retrieval with a bi-encoder (zero-shot or fine-tuned).

query_mode:
  concat - the five reviews joined into one text, encoded once
  mean   - each review encoded separately, embeddings averaged
"""
import argparse

import torch
import torch.nn.functional as F

import config
from models import BiEncoder, dense_search, device
from utils import evaluate_val, load_prepared, query_text, save_cands, set_seed


def encode_queries(model, reviews_list, mode, max_len, bs):
    if mode == "concat":
        return model.encode([query_text(r) for r in reviews_list], max_len, bs)
    flat, owner = [], []
    for qi, revs in enumerate(reviews_list):
        for r in revs:
            flat.append(r)
            owner.append(qi)
    emb = model.encode(flat, max_len, bs)
    out = torch.zeros(len(reviews_list), emb.shape[1])
    out.index_add_(0, torch.tensor(owner), emb)
    return F.normalize(out, dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.DENSE_BASE_MODEL)
    ap.add_argument("--tag", default="dense_zs")
    ap.add_argument("--query_mode", choices=["concat", "mean"], default="concat")
    ap.add_argument("--q_max_len", type=int, default=256)
    ap.add_argument("--d_max_len", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--topk", type=int, default=200)
    args = ap.parse_args()
    set_seed()

    data = load_prepared()
    model = BiEncoder(args.model).to(device())
    d_emb = model.encode(data["item_texts"], args.d_max_len, args.batch_size)

    for split in ("train", "test"):
        q_emb = encode_queries(model, data[split]["reviews"], args.query_mode,
                               args.q_max_len, args.batch_size)
        cand, score = dense_search(q_emb, d_emb, args.topk)
        save_cands(args.tag, split, cand, score)
    evaluate_val(args.tag, data)


if __name__ == "__main__":
    main()
