"""Step 7. Learning-to-rank: fine-tune a cross-encoder reranker.

For each training query we build a group = [gold item] + (G-1) hard negatives
sampled from the fused top candidates, and optimise a listwise softmax
cross-entropy loss (the gold item should get the highest score in its group).
Validation queries are excluded from training.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

import config
from models import CrossEncoder, autocast, device
from utils import load_cands, load_prepared, query_text, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.RERANK_BASE_MODEL)
    ap.add_argument("--cand_tag", default="fused")
    ap.add_argument("--neg_pool", type=int, default=50)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--queries_per_batch", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--review_chars", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(config.MODEL_DIR, "reranker"))
    args = ap.parse_args()
    set_seed()
    rng = np.random.RandomState(config.SEED)

    data = load_prepared()
    items = data["item_texts"]
    gold = data["train"]["gold"]
    queries = [query_text(r, args.review_chars) for r in data["train"]["reviews"]]
    cand, _, _ = load_cands(args.cand_tag, "train")
    train_rows = np.where(~data["val_mask"])[0]

    dev = device()
    model = CrossEncoder(args.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    B = args.queries_per_batch
    steps = args.epochs * (len(train_rows) // B)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    G = args.group_size

    step = 0
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(train_rows)
        for s in range(0, len(perm) - B + 1, B):
            q_txt, d_txt = [], []
            for r in perm[s:s + B]:
                pool = [c for c in cand[r, :args.neg_pool] if c != gold[r]]
                negs = rng.choice(pool, size=G - 1, replace=len(pool) < G - 1)
                for d in [gold[r], *negs]:  # gold always at position 0 of its group
                    q_txt.append(queries[r])
                    d_txt.append(items[d])
            batch = model.tokenize(q_txt, d_txt, args.max_len).to(dev)
            with autocast():
                logits = model(batch).view(B, G)
            loss = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=dev))

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 200 == 0:
                print(f"epoch {ep} step {step}/{steps} loss {loss.item():.4f}")

    os.makedirs(args.out, exist_ok=True)
    model.save(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
