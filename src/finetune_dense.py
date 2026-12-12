"""Fine-tune the bi-encoder on (five reviews -> item) pairs.

Loss: InfoNCE / contrastive cross-entropy over in-batch negatives plus one
BM25 hard negative per query. In-batch false negatives (same gold item) are masked.
Validation queries are excluded from training.

--pseudo adds test queries with pseudo-labelled items (self-training, P2c),
produced by pseudo_label.py.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

import config
from models import BiEncoder, autocast, device
from utils import load_cands, load_prepared, query_text, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.DENSE_BASE_MODEL)
    ap.add_argument("--hardneg_tag", default="bm25")
    ap.add_argument("--hardneg_pool", type=int, default=30)
    ap.add_argument("--pseudo", default=None, help="npz from pseudo_label.py (optional)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--q_max_len", type=int, default=256)
    ap.add_argument("--d_max_len", type=int, default=256)
    ap.add_argument("--out", default=os.path.join(config.MODEL_DIR, "dense_ft"))
    args = ap.parse_args()
    set_seed()
    rng = np.random.RandomState(config.SEED)

    data = load_prepared()
    items = data["item_texts"]
    P = args.hardneg_pool

    # training examples: (query text, positive item, hard-negative pool)
    rows = np.where(~data["val_mask"])[0]
    train_q = [query_text(r) for r in data["train"]["reviews"]]
    hn_train, _, _ = load_cands(args.hardneg_tag, "train")
    ex_q = [train_q[r] for r in rows]
    ex_pos = data["train"]["gold"][rows]
    ex_pool = hn_train[rows, :P]

    if args.pseudo:
        z = np.load(args.pseudo)
        t_rows, t_items = z["rows"], z["items"]
        test_q = [query_text(r) for r in data["test"]["reviews"]]
        hn_test, _, _ = load_cands(args.hardneg_tag, "test")
        ex_q += [test_q[r] for r in t_rows]
        ex_pos = np.concatenate([ex_pos, t_items])
        ex_pool = np.vstack([ex_pool, hn_test[t_rows, :P]])
        print(f"self-training: +{len(t_rows)} pseudo-labelled test queries")
    print(f"training pairs: {len(ex_q)}")

    dev = device()
    model = BiEncoder(args.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(ex_q) // args.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    step = 0
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(ex_q))
        for s in range(0, len(perm) - args.batch_size + 1, args.batch_size):
            b = perm[s:s + args.batch_size]
            pos = ex_pos[b]
            neg = []
            for i in b:
                pool = [c for c in ex_pool[i] if c != ex_pos[i]]
                neg.append(rng.choice(pool) if pool else rng.randint(len(items)))
            doc_ids = np.concatenate([pos, np.array(neg)])

            qb = model.tokenize([ex_q[i] for i in b], args.q_max_len).to(dev)
            db = model.tokenize([items[d] for d in doc_ids], args.d_max_len).to(dev)
            with autocast():
                q = model(qb)
                d = model(db)
            logits = q @ d.T / args.temperature  # (B, 2B)
            same = torch.as_tensor(doc_ids[None, :] == pos[:, None], device=dev)
            same[torch.arange(len(b)), torch.arange(len(b))] = False
            logits = logits.masked_fill(same, -1e4)
            loss = F.cross_entropy(logits, torch.arange(len(b), device=dev))

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(f"epoch {ep} step {step}/{steps} loss {loss.item():.4f}")

    os.makedirs(args.out, exist_ok=True)
    model.save(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
