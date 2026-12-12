"""Category classification of reviews and products (course notebooks P1d, P2c, P5b).

Why: train_gold.json gives the category of every training product, and the
taxonomy gives 500 category paths. If we know which category the five reviews
talk about, candidates from other categories can be pushed down.

How:
  * Fixed features (as in P2c/P5b): embeddings from our fine-tuned bi-encoder,
    for queries (five reviews concatenated) and for catalog items.
  * Label embeddings (P2c): each category path is cleaned (P1d's
    preprocess_label_text) and encoded with the same encoder.
  * Label GCN (P5b): leaf categories that share a parent are connected; a GCN
    propagates label embeddings over this graph; logits = Proj(x) . GCN(E)^T.
  * Self-training (P2c): every few epochs, confident predictions on unlabeled
    catalog items and test queries are added as pseudo-labels.
  * Training data: labelled train queries + their gold items (one classifier
    for both, since they share the embedding space). Validation queries are held out.

Output: outputs/category/probs.npz with category distributions for all
catalog items, train queries and test queries.
"""
import argparse
import copy
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from models import BiEncoder, device
from utils import load_prepared, query_text, set_seed

CAT_DIR = os.path.join(config.OUT_DIR, "category")


# ------------------------------------------------------------------ labels
def norm_path(p):
    if isinstance(p, (list, tuple)):
        p = " > ".join(map(str, p))
    return " > ".join(s.strip() for s in str(p).split(">") if s.strip())


def load_taxonomy():
    with open(config.TAXONOMY, encoding="utf-8") as f:
        return [norm_path(line) for line in f if line.strip()]


def preprocess_label_text(label_path_str):
    """From P1d: split on '>' and '&', drop other special characters."""
    cleaned = re.sub(r"[>&]", " ", label_path_str)
    cleaned = re.sub(r"[^a-zA-Z0-9 ]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def build_sibling_adj(paths):
    """Leaf categories with the same parent are connected (P5b), plus self-loops.
    Returns the symmetric-normalised adjacency D^-1/2 (A + I) D^-1/2."""
    parents = [" > ".join(p.split(" > ")[:-1]) for p in paths]
    A = np.eye(len(paths), dtype=np.float32)
    groups = {}
    for i, par in enumerate(parents):
        groups.setdefault(par, []).append(i)
    for idx in groups.values():
        if len(idx) > 1:
            A[np.ix_(idx, idx)] = 1.0
    d_inv_sqrt = 1.0 / np.sqrt(A.sum(1))
    return torch.tensor(A * d_inv_sqrt[:, None] * d_inv_sqrt[None, :])


# ------------------------------------------------------------------ models (P2c / P5b)
class InnerProductClassifier(nn.Module):
    """P2c: logits = Proj(x) . E^T with trainable label embeddings E."""

    def __init__(self, input_dim, label_embeddings, dropout=0.5):
        super().__init__()
        self.proj = nn.Linear(input_dim, label_embeddings.size(1))
        self.label_emb = nn.Parameter(label_embeddings.clone())
        self.dropout = dropout

    def forward(self, x):
        x = F.dropout(self.proj(x), p=self.dropout, training=self.training)
        return x @ self.label_emb.T


class LabelGCN(nn.Module):
    """P5b: H <- A_hat H W per layer, ReLU + dropout between layers."""

    def __init__(self, emb_dim, num_layers=1, dropout=0.5):
        super().__init__()
        self.weights = nn.ParameterList(
            [nn.Parameter(torch.empty(emb_dim, emb_dim)) for _ in range(num_layers)])
        for W in self.weights:
            nn.init.xavier_uniform_(W)
        self.dropout = dropout

    def forward(self, H, A_hat):
        for i, W in enumerate(self.weights):
            H = A_hat @ H @ W
            if i < len(self.weights) - 1:
                H = F.dropout(F.relu(H), p=self.dropout, training=self.training)
        return H


class GCNEnhancedClassifier(nn.Module):
    """P5b: logits = Proj(x) . GCN(E, A_hat)^T."""

    def __init__(self, input_dim, label_init_emb, A_hat, num_layers=1, dropout=0.5):
        super().__init__()
        emb_dim = label_init_emb.size(1)
        self.proj = nn.Linear(input_dim, emb_dim)
        self.gcn = LabelGCN(emb_dim, num_layers, dropout)
        self.label_init_emb = nn.Parameter(label_init_emb.clone())
        self.register_buffer("A_hat", A_hat)
        self.dropout = dropout

    def forward(self, x):
        label_emb = self.gcn(self.label_init_emb, self.A_hat)
        x = F.dropout(self.proj(x), p=self.dropout, training=self.training)
        return x @ label_emb.T


# ------------------------------------------------------------------ helpers
def get_embeddings(encoder_path, data, label_texts):
    os.makedirs(CAT_DIR, exist_ok=True)
    cache = os.path.join(CAT_DIR, f"emb_{os.path.basename(encoder_path.rstrip('/'))}.pt")
    if os.path.exists(cache):
        print(f"loading cached embeddings: {cache}")
        return torch.load(cache)
    enc = BiEncoder(encoder_path).to(device())
    emb = {
        "items": enc.encode(data["item_texts"], 256).half(),
        "train": enc.encode([query_text(r) for r in data["train"]["reviews"]], 256).half(),
        "test": enc.encode([query_text(r) for r in data["test"]["reviews"]], 256).half(),
        "labels": enc.encode(label_texts, 64).half(),
    }
    torch.save(emb, cache)
    del enc
    torch.cuda.empty_cache()
    return emb


@torch.no_grad()
def predict_probs(model, X, bs=4096):
    model.eval()
    return torch.cat([F.softmax(model(X[s:s + bs]), dim=1) for s in range(0, len(X), bs)])


def evaluate(model, X, y):
    p = predict_probs(model, X)
    top1 = (p.argmax(1) == y).float().mean().item()
    top3 = (p.topk(3, dim=1).indices == y[:, None]).any(1).float().mean().item()
    return top1, top3


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=os.path.join(config.MODEL_DIR, "dense_ft"))
    ap.add_argument("--classifier", choices=["gcn", "inner"], default="gcn",
                    help="gcn: P5b label GCN, inner: P2c inner-product classifier (ablation)")
    ap.add_argument("--gcn_layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--self_train", type=int, default=1, help="1: P2c pseudo-labeling on")
    ap.add_argument("--pl_every", type=int, default=5)
    ap.add_argument("--pl_threshold", type=float, default=0.9)
    args = ap.parse_args()
    set_seed()
    dev = device()

    data = load_prepared()
    paths = load_taxonomy()
    path2id = {p: i for i, p in enumerate(paths)}
    y_train = np.array([path2id.get(norm_path(c), -1) for c in data["train"]["category"]])
    print(f"categories: {len(paths)} | train labels matched to taxonomy: {(y_train >= 0).mean():.2%}")

    emb = get_embeddings(args.encoder, data, [preprocess_label_text(p) for p in paths])
    X_items = emb["items"].float().to(dev)
    X_train = emb["train"].float().to(dev)
    X_test = emb["test"].float().to(dev)
    L = emb["labels"].float().to(dev)

    val_mask, gold = data["val_mask"], data["train"]["gold"]
    tr = np.where(~val_mask & (y_train >= 0))[0]
    va = np.where(val_mask & (y_train >= 0))[0]

    # labelled items = gold items of (non-validation) train queries
    item_label = {}
    for r in tr:
        item_label.setdefault(int(gold[r]), int(y_train[r]))
    li = np.array(sorted(item_label))
    ly = np.array([item_label[i] for i in li])

    X_lab = torch.cat([X_train[tr], X_items[li]])
    y_lab = torch.tensor(np.concatenate([y_train[tr], ly]), device=dev)
    X_val, y_val = X_train[va], torch.tensor(y_train[va], device=dev)
    unl_items = np.setdiff1d(np.arange(len(X_items)), li)
    X_unl = torch.cat([X_items[unl_items], X_test])  # unlabeled pool for self-training
    print(f"labelled: {len(tr)} queries + {len(li)} items | val: {len(va)} | unlabeled: {len(X_unl)}")

    if args.classifier == "gcn":
        A_hat = build_sibling_adj(paths).to(dev)
        model = GCNEnhancedClassifier(X_lab.size(1), L, A_hat, args.gcn_layers, args.dropout).to(dev)
    else:
        model = InnerProductClassifier(X_lab.size(1), L, args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    g = torch.Generator().manual_seed(config.SEED)
    X_pl, y_pl = None, None
    best_acc, best_state, bad = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        X_ep, y_ep = (X_lab, y_lab) if X_pl is None else (torch.cat([X_lab, X_pl]), torch.cat([y_lab, y_pl]))
        model.train()
        perm = torch.randperm(len(X_ep), generator=g).to(dev)
        total = 0.0
        for s in range(0, len(perm), args.batch_size):
            idx = perm[s:s + args.batch_size]
            loss = F.cross_entropy(model(X_ep[idx]), y_ep[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        acc, acc3 = evaluate(model, X_val, y_val)
        improved = acc > best_acc
        print(f"[epoch {epoch:3d}] loss {total / len(X_ep):.4f} | val acc {acc:.4f} top3 {acc3:.4f}"
              + (" *" if improved else ""))
        if improved:
            best_acc, best_state, bad = acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1

        # P2c self-training: refresh pseudo-labels every pl_every epochs
        if args.self_train and epoch % args.pl_every == 0:
            p = predict_probs(model, X_unl)
            conf, pred = p.max(1)
            keep = conf >= args.pl_threshold
            X_pl, y_pl = (X_unl[keep], pred[keep]) if keep.any() else (None, None)
            print(f"[self-training] epoch {epoch}: {int(keep.sum())} pseudo-labels (conf >= {args.pl_threshold})")

        if bad >= args.patience:
            print(f"[early stopping] no improvement for {args.patience} epochs")
            break

    model.load_state_dict(best_state)
    acc, acc3 = evaluate(model, X_val, y_val)
    print(f"[final] val category acc {acc:.4f} | top3 {acc3:.4f}")

    np.savez_compressed(
        os.path.join(CAT_DIR, "probs.npz"),
        items=predict_probs(model, X_items).cpu().numpy().astype(np.float16),
        train=predict_probs(model, X_train).cpu().numpy().astype(np.float16),
        test=predict_probs(model, X_test).cpu().numpy().astype(np.float16),
    )
    print(f"saved -> {os.path.join(CAT_DIR, 'probs.npz')}")


if __name__ == "__main__":
    main()
