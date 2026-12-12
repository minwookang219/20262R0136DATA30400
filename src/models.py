"""Bi-encoder (dense retrieval) and cross-encoder (reranker) wrappers."""
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def autocast():
    return torch.autocast(device_type="cuda", dtype=torch.float16,
                          enabled=torch.cuda.is_available())


class BiEncoder(torch.nn.Module):
    """Shared encoder for reviews and items, mean pooling + L2 normalisation."""

    def __init__(self, name_or_path):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.enc = AutoModel.from_pretrained(name_or_path)

    def tokenize(self, texts, max_len):
        return self.tok(texts, padding=True, truncation=True,
                        max_length=max_len, return_tensors="pt")

    def forward(self, batch):
        h = self.enc(**batch).last_hidden_state
        m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
        emb = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return F.normalize(emb.float(), dim=-1)

    @torch.no_grad()
    def encode(self, texts, max_len, batch_size=128):
        self.eval()
        dev = device()
        order = np.argsort([-len(t) for t in texts], kind="stable")  # length bucketing
        out = torch.empty(len(texts), self.enc.config.hidden_size)
        for s in range(0, len(texts), batch_size):
            idx = order[s:s + batch_size]
            batch = self.tokenize([texts[i] for i in idx], max_len).to(dev)
            with autocast():
                out[torch.as_tensor(idx)] = self(batch).float().cpu()
        return out

    def save(self, path):
        self.enc.save_pretrained(path)
        self.tok.save_pretrained(path)


class CrossEncoder(torch.nn.Module):
    """Scores a (reviews, item) pair jointly; one logit per pair."""

    def __init__(self, name_or_path):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=1)

    def tokenize(self, queries, docs, max_len):
        return self.tok(queries, docs, padding=True, truncation="longest_first",
                        max_length=max_len, return_tensors="pt")

    def forward(self, batch):
        return self.model(**batch).logits.squeeze(-1).float()

    def save(self, path):
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)


@torch.no_grad()
def dense_search(q_emb, d_emb, topk, chunk=1024):
    dev = device()
    d = d_emb.to(dev)
    cands, scores = [], []
    for s in range(0, len(q_emb), chunk):
        S = q_emb[s:s + chunk].to(dev) @ d.T
        v, c = S.topk(topk, dim=1)
        cands.append(c.cpu().numpy())
        scores.append(v.cpu().numpy())
    return np.vstack(cands), np.vstack(scores)
