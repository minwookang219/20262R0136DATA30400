"""Step 2. BM25 retrieval (sparse matrix implementation, no extra dependency).

Query = the five reviews concatenated; documents = item texts.
Writes top-K candidates for every train and test query.
"""
import argparse

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from utils import evaluate_val, load_prepared, query_text, save_cands, set_seed, topk_rows


def build_bm25(item_texts, k1, b):
    vec = CountVectorizer(lowercase=True, stop_words="english",
                          token_pattern=r"(?u)\b\w\w+\b", dtype=np.float32)
    X = vec.fit_transform(item_texts).tocsr().astype(np.float32)  # (N, V) term counts
    N = X.shape[0]
    df = np.bincount(X.indices, minlength=X.shape[1]).astype(np.float32)
    idf = np.log1p((N - df + 0.5) / (df + 0.5))
    dl = np.asarray(X.sum(1)).ravel()
    avgdl = max(dl.mean(), 1e-9)
    rows = np.repeat(np.arange(N), np.diff(X.indptr))
    tf = X.data
    W = X.copy()
    W.data = idf[X.indices] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[rows] / avgdl))
    return vec, W.T.tocsr()  # (V, N)


def query_matrix(vec, texts, mode):
    Q = vec.transform(texts).astype(np.float32)
    if mode == "binary":
        Q.data[:] = 1.0
    elif mode == "log":
        Q.data = 1.0 + np.log(Q.data)
    return Q.tocsr()


def search(Q, WT, topk, chunk=512):
    cands, scores = [], []
    for s in range(0, Q.shape[0], chunk):
        S = (Q[s:s + chunk] @ WT).toarray()
        c, v = topk_rows(S, topk)
        cands.append(c)
        scores.append(v)
    return np.vstack(cands), np.vstack(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k1", type=float, default=1.2)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--query_tf", choices=["raw", "binary", "log"], default="raw")
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--tag", default="bm25")
    args = ap.parse_args()
    set_seed()

    data = load_prepared()
    vec, WT = build_bm25(data["item_texts"], args.k1, args.b)
    print(f"vocab size: {WT.shape[0]}")

    for split in ("train", "test"):
        texts = [query_text(r) for r in data[split]["reviews"]]
        Q = query_matrix(vec, texts, args.query_tf)
        cand, score = search(Q, WT, args.topk)
        save_cands(args.tag, split, cand, score)
    evaluate_val(args.tag, data)


if __name__ == "__main__":
    main()
