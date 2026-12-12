"""Baseline. TF-IDF retrieval with cosine similarity (course notebook P4a).

Documents = item texts, query = the five reviews concatenated.
Both sides are L2-normalised TF-IDF vectors, so cosine = dot product.
"""
import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from bm25 import search
from utils import evaluate_val, load_prepared, query_text, save_cands, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--sublinear_tf", action="store_true")
    ap.add_argument("--tag", default="tfidf")
    args = ap.parse_args()
    set_seed()

    data = load_prepared()
    vec = TfidfVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b\w\w+\b",
                          norm="l2", sublinear_tf=args.sublinear_tf, dtype=np.float32)
    D = vec.fit_transform(data["item_texts"])
    DT = D.T.tocsr()
    print(f"TF-IDF index: {D.shape[0]} docs, vocab={D.shape[1]}")

    for split in ("train", "test"):
        Q = vec.transform([query_text(r) for r in data[split]["reviews"]]).tocsr()
        cand, score = search(Q, DT, args.topk)
        save_cands(args.tag, split, cand, score)
    evaluate_val(args.tag, data)


if __name__ == "__main__":
    main()
