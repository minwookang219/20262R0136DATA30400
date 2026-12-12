"""Write a Kaggle CSV (top-10 distinct item IDs per test query) from any candidate file.

Use it for every method you report (bm25, dense_zs, dense_ft, fused, reranked)
so each row of the results table has a Kaggle Recall@10.
Check the column names / separator against the provided dummy baseline file.
"""
import argparse
import csv
import os

import config
from utils import load_cands, load_prepared


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--final", action="store_true", help="name the file <STUDENT_ID>_final.csv")
    ap.add_argument("--id_col", default="query_id")
    ap.add_argument("--format", choices=["wide", "single"], default="wide",
                    help="wide: item_id_1..item_id_10 columns (Kaggle format); "
                         "single: one column with space-separated IDs")
    ap.add_argument("--pred_col", default="item_ids", help="column name for --format single")
    ap.add_argument("--sep", default=" ", help="separator for --format single")
    ap.add_argument("--exclude_train_items", action="store_true",
                    help="drop items that are gold answers in train_gold.json (only if test "
                         "products are disjoint from train products - verify on Kaggle)")
    args = ap.parse_args()

    data = load_prepared()
    cand, _, _ = load_cands(args.tag, "test")
    banned = set(data["train"]["gold"].tolist()) if args.exclude_train_items else set()

    os.makedirs(config.SUB_DIR, exist_ok=True)
    name = f"{config.STUDENT_ID}_final.csv" if args.final else f"{config.STUDENT_ID}_{args.tag}.csv"
    path = os.path.join(config.SUB_DIR, name)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if args.format == "wide":
            w.writerow([args.id_col] + [f"item_id_{k}" for k in range(1, 11)])
        else:
            w.writerow([args.id_col, args.pred_col])
        for qid, row in zip(data["test"]["qids"], cand):
            seen, top = set(), []
            for c in row:
                c = int(c)
                if c in seen or c in banned:
                    continue
                seen.add(c)
                top.append(data["item_ids"][c])
                if len(top) == 10:
                    break
            assert len(top) == 10, f"fewer than 10 candidates for query {qid}"
            w.writerow([qid] + top if args.format == "wide" else [qid, args.sep.join(top)])
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
