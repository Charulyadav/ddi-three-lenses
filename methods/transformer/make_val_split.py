"""Write the shared validation split: 10% of training documents per source, seed 13.

Uses the same function as train.py's fallback, so the IDs match the split
already used in earlier runs.

Run from the repo root:
  python methods/transformer/make_val_split.py
"""
import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import find_file, read_jsonl, split_train_val  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", default=None, help="train instance file (default: data/processed/*train*.jsonl)")
ap.add_argument("--out", default="data/splits/val_docs.txt")
args = ap.parse_args()

train_all = read_jsonl(args.train or find_file("data/processed/*train*.jsonl"))
train, val, _ = split_train_val(train_all)
val_docs = sorted({x["document_id"] for x in val})

os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    f.write("\n".join(val_docs) + "\n")

docs_by_source = Counter()
for d in {(x["document_id"], x["source"]) for x in val}:
    docs_by_source[d[1]] += 1
pos = sum(x["label"] != "negative" for x in val)
print(f"wrote {args.out}: {len(val_docs)} documents {dict(docs_by_source)}, "
      f"{len(val)} pairs ({pos} positive); training keeps {len(train)} pairs")
