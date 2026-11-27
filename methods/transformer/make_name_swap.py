"""Write the name-swapped test set: data/analysis/name_swap_test.jsonl.

Each test pair's two target drugs are renamed to random drugs of the same entity type taken
from the training documents the model trains on (training set minus validation documents).
Every mention of a target name in the sentence is renamed. Labels and instance IDs are
unchanged. Pairs that cannot be swapped cleanly (discontinuous or overlapping targets) are
kept as they are with "swapped": false. Fixed seed, so rebuilding gives the same file.

Run from the repo root:
  python methods/transformer/make_name_swap.py
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import read_jsonl, split_train_val  # noqa: E402
from memorization import make_swap_set  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", default="data/processed/ddi_train_instances.jsonl")
ap.add_argument("--test", default="data/processed/ddi_test_instances.jsonl")
ap.add_argument("--val_file", default="data/splits/val_docs.txt")
ap.add_argument("--out", default="data/analysis/name_swap_test.jsonl")
ap.add_argument("--seed", type=int, default=13)
args = ap.parse_args()

train, _, _ = split_train_val(read_jsonl(args.train), args.val_file)
test = read_jsonl(args.test)
swapped = make_swap_set(test, train, seed=args.seed)

os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    for x in swapped:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

n_ok = sum(x["swapped"] for x in swapped)
pos_ok = sum(x["swapped"] and x["label"] != "negative" for x in swapped)
mentions = Counter(x["swap"]["n_mentions_renamed"] for x in swapped if x["swapped"])
print(f"wrote {args.out}: {len(swapped)} pairs, {n_ok} swapped ({pos_ok} of them interactions), "
      f"{len(swapped) - n_ok} kept unchanged")
print(f"mentions renamed per pair: {dict(sorted(mentions.items()))}")
