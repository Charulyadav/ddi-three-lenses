"""Shared learning-curve subsets of the TRAINING set (Day 4).

Writes data/splits/lc_<pct>_seed<s>.txt, one instance_id per line, for
pct in 10, 25, 50 and seeds 1-3 (100% = the full training file).

- Stratified by label, so every subset keeps the class ratios of the full set.
- Nested within a seed: 10% is a subset of 25%, which is a subset of 50%.
- Deterministic: rerunning gives the same files.

Every method should use these files for its learning curve, so the curves are
comparable. Methods that only run one seed use seed1.

Run from the repo root:  python3 data/make_lc_splits.py
"""
import json
import os
import random
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "data", "processed", "ddi_train_instances.jsonl")
OUT = os.path.join(ROOT, "data", "splits")
PCTS = [10, 25, 50]
SEEDS = [1, 2, 3]


def main():
    """Write the nested, label-stratified 10/25/50% training subsets for seeds 1-3 to data/splits/."""
    by_label = defaultdict(list)
    with open(TRAIN) as f:
        for line in f:
            r = json.loads(line)
            by_label[r["label"]].append(r["instance_id"])
    os.makedirs(OUT, exist_ok=True)
    for seed in SEEDS:
        rng = random.Random(seed)
        order = {lab: rng.sample(ids, len(ids)) for lab, ids in sorted(by_label.items())}
        for pct in PCTS:
            ids = []
            for lab, shuffled in order.items():
                ids += shuffled[:round(len(shuffled) * pct / 100)]
            with open(os.path.join(OUT, f"lc_{pct}_seed{seed}.txt"), "w") as f:
                f.write("\n".join(sorted(ids)) + "\n")
            print(f"lc_{pct}_seed{seed}: {len(ids)} instances")


if __name__ == "__main__":
    main()
