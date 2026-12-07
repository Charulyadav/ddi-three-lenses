"""Checkpoint 2 pipeline check: features -> default Logistic Regression -> one valid
predictions file in the shared format (instance_id, gold, pred, method, run_id).

This is NOT a result: no tuning, run_id='smoke_logreg'. It only proves the pipeline runs
end-to-end and that the file is accepted by the shared eval script (Tejas).
Real training/tuning (cross-validation on train only) is Day 3.
"""
import csv
import os
import time
from collections import Counter

from sklearn.linear_model import LogisticRegression

from features import FeatureBuilder
from preprocess import ROOT, load_parsed

LABELS = ["mechanism", "effect", "advise", "int", "negative"]
OUT_DIR = os.path.join(ROOT, "preds")


def main():
    """Build features, fit a default Logistic Regression and write one checked predictions file."""
    train, test = load_parsed("train"), load_parsed("test")
    t0 = time.time()
    fb = FeatureBuilder()
    X_tr, X_te = fb.fit_transform(train), fb.transform(test)
    print(f"features built in {time.time() - t0:.0f}s: train {X_tr.shape}, test {X_te.shape}")
    print("group sizes:", fb.group_sizes())

    y_tr = [r["label"] for r in train]
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    t0 = time.time()
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    print(f"fit+predict {time.time() - t0:.0f}s; pred distribution {dict(Counter(pred))}")

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "classical_smoke_logreg.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance_id", "gold", "pred", "method", "run_id"])
        for r, p in zip(test, pred):
            w.writerow([r["instance_id"], r["label"], p, "classical", "smoke_logreg"])

    # format validation (the interface contract), not metrics
    ids = [r["instance_id"] for r in test]
    assert len(ids) == len(set(ids)) == 5716
    assert set(pred) <= set(LABELS)
    print("wrote", path)


if __name__ == "__main__":
    main()
