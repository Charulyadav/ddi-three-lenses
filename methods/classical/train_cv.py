"""Day 3: tune Logistic Regression, Linear SVM and XGBoost with 5-fold cross-validation
on the TRAINING set only, and compare class weighting vs. downsampling negatives.

- Folds: StratifiedGroupKFold grouped by document, so sentences from one document
  never sit on both sides of a split (keeps the rare 'int' class in every fold).
- Features (TF-IDF vocabularies) are fit on the training part of each fold only.
- Downsampling is applied to the training part only; the held-out part is untouched.
- Selection metric: micro F1 over the 4 positive types (common.tuning_f1).

Output: results/classical/cv_results.csv (one row per model x strategy x params,
mean/std over folds), written incrementally.

Run from the repo root:  .venv/bin/python methods/classical/train_cv.py [logreg linsvm xgboost]
"""
import csv
import itertools
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, SEED, encode, fit, make_model, resample, tuning_f1  # noqa: E402
from features import FeatureBuilder  # noqa: E402
from preprocess import load_parsed  # noqa: E402

N_FOLDS = 5
GRIDS = {
    "logreg": {"strategies": ["none", "weighted", "down1", "down2"],
               "params": [{"C": c} for c in [0.3, 1, 3, 10, 30, 100]]},
    "linsvm": {"strategies": ["none", "weighted", "down1", "down2"],
               "params": [{"C": c} for c in [0.03, 0.1, 0.3, 1, 3]]},
    # one fit per depth; 100/200/400 trees are read off the same fit
    "xgboost": {"strategies": ["weighted", "down1", "down2"],
                "params": [{"max_depth": d, "n_estimators": 400} for d in [4, 8]]},
    # The best setting (weighted, depth 8) was at the 400-tree edge, so it was re-run
    # with 600/800 trees: GRIDS["xgboost"] = weighted, depth 8, n_estimators 800,
    # XGB_TREES = [600, 800]. Those rows are appended to cv_results.csv.
}
XGB_TREES = [100, 200, 400]
FIELDS = ["model", "strategy", "params", "f1_mean", "f1_std", "fold_f1s", "fit_sec_mean"]


def make_folds(rows):
    """Build the document-grouped, stratified CV folds with features fit on each fold's training part.

    Returns a list of (X_tr, y_tr, X_va, y_va).
    """
    y = encode(rows)
    groups = [r["document_id"] for r in rows]
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = []
    for k, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
        fb = FeatureBuilder()
        X_tr = fb.fit_transform([rows[i] for i in tr])
        X_va = fb.transform([rows[i] for i in va])
        folds.append((X_tr, y[tr], X_va, y[va]))
        print(f"fold {k}: train {X_tr.shape}, val {X_va.shape}", flush=True)
    return folds


def run_linear(name, strategy, params, fold):
    """Fit one model, strategy and parameter setting on one fold; return (validation F1, fit seconds)."""
    X_tr, y_tr, X_va, y_va = fold
    X, y, w = resample(X_tr, y_tr, strategy)
    if name != "xgboost" and strategy == "weighted":
        w = None  # use the model's own class_weight instead of sample weights
        model = make_model(name, params).set_params(class_weight="balanced")
    else:
        model = make_model(name, params)
    t0 = time.time()
    fit(model, X, y, w)
    return tuning_f1(y_va, model.predict(X_va)), time.time() - t0


def write(writer, f, model, strategy, params, f1s, secs):
    """Write one CV result row (mean/std over folds), flush the file and print a summary line."""
    writer.writerow({
        "model": model, "strategy": strategy, "params": params,
        "f1_mean": round(float(np.mean(f1s)), 4), "f1_std": round(float(np.std(f1s)), 4),
        "fold_f1s": " ".join(f"{v:.4f}" for v in f1s),
        "fit_sec_mean": round(float(np.mean(secs)), 1),
    })
    f.flush()
    print(f"{model:8s} {strategy:9s} {str(params):45s} F1 {np.mean(f1s):.4f} ± {np.std(f1s):.4f}",
          flush=True)


def main(models):
    """Run the CV grid for the given models and append the results to cv_results.csv."""
    rows = load_parsed("train")
    folds = make_folds(rows)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "cv_results.csv")
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        for name in models:
            g = GRIDS[name]
            combos = list(itertools.product(g["strategies"], g["params"]))
            if name in ("logreg", "linsvm"):
                jobs = [(s, p, k) for s, p in combos for k in range(N_FOLDS)]
                out = Parallel(n_jobs=8)(delayed(run_linear)(name, s, p, folds[k]) for s, p, k in jobs)
                for s, p in combos:
                    res = [o for (s2, p2, _), o in zip(jobs, out) if s2 == s and p2 == p]
                    write(w, f, name, s, p, [r[0] for r in res], [r[1] for r in res])
            else:
                for s, p in combos:
                    f1s = {t: [] for t in XGB_TREES}
                    secs = []
                    for X_tr, y_tr, X_va, y_va in folds:
                        X, y, sw = resample(X_tr, y_tr, s)
                        model = make_model(name, p)
                        t0 = time.time()
                        fit(model, X, y, sw)
                        secs.append(time.time() - t0)
                        for t in XGB_TREES:
                            pred = model.predict(X_va, iteration_range=(0, t))
                            f1s[t].append(tuning_f1(y_va, pred))
                    for t in XGB_TREES:
                        write(w, f, name, s, {**p, "n_estimators": t}, f1s[t], secs)


if __name__ == "__main__":
    main(sys.argv[1:] or ["logreg", "linsvm", "xgboost"])
