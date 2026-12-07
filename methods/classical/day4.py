"""Day 4: feature ablation and learning curve for the classical method.

Both experiments keep the tuned settings fixed (results/classical/best_configs.json);
nothing is re-tuned and no choice is made from the test scores, so scoring on the
test set here is analysis, not tuning. Test scores come from the shared
eval/evaluate.py (micro_f1, plus the CLI on the written prediction files).

  ablation  XGBoost (best model): full feature set, then each of the five groups
            removed in turn, trained on all of train, scored on test.
            Linear SVM: the same, scored on test AND with the 5-fold CV from
            train_cv.py (as a train-only check that the ranking holds).
  lc        XGBoost and Linear SVM trained on the shared subsets in data/splits/
            (10/25/50% x 3 seeds) and on 100% of train, scored on test.

Prediction files go to preds/classical_analysis/ (kept out of preds/ so they never
land in the master results table). Summary tables go to results/classical/.

Run from the repo root:
  .venv/bin/python methods/classical/day4.py ablation
  .venv/bin/python methods/classical/day4.py lc
"""
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import LABELS, PREDS, REPO, RESULTS, encode, fit, make_model, resample  # noqa: E402
from features import ALL_GROUPS, FeatureBuilder  # noqa: E402
from preprocess import load_parsed  # noqa: E402

sys.path.insert(0, REPO)
from eval.evaluate import micro_scores  # noqa: E402

OUT_PREDS = os.path.join(PREDS, "classical_analysis")
BEST = json.load(open(os.path.join(RESULTS, "best_configs.json")))


def build_model(name):
    """Return an unfitted model with its tuned settings from best_configs.json, and its imbalance strategy."""
    cfg = BEST[name]
    model = make_model(name, cfg["params"])
    if name != "xgboost" and cfg["strategy"] == "weighted":
        model.set_params(class_weight="balanced")
    return model, cfg["strategy"]


def train_and_predict(name, train_rows, test_rows, groups):
    """Fit the feature groups and the tuned model on train_rows and predict test_rows.

    Returns (predicted labels, training seconds, number of features).
    """
    fb = FeatureBuilder(groups=groups)
    X_tr, X_te = fb.fit_transform(train_rows), fb.transform(test_rows)
    model, strategy = build_model(name)
    X, y, w = resample(X_tr, encode(train_rows), strategy)
    if name != "xgboost" and strategy == "weighted":
        w = None
    t0 = time.time()
    fit(model, X, y, w)
    secs = time.time() - t0
    return [LABELS[p] for p in model.predict(X_te)], secs, X_tr.shape[1]


def write_preds(test_rows, pred, run_id):
    """Write test predictions in the shared format to preds/classical_analysis/classical_<run_id>.csv."""
    os.makedirs(OUT_PREDS, exist_ok=True)
    path = os.path.join(OUT_PREDS, f"classical_{run_id}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance_id", "gold", "pred", "method", "run_id"])
        for r, p in zip(test_rows, pred):
            w.writerow([r["instance_id"], r["label"], p, "classical", run_id])


def score(test_rows, pred):
    """Score predictions against the test gold labels with the shared micro P/R/F1."""
    return micro_scores([r["label"] for r in test_rows], pred)


def cv_ablation_linsvm(train_rows):
    """5-fold CV (same folds as train_cv.py) for Linear SVM with each group removed."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedGroupKFold
    from common import SEED, tuning_f1

    y = encode(train_rows)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(skf.split(np.zeros(len(y)), y, [r["document_id"] for r in train_rows]))

    def one(groups, tr, va):
        """Train Linear SVM with the given feature groups on one CV fold and return its validation F1."""
        fb = FeatureBuilder(groups=groups)
        X_tr = fb.fit_transform([train_rows[i] for i in tr])
        X_va = fb.transform([train_rows[i] for i in va])
        model, _ = build_model("linsvm")
        model.fit(X_tr, y[tr])
        return tuning_f1(y[va], model.predict(X_va))

    settings = [("full", ALL_GROUPS)] + [(f"no-{g}", [x for x in ALL_GROUPS if x != g]) for g in ALL_GROUPS]
    jobs = [(name, groups, tr, va) for name, groups in settings for tr, va in splits]
    out = Parallel(n_jobs=8)(delayed(one)(g, tr, va) for _, g, tr, va in jobs)
    res = {}
    for (name, *_), f1 in zip(jobs, out):
        res.setdefault(name, []).append(f1)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in res.items()}


def ablation():
    """Run the feature-group ablation for Linear SVM and XGBoost (test, plus CV for Linear SVM); write ablation.csv."""
    train, test = load_parsed("train"), load_parsed("test")
    cv = cv_ablation_linsvm(train)
    print("Linear SVM CV ablation done", flush=True)
    rows = []
    for name in ["linsvm", "xgboost"]:
        settings = [("full", ALL_GROUPS)] + [(f"no-{g}", [x for x in ALL_GROUPS if x != g]) for g in ALL_GROUPS]
        full_f1 = None
        for setting, groups in settings:
            pred, secs, n_feat = train_and_predict(name, train, test, groups)
            run_id = f"{name}_ablation_{setting.replace('_', '-')}"
            write_preds(test, pred, run_id)
            s = score(test, pred)
            full_f1 = s["f1"] if setting == "full" else full_f1
            row = {"model": name, "setting": setting, "n_features": n_feat,
                   "test_p": round(s["precision"], 4), "test_r": round(s["recall"], 4),
                   "test_f1": round(s["f1"], 4), "test_delta_f1": round(s["f1"] - full_f1, 4),
                   "cv_f1_mean": "", "cv_f1_std": "", "train_sec": round(secs, 1), "run_id": run_id}
            if name == "linsvm":
                row["cv_f1_mean"], row["cv_f1_std"] = (round(x, 4) for x in cv[setting])
            rows.append(row)
            print(f"{name:8s} {setting:18s} test F1 {s['f1']:.4f} ({row['test_delta_f1']:+.4f})"
                  f"{'  CV ' + str(row['cv_f1_mean']) if row['cv_f1_mean'] != '' else ''}", flush=True)
    path = os.path.join(RESULTS, "ablation.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


def learning_curve():
    """Train Linear SVM and XGBoost on each training subset and on all of train, score on test; write learning_curve.csv."""
    train, test = load_parsed("train"), load_parsed("test")
    by_id = {r["instance_id"]: r for r in train}
    splits = os.path.join(REPO, "data", "splits")
    rows = []
    for name in ["linsvm", "xgboost"]:
        runs = [(pct, seed) for pct in [10, 25, 50] for seed in [1, 2, 3]] + [(100, None)]
        for pct, seed in runs:
            if pct == 100:
                subset = train
            else:
                ids = open(os.path.join(splits, f"lc_{pct}_seed{seed}.txt")).read().split()
                subset = [by_id[i] for i in ids]
            pred, secs, _ = train_and_predict(name, subset, test, ALL_GROUPS)
            run_id = f"{name}_lc{pct}" + (f"_seed{seed}" if seed else "")
            write_preds(test, pred, run_id)
            s = score(test, pred)
            rows.append({"model": name, "pct": pct, "seed": seed or "", "n_train": len(subset),
                         "test_p": round(s["precision"], 4), "test_r": round(s["recall"], 4),
                         "test_f1": round(s["f1"], 4), "train_sec": round(secs, 1), "run_id": run_id})
            print(f"{name:8s} {pct:3d}% seed {seed or '-'}  n={len(subset):5d}  test F1 {s['f1']:.4f}", flush=True)
    path = os.path.join(RESULTS, "learning_curve.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    for split in ("train", "test"):
        if not os.path.exists(os.path.join(HERE, "cache", f"{split}_parsed.jsonl")):
            sys.exit(f"Missing methods/classical/cache/{split}_parsed.jsonl: run  python methods/classical/preprocess.py  first.")
    {"ablation": ablation, "lc": learning_curve}[sys.argv[1]]()
