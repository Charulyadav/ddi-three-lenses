"""Day 3: train each classifier with its best CV setting on the FULL training set and
write test predictions to preds/ in the shared format.

For each model (logreg, linsvm, xgboost) the setting (imbalance strategy + params)
with the highest mean CV F1 in results/classical/cv_results.csv is used. No test
labels are looked at here; scores come from the shared eval script in eval/.

Outputs:
  preds/classical_<model>_<strategy>.csv
  results/classical/best_configs.json   chosen setting + CV F1 per model
  results/classical/timing.json         training / prediction time per model
  results/classical/models/             fitted model + feature builder (kept in git:
                                        demo.py loads them for live inference)

Run from the repo root:  .venv/bin/python methods/classical/final_train.py
"""
import ast
import csv
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LABELS, PREDS, RESULTS, encode, fit, make_model, resample  # noqa: E402
from features import FeatureBuilder  # noqa: E402
from preprocess import load_parsed  # noqa: E402

MODELS = ["logreg", "linsvm", "xgboost"]


def best_configs():
    """For each model, pick the strategy and parameters with the highest mean CV F1 in cv_results.csv."""
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "cv_results.csv"))))
    best = {}
    for r in rows:
        r["f1_mean"] = float(r["f1_mean"])
        if r["model"] not in best or r["f1_mean"] > best[r["model"]]["f1_mean"]:
            best[r["model"]] = r
    return {m: {"strategy": b["strategy"], "params": ast.literal_eval(b["params"]),
                "cv_f1_mean": b["f1_mean"], "cv_f1_std": float(b["f1_std"])}
            for m, b in best.items()}


def main(models):
    """Train the given models with their best CV settings on all of train and write test predictions,
    model pickles, best_configs.json and timing.json.
    """
    train, test = load_parsed("train"), load_parsed("test")
    y_tr = encode(train)
    cfgs = best_configs()

    t0 = time.time()
    fb = FeatureBuilder()
    X_tr = fb.fit_transform(train)
    X_te = fb.transform(test)
    feat_sec = time.time() - t0

    os.makedirs(os.path.join(RESULTS, "models"), exist_ok=True)
    tpath = os.path.join(RESULTS, "timing.json")
    timing = json.load(open(tpath)) if os.path.exists(tpath) else {}
    for name in models:
        cfg = cfgs[name]
        X, y, w = resample(X_tr, y_tr, cfg["strategy"])
        model = make_model(name, cfg["params"])
        if name != "xgboost" and cfg["strategy"] == "weighted":
            model.set_params(class_weight="balanced")
            w = None
        t0 = time.time()
        fit(model, X, y, w)
        train_sec = time.time() - t0
        t0 = time.time()
        pred = model.predict(X_te)
        pred_sec = time.time() - t0

        run_id = f"{name}_{cfg['strategy']}"
        path = os.path.join(PREDS, f"classical_{run_id}.csv")
        with open(path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["instance_id", "gold", "pred", "method", "run_id"])
            for r, p in zip(test, pred):
                wr.writerow([r["instance_id"], r["label"], LABELS[p], "classical", run_id])
        with open(os.path.join(RESULTS, "models", f"{run_id}.pkl"), "wb") as f:
            pickle.dump({"model": model, "features": fb, "config": cfg}, f)

        timing[name] = {"run_id": run_id, "feature_extraction_sec": round(feat_sec, 1),
                        "train_sec": round(train_sec, 1), "predict_sec": round(pred_sec, 2),
                        "n_train_rows": int(X.shape[0]), "n_features": int(X.shape[1])}
        print(f"{name}: {cfg['strategy']} {cfg['params']} (CV F1 {cfg['cv_f1_mean']:.4f}) "
              f"train {train_sec:.0f}s, predict {pred_sec:.2f}s -> {path}", flush=True)

    json.dump(cfgs, open(os.path.join(RESULTS, "best_configs.json"), "w"), indent=2)
    json.dump(timing, open(tpath, "w"), indent=2)


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
