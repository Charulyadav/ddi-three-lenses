"""Shared helpers for the classical method: labels, models, imbalance handling,
and the CV-only tuning metric."""
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(REPO, "results", "classical")
PREDS = os.path.join(REPO, "preds")

LABELS = ["mechanism", "effect", "advise", "int", "negative"]
POS_IDX = [0, 1, 2, 3]
SEED = 42


def encode(rows):
    """Turn the rows' label strings into integer class indices (positions in LABELS)."""
    return np.array([LABELS.index(r["label"]) for r in rows])


def tuning_f1(y_true, y_pred):
    """Micro F1 over the four positive types (the DDI 2013 measure).

    Used ONLY to pick hyperparameters inside cross-validation on train.
    Every reported test number comes from the shared eval script in eval/.
    """
    return f1_score(y_true, y_pred, labels=POS_IDX, average="micro", zero_division=0)


def resample(X, y, strategy, seed=SEED):
    """Return (X, y, sample_weight) for an imbalance strategy.

    none        : data as is
    weighted    : 'balanced' class weights (inverse class frequency)
    downN       : keep every positive pair, randomly keep N x #positives negatives
    """
    if strategy == "none":
        return X, y, None
    if strategy == "weighted":
        return X, y, compute_sample_weight("balanced", y)
    if strategy.startswith("down"):
        ratio = float(strategy[4:])
        rng = np.random.RandomState(seed)
        pos = np.where(y != LABELS.index("negative"))[0]
        neg = np.where(y == LABELS.index("negative"))[0]
        keep_neg = rng.choice(neg, size=min(len(neg), int(ratio * len(pos))), replace=False)
        idx = np.sort(np.concatenate([pos, keep_neg]))
        return X[idx], y[idx], None
    raise ValueError(strategy)


def make_model(name, params):
    """Create an unfitted classifier ('logreg', 'linsvm' or 'xgboost') with the given hyperparameters."""
    if name == "logreg":
        return LogisticRegression(C=params["C"], max_iter=3000, random_state=SEED)
    if name == "linsvm":
        return LinearSVC(C=params["C"], max_iter=10000, random_state=SEED)
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=params["n_estimators"], max_depth=params["max_depth"],
            learning_rate=params.get("learning_rate", 0.1), colsample_bytree=0.5,
            tree_method="hist", n_jobs=8, random_state=SEED)
    raise ValueError(name)


def fit(model, X, y, w):
    """Fit the model, passing sample weights only when w is given."""
    if w is None:
        return model.fit(X, y)
    return model.fit(X, y, sample_weight=w)
