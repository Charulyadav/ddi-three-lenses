# Classical ML method (Pavani)

Feature-based classical ML: Logistic Regression, Linear SVM, XGBoost.

Setup (Python 3.12):

```
python -m venv .venv && .venv/bin/pip install -r methods/classical/requirements.txt
```

Run from the repo root:

1. `python3 data/build_instances.py`: builds the shared instance files in `data/processed/` (already committed)
2. `.venv/bin/python methods/classical/preprocess.py`: scispaCy parse, cached to `methods/classical/cache/` (about 3 min)
3. `.venv/bin/python methods/classical/smoke_test.py`: pipeline check that writes `preds/classical_smoke_logreg.csv`

Feature groups (`features.py`): `sent_tfidf`, `between_tfidf`, `dep_path`, `trigger_neg`, `dist_count`.

## Day 3: training

4. `.venv/bin/python methods/classical/train_cv.py`: 5-fold cross-validation on **train only** (grouped by document) for Logistic Regression, Linear SVM and XGBoost, comparing no handling / class weighting / downsampling negatives (1:1, 2:1). Results go to `results/classical/cv_results.csv`.
5. `.venv/bin/python methods/classical/final_train.py`: retrains each model's best CV setting on the full training set and writes `preds/classical_<model>_<strategy>.csv`, `results/classical/best_configs.json` and `results/classical/timing.json`.

CV F1 is used only to pick settings. All reported test numbers come from the shared script in `eval/`.

| Model | Best setting (CV) | CV micro F1 | Train time |
|---|---|---|---|
| Logistic Regression | class weighting, C=30 | 0.636 ± 0.022 | 16 s |
| Linear SVM | class weighting, C=0.3 | 0.645 ± 0.024 | 7 s |
| XGBoost | class weighting, depth 8, 800 trees | 0.663 ± 0.026 | 384 s |

Class weighting beat downsampling for all three models (downsampling 2:1 came second, 1:1 last).
