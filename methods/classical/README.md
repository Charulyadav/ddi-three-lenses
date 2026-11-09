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

## Test results (shared `eval/evaluate.py`)

Scored with `python eval/evaluate.py preds/classical_{logreg,linsvm,xgboost}_weighted.csv --out results/classical/eval --plots`. Per-label tables and confusion matrices are in `results/classical/eval/`. The rows are also in `results/master_results.csv`.

| Model | P | R | micro F1 | mechanism | effect | advise | int |
|---|---|---|---|---|---|---|---|
| XGBoost | 0.692 | 0.651 | **0.671** | 0.689 | 0.660 | 0.717 | 0.489 |
| Linear SVM | 0.682 | 0.650 | 0.665 | 0.670 | 0.664 | 0.719 | 0.493 |
| Logistic Regression | 0.653 | 0.644 | 0.648 | 0.658 | 0.633 | 0.726 | 0.468 |

## Day 4: feature ablation and learning curve

`.venv/bin/python methods/classical/day4.py ablation` and `... day4.py lc`. Both keep the Day 3 settings fixed. Nothing is re-tuned and no choice is made from these test scores, so they are analysis, not tuning. Scores come from `eval/evaluate.py`. Prediction files are in `preds/classical_analysis/`, kept out of `preds/` so they don't enter the master table. Tables are in `results/classical/ablation.csv` and `learning_curve.csv`.

### Feature ablation (each group removed in turn, trained on all of train, test micro F1)

| Removed group | Features left | XGBoost | Δ | Linear SVM | Δ | Linear SVM CV (train only) |
|---|---|---|---|---|---|---|
| none (full) | 52,333 | 0.671 | | 0.665 | | 0.645 |
| `sent_tfidf` | 30,160 | 0.636 | **−0.034** | 0.617 | **−0.048** | 0.590 |
| `between_tfidf` | 40,043 | 0.667 | −0.004 | 0.645 | −0.021 | 0.644 |
| `dep_path` | 34,493 | 0.667 | −0.004 | 0.645 | −0.020 | 0.624 |
| `trigger_neg` | 52,317 | 0.680 | +0.009 | 0.667 | +0.002 | 0.641 |
| `dist_count` | 52,319 | 0.693 | +0.023 | 0.664 | −0.002 | 0.650 |

- The whole-sentence TF-IDF is the most important group for both models.
- For Linear SVM, the words between the drugs and the dependency path add about 2 points each. XGBoost relies on them much less.
- The small hand-made groups (`trigger_neg`, `dist_count`) don't help, and for XGBoost removing them raises test F1. Each XGBoost setting is a single run on the test set, so differences of about 1 point may be noise. Because these are test scores, **the final model is not changed based on them**. Any feature-set change would have to be justified with cross-validation on train first.
- Caveat: removing `dep_path` still leaves three path-based features in other groups (path length and the no-path flag in `dist_count`, trigger-on-path in `trigger_neg`), so the ablation slightly understates the value of the dependency path.

### Learning curve (shared subsets in `data/splits/`, mean ± std over 3 seeds, test micro F1)

| Training data | Pairs | XGBoost | Linear SVM |
|---|---|---|---|
| 10% | 2,780 | 0.568 ± 0.023 | 0.552 ± 0.004 |
| 25% | 6,948 | 0.621 ± 0.017 | 0.621 ± 0.020 |
| 50% | 13,897 | 0.660 ± 0.014 | 0.649 ± 0.007 |
| 100% | 27,792 | 0.670 | 0.665 |

The curve rises steeply up to 50% and then flattens: doubling from 50% to 100% adds only 1–1.5 points. More training data alone would not close much of the gap to transformer models, so better features or representations would matter more.
