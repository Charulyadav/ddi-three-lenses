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
