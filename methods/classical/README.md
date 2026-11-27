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

## Day 5: analysis

`.venv/bin/python methods/classical/day5.py` (features, bootstrap, errors) and `methods/classical/day5_figures.py`. These use the final Day 3 models, with no retraining. Outputs are in `results/classical/day5/`. Metrics come from `eval/evaluate.py`, and the bootstrap code (`stats.py`) reproduces its micro F1 exactly.

### Confidence intervals and significance (2,000 bootstrap resamples)

| Model | Test micro F1 | 95% CI (pairs) | 95% CI (documents) |
|---|---|---|---|
| XGBoost | 0.671 | [0.642, 0.696] | [0.604, 0.728] |
| Linear SVM | 0.665 | [0.639, 0.691] | [0.603, 0.721] |
| Logistic Regression | 0.648 | [0.621, 0.674] | [0.586, 0.704] |

| Comparison | F1 difference | p (pairs) | p (documents) |
|---|---|---|---|
| XGBoost vs Linear SVM | +0.005 | 0.65 | 0.81 |
| XGBoost vs Logistic Regression | +0.022 | 0.05 | 0.33 |
| Linear SVM vs Logistic Regression | +0.017 | **0.005** | **0.012** |

- XGBoost and Linear SVM are **statistically tied**. Linear SVM is reliably better than Logistic Regression. XGBoost vs Logistic Regression is borderline and not significant once documents are resampled.
- Resampling whole documents roughly doubles the interval width, because pairs from the same sentence are correlated. The master table uses the pair-level CI.

### What the models learn (`figures/top_features_logreg.png`, `top_features_*.csv`)

- **mechanism**: pharmacokinetic cues (`decrease`, `%`, `contain`, the mechanism trigger count, a direct-object path)
- **effect**: hedged clinical outcomes (`drug1 may`, `enhances`, `synergism`, `antagonism`, `rhabdomyolysis`, `when drug1`)
- **advise**: modal and recommendation words (`should`, `advisable`, `dose`, the advise trigger count, `certain`)
- **int**: the word *interaction* or *interact* itself, on the dependency path or in the sentence
- XGBoost draws 39% of its total gain from sentence TF-IDF and 31% from the 15 trigger and negation counts. So the hand-made triggers are used heavily, even though removing them does not hurt (Day 4), because the TF-IDF features carry the same words.
- **Dataset quirks the models pick up.** The top mechanism feature (`drug0 <nsubj delay`) comes from one long sentence that yields 11 mechanism pairs. `drug0 :` is a DrugBank formatting pattern ("Drug: ..."). Pair-level training lets one sentence with many drugs dominate a rare feature.

### Error analysis (`error_subsets.csv`, `confusions_xgboost.csv`, `error_examples.md`, `errors_xgboost.csv`)

| Test subset | Pairs | Positive pairs | XGBoost F1 | Linear SVM F1 |
|---|---|---|---|---|
| all | 5,716 | 979 | 0.670 | 0.665 |
| negation in sentence | 1,512 | 137 | 0.560 | 0.520 |
| no negation | 4,204 | 842 | 0.688 | 0.685 |
| ≥ 2 other drugs in sentence | 4,714 | 597 | 0.615 | 0.613 |
| no other drugs | 334 | 178 | 0.797 | 0.795 |
| long sentence (> 57 tokens, top 25%) | 1,366 | 90 | 0.490 | 0.606 |
| drugs far apart (> 10 tokens between) | 2,445 | 394 | 0.581 | 0.551 |
| DrugBank | 5,265 | 884 | 0.695 | 0.683 |
| MedLine | 451 | 95 | 0.432 | 0.492 |

- **Most errors are detection errors, not type errors.** Top XGBoost errors: effect→negative 104, mechanism→negative 86, negative→mechanism 69, negative→effect 64, negative→advise 59. The one big type confusion is **int→effect (38 of 96 `int` pairs)**, since both are often worded as "X interacts with / enhances Y".
- Performance drops sharply with negation, several other drugs, long sentences, distant drugs, and on MedLine abstracts (less formulaic than DrugBank labels).
- **243 of the 979 test interactions are missed or mistyped by all three models**, a hard core for the Day 6 cross-method comparison.
- All 159 test pairs with no dependency path are negative, and none of the models predicts an interaction for them.

### Comparison with published DDI 2013 systems (`published_comparison.csv`)

| System | Approach | micro F1 |
|---|---|---|
| WBI (2013, 2nd) | SVM ensemble | 0.609 |
| FBK-irst (2013 winner) | hybrid kernel SVM | 0.651 |
| Kim et al. 2015 | linear SVM, rich features | 0.670 |
| Liu et al. 2016 | CNN | 0.698 |
| PubMedBERT (Gu et al. 2021, Table 6) | fine-tuned biomedical BERT | 0.824 |
| **This work: Linear SVM / XGBoost** | TF-IDF + dependency path + triggers | **0.665 / 0.671** |

Our classical models beat the 2013 challenge winner and match the best published feature-based system (Kim et al. 2015). They are about 3 points below the first CNN and about 15 points below fine-tuned biomedical transformers. Training takes 7 s (Linear SVM) to 6.4 min (XGBoost) on a CPU. Note that some published systems filter candidate pairs with rules before classifying; we classify every pair.

## Day 6: cross-method comparison (script ready, waiting for teammates' predictions)

`methods/classical/day6_compare.py` runs the whole comparison once the transformer and LLM test predictions are in `preds/`. It was tested on dummy files only, and no results are committed yet.

```
.venv/bin/python methods/classical/day6_compare.py \
    --runs transformer:<run_id or seed group> classical:xgboost_weighted llm:<run_id>
```

- A seed group (e.g. `transformer:bioclinical-modernbert`) expands to all its `_seed<N>` files. Significance is tested for each seed. The pattern and ensemble analyses use the seed with the median test F1, so neither the luckiest nor the unluckiest seed drives them.
- Files are checked with `eval/evaluate.py` (format and coverage) before anything is scored.
- Outputs go to `results/comparison/`:
  - `bootstrap_ci.csv` and `significance.csv`: CIs and paired bootstrap tests between methods, at pair and document level
  - `who_is_right.csv`: which methods get each pair right, overall and per gold label
  - `pairs_by_pattern.csv`: every pair not all methods get right, with each method's prediction
  - `agreement.csv`: raw agreement and Cohen's kappa
  - `subsets_by_method.csv`: F1 per method on the Day 5 subsets
  - `ensemble_majority.*` (optional): majority vote. The tie-break goes to the first run on the command line, fixed in advance so it isn't tuned on test.
- The Day 5 subsets now live in `subsets.py`, shared by Days 5 and 6. Day 5 output is unchanged.
