# Fine-tuned transformers: analysis (Days 4-6)

Owner: Charul. The two questions for this arm (team plan, Day 6): **architecture vs domain pretraining**, and **generalization vs drug-name memorization**.

All runs: entity markers unless noted, the Day 3 settings picked on BioClinical ModernBERT (lr 5e-5, batch 16, balanced class weights, max_len 512, up to 5 epochs, early stopping on validation micro F1 with patience 2, validation split `data/splits/val_docs.txt`), Kaggle Tesla T4 with fp16. Test scores come from `eval/evaluate.py`; paired tests use `methods/classical/stats.py` (2,000 resamples, same seed vs same seed). The tables here are written by `python methods/transformer/analyze_transformer.py`; the figures are in `results/figures/`.

## 1. Architecture or domain? (`two_by_two.csv`, `epochs_check.csv`, fig 2)

Test micro F1, mean ± std over seeds:

| | General-domain pretraining | Biomedical pretraining |
|---|---|---|
| BERT | BERT-base 0.779 ± 0.013 (3) | BioBERT 0.776 ± 0.017 (3) |
| ModernBERT | ModernBERT-base 0.637 ± 0.027 (3); with 10 epochs 0.709 ± 0.022 (3) | BioClinical ModernBERT **0.782 ± 0.044** (5) |

- **Domain pretraining matters for ModernBERT, not for BERT.** BioClinical ModernBERT beats ModernBERT-base by +0.145 at the same settings, significant in all 3 seed pairs (+0.164 / +0.168 / +0.061). BioBERT vs BERT: −0.003 on average, and the per-seed sign flips (+0.020, −0.032, +0.001).
- **The newer architecture alone does not help.** BioClinical ModernBERT and BERT-base are tied: per-seed differences are +0.044, −0.020, −0.058, each significant but in different directions, so seed noise is bigger than the gap.
- **Epoch-budget check.** ModernBERT-base was still improving at epoch 5 (best epochs 5, 5, 4), so it was rerun with up to 10 epochs. It gains +0.072 (best epochs 5, 9, 9) but stays below the other three: BERT minus it +0.077 / +0.100 / +0.035, BioBERT +0.097 / +0.068 / +0.035, all p ≤ 0.001. With 10 epochs, the domain gain for ModernBERT is +0.073.
- **Caveat.** Settings were tuned on BioClinical ModernBERT only and reused for the others (the plan). ModernBERT-base may prefer other settings, but even twice the epochs left it clearly behind.
- **Seed variance is large.** The main model's 5 seeds range from 0.711 to 0.818. Seed 3 lagged from epoch 1 on validation too, so it is not a test-set fluke. Report seed means, not single runs.
- `int` is the weakest class for every model (F1 0.48 to 0.52; mean 0.509 for the main model), mostly confused with `effect`.

## 2. Generalization or memorization?

Three checks, each pointing the same way: the models read the sentence, not the drug names.

**a. Name swap** (`name_swap.csv`, fig 6). Both target drugs are renamed to random training drugs of the same entity type, with every mention in the sentence renamed (`data/analysis/name_swap_test.jsonl`, 5,687 of 5,716 test pairs; built by `make_name_swap.py`). The labels stay the same.

| Model (seeds) | Predictions that change: all pairs | Gold interactions | F1 original → swapped |
|---|---|---|---|
| BERT-base (3) | 2.1% | 6.5% | 0.780 → 0.788 |
| BioBERT (3) | 2.0% | 5.5% | 0.776 → 0.776 |
| ModernBERT-base (3, 5 epochs) | 4.9% | 14.2% | 0.638 → 0.648 |
| BioClinical ModernBERT (seeds 4, 5) | 1.5% | 5.2% | 0.804 → 0.803 |

F1 does not drop for any model. Flips are more common when not both drugs were seen in training (main model 2.0% vs 1.2%), so the names matter a little for familiar drugs but do not drive the predictions.

**b. Markers vs placeholders** (`markers_vs_placeholders.csv`). With placeholders (DRUG1/DRUG2/DRUG0) the model never sees any drug name.

| Input | Seeds | Test micro F1 | int F1 |
|---|---|---|---|
| Entity markers | 5 | 0.782 ± 0.044 | 0.509 |
| Placeholders | 3 | 0.749 ± 0.033 | 0.507 |

Markers are better by 0.033, significant in 2 of 3 seed pairs (+0.038, +0.022, −0.004). If the markers' advantage came from memorizing names, it should be biggest on drugs seen in training. It is not: markers minus placeholders is +0.026 on "one drug seen", +0.039 on "both seen" and +0.046 on "neither seen", and −0.018 on "exact pair is a train interaction" (`coverage_buckets.csv`, seed means). Seeing the real names helps a little everywhere, including on unseen drugs.

**c. Drug coverage** (`results/comparison/coverage/`, fig 5). No method scores best on test pairs whose exact pair is a training interaction; all score lowest there. On interactions whose label changed since training, the transformer follows the sentence as often as the placeholder control does (details in that README).

## 3. Learning curve (`learning_curve.csv`, fig 3)

Main model on Pavani's shared subsets (pairs in validation docs dropped), mean ± std over the 3 subset seeds:

| Training data | Pairs used | Same steps at every size | Fixed 5 epochs | XGBoost | Linear SVM |
|---|---|---|---|---|---|
| 10% | about 2,550 | 0.459 ± 0.096 | 0.236 ± 0.100 | 0.568 | 0.552 |
| 25% | about 6,380 | 0.600 ± 0.068 | 0.451 ± 0.132 | 0.621 | 0.621 |
| 50% | about 12,760 | 0.696 ± 0.061 | 0.653 ± 0.076 | 0.660 | 0.649 |
| 100% | 25,478 | 0.782 ± 0.044 | 0.782 ± 0.044 | 0.671 | 0.665 |

- The classical models use every pair in a subset (2,780 / 6,948 / 13,897 / 27,792), because they train on the full training set. The transformer drops the pairs in validation docs (about 8%). Both follow the shared subsets; the x-axis in fig 3 is the share of the training set.
- "Same steps" gives each subset up to as many optimizer steps as 5 full-data epochs (50 / 20 / 10 epochs, `data.matched_step_epochs`), with the same early stopping. Early stopping fired well before that budget (best epoch means 12.7 / 7 / 6). With a fixed 5 epochs, the small subsets were undertrained: every run peaked at its last epoch.
- **The classical models win with little data (10%), the two are about level at 25%, and the transformer pulls ahead from 50%.** XGBoost gains only 0.10 F1 from 10% to 100%; the transformer gains 0.32.
- The transformer's spread across subsets is large at small sizes (± 0.10 at 10%).
