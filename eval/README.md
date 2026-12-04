# Shared evaluation

Owner: Tejas. Every number in the report comes from `eval/evaluate.py`, so please don't report scores from your own metric code.

The script follows `docs/` (predictions file format): one CSV per run in `preds/`, named `<method>_<run_id>.csv`, with the columns `instance_id, gold, pred, method, run_id`.

## Run it (from the repo root)

```bash
python eval/evaluate.py                                   # score every file in preds/
python eval/evaluate.py preds/llm_zeroshot-gpt.csv        # score one run
python eval/evaluate.py preds/ --out results/eval --plots # also save tables and pictures
```

Gold labels come from the shared test instance file. The script finds it in `data/processed/` on its own; to choose the file yourself, add `--instances data/processed/<file>`. The `gold` column in your predictions file is only compared with it, and any difference is reported as a warning.

It needs `pandas` and `numpy` (and `matplotlib` for `--plots`).

## What it checks

The script stops with an error, and scores nothing, when a predictions file breaks the format:

- a missing column or an empty value
- a label that is not exactly `mechanism`, `effect`, `advise`, `int` or `negative` (the message says how to fix it, for example `'Advice' should be 'advise'`)
- a `method` other than `classical`, `transformer` or `llm`
- a `run_id` with capitals or spaces
- the same `instance_id` twice in one run
- an `instance_id` that is not in the instance file, or a test instance with no prediction

It only warns when the file name isn’t `<method>_<run_id>.csv`, the columns are in a different order, or a file holds more than one run.

For a dry run on a few pairs (for example 50 training pairs), add `--allow-partial --instances <train file>` so missing pairs become warnings instead of errors.

## What it reports

For every `method` + `run_id`:

- **micro precision, recall and F1 over the four interaction types.** Rows where gold and prediction are both `negative` are ignored. A wrong interaction type (gold `effect`, predicted `mechanism`) counts as one false positive and one false negative.
- **precision, recall, F1 and support for each interaction type**
- **macro F1:** the unweighted mean of the four per-type F1 scores, so the rare `int` class counts as much as the others
- **detection precision, recall and F1:** whether an interaction is found at all, ignoring its type (the other official DDI 2013 score). A wrong type still counts as a detected interaction.
- **a 5 × 5 confusion matrix**, rows = gold, columns = prediction

Runs that differ only by a `_seed<N>` ending (`bioclinical-modernbert_seed1`, `_seed2`, `_seed3`) are also reported as mean ± sample standard deviation. Other runs are never averaged together.

## Saved outputs (`--out results/eval`)

- `results_by_run.csv` and `.json`: one row per run, ready for the master results table
- `results_seeds.csv`: mean and std for seeded runs
- `per_label_<method>_<run_id>.csv` and `confusion_<method>_<run_id>.csv` (and `.png` with `--plots`)

## Using the metrics in your own code

```python
from eval.evaluate import micro_f1, micro_scores, per_label_scores, macro_f1, detection_scores, confusion

micro_f1(gold_list, pred_list)            # fast enough for bootstrap resampling
macro_f1(gold_list, pred_list)            # mean of the four per-type F1 scores
detection_scores(gold_list, pred_list)    # dict with tp, fp, fn, precision, recall, f1
```

## Checking the master results table

```bash
python eval/check_master.py                              # every row against preds/
python eval/check_master.py --out results/master_check.csv
```

For every row of `results/master_results.csv`, `check_master.py` rescores the matching file in `preds/` with this script and compares micro P/R/F1 and per-type F1. For `<group>_mean<N>` rows it compares the seed means, the seed count, and the micro F1 std written in the notes. It also recomputes the CIs with `methods/classical/stats.py` (seed 0, 2,000 resamples). CI endpoints move by about 0.002 with another random draw, so differences up to 0.004 count as bootstrap noise. It lists any predictions file without a row and any row without a file, and exits with 1 when something needs attention. Smoke and check runs are skipped, as in `.gitignore`.

## Tests

```bash
python -m unittest discover -s eval -v      # 33 tests, including check_master.py
```

`eval/examples/` holds made-up files in the team format. The ten-row worked example (`llm_worked-example.csv`) must give P = 0.571, R = 0.667, F1 = 0.615.
