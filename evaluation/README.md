# Shared evaluation

Owner: Tejas. Every number in the report comes from `evaluate.py`, so please don't report scores from your own metric code.

## Run it

```bash
# one file, a few files, or a whole folder
python evaluation/evaluate.py predictions/my_run.csv
python evaluation/evaluate.py predictions/

# also save CSV/JSON results and confusion-matrix pictures
python evaluation/evaluate.py predictions/ --out results/ --plots

# check that a run covers every test pair exactly once, with the right gold labels
python evaluation/evaluate.py predictions/ --instances data/test_instances.jsonl --label-col label
```

It needs only `pandas` and `numpy` (`matplotlib` for `--plots`).

## Predictions file format

One row per drug pair, as a CSV (TSV and JSONL also work):

| column | meaning |
|---|---|
| `instance_id` | the pair's ID from the shared instance files |
| `gold` | the true label |
| `pred` | your predicted label |
| `method` | e.g. `classical_lr`, `biobert`, `llm_zero_shot` |
| `run_id` | e.g. the seed, `1` if there is only one run |

Labels: `mechanism`, `effect`, `advise`, `int`, `negative`. Capitals and the spelling `advice` are accepted and converted. Any other label stops the script with an error, so mistakes can’t slip into the results.

Two optional columns are summarised when present; any other extra columns are ignored:

- `valid`: 1/0, whether the raw model output was usable (for the LLM runs)
- `seconds`: inference time for that pair

## What is counted

- **Micro precision, recall and F1 over the four interaction types.** Rows where gold and prediction are both `negative` are ignored. A wrong interaction type (gold `effect`, predicted `mechanism`) counts as one false positive and one false negative.
- **Precision, recall, F1 and support for each interaction type.**
- **A 5 × 5 confusion matrix**, rows = gold, columns = prediction.
- **Mean ± sample standard deviation across runs** when a method has two or more `run_id`s (for example 3 seeds).

Scores are computed separately for every `method` + `run_id` pair, so several runs can live in one file.

## Saved outputs (`--out results/`)

- `results_by_run.csv` and `.json`: one row per method and run, ready for the master results table
- `results_summary.csv`: mean and std for methods with several runs
- `per_label_<method>_run<id>.csv` and `confusion_<method>_run<id>.csv` (and `.png` with `--plots`)

## Using the metrics in your own code

```python
from evaluation.evaluate import micro_scores, micro_f1, per_label_scores, confusion

micro_f1(gold_list, pred_list)          # fast enough for bootstrap resampling
```

## Tests

```bash
python -m unittest discover -s evaluation -v
```

The examples in `evaluation/examples/` include the ten-row worked example, which must give P = 0.571, R = 0.667, F1 = 0.615.
