# Day 4 (Tejas): few-shot prompting

**Result:** the few-shot run predicted all 5,716 test pairs; 97.2% of answers were valid JSON with an allowed label, and inference took 0.11 s per pair on an NVIDIA L4. The comparison with zero-shot is Day 5 (`day5_summary.md`).

## What was run

- **Model:** Qwen/Qwen2.5-1.5B-Instruct, the same model as zero-shot and fine-tuning; prompt version v2 (full prompt with the five label definitions); greedy decoding, at most 12 new tokens.
- **Examples:** one labelled training example per label (5 in total), drawn from the training file only (seed 13, sentences of at most 220 characters preferred), shown in a shuffled order. Test pairs are never used as examples.
- **Answer format:** JSON `{"label": "<label>"}`, checked with the Pydantic schema in `methods/llm/parsing.py`; an invalid answer is written as `negative` and counted.
- **Command:**

```bash
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id fewshot-qwen1.5b \
    --epochs 0 --few-shot 1 --eval-batch-size 16 --checkpoint-dir <a folder on Google Drive>
```

## The five examples (prompt order)

| # | Label | Drug 1 | Drug 2 | Sentence |
| --- | --- | --- | --- | --- |
| 1 | int | miconazole | hypoglycemic agents | A potential interaction between oral miconazole and oral hypoglycemic agents leading to severe hypoglycemia has been reported. |
| 2 | advise | ATROVENT | anticholinergic | Caution is therefore advised in the coadministration of ATROVENT Inhalation Aerosol with other anticholinergic-containing drugs. |
| 3 | mechanism | carbamazepine | SUPRAX | Carbamazepine: Elevated carbamazepine levels have been reported in postmarketing experience when SUPRAX is administered concomitantly. |
| 4 | negative | aminoglutethimide | nevirapine | Example inducers include aminoglutethimide, carbamazepine, nafcillin, nevirapine, phenobarbital, phenytoin, and rifamycins. |
| 5 | effect | TORADOL | antiepileptic drugs | Antiepileptic Drugs: Sporadic cases of seizures have been reported during concomitant use of TORADOL and antiepileptic drugs (phenytoin, carbamazepine). |

## Output validation (`check_outputs.py`): PASS

- **Prediction file:** 5,716 rows for 5,716 test pairs; no duplicates, no missing or extra IDs, only allowed labels, gold labels match the instance file.
- **JSON validity:** every raw answer in the log was parsed again with the Pydantic schema: 5,554 of 5,716 valid (97.2%). All 162 invalid answers are the same near-miss, `{"label": "advice"}` instead of `advise`; they are scored as `negative`, as the team rules say.
- **Consistency:** the logged validity flags, the logged labels and the prediction file all agree with the re-parsed answers.

## Inference time

625.8 s for 5,716 pairs = 0.110 s per pair on an NVIDIA L4 (batches of 16). Zero-shot ran on a Tesla T4, so the two times are not directly comparable.

## What the model predicted

| Label | Gold count | Few-shot predictions |
| --- | --- | --- |
| mechanism | 302 | 4,700 |
| effect | 360 | 66 |
| advise | 221 | 19 |
| int | 96 | 764 |
| negative | 4,737 | 167 |

The model labels 4,700 of the 5,716 pairs (82%) as `mechanism`. Scored with the shared eval script: micro precision 0.059, recall 0.337, F1 0.101 (95% CI 0.091 to 0.112).

## Files

- `preds/llm_fewshot-qwen1.5b.csv`: predictions in the team format
- `results/llm_logs/fewshot-qwen1.5b.jsonl`, `.config.json`, `.train.json`: raw answer per pair, settings and examples, timing
- `results/llm_analysis/check_fewshot-qwen1.5b.json`: the validation report (also run for zero-shot and fine-tuned)
- `results/llm_analysis/day4_fewshot_examples.csv`: the five examples with their sentences
