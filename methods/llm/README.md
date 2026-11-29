# LLM method: prompting and fine-tuning with structured output

Owner: Tejas. An instruction-following LLM labels each drug pair and must answer with JSON holding one allowed label, checked with Pydantic. The method has two parts:

1. **Prompting, no training:** zero-shot (label definitions only) and few-shot (plus one training example per label).
2. **LoRA fine-tuning:** the same model is trained on the training pairs to give the same JSON answer. Only small adapter weights are trained; the base model stays frozen.

All three runs use **one open model** (default `Qwen/Qwen2.5-1.5B-Instruct`, which fits a free Colab T4), so the comparison isolates the effect of fine-tuning. An API model (Gemini) can be added as a larger prompting reference with `run_llm.py`.

## Files

| File | What it does |
|---|---|
| `prompting.py` | label definitions, `<DRUG1>`/`<DRUG2>` marking, prompts, few-shot selection |
| `parsing.py` | the Pydantic schema and the parser for the model's answer |
| `data.py` | reads the shared instance files in `data/processed/` |
| `finetune.py` | LoRA fine-tuning, and batched zero-/few-shot evaluation of open models (GPU) |
| `ft_core.py` | the torch-free parts of fine-tuning: splits, negative sampling, prompt formatting, loss masking |
| `colab_llm.ipynb` | runs the three open-model experiments on Google Colab |
| `kaggle_llm.ipynb` | the same runs as a Kaggle background job (Save & Run All) |
| `run_llm.py`, `backends.py` | prompting through an API (`gemini`, `openai`) or the offline `dummy` check |
| `summarize_logs.py` | validity rate and time per pair for every run |
| `check_outputs.py` | Day 3-4 checks: the prediction file, every raw answer re-validated with the Pydantic schema, validity and inference time |
| `analyze_llm.py` | Day 5 analysis: zero-shot vs few-shot vs fine-tuned (CIs, paired tests, per-label, confusion, validity, sources) into `results/llm_analysis/` |
| `day6_errors.py` | Day 6 cross-method error analysis: kinds of errors (missed, false alarm, wrong type), false alarms on repeated drug mentions, errors by sentence length and drug count, into `results/comparison/errors/`. Adds to Pavani's `methods/classical/day6_compare.py`, same runs |
| `test_llm.py`, `test_ft_core.py`, `test_analyze_llm.py`, `test_check_outputs.py`, `test_day6_errors.py` | tests: `python -m unittest discover -s methods/llm -v` |

## Running the open-model experiments (GPU)

The easiest way is `colab_llm.ipynb` on a Colab T4. The commands, from the repo root:

```bash
pip install -r methods/llm/requirements.txt

# smoke test (minutes): writes to results/llm_dryrun/, never to preds/
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id smoke-ft \
    --epochs 1 --max-train 300 --val-limit 100 --test-limit 100

# the three runs reported in results/master_results.csv (exact commands)
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id zeroshot-qwen1.5b --epochs 0
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id fewshot-qwen1.5b \
    --epochs 0 --few-shot 1 --eval-batch-size 16 --checkpoint-dir <a folder on Google Drive>
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id ft-qwen1.5b_seed1 \
    --prompt short --epochs 1 --batch-size 4 --grad-accum 4 --val-limit 500 --neg-ratio 1 --seed 1

# score and summarise
python eval/evaluate.py preds/llm_zeroshot-qwen1.5b.csv preds/llm_fewshot-qwen1.5b.csv preds/llm_ft-qwen1.5b_seed1.csv
python methods/llm/summarize_logs.py --save
python methods/llm/check_outputs.py zeroshot-qwen1.5b fewshot-qwen1.5b ft-qwen1.5b_seed1   # writes results/llm_analysis/check_*.json
python methods/llm/analyze_llm.py          # Day 5 comparison, written to results/llm_analysis/ (day5_summary.md)
python methods/llm/day6_errors.py --plots  # Day 6 error kinds across the three methods, written to results/comparison/errors/
```

On a Colab T4, prefix the commands with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and run `pip uninstall -y torchao` first (Colab's preinstalled version is too old for current `peft`).

### Reported runs (test set, 5,716 pairs; shared eval script)

| Run | Micro P | Micro R | Micro F1 (95% CI) | Valid answers | Time | GPU |
|---|---|---|---|---|---|---|
| zero-shot | 0.083 | 0.406 | 0.138 (0.126–0.151) | 97.4% | 0.71 s per pair | T4 |
| few-shot (1 per label) | 0.059 | 0.337 | 0.101 (0.091–0.112) | 97.2% | 0.11 s per pair | L4 |
| LoRA fine-tuned | 0.662 | 0.847 | 0.743 (0.720–0.765) | 100% | 123 min training, 0.30 s per pair | T4 |

Confidence intervals: paired instance-level bootstrap, 2,000 resamples, seed 0 (`methods/classical/stats.py`). Times are not comparable across GPUs. Every invalid answer in the two prompting runs was `"advice"` instead of `"advise"`; invalid answers count as `negative`.

Useful options: `--checkpoint-dir DIR` saves evaluation answers as they are made, so rerunning the same command after a disconnect continues where it stopped; `--no-test` for tuning runs (train and validation only), `--prompt short` for about 3 times faster training, `--train-ids data/splits/lc_25_seed1.txt` for a learning-curve point, `--load-4bit --grad-ckpt` to fine-tune a 7-8B model on a T4 (needs `bitsandbytes`).

## How fine-tuning is set up

- **Data:** the training file minus the shared validation documents (`data/splits/val_docs.txt`): 25,478 training pairs and 2,314 validation pairs. The test set is used once, for the final predictions.
- **Imbalance:** each epoch uses every interaction pair plus `--neg-ratio` negatives per interaction (default 2; the reported run used 1, i.e. 7,224 examples), freshly drawn each epoch, instead of the 6:1 ratio in the data. With 1:1 training against roughly 5:1 at test time, the model over-predicts interactions (recall 0.85, precision 0.66).
- **Input and answer:** by default the same prompt as zero-shot (`--prompt full`); the reported run used `--prompt short` (a one-line instruction instead of the label definitions, about 3 times faster to train; the model learns the labels from the examples). The answer is `{"label": "<label>"}` and the loss is computed on the answer only.
- **LoRA:** rank 16, alpha 32, dropout 0.05 on all linear layers; learning rate 2e-4 with warm-up and linear decay; effective batch 16; fp16 on a T4.
- **Model selection:** validation micro F1 after every epoch (computed with the shared eval script's functions); the best epoch is kept, with early stopping. The reported run trained 1 epoch (free-GPU time limits) and was checked on 500 random validation pairs (F1 0.763).
- **Validity:** fine-tuned answers go through the same Pydantic check; invalid answers are written as `negative` and counted.

## What each run writes

- `preds/llm_<run_id>.csv`: full test runs, in the team predictions format (`method` = `llm`)
- `results/llm_dryrun/llm_<run_id>.csv`: smoke and dry runs, never in `preds/`
- `results/llm_logs/<run_id>.jsonl`: one line per test pair with the raw answer, `valid` and the error
- `results/llm_logs/<run_id>.config.json`: model, prompt, hyperparameters and few-shot examples
- `results/llm_logs/<run_id>.train.json`: validation history, training and inference time, parameter counts, GPU
- `outputs/llm_lora/<run_id>/`: the best LoRA adapter (git-ignored; keep a copy in Google Drive)

## Prompting through an API (optional)

```bash
export GEMINI_API_KEY=...
python methods/llm/run_llm.py --backend gemini --model <model-name> --run-id dryrun-gemini --split train --limit 20
python methods/llm/run_llm.py --backend gemini --model <model-name> --run-id zeroshot-gemini
python methods/llm/run_llm.py --backend gemini --model <model-name> --run-id fewshot-gemini --few-shot 1
```

Runs resume where they stopped; `--sleep 4` slows down for free-tier limits. The `dummy` backend is only a pipeline check and never writes to `preds/`.

## Rules this follows

- Few-shot examples and fine-tuning data come from the training file only; validation comes from the shared split.
- Greedy decoding (temperature 0), so the same input gives the same answer.
- Prompt changes bump `PROMPT_VERSION` in `prompting.py`, so every log shows which prompt produced it.
- API keys and model weights are never committed.
