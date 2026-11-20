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
| `run_llm.py`, `backends.py` | prompting through an API (`gemini`, `openai`) or the offline `dummy` check |
| `summarize_logs.py` | validity rate and time per pair for every run |
| `test_llm.py`, `test_ft_core.py` | tests: `python -m unittest discover -s methods/llm -v` |

## Running the open-model experiments (GPU)

The easiest way is `colab_llm.ipynb` on a Colab T4. The commands, from the repo root:

```bash
pip install -r methods/llm/requirements.txt

# smoke test (minutes): writes to results/llm_dryrun/, never to preds/
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id smoke-ft \
    --epochs 1 --max-train 300 --val-limit 100 --test-limit 100

# baselines on the same model, no training
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id zeroshot-qwen1.5b --epochs 0
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id fewshot-qwen1.5b --epochs 0 --few-shot 1

# fine-tuned run
python methods/llm/finetune.py --model Qwen/Qwen2.5-1.5B-Instruct --run-id ft-qwen1.5b_seed1 --epochs 2 --seed 1

# score and summarise
python eval/evaluate.py preds/llm_zeroshot-qwen1.5b.csv preds/llm_fewshot-qwen1.5b.csv preds/llm_ft-qwen1.5b_seed1.csv
python methods/llm/summarize_logs.py --save
```

Useful options: `--no-test` for tuning runs (train and validation only), `--prompt short` for about 3 times faster training, `--train-ids data/splits/lc_25_seed1.txt` for a learning-curve point, `--load-4bit --grad-ckpt` to fine-tune a 7-8B model on a T4 (needs `bitsandbytes`).

## How fine-tuning is set up

- **Data:** the training file minus the shared validation documents (`data/splits/val_docs.txt`): 25,478 training pairs and 2,314 validation pairs. The test set is used once, for the final predictions.
- **Imbalance:** each epoch uses every interaction pair plus 2 negatives per interaction (`--neg-ratio`), freshly drawn each epoch, instead of the 6:1 ratio in the data.
- **Input and answer:** the same prompt as zero-shot (`--prompt full`) and the answer `{"label": "<label>"}`. The loss is computed on the answer only.
- **LoRA:** rank 16, alpha 32, dropout 0.05 on all linear layers; learning rate 2e-4 with warm-up and linear decay; effective batch 16; fp16 on a T4.
- **Model selection:** validation micro F1 after every epoch (computed with the shared eval script's functions); the best epoch is kept, with early stopping.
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
