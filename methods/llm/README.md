# LLM method: prompted LLMs with structured output

Owner: Tejas. An instruction-following LLM labels each drug pair without any fine-tuning. Zero-shot (no examples) is compared with few-shot (a few labelled training examples). Every answer must be JSON with one allowed label, checked with Pydantic.

## Files

| File | What it does |
|---|---|
| `prompting.py` | label definitions, `<DRUG1>`/`<DRUG2>` marking, prompt building, few-shot selection |
| `parsing.py` | the Pydantic schema and the parser for the model's raw answer |
| `backends.py` | how the model is called: `dummy` (offline test), `gemini`, `openai`, `hf` (local model) |
| `data.py` | reads the shared instance files in `data/processed/` |
| `run_llm.py` | runs a whole experiment and writes the predictions file and the log |
| `summarize_logs.py` | validity rate and time per pair for every run |
| `test_llm.py` | tests (`python -m unittest discover -s methods/llm -v`) |

## Setup

```bash
python -m pip install "pydantic>=2"
# only for the hf backend: python -m pip install transformers torch
```

## Steps (from the repo root)

```bash
# 1. check the drug marking on real pairs and read the full prompt (no model calls)
python methods/llm/run_llm.py --preview 3
python methods/llm/run_llm.py --preview 1 --few-shot 1

# 2. dry run on 50 training pairs with the offline dummy backend, then score it
python methods/llm/run_llm.py --backend dummy --run-id dryrun-dummy --split train --limit 50
#    (the script prints the exact eval command to score this file)

# 3. real runs on all test pairs
export GEMINI_API_KEY=...            # or OPENAI_API_KEY for --backend openai
python methods/llm/run_llm.py --backend gemini --model <model-name> --run-id zeroshot-gemini
python methods/llm/run_llm.py --backend gemini --model <model-name> --run-id fewshot-gemini --few-shot 1

# 4. score and summarise
python eval/evaluate.py preds/llm_zeroshot-gemini.csv preds/llm_fewshot-gemini.csv
python methods/llm/summarize_logs.py --save
```

Test a real backend on a small dry run first (`--split train --limit 20`) before spending calls on the test set.

## What each run writes

- `preds/llm_<run_id>.csv`: full test runs, in the team predictions format (`method` = `llm`)
- `results/llm_dryrun/llm_<run_id>.csv`: dry runs (`--limit`, `--split train` or the dummy backend), never in `preds/`
- `results/llm_logs/<run_id>.jsonl`: one line per pair with the raw answer, `valid`, the error and `seconds`
- `results/llm_logs/<run_id>.config.json`: backend, model, prompt version and the exact few-shot examples

If a run stops (rate limit, network problem, Ctrl+C), run the same command again and it continues where it left off. Use `--fresh` to start over, and `--sleep 4` to slow down for free-tier limits.

## Rules this follows

- **Few-shot examples come from the training file only**, one or more per label, chosen with a fixed seed and the same for every test pair.
- **Temperature 0**, so the same prompt gives the same answer.
- **Invalid answers** (no JSON, or a label outside the five) are written as `negative` and logged with `valid: false`, as `docs/` asks. Validity is reported by `summarize_logs.py`.
- **Prompt changes** must bump `PROMPT_VERSION` in `prompting.py`, so every log shows which prompt produced it.
- The `dummy` backend is only a pipeline check. Its output never goes to `preds/` or the results table.
