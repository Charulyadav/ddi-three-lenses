# Fine-tuned transformers (Charul)

Pair-level relation classification with a fine-tuned encoder: the sentence with the two target drugs marked (`[E1] drug [/E1] ... [E2] drug [/E2]`, or replaced by DRUG1/DRUG2/DRUG0 placeholders), the encoder's embeddings at the two start markers concatenated, then a linear layer over the 5 labels. Weighted cross-entropy (balanced class weights), AdamW with linear warmup, early stopping on validation micro F1.

| Key | Model | Role |
|---|---|---|
| `bioclinical-modernbert` | `thomas-sounack/BioClinical-ModernBERT-base` | main model |
| `modernbert` | `answerdotai/ModernBERT-base` | same architecture, general domain |
| `biobert` | `dmis-lab/biobert-base-cased-v1.2` | older architecture, biomedical |
| `bert` | `bert-base-cased` | older architecture, general domain |

Results and analysis: `results/transformer_analysis/README.md`, `results/comparison/coverage/README.md`, figures in `results/figures/`.

## Setup

GPU needed for training (all reported runs: Kaggle Tesla T4, fp16, about 5 min per epoch on the full training set for the base-size models). Everything else runs on CPU.

```
pip install -r methods/transformer/requirements.txt
```

## Files

| File | What it does |
|---|---|
| `data.py` | Inputs (markers or placeholders), shared validation split, learning-curve subsets, length-grouped batching, class weights, run IDs. No torch. |
| `train.py` | Trains one run, writes `preds/transformer_<run_id>.csv` (team format) and a JSON log to `results/transformer_logs/`. |
| `make_val_split.py` | Rebuilds `data/splits/val_docs.txt` (62 train documents, split by document). |
| `select_config.py` | Day 3: picks the best tuning run by validation micro F1 and promotes it to seed 1. |
| `run_queue.py` | Runs a queue of training jobs, one per GPU (used by the Kaggle notebooks). |
| `memorization.py`, `make_name_swap.py` | Drug coverage buckets and the name-swapped test set (`data/analysis/name_swap_test.jsonl`). |
| `analyze_transformer.py` | Days 4-5 tables in `results/transformer_analysis/` (CPU). |
| `coverage_comparison.py` | Day 6: coverage buckets for the three methods, in `results/comparison/coverage/` (CPU). |
| `make_figures.py` | Day 6: combined figures in `results/figures/` (CPU). |
| `day3_kaggle.ipynb`, `day45_kaggle.ipynb`, `rerun_kaggle.ipynb` | The notebooks that produced every reported run (Kaggle, GPU T4 x2). `day3_colab.ipynb` is the Colab version of Day 3. |
| `test_*.py` | Unit tests (34): `python -m unittest discover -s methods/transformer -v` |

## Reproduce

Run from the repo root. The Day 3 settings were chosen on the validation split only (`results/transformer_logs/tuning/`): lr 5e-5, batch 16, balanced class weights, max_len 512, up to 5 epochs, patience 2. Note that `train.py`'s default lr is 2e-5, so pass `--lr 5e-5`.

```
# main model, one seed (seeds 1-5 were run)
python methods/transformer/train.py --model bioclinical-modernbert --seed 1 --lr 5e-5 --batch_size 16 --epochs 5

# other models (seeds 1-3), with name-swap predictions
python methods/transformer/train.py --model bert --seed 1 --lr 5e-5 --extra_eval nameswap=data/analysis/name_swap_test.jsonl

# placeholders instead of markers
python methods/transformer/train.py --model bioclinical-modernbert --input placeholder --seed 1 --lr 5e-5

# ModernBERT-base with a 10-epoch budget
python methods/transformer/train.py --model modernbert --seed 1 --lr 5e-5 --epochs 10 --tag ep10

# learning curve, same steps at every size: 10% -> 50 epochs, 25% -> 20, 50% -> 10 (subset seed = train seed)
python methods/transformer/train.py --model bioclinical-modernbert --lc_pct 10 --lc_seed 1 --seed 1 --lr 5e-5 \
    --epochs 50 --tag steps --preds_dir preds/transformer_analysis

# score, analyze, compare, plot (CPU)
python eval/evaluate.py preds/transformer_bioclinical-modernbert_markers_seed*.csv
python methods/transformer/analyze_transformer.py
python methods/transformer/coverage_comparison.py
python methods/transformer/make_figures.py
```

The Kaggle notebooks run exactly these commands with every seed, two at a time, and push the outputs. Run IDs follow `[tag_]<model>_<input>[_lc<pct>s<lcseed>][_cw-<scheme>]_seed<N>`. Learning-curve and name-swap predictions go to `preds/transformer_analysis/`, so they stay out of the master table.

## Notes

- The validation split holds out whole documents (51 DrugBank + 11 MedLine), so no sentence from a validation document is used for training. Learning-curve subsets drop their pairs in validation docs.
- The test set was used only for final scoring. No setting was chosen from test scores.
- On GPUs older than compute capability 8 (T4, P100), `train.py` uses fp16. `torch.cuda.is_bf16_supported()` returns True on a T4 but runs bf16 through slow emulation.
