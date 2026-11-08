# Three Lenses on Drug-Drug Interaction Extraction

NLP final project: Pavani Jain, Charul, Tejas.

We compare three methods on the same task (DDI Extraction 2013, drug pair relation classification), the same data and the same evaluation:

| Method | Owner | Folder |
|---|---|---|
| Feature-based classical ML | Pavani | `methods/classical/` |
| Fine-tuned biomedical transformers | Charul | `methods/transformer/` |
| Prompted LLMs with structured output | Tejas | `methods/llm/` |

## Repo structure

```
data/
  raw/          original files (ddi_train.jsonl, ddi_test_official.jsonl), never edited
  processed/    shared instance files (one row per drug pair), owned by Pavani
  splits/       validation split and learning-curve subsets
eval/           shared evaluation script, owned by Tejas
methods/
  classical/    Pavani
  transformer/  Charul
  llm/          Tejas
preds/          all prediction files, one CSV per run (see docs/predictions_format.md)
results/
  master_results.csv
  figures/
docs/           formats, notes, report drafts
```

## Team rules

1. The official test set is for final evaluation only. All tuning happens on training data.
2. Every reported number comes from the shared script in `eval/`.
3. Files in `data/raw/`, `data/processed/` and `data/splits/` are frozen after Checkpoint 1. Change them only after telling everyone.
4. Work on your own branch and open a pull request into `main`. Each PR is reviewed by one teammate.
5. Never commit model checkpoints or API keys.
