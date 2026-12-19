# Three Lenses on Drug-Drug Interaction Extraction

CS6120 Natural Language Processing, Northeastern University. Team: Pavani Jain, Charul, Tejas Prashant Vanjari.

We compare three families of methods on the DDI Extraction 2013 corpus (classify each pair of drug mentions in a sentence as *mechanism*, *effect*, *advise*, *int* or *negative*). All three use the same data, the same official test set and one shared evaluation script.

| Method | Owner | Folder | Best test micro F1 |
|---|---|---|---|
| Classical ML: TF-IDF, dependency-path and trigger features; LogReg / Linear SVM / XGBoost | Pavani | `methods/classical/` | 0.671 (XGBoost) |
| Fine-tuned transformers: BERT, BioBERT, ModernBERT, BioClinical ModernBERT with entity markers | Charul | `methods/transformer/` | 0.782 ± 0.044 (BioClinical ModernBERT, 5 seeds) |
| LLM: Qwen2.5-1.5B zero-shot, few-shot and LoRA fine-tuned | Tejas | `methods/llm/` | 0.743 (LoRA) |

## Start here

| What | Where |
|---|---|
| Project demo, no input needed: live inference with our three trained classical models (LogReg, Linear SVM, XGBoost) on sample sentences, then a guided tour of all results | `python demo.py` (needs `pip install -r methods/classical/requirements.txt`) |
| All unit tests of the team (173) | `python -m unittest tests/test_ddi_project.py -v` |
| Full report content | `docs/report/report_content.md` |
| Every reported number | `results/master_results.csv` |
| Cross-method findings | `results/comparison/README.md` |

Setup and the exact commands to reproduce every result are in **Appendix B** of the report (`docs/report/report_content.md`). In short:

```
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r methods/classical/requirements.txt
pip install -r methods/transformer/requirements.txt      # GPU needed only for training
pip install -r methods/llm/requirements.txt              # GPU needed only for fine-tuning
pip install pandas matplotlib "numpy==1.26.4"           # keep numpy 1.26 for spaCy
python -m unittest tests/test_ddi_project.py -v
python eval/evaluate.py preds/                           # score every saved run
```

## Repository structure

```
demo.py                 project demo: live inference with the trained classical models + guided tour
tests/                  test_ddi_project.py: all 173 unit tests in one file
data/
  raw/                  official DDI 2013 XML (DDICorpus/) and the BigBio copy used for checks; never edited
  build_instances.py    builds the shared instance files (one row per drug pair)
  processed/            ddi_{train,test}_instances.jsonl, class_counts.json
  make_lc_splits.py     builds the learning-curve subsets
  splits/               validation documents and learning-curve subsets
eval/                   shared evaluation script (evaluate.py) and master-table checker (check_master.py)
methods/
  classical/            Pavani: preprocessing, features, tuning, training, analysis
  transformer/          Charul: training, analysis, figures, Kaggle/Colab notebooks
  llm/                  Tejas: prompting, LoRA fine-tuning, analysis, Colab/Kaggle notebooks
preds/                  one prediction CSV per run (format: docs/predictions_format.md)
results/                master_results.csv, per-method results, comparison/, figures/
tools/                  build_demo_data.py: refreshes the data embedded in demo.py
docs/                   predictions format and the report
```

Each method folder has its own README with its files and commands.

## Team rules

1. The official test set is used only for final evaluation. All tuning happens on training data.
2. Every reported number comes from the shared script in `eval/`.
3. All methods read the same instance files in `data/processed/`.
4. Model checkpoints and API keys are never committed.
