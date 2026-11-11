# Shared learning-curve subsets

Owner: Pavani. Rebuild with `python3 data/make_lc_splits.py`.

**Every method uses these files for its learning curve**, so the curves are comparable.

| File | Contents |
|---|---|
| `lc_10_seed{1,2,3}.txt` | 10% of the training set (2,780 pairs) |
| `lc_25_seed{1,2,3}.txt` | 25% (6,948 pairs) |
| `lc_50_seed{1,2,3}.txt` | 50% (13,897 pairs) |
| 100% | the full `data/processed/ddi_train_instances.jsonl` |

- One `instance_id` per line, taken from `data/processed/ddi_train_instances.jsonl`.
- Stratified by label, so every subset keeps the class ratios of the full training set.
- Nested within a seed: the 10% subset is inside the 25% subset, which is inside the 50% subset.
- If you only run one seed, use `seed1`.
- The test set is unchanged. Always evaluate on the full official test set.

If you need a validation split for tuning, take it from inside whichever subset you train on, never from the test set.

## Validation split (transformer method)

`val_docs.txt`: 62 training documents (51 DrugBank, 11 MedLine), one `document_id` per line, 2,314 pairs (409 positive).
10% of training documents per source, seed 13, document-level so no sentence appears in both train and validation.
Rebuild with `python methods/transformer/make_val_split.py`. Anyone can reuse it for tuning.
