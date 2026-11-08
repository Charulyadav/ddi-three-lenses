# DDI 2013 instance files (shared, frozen at Checkpoint 1)

Owner: Pavani. Rebuild from the repo root with `python3 data/build_instances.py` (standard library only).

Built from the official DDI Extraction 2013 XML in `data/raw/DDICorpus/`, which is the corpus BigBio's `ddi_corpus` comes from.
We use the XML because it is split into sentences and lists every candidate pair, negatives included. The BigBio source view keeps only the positive relations, at document level.
Positive counts match BigBio exactly (train 4,021 / test 979).

## Files
- `ddi_train_instances.jsonl`: official train split (DrugBank + MedLine)
- `ddi_test_instances.jsonl`: official test split for the DDI Extraction task. **Use it for final evaluation only.**
- `class_counts.json`: counts per split

## Label set
`mechanism`, `effect`, `advise`, `int`, `negative`, all lowercase.
Same spelling as the XML, BigBio and the DDI 2013 papers (BigBio uses uppercase: `ADVISE`).

## Instance IDs
These are the official pair IDs, unchanged: `DDI-{DrugBank|MedLine}.d{doc}.s{sentence}.p{pair}`, e.g. `DDI-DrugBank.d519.s3.p0`.
They are unique, stay the same on every rebuild, and are the join key for predictions files.

## Fields (one JSON object per line)
| field | meaning |
|---|---|
| `instance_id` | official pair ID |
| `split`, `source` | `train`/`test`, `DrugBank`/`MedLine` |
| `document_id`, `sentence_id` | official IDs |
| `sentence` | original sentence, real drug names |
| `e1`, `e2` | `{id, text, type, offsets}`. Offsets are `[[start, end_exclusive], ...]` into `sentence`; discontinuous entities have more than one span |
| `label` | one of the label set |
| `sentence_placeholder` | target drugs replaced by `DRUG1` / `DRUG2`, every other drug mention by `DRUG0` |
| `n_entities` | number of drug mentions in the sentence |

Placeholder rule: a discontinuous entity is replaced at its first span. If a target's first span is already taken by the other target, it falls back to its next span (e.g. "synthetic steroidal estrogen and progestogen" → "DRUG1 and DRUG2").
Every placeholder sentence contains exactly one `DRUG1` and one `DRUG2` (checked).

## Class counts
| split | docs | pairs | mechanism | effect | advise | int | negative |
|---|---|---|---|---|---|---|---|
| train | 624 | 27,792 | 1,319 | 1,687 | 826 | 189 | 23,771 |
| test | 191 | 5,716 | 302 | 360 | 221 | 96 | 4,737 |

Note: one train pair is marked as an interaction but has no type in the XML. It is labelled `int`, as BigBio does, which gives 189 `int` pairs instead of the 188 sometimes quoted.
