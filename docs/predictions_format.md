# Predictions File Format

Every method writes one CSV per run to `preds/`.

**File name:** `preds/<method>_<run_id>.csv`
Example: `preds/transformer_bioclinical-modernbert_seed1.csv`

**Columns (in this order, with a header row):**

| Column | Type | Description |
|---|---|---|
| `instance_id` | string | ID from the shared instance files. Must match exactly. |
| `gold` | string | Gold label copied from the instance file (for readability only; the eval script reads gold from the instance file). |
| `pred` | string | Predicted label. Must be one of the allowed labels. |
| `method` | string | `classical`, `transformer` or `llm` |
| `run_id` | string | Short run name, lowercase, no spaces (e.g., `logreg_weighted`, `bioclinical-modernbert_seed1`, `zeroshot_gpt`) |

**Allowed labels (lowercase, exact spelling):** `mechanism`, `effect`, `advise`, `int`, `negative`
Confirmed by Pavani: label spelling as above. Instance IDs are the official DDI 2013 pair IDs, `DDI-{DrugBank|MedLine}.d{doc}.s{sentence}.p{pair}` (see `data/processed/README.md`).

**Rules:**
- One row per test instance. No missing or duplicate `instance_id`s.
- If a method fails to produce a valid label (e.g., invalid LLM JSON), write `negative` and log the failure separately, so validity is measured but the file stays complete.

**Example:**

```
instance_id,gold,pred,method,run_id
DDI-DrugBank.d1.s0.p0,negative,negative,transformer,bioclinical-modernbert_seed1
DDI-DrugBank.d1.s0.p1,effect,effect,transformer,bioclinical-modernbert_seed1
DDI-MedLine.d5.s2.p0,mechanism,effect,transformer,bioclinical-modernbert_seed1
```
