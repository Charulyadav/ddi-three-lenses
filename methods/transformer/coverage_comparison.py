"""Day 6 (Charul): drug-coverage buckets for the cross-method comparison.

Same runs as Pavani's comparison (results/comparison/README.md): the 5 seeds of
BioClinical ModernBERT with entity markers, XGBoost, and the LoRA fine-tuned Qwen.
Test pairs are bucketed by how many of their two target drugs appear in the training
data the models saw (train minus the shared validation docs), and by whether the exact
pair is a training interaction (memorization.coverage_buckets).

Writes to results/comparison/coverage/:
  coverage_by_method.csv     micro F1 per bucket and run, 95% CIs over pairs and over documents,
                             plus the transformer's 5-seed mean and std
  coverage_significance.csv  paired bootstrap per bucket: each transformer seed vs XGBoost and vs the LLM
  label_changed.csv          memorization check on test interactions whose exact pair is a training
                             interaction with a DIFFERENT label: does a method predict the gold label
                             or repeat the training label? Split into gold int / not int, and includes
                             the placeholder model (never sees drug names) as a control

Scores use eval/evaluate.py; CIs and tests use methods/classical/stats.py (2,000 resamples, seed 0).
Run from the repo root:
  python methods/transformer/coverage_comparison.py
"""
import argparse
import csv
import importlib.util
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "methods", "classical"))
from data import read_jsonl, split_train_val  # noqa: E402
from memorization import (coverage, coverage_buckets, interaction_pairs, target_names,  # noqa: E402
                          train_pair_labels)
import stats  # noqa: E402  (methods/classical/stats.py)

_spec = importlib.util.spec_from_file_location("team_eval", os.path.join(REPO, "eval", "evaluate.py"))
team_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(team_eval)

TRANSFORMER = "transformer_bioclinical-modernbert_markers"
SEEDS = [1, 2, 3, 4, 5]
MEDIAN_SEED = 4  # median test F1 of the 5 seeds, as in Pavani's and Tejas's Day 6 pages
OTHERS = {"classical": "classical_xgboost_weighted", "llm": "llm_ft-qwen1.5b_seed1"}
PLACEHOLDER = "transformer_bioclinical-modernbert_placeholder"  # control for the label-change check
PLACEHOLDER_SEEDS = [1, 2, 3]


def read_preds(path):
    """Read a predictions CSV into {instance_id: predicted label}."""
    with open(path, encoding="utf-8") as f:
        return {r["instance_id"]: r["pred"] for r in csv.DictReader(f)}


def main():
    """Compute per-bucket F1, CIs and significance tests for each method and write the coverage CSVs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_dir", default="preds")
    ap.add_argument("--out", default="results/comparison/coverage")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    test = read_jsonl("data/processed/ddi_test_instances.jsonl")
    ids = [x["instance_id"] for x in test]
    gold = {x["instance_id"]: x["label"] for x in test}
    doc = {x["instance_id"]: x["document_id"] for x in test}
    train, _, _ = split_train_val(read_jsonl("data/processed/ddi_train_instances.jsonl"), "data/splits/val_docs.txt")
    buckets = coverage_buckets(ids, coverage(test, target_names(train), interaction_pairs(train)))

    runs = {f"transformer:seed{s}": read_preds(os.path.join(args.preds_dir, f"{TRANSFORMER}_seed{s}.csv")) for s in SEEDS}
    runs.update({m: read_preds(os.path.join(args.preds_dir, f"{name}.csv")) for m, name in OTHERS.items()})
    for name, p in runs.items():
        assert set(p) == set(ids), f"{name}: not a full test-set predictions file"

    f1_rows, sig_rows = [], []
    exact = {}  # (bucket, run) -> unrounded F1, so the console summary rounds once (0.67053 -> 0.671)
    for b, bids in buckets.items():
        g = [gold[i] for i in bids]
        W = stats.resample_weights(len(bids), n_boot=args.n_boot, seed=0)
        Wd = stats.resample_weights(len(bids), groups=[doc[i] for i in bids], n_boot=args.n_boot, seed=0)
        base = {"bucket": b, "n_pairs": len(bids), "n_interactions": sum(x != "negative" for x in g)}
        preds = {name: [p[i] for i in bids] for name, p in runs.items()}
        seed_f1 = []
        for name, pr in preds.items():
            f1, lo, hi = stats.bootstrap_ci(g, pr, W)
            _, dlo, dhi = stats.bootstrap_ci(g, pr, Wd)
            exact[(b, name)] = f1
            if name.startswith("transformer"):
                seed_f1.append(f1)
            f1_rows.append({**base, "run": name, "f1": round(f1, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                            "doc_ci_low": round(dlo, 4), "doc_ci_high": round(dhi, 4), "f1_std": ""})
        exact[(b, "mean")] = statistics.mean(seed_f1)
        f1_rows.append({**base, "run": f"transformer:mean of {len(SEEDS)} seeds", "f1": round(statistics.mean(seed_f1), 4),
                        "ci_low": "", "ci_high": "", "doc_ci_low": "", "doc_ci_high": "",
                        "f1_std": round(statistics.stdev(seed_f1), 4)})
        for s in SEEDS:
            for other in OTHERS:
                d, lo, hi, p = stats.paired_test(g, preds[f"transformer:seed{s}"], preds[other], W)
                _, _, _, dp = stats.paired_test(g, preds[f"transformer:seed{s}"], preds[other], Wd)
                sig_rows.append({"bucket": b, "a": f"transformer:seed{s}", "b": other, "f1_diff": round(d, 4),
                                 "diff_ci_low": round(lo, 4), "diff_ci_high": round(hi, 4),
                                 "p_value": round(p, 4), "doc_p_value": round(dp, 4)})

    # ---------- label-changed pairs ----------
    pair_label = train_pair_labels(train)
    key = {x["instance_id"]: frozenset((x["e1"]["text"].lower(), x["e2"]["text"].lower())) for x in test}
    changed = [i for i in buckets["exact pair is a train interaction"]
               if gold[i] != "negative" and pair_label[key[i]] != gold[i]]
    groups = {"transformer (markers)": [runs[f"transformer:seed{s}"] for s in SEEDS],
              "transformer (placeholders)": [read_preds(os.path.join(args.preds_dir, f"{PLACEHOLDER}_seed{s}.csv"))
                                             for s in PLACEHOLDER_SEEDS],
              "classical": [runs["classical"]], "llm": [runs["llm"]]}
    lc_rows = []
    for subset, sel in (("all label-changed", changed), ("gold int", [i for i in changed if gold[i] == "int"]),
                        ("gold not int", [i for i in changed if gold[i] != "int"])):
        for name, ps in groups.items():
            n = len(sel) * len(ps)
            lc_rows.append({"subset": subset, "n_interactions": len(sel), "method": name, "n_runs": len(ps),
                            "share_pred_gold": round(sum(p[i] == gold[i] for p in ps for i in sel) / n, 3),
                            "share_pred_train_label": round(sum(p[i] == pair_label[key[i]] for p in ps for i in sel) / n, 3),
                            "share_pred_negative": round(sum(p[i] == "negative" for p in ps for i in sel) / n, 3)})

    for name, rows in (("coverage_by_method.csv", f1_rows), ("coverage_significance.csv", sig_rows),
                       ("label_changed.csv", lc_rows)):
        with open(os.path.join(args.out, name), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", os.path.join(args.out, name), f"({len(rows)} rows)")

    # console summary: median seed, 5-seed mean, XGBoost, LLM; seeds significantly better / worse
    print(f"\n{'bucket':42s} {'pairs':>6s} {'inter':>6s} {'tr s4':>6s} {'tr mean':>14s} {'xgb':>6s} {'llm':>6s}"
          "  vs xgb (+/-)  vs llm (+/-)")
    for b in buckets:
        r = {x["run"]: x for x in f1_rows if x["bucket"] == b}
        mean = r[f"transformer:mean of {len(SEEDS)} seeds"]
        cnt = {}
        for other in OTHERS:
            sel = [x for x in sig_rows if x["bucket"] == b and x["b"] == other and x["p_value"] < 0.05]
            cnt[other] = f"{sum(x['f1_diff'] > 0 for x in sel)}/{sum(x['f1_diff'] < 0 for x in sel)}"
        print(f"{b:42s} {mean['n_pairs']:6d} {mean['n_interactions']:6d} {exact[(b, f'transformer:seed{MEDIAN_SEED}')]:6.3f} "
              f"{exact[(b, 'mean')]:6.3f} +/- {mean['f1_std']:.3f} {exact[(b, 'classical')]:6.3f} {exact[(b, 'llm')]:6.3f}"
              f"  {cnt['classical']:>12s}  {cnt['llm']:>12s}")
    print("\nlabel-changed pairs: share predicting the gold label / the training label")
    for r in lc_rows:
        print(f"  {r['subset']:18s} n={r['n_interactions']:3d}  {r['method']:27s} gold {r['share_pred_gold']:.2f}"
              f"  train label {r['share_pred_train_label']:.2f}")


if __name__ == "__main__":
    main()
