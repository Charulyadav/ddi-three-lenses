"""Validate an LLM run's outputs and report validity and inference time (Days 3-4).

For one run it checks, independently of the run itself:
  1. the predictions file: one row per test pair, no duplicates or extra IDs, allowed labels only,
     the team columns, gold labels matching the instance file;
  2. every raw answer in the log, parsed again with the Pydantic schema (parsing.py): the logged
     'valid' flag and label must match, and the prediction file must hold that label (invalid -> negative);
  3. inference time and GPU from the run's .train.json.

Writes results/llm_analysis/check_<run_id>.json and exits with 1 if any check fails.

Usage (repo root):
  python methods/llm/check_outputs.py fewshot-qwen1.5b
  python methods/llm/check_outputs.py zeroshot-qwen1.5b fewshot-qwen1.5b ft-qwen1.5b_seed1
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from parsing import parse_answer  # noqa: E402  (Pydantic schema)

LABELS = ["mechanism", "effect", "advise", "int", "negative"]
COLUMNS = ["instance_id", "gold", "pred", "method", "run_id"]


def check_run(run_id: str, gold: dict, pred_rows: list, log_rows: list, train: dict) -> dict:
    """All checks for one run; `gold` = {instance_id: label} for the test set."""
    problems = []
    ids = [r.get("instance_id") for r in pred_rows]
    counts = Counter(ids)
    dup = sorted(i for i, n in counts.items() if n > 1)
    missing = sorted(set(gold) - set(ids))
    extra = sorted(set(ids) - set(gold))
    bad_labels = sorted({r.get("pred") for r in pred_rows} - set(LABELS))
    wrong_gold = sorted(r["instance_id"] for r in pred_rows if r["instance_id"] in gold and r.get("gold") != gold[r["instance_id"]])
    bad_cols = [c for c in COLUMNS if pred_rows and c not in pred_rows[0]]
    other_method = sorted({r.get("method") for r in pred_rows} - {"llm"})
    other_run = sorted({r.get("run_id") for r in pred_rows} - {run_id})
    for name, items in (("duplicate IDs", dup), ("missing test pairs", missing), ("IDs not in the test set", extra),
                        ("labels not allowed", bad_labels), ("gold labels that differ from the instance file", wrong_gold),
                        ("missing columns", bad_cols), ("method other than 'llm'", other_method),
                        ("run_id other than the file name", other_run)):
        if items:
            problems.append(f"{len(items)} {name}, e.g. {items[:3]}")

    pred = {r["instance_id"]: r["pred"] for r in pred_rows}
    log = {r["instance_id"]: r for r in log_rows}
    if set(log) != set(gold):
        problems.append(f"log covers {len(set(log) & set(gold))} of {len(gold)} test pairs")
    asked = [r for r in log.values() if not r.get("skipped")]
    revalid, flag_mismatch, label_mismatch, file_mismatch = 0, [], [], []
    reasons = Counter()
    for r in asked:
        label, error = parse_answer(r.get("raw"))
        if label is not None:
            revalid += 1
        else:
            reasons[error] += 1
        if (label is not None) != bool(r.get("valid")):
            flag_mismatch.append(r["instance_id"])
        expected = label or "negative"
        if r.get("pred") != expected:
            label_mismatch.append(r["instance_id"])
        if pred.get(r["instance_id"]) not in (None, expected):
            file_mismatch.append(r["instance_id"])
    for name, items in (("answers whose logged 'valid' flag differs on re-validation", flag_mismatch),
                        ("log labels that differ from the re-parsed answer", label_mismatch),
                        ("prediction-file labels that differ from the re-parsed answer", file_mismatch)):
        if items:
            problems.append(f"{len(items)} {name}, e.g. {items[:3]}")

    secs = float(train.get("test_inference_time_sec") or 0.0)
    return {
        "run_id": run_id, "ok": not problems, "problems": problems,
        "test_pairs": len(gold), "prediction_rows": len(pred_rows), "answers_checked": len(asked),
        "skipped_pairs": len(log) - len(asked),
        "valid_answers": revalid, "invalid_answers": len(asked) - revalid,
        "validity": round(revalid / max(1, len(asked)), 4),
        "invalid_reasons": dict(reasons.most_common()),
        "predicted_labels": dict(Counter(pred.values()).most_common()),
        "inference_time_sec": round(secs, 1), "seconds_per_pair": round(secs / max(1, len(asked)), 4),
        "train_time_min": round(float(train.get("train_time_min") or 0.0), 1), "gpu": train.get("gpu"),
    }


def main(argv=None) -> int:
    """Command-line entry point: check each run, print a report and save check_<run_id>.json.

    Returns 0 if every run passes, 1 otherwise.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="run ids, e.g. fewshot-qwen1.5b (reads preds/llm_<run_id>.csv)")
    ap.add_argument("--instances", default=str(REPO / "data" / "processed" / "ddi_test_instances.jsonl"))
    ap.add_argument("--out", default=str(REPO / "results" / "llm_analysis"))
    args = ap.parse_args(argv)

    test = [json.loads(l) for l in open(args.instances, encoding="utf-8") if l.strip()]
    gold = {r["instance_id"]: r["label"] for r in test if r.get("split", "test") == "test"}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for rid in args.runs:
        with open(REPO / "preds" / f"llm_{rid}.csv", newline="", encoding="utf-8") as f:
            pred_rows = list(csv.DictReader(f))
        log_dir = REPO / "results" / "llm_logs"
        log_rows = [json.loads(l) for l in open(log_dir / f"{rid}.jsonl", encoding="utf-8") if l.strip()]
        train = json.loads((log_dir / f"{rid}.train.json").read_text())
        rep = check_run(rid, gold, pred_rows, log_rows, train)
        (out / f"check_{rid}.json").write_text(json.dumps(rep, indent=2) + "\n")
        all_ok &= rep["ok"]
        print(f"{rid}: {'PASS' if rep['ok'] else 'FAIL'}")
        print(f"  prediction file   {rep['prediction_rows']} rows for {rep['test_pairs']} test pairs")
        print(f"  JSON validity     {rep['valid_answers']}/{rep['answers_checked']} = {rep['validity']:.1%} "
              f"(re-validated with the Pydantic schema)")
        for reason, n in rep["invalid_reasons"].items():
            print(f"    invalid: {reason} ({n})")
        print(f"  inference time    {rep['inference_time_sec']:.1f} s = {rep['seconds_per_pair']:.3f} s per pair on {rep['gpu']}")
        print("  predicted labels  " + ", ".join(f"{k} {v}" for k, v in rep["predicted_labels"].items()))
        for p in rep["problems"]:
            print(f"  PROBLEM: {p}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
