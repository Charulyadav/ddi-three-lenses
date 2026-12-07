#!/usr/bin/env python3
"""Summarise LLM runs from results/llm_logs/: output validity and inference time.

These two numbers can't come from the predictions files (the team format has
fixed columns), so they come from the run logs instead.

  python methods/llm/summarize_logs.py            # print the table
  python methods/llm/summarize_logs.py --save     # also write results/llm_logs/summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOG_DIR = REPO / "results" / "llm_logs"
FIELDS = ["run_id", "backend", "model", "few_shot", "prompt_version", "split", "n_pairs", "skipped",
          "valid", "validity_rate", "mean_seconds", "total_minutes", "top_errors"]


def summarise(log_path: Path) -> dict:
    """Summarise one run log with its config: pair counts, validity, timing and the commonest errors."""
    rows = [json.loads(line) for line in open(log_path, encoding="utf-8") if line.strip()]
    cfg_path = log_path.parent / f"{log_path.stem}.config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    asked = [r for r in rows if not r.get("skipped")]
    valid = sum(r["valid"] for r in asked)
    secs = [r["seconds"] for r in asked]
    errors = Counter((r.get("error") or "").split(":")[0] for r in asked if not r["valid"])
    return {
        "run_id": log_path.stem, "backend": cfg.get("backend"), "model": cfg.get("model"),
        "few_shot": cfg.get("few_shot"), "prompt_version": cfg.get("prompt_version"), "split": cfg.get("split"),
        "n_pairs": len(rows), "skipped": len(rows) - len(asked), "valid": valid,
        "validity_rate": round(valid / len(asked), 4) if asked else None,
        "mean_seconds": round(sum(secs) / len(secs), 4) if secs else None,
        "total_minutes": round(sum(secs) / 60, 2) if secs else None,
        "top_errors": "; ".join(f"{k} ({v})" for k, v in errors.most_common(3)),
    }


def main(argv=None) -> int:
    """Command-line entry point: print a summary line per run log and optionally save summary.csv."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--save", action="store_true", help="write results/llm_logs/summary.csv")
    args = ap.parse_args(argv)
    logs = sorted(LOG_DIR.glob("*.jsonl"))
    if not logs:
        print(f"No logs in {LOG_DIR}")
        return 1
    table = [summarise(p) for p in logs]
    for t in table:
        vr = f"{t['validity_rate']:.1%}" if t["validity_rate"] is not None else "-"
        ms = f"{t['mean_seconds']:.3f}" if t["mean_seconds"] is not None else "-"
        print(f"{t['run_id']:<28} {t['n_pairs']:>5} pairs  valid {vr:>6}  {ms} s/pair  "
              f"{t['total_minutes']} min  {t['backend']}/{t['model']}  few-shot={t['few_shot']}")
        if t["top_errors"]:
            print(f"{'':<28} invalid answers: {t['top_errors']}")
    if args.save:
        out = LOG_DIR / "summary.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(table)
        print(f"\nSaved {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
