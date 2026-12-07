#!/usr/bin/env python3
"""Run the prompted-LLM method on DDI pairs (owner: Tejas).

Examples (from the repository root)
  # 1. look at a few marked sentences and the full prompt, no model calls
  python methods/llm/run_llm.py --preview 3

  # 2. dry run on 50 training pairs with the offline dummy backend
  python methods/llm/run_llm.py --backend dummy --run-id dryrun-dummy --split train --limit 50

  # 3. real runs on the test set
  python methods/llm/run_llm.py --backend gemini --model <model-name> --run-id zeroshot-gemini
  python methods/llm/run_llm.py --backend gemini --model <model-name> --run-id fewshot-gemini --few-shot 1

Outputs
  preds/llm_<run_id>.csv                full test runs, in the team predictions format
  results/llm_dryrun/llm_<run_id>.csv   dry runs (--limit, --split train or the dummy backend)
  results/llm_logs/<run_id>.jsonl       one line per pair: raw answer, valid, error, seconds
  results/llm_logs/<run_id>.config.json the settings and few-shot examples used

A run that stops (rate limit, network, Ctrl+C) resumes where it left off when
you run the same command again. Use --fresh to start over.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backends import BackendError, make_backend  # noqa: E402
from data import REPO, DataFormatError, find_instance_file, load_pairs  # noqa: E402
from parsing import parse_answer  # noqa: E402
from prompting import PROMPT_VERSION, build_messages, select_few_shot  # noqa: E402

RUN_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
COLUMNS = ["instance_id", "gold", "pred", "method", "run_id"]


def parse_args(argv=None):
    """Parse the command-line options for a prompted-LLM run."""
    ap = argparse.ArgumentParser(description="Prompted-LLM predictions for DDI pairs.")
    ap.add_argument("--backend", default="dummy", choices=["dummy", "gemini", "openai", "hf"])
    ap.add_argument("--model", help="model name (required for gemini, openai and hf)")
    ap.add_argument("--run-id", help="short lowercase name, e.g. zeroshot-gemini (required unless --preview)")
    ap.add_argument("--few-shot", type=int, default=0, metavar="K",
                    help="training examples per label (0 = zero-shot, 1 = five examples in total)")
    ap.add_argument("--split", default="test", choices=["test", "train"], help="which pairs to label")
    ap.add_argument("--limit", type=int, help="label only this many randomly chosen pairs (a dry run)")
    ap.add_argument("--test-file", help="test instance file (default: found in data/processed/)")
    ap.add_argument("--train-file", help="training instance file (default: found in data/processed/)")
    ap.add_argument("--seed", type=int, default=13, help="seed for few-shot and --limit sampling")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds to wait between calls (free-tier limits)")
    ap.add_argument("--max-output-tokens", type=int, default=512, help="gemini only")
    ap.add_argument("--api-base", help="openai only: base URL of an OpenAI-compatible server")
    ap.add_argument("--fresh", action="store_true", help="delete this run's log and start over")
    ap.add_argument("--preview", type=int, metavar="N", help="print N marked sentences and one full prompt, then stop")
    return ap.parse_args(argv)


def _load(split: str, path: str | None) -> tuple[list[dict], Path]:
    """Load the pairs of a split (from path or the default file), print a summary, and return (pairs, path)."""
    p = Path(path) if path else find_instance_file(split)
    pairs, problems = load_pairs(p, split)
    print(f"Loaded {len(pairs)} {split} pairs from {p.relative_to(REPO) if p.is_relative_to(REPO) else p}")
    if problems:
        print(f"  {len(problems)} pair(s) could not be marked; they are written as 'negative' and logged as skipped, e.g.:")
        for msg in problems[:3]:
            print("   - " + msg)
    return pairs, p


def preview(args) -> int:
    """Print a few marked sentences and the full prompt for the first pair, without calling a model."""
    pairs, _ = _load(args.split, args.test_file if args.split == "test" else args.train_file)
    examples = []
    if args.few_shot:
        train, _ = _load("train", args.train_file)
        examples = select_few_shot([t for t in train if t["marked"]], args.few_shot, args.seed)
    for p in [p for p in pairs if p["marked"]][: args.preview]:
        print("-" * 70)
        print(f"{p['instance_id']}   gold: {p['label']}")
        print(f"  DRUG1 = {p['e1_text']!r}   DRUG2 = {p['e2_text']!r}")
        print(f"  {p['marked']}")
    if any(p["marked"] for p in pairs):
        print("=" * 70)
        print("Full prompt for the first pair:")
        first = next(p for p in pairs if p["marked"])
        for m in build_messages(first, examples):
            print(f"[{m['role']}]\n{m['content']}\n")
    return 0


def _read_log(path: Path) -> list[dict]:
    """Return the records in a run's JSONL log, or [] if it does not exist yet."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(args) -> int:
    """Label the pairs with the chosen backend, resuming from the log, then write the predictions file.

    Returns 0 on success, 1 on bad settings, 3 if stopped early.
    """
    if not args.run_id or not RUN_ID.match(args.run_id):
        print("Error: --run-id must be lowercase letters, digits, '.', '_' or '-', e.g. zeroshot-gemini", file=sys.stderr)
        return 1
    pairs, data_file = _load(args.split, args.test_file if args.split == "test" else args.train_file)

    examples, train_file = [], None
    if args.few_shot:
        train, train_file = (pairs, data_file) if args.split == "train" else _load("train", args.train_file)
        examples = select_few_shot([t for t in train if t["marked"]], args.few_shot, args.seed)
        print(f"Few-shot: {len(examples)} training examples ({args.few_shot} per label)")
    example_ids = {e["instance_id"] for e in examples}

    if args.limit:
        pool = sorted((p for p in pairs if p["instance_id"] not in example_ids), key=lambda p: p["instance_id"])
        pairs = random.Random(args.seed).sample(pool, min(args.limit, len(pool)))
        pairs.sort(key=lambda p: p["instance_id"])

    dry = args.limit is not None or args.split != "test" or args.backend == "dummy"
    out_dir = REPO / ("results/llm_dryrun" if dry else "preds")
    log_dir = REPO / "results" / "llm_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{args.run_id}.jsonl"
    config = {
        "run_id": args.run_id, "backend": args.backend, "model": args.model, "few_shot": args.few_shot,
        "prompt_version": PROMPT_VERSION, "split": args.split, "limit": args.limit, "seed": args.seed,
        "data_file": str(data_file.relative_to(REPO)) if data_file.is_relative_to(REPO) else str(data_file),
        "few_shot_examples": [{k: e[k] for k in ("instance_id", "label", "marked", "e1_text", "e2_text")}
                              for e in examples],
    }
    config_path = log_dir / f"{args.run_id}.config.json"

    if args.fresh and log_path.exists():
        log_path.unlink()
    done = {r["instance_id"]: r for r in _read_log(log_path)}
    if done and config_path.exists():
        old = json.loads(config_path.read_text())
        keys = ("backend", "model", "few_shot", "prompt_version", "split", "limit", "seed")
        if any(old.get(k) != config.get(k) for k in keys):
            print(f"Error: {log_path.name} was made with different settings. Use a new --run-id, or --fresh to start over.",
                  file=sys.stderr)
            return 1
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False))

    todo = [p for p in pairs if p["instance_id"] not in done]
    print(f"Run '{args.run_id}': {len(pairs)} pairs, {len(done)} already done, {len(todo)} to go "
          f"(backend={args.backend}, model={args.model or '-'}, few-shot={args.few_shot})")

    if todo:
        try:
            backend = make_backend(args.backend, args.model, max_output_tokens=args.max_output_tokens,
                                   api_base=args.api_base)
        except BackendError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        t_start = time.perf_counter()
        try:
            with open(log_path, "a", encoding="utf-8") as log:
                for i, p in enumerate(todo, 1):
                    if p["marked"] is None:
                        raw, seconds, label, error, skipped = None, 0.0, None, f"skipped: {p['error']}", True
                    else:
                        messages = build_messages(p, examples)
                        t0 = time.perf_counter()
                        raw = backend.generate(messages)
                        seconds = time.perf_counter() - t0
                        label, error = parse_answer(raw)
                        skipped = False
                    rec = {
                        "instance_id": p["instance_id"], "gold": p["label"],
                        "pred": label or "negative", "valid": label is not None, "error": error,
                        "skipped": skipped, "raw": raw, "seconds": round(seconds, 4),
                        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                    log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    log.flush()
                    done[p["instance_id"]] = rec
                    if i % 25 == 0 or i == len(todo):
                        rate = (time.perf_counter() - t_start) / i
                        print(f"  {i}/{len(todo)} done, {rate:.2f} s per pair, about "
                              f"{rate * (len(todo) - i) / 60:.1f} min left", flush=True)
                    if args.sleep:
                        time.sleep(args.sleep)
        except BackendError as e:
            print(f"\nStopped: {e}\nProgress is saved. Run the same command again to continue.", file=sys.stderr)
            return 3
        except KeyboardInterrupt:
            print("\nStopped. Progress is saved. Run the same command again to continue.", file=sys.stderr)
            return 3

    rows = [done[p["instance_id"]] for p in pairs]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"llm_{args.run_id}.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r["instance_id"], r["gold"], r["pred"], "llm", args.run_id])

    asked = [r for r in rows if not r.get("skipped")]
    valid = sum(r["valid"] for r in asked)
    secs = [r["seconds"] for r in asked]
    print("=" * 66)
    print(f"Wrote {out_path.relative_to(REPO)}  ({len(rows)} rows)")
    if asked:
        print(f"Valid answers: {valid}/{len(asked)} ({valid / len(asked):.1%})")
        print(f"Time: {sum(secs) / len(secs):.3f} s per pair, {sum(secs):.1f} s in total")
    if len(asked) < len(rows):
        print(f"Skipped (drugs could not be marked): {len(rows) - len(asked)}")
    print("Predicted labels: " + ", ".join(f"{k} {v}" for k, v in Counter(r["pred"] for r in rows).most_common()))
    rel = out_path.relative_to(REPO)
    if dry:
        print(f"\nScore it:  python eval/evaluate.py {rel} --instances {config['data_file']} "
              f"--split {args.split} --allow-partial")
    else:
        print(f"\nScore it:  python eval/evaluate.py {rel}")
    return 0


def main(argv=None) -> int:
    """Command-line entry point: preview or run, and return the exit code."""
    args = parse_args(argv)
    try:
        return preview(args) if args.preview else run(args)
    except DataFormatError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
