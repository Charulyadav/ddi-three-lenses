"""Day 3: pick the best tuning run by VALIDATION micro F1 and (optionally) promote it.

Tuning runs are tagged (e.g. --tag tune-lr3e-5-bs16) and write their logs to
results/transformer_logs/tuning/ and their test predictions to preds/tuning/.
The test predictions of tuning runs are never read here except to copy the winner:
selection uses the validation F1 in the logs only.

Promoting the winner copies it to the final names (tag removed), so it counts as
seed 1 of the final 3-seed group:
  preds/tuning/transformer_<tag>_<id>.csv  ->  preds/transformer_<id>.csv
  results/transformer_logs/tuning/<tag>_<id>.json  ->  results/transformer_logs/<id>.json

Run from the repo root:
  python methods/transformer/select_config.py                # table + best config
  python methods/transformer/select_config.py --promote      # also copy the winner
"""
import argparse
import csv
import glob
import json
import os

COLUMNS = ["run_id", "lr", "batch_size", "class_weight", "max_len", "best_epoch",
           "epochs_run", "val_p", "val_r", "best_val_f1", "train_time_min"]


def load_runs(log_dir):
    """Read every tuning log in log_dir into a summary dict (settings and best-epoch validation scores)."""
    runs = []
    for path in sorted(glob.glob(os.path.join(log_dir, "*.json"))):
        with open(path, encoding="utf-8") as f:
            log = json.load(f)
        best = next(h for h in log["history"] if h["epoch"] == log["best_epoch"])
        a = log["args"]
        runs.append({
            "run_id": log["run_id"], "tag": a.get("tag"), "lr": a["lr"], "batch_size": a["batch_size"],
            "class_weight": a.get("class_weight", "balanced"), "max_len": a["max_len"],
            "best_epoch": log["best_epoch"], "epochs_run": len(log["history"]),
            "val_p": best["val_p"], "val_r": best["val_r"], "best_val_f1": log["best_val_f1"],
            "train_time_min": log["train_time_min"], "args": a,
        })
    return runs


def best_run(runs):
    """Highest validation F1. Ties go to the run that needed fewer epochs, then the lower LR."""
    if not runs:
        raise SystemExit("No tuning logs found.")
    return max(runs, key=lambda r: (round(r["best_val_f1"], 4), -r["best_epoch"], -r["lr"]))


def final_run_id(run):
    """Tuning run ID without its tag prefix: the name the run gets as a final seed."""
    tag = run["tag"]
    if not tag or not run["run_id"].startswith(tag + "_"):
        raise SystemExit(f"Run {run['run_id']} has no tag prefix to remove.")
    return run["run_id"][len(tag) + 1:]


def promote(run, tuning_preds, preds_dir, tuning_logs, log_dir):
    """Copy the run's predictions and log to the final (untagged) names. Returns the new predictions path."""
    new_id = final_run_id(run)
    src = os.path.join(tuning_preds, f"transformer_{run['run_id']}.csv")
    dst = os.path.join(preds_dir, f"transformer_{new_id}.csv")
    with open(src, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    os.makedirs(preds_dir, exist_ok=True)
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["instance_id", "gold", "pred", "method", "run_id"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "run_id": new_id})
    with open(os.path.join(tuning_logs, f"{run['run_id']}.json"), encoding="utf-8") as f:
        log = json.load(f)
    log.update({"run_id": new_id, "promoted_from": run["run_id"]})
    log["args"]["tag"] = None
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, f"{new_id}.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    return dst


def seed_command(run, seed):
    """train.py command line that repeats the run's settings with another seed."""
    a = run["args"]
    parts = ["python methods/transformer/train.py", f"--model {a['model']}", f"--input {a['input']}",
             f"--lr {a['lr']}", f"--batch_size {a['batch_size']}", f"--epochs {a['epochs']}",
             f"--patience {a['patience']}", f"--max_len {a['max_len']}",
             f"--class_weight {a.get('class_weight', 'balanced')}", f"--seed {seed}"]
    return " ".join(parts)


def main():
    """Print the tuning table and best run, optionally promote it, and print commands for the remaining seeds."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", default="results/transformer_logs/tuning")
    ap.add_argument("--tuning_preds", default="preds/tuning")
    ap.add_argument("--promote", action="store_true", help="copy the winner to the final names as seed 1")
    ap.add_argument("--preds_dir", default="preds")
    ap.add_argument("--final_log_dir", default="results/transformer_logs")
    args = ap.parse_args()

    runs = sorted(load_runs(args.log_dir), key=lambda r: -r["best_val_f1"])
    print(" | ".join(COLUMNS))
    for r in runs:
        print(" | ".join(f"{r[c]:.4f}" if isinstance(r[c], float) and c != "lr" else str(r[c]) for c in COLUMNS))
    best = best_run(runs)
    print(f"\nbest: {best['run_id']} (val F1 {best['best_val_f1']:.4f}, epoch {best['best_epoch']})")
    print(f"final run ID: {final_run_id(best)}")
    if args.promote:
        print(f"promoted to {promote(best, args.tuning_preds, args.preds_dir, args.log_dir, args.final_log_dir)}")
    print("\nremaining seeds:")
    for seed in (2, 3):
        print("  " + seed_command(best, seed))


if __name__ == "__main__":
    main()
