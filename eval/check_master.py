#!/usr/bin/env python3
"""Check results/master_results.csv against the shared eval script (owner: Tejas).

For every row of the master results table, this rescores the matching
predictions file in preds/ with eval/evaluate.py and compares:
  * micro_p, micro_r, micro_f1, f1_<type>, macro_f1 and detection_f1 for single runs
  * the same columns for <group>_mean<N> rows (mean over the N seeds), plus the
    seed count and the sample std of micro F1 written in the notes
  * f1_ci_low / f1_ci_high, recomputed with methods/classical/stats.py
    (instance-level bootstrap, 2,000 resamples, seed 0) when that file exists.
    Bootstrap endpoints move by about 0.002 with another random seed or row
    order, so CI differences up to 0.004 count as bootstrap noise, not errors.
It also lists predictions files with no row, and rows with no predictions file.

Usage (repository root):
  python3 eval/check_master.py
  python3 eval/check_master.py --no-ci          # skip the bootstrap check (faster)
  python3 eval/check_master.py --out results/master_check.csv

Exit code 0 when every row matches, 1 when something needs attention.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = {"micro_p": "micro_precision", "micro_r": "micro_recall", "micro_f1": "micro_f1",
           "macro_f1": "macro_f1", "detection_f1": "detection_f1"}
SKIP_NAMES = ("smoke", "check", "dummy", "example")   # pipeline checks, not results (see .gitignore)
MEAN_ROW = re.compile(r"^(?P<group>.+)_mean(?P<n>\d+)$")
STD_IN_NOTES = re.compile(r"micro F1\s*([0-9]*\.[0-9]+)", re.IGNORECASE)


def load_eval(root: Path = ROOT):
    """Load eval/evaluate.py by file path and return it as a module."""
    spec = importlib.util.spec_from_file_location("team_evaluate", root / "eval" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_stats(root: Path = ROOT):
    """Load methods/classical/stats.py as a module, or return None if the file is missing."""
    path = root / "methods" / "classical" / "stats.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("team_stats", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prediction_files(preds_dir: Path) -> list[Path]:
    """Return the sorted .csv files in preds_dir, leaving out smoke/check/dummy/example runs."""
    return [p for p in sorted(preds_dir.glob("*.csv")) if not any(x in p.name for x in SKIP_NAMES)]


def _num(v):
    """Convert v to a float; return None if it is empty, NaN or not a number."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(x) else x


def check(master: pd.DataFrame, by_run: pd.DataFrame, seeds: pd.DataFrame, positive: list[str],
          ci: dict | None, tol: float = 0.0006, ci_tol: float = 0.004) -> pd.DataFrame:
    """Compare each row of the master table with the eval script's scores and CIs.

    Returns one row per master row (plus predictions files with no row) with a status and details.
    """
    runs = {(r["method"], r["run_id"]): r for _, r in by_run.iterrows()}
    groups = {(r["method"], r["run_group"]): r for _, r in seeds.iterrows()} if not seeds.empty else {}
    cols = dict(METRICS, **{f"f1_{l}": f"f1_{l}" for l in positive})
    rows, seen = [], set()
    for _, m in master.iterrows():
        method, run = str(m["method"]).strip(), str(m["run_id"]).strip()
        issues, notes, checked, worst = [], [], 0, 0.0
        mean = MEAN_ROW.match(run)
        if (method, run) in runs:
            ref, suffix = runs[(method, run)], ""
            seen.add((method, run))
        elif mean and (method, mean.group("group")) in groups:
            ref, suffix = groups[(method, mean.group("group"))], "_mean"
            if int(ref["n_seeds"]) != int(mean.group("n")):
                issues.append(f"{mean.group('n')} seeds in the name, {int(ref['n_seeds'])} predictions files")
            std = STD_IN_NOTES.search(str(m.get("notes", "")))
            if std:
                d = abs(float(std.group(1)) - float(ref["micro_f1_std"]))
                checked += 1
                worst = max(worst, d)
                if d > tol:
                    issues.append(f"std in notes {std.group(1)}, eval script {ref['micro_f1_std']:.4f}")
        else:
            rows.append({"method": method, "run_id": run, "status": "no predictions file", "values_checked": 0,
                         "max_difference": None, "details": "no matching file in preds/"})
            continue
        for mc, ec in cols.items():
            if mc not in master.columns:
                continue
            have, want = _num(m[mc]), ref.get(ec + suffix)
            if have is None or want is None or pd.isna(want):
                continue
            d = abs(have - float(want))
            checked += 1
            worst = max(worst, d)
            if d > tol:
                issues.append(f"{mc} {have:.4f} vs {float(want):.4f}")
        if ci is not None and not suffix and (method, run) in ci:
            lo, hi = ci[(method, run)]
            for mc, want in (("f1_ci_low", lo), ("f1_ci_high", hi)):
                have = _num(m.get(mc))
                if have is None:
                    continue
                d = abs(have - want)
                checked += 1
                if d > ci_tol:
                    issues.append(f"{mc} {have:.4f} vs {want:.4f}")
                elif d > tol:
                    notes.append(f"{mc} differs by {d:.4f} (separate bootstrap run; within noise, not an error)")
        status = "ok" if not issues else "different"
        rows.append({"method": method, "run_id": run, "status": status, "values_checked": checked,
                     "max_difference": round(worst, 4), "details": "; ".join(issues + notes)})
    for key in sorted(set(runs) - seen):
        rows.append({"method": key[0], "run_id": key[1], "status": "missing row", "values_checked": 0,
                     "max_difference": None, "details": "predictions file in preds/ but no row in the table"})
    return pd.DataFrame(rows, columns=["method", "run_id", "status", "values_checked", "max_difference", "details"])


def bootstrap_cis(stats, df: pd.DataFrame, ids: list[str], gold: list[str], n_boot: int = 2000) -> dict:
    """Return {(method, run_id): (ci_low, ci_high)} for micro F1 from a seed-0 instance bootstrap."""
    W = stats.resample_weights(len(ids), n_boot=n_boot, seed=0)
    out = {}
    for (method, run), g in df.groupby(["method", "run_id"]):
        pred = g.set_index("instance_id")["pred"].reindex(ids).tolist()
        _, lo, hi = stats.bootstrap_ci(gold, pred, W)
        out[(method, run)] = (float(lo), float(hi))
    return out


def main(argv=None) -> int:
    """Command-line entry point: check the master table and print a report. Returns the exit code."""
    ap = argparse.ArgumentParser(description="Check the master results table against eval/evaluate.py.")
    ap.add_argument("--master", default=str(ROOT / "results" / "master_results.csv"))
    ap.add_argument("--preds", default=str(ROOT / "preds"))
    ap.add_argument("--instances", help="test instance file (default: found in data/processed/)")
    ap.add_argument("--no-ci", action="store_true", help="skip the bootstrap CI check")
    ap.add_argument("--out", help="also save the check as a CSV")
    args = ap.parse_args(argv)

    ev = load_eval()
    inst = Path(args.instances) if args.instances else ev.find_instance_file(str(ROOT / "data" / "processed"))
    gold_by_id, note = ev.load_instances(Path(inst))
    frames = []
    for path in prediction_files(Path(args.preds)):
        df, _ = ev.load_predictions([str(path)])
        df, problems, _ = ev.attach_gold(df, gold_by_id, False)
        if problems:
            print(f"Skipped {path.name}: " + "; ".join(problems), file=sys.stderr)
            continue
        frames.append(df)
    if not frames:
        print("No predictions files to check.", file=sys.stderr)
        return 1
    df = pd.concat(frames, ignore_index=True)
    by_run, _ = ev.score_runs(df)
    seeds = ev.summarise_seeds(by_run)

    ci = None
    if not args.no_ci:
        stats = load_stats()
        if stats is None:
            print("methods/classical/stats.py not found, so the CIs are not checked.")
        else:
            ids = list(gold_by_id)
            ci = bootstrap_cis(stats, df, ids, [gold_by_id[i] for i in ids])

    master = pd.read_csv(args.master, dtype=str)
    result = check(master, by_run, seeds, list(ev.POSITIVE), ci)

    print(f"Gold labels: {note}")
    print(f"Checked {len(master)} rows of {args.master} against {by_run.shape[0]} predictions files"
          + ("" if ci is None else ", including the bootstrap CIs") + ".\n")
    counts = result["status"].value_counts()
    for status in ["ok", "different", "no predictions file", "missing row"]:
        if status in counts:
            print(f"  {status:<20} {int(counts[status])}")
    bad = result[result["status"] != "ok"]
    noted = result[(result["status"] == "ok") & (result["details"] != "")]
    if len(bad):
        print("\nNeeds attention:")
        for _, r in bad.iterrows():
            print(f"  {r['method']}/{r['run_id']}: {r['status']}. {r['details']}")
    if len(noted):
        diffs = [float(x) for d in noted["details"] for x in re.findall(r"differs by ([0-9.]+)", d)]
        print(f"\nFor information: {len(noted)} row(s) have CI endpoints that differ by up to {max(diffs):.4f} "
              f"from a seed-0 recomputation. That is bootstrap noise (another random draw or row order), "
              f"not an error; details in --out.")
    if not len(bad):
        print(f"\nEvery row matches the eval script ({int(result['values_checked'].sum())} values checked).")
    if args.out:
        result.to_csv(args.out, index=False)
        print(f"Saved {args.out}")
    return 0 if not len(bad) else 1


if __name__ == "__main__":
    sys.exit(main())
