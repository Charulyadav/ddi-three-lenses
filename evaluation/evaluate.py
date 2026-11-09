#!/usr/bin/env python3
"""Shared evaluation script for the DDI 2013 project (owner: Tejas).

Every number in the report comes from this script. It scores one or more
predictions files that use the team format:

    instance_id, gold, pred, method, run_id

Metrics, computed separately for every (method, run_id):
  * micro precision, recall and F1 over the four interaction types
    (mechanism, effect, advise, int). Correct "negative" answers are not
    counted, and a wrong interaction type counts as one false positive for
    the predicted type and one false negative for the gold type.
  * precision, recall, F1 and support for each of the four types
  * a 5 x 5 confusion matrix (rows = gold, columns = prediction)

Optional extra columns are summarised when present (all other extra columns
are ignored):
  * valid    1/0 or true/false: was the raw model output usable? (LLM runs)
  * seconds  inference time for that instance

When a method has several runs (for example 3 seeds), the script also
prints the mean and sample standard deviation across runs.

Usage
  python evaluation/evaluate.py predictions/*.csv
  python evaluation/evaluate.py predictions/ --out results/ --plots
  python evaluation/evaluate.py preds.csv --instances data/test.jsonl

The functions micro_scores(), per_label_scores() and confusion() can be
imported, for example for bootstrap confidence intervals.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

POSITIVE = ["mechanism", "effect", "advise", "int"]
LABELS = POSITIVE + ["negative"]
REQUIRED_COLUMNS = ["instance_id", "gold", "pred", "method", "run_id"]

# Spellings we accept and quietly map to the canonical label.
ALIASES = {
    "advice": "advise",
    "none": "negative",
    "false": "negative",
    "no_relation": "negative",
    "ddi-false": "negative",
}


class EvaluationError(ValueError):
    """Raised when a predictions file breaks the team format."""


# --------------------------------------------------------------------------
# label handling
# --------------------------------------------------------------------------
def normalise_labels(values: pd.Series, column: str) -> pd.Series:
    """Lowercase, strip and map aliases. Raise if any label is not allowed."""
    if values.isna().any():
        n = int(values.isna().sum())
        raise EvaluationError(f"{n} empty value(s) in column '{column}'. Every row needs a label.")
    out = values.astype(str).str.strip().str.lower().replace(ALIASES)
    bad = sorted(set(out) - set(LABELS))
    if bad:
        raise EvaluationError(
            f"Column '{column}' has labels that are not allowed: {bad}. "
            f"Allowed: {LABELS}."
        )
    return out


# --------------------------------------------------------------------------
# metrics (plain numpy, so they are fast enough for bootstrapping)
# --------------------------------------------------------------------------
def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def micro_scores(gold: Sequence[str], pred: Sequence[str]) -> dict:
    """Micro P/R/F1 over the four interaction types (negative is ignored)."""
    g = np.asarray(gold, dtype=object)
    p = np.asarray(pred, dtype=object)
    if g.shape != p.shape:
        raise EvaluationError("gold and pred must have the same length")
    gold_pos = np.isin(g, POSITIVE)
    pred_pos = np.isin(p, POSITIVE)
    tp = int(np.sum(pred_pos & (g == p)))
    fp = int(np.sum(pred_pos)) - tp
    fn = int(np.sum(gold_pos)) - tp
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def micro_f1(gold: Sequence[str], pred: Sequence[str]) -> float:
    """Shortcut for micro_scores(gold, pred)['f1']."""
    return micro_scores(gold, pred)["f1"]


def per_label_scores(gold: Sequence[str], pred: Sequence[str]) -> pd.DataFrame:
    """Precision, recall, F1 and support for each interaction type."""
    g = np.asarray(gold, dtype=object)
    p = np.asarray(pred, dtype=object)
    rows = []
    for label in POSITIVE:
        tp = int(np.sum((g == label) & (p == label)))
        fp = int(np.sum(p == label)) - tp
        fn = int(np.sum(g == label)) - tp
        rows.append({
            "label": label,
            "precision": _safe_div(tp, tp + fp),
            "recall": _safe_div(tp, tp + fn),
            "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
            "support": int(np.sum(g == label)),
        })
    return pd.DataFrame(rows).set_index("label")


def confusion(gold: Sequence[str], pred: Sequence[str]) -> pd.DataFrame:
    """5 x 5 confusion matrix with rows = gold and columns = prediction."""
    cm = pd.crosstab(
        pd.Categorical(list(gold), categories=LABELS),
        pd.Categorical(list(pred), categories=LABELS),
        dropna=False,
    )
    cm.index = [f"gold_{x}" for x in LABELS]
    cm.columns = [f"pred_{x}" for x in LABELS]
    return cm.astype(int)


# --------------------------------------------------------------------------
# loading and checking files
# --------------------------------------------------------------------------
def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_values=[""])
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True, dtype=False)
    if suffix == ".json":
        return pd.read_json(path, dtype=False)
    raise EvaluationError(f"Unsupported file type: {path} (use .csv, .tsv, .jsonl or .json)")


def expand_paths(paths: Iterable[str]) -> list[Path]:
    """Accept files and folders; folders contribute their .csv/.tsv/.jsonl files."""
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(x for x in p.iterdir() if x.suffix.lower() in {".csv", ".tsv", ".jsonl"}))
        elif p.exists():
            out.append(p)
        else:
            raise EvaluationError(f"File or folder not found: {p}")
    if not out:
        raise EvaluationError("No predictions files found.")
    return out


def load_predictions(paths: Iterable[str]) -> pd.DataFrame:
    """Read, check and combine predictions files."""
    frames = []
    for path in expand_paths(paths):
        df = _read_table(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise EvaluationError(f"{path}: missing column(s) {missing}. Required: {REQUIRED_COLUMNS}.")
        df = df.copy()
        df["source_file"] = path.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for col in ("instance_id", "method", "run_id"):
        df[col] = df[col].astype(str).str.strip()
        if (df[col] == "").any() or (df[col] == "nan").any():
            raise EvaluationError(f"Column '{col}' has empty values.")
    df["gold"] = normalise_labels(df["gold"], "gold")
    df["pred"] = normalise_labels(df["pred"], "pred")
    dup = df.duplicated(["method", "run_id", "instance_id"], keep=False)
    if dup.any():
        ex = df.loc[dup, ["method", "run_id", "instance_id"]].head(5).to_dict("records")
        raise EvaluationError(f"{int(dup.sum())} rows repeat the same instance within one run, e.g. {ex}")
    if "valid" in df.columns:
        raw = df["valid"]
        present = raw.notna() & (raw.astype(str).str.strip() != "")
        mapped = raw.astype(str).str.strip().str.lower().map(
            {"1": True, "true": True, "yes": True, "0": False, "false": False, "no": False}
        )
        if (present & mapped.isna()).any():
            raise EvaluationError("Column 'valid' must hold 1/0 or true/false.")
        df["valid"] = mapped.where(present)
    if "seconds" in df.columns:
        try:
            df["seconds"] = pd.to_numeric(df["seconds"].replace("", np.nan), errors="raise")
        except (ValueError, TypeError) as e:
            raise EvaluationError(f"Column 'seconds' must be numeric: {e}") from None
    return df


def check_coverage(df: pd.DataFrame, instances_path: str, id_col: str = "instance_id",
                   label_col: str = "label") -> list[str]:
    """Check every run predicts every instance exactly once, with the right gold label.

    Returns a list of problems (empty when everything matches).
    """
    ref = _read_table(Path(instances_path))
    if id_col not in ref.columns or label_col not in ref.columns:
        raise EvaluationError(
            f"{instances_path} needs columns '{id_col}' and '{label_col}' "
            f"(change them with --id-col and --label-col). Found: {list(ref.columns)}"
        )
    ref = ref[[id_col, label_col]].copy()
    ref[id_col] = ref[id_col].astype(str).str.strip()
    ref[label_col] = normalise_labels(ref[label_col], label_col)
    gold_by_id = dict(zip(ref[id_col], ref[label_col]))
    problems = []
    for (method, run), g in df.groupby(["method", "run_id"], sort=True):
        ids = set(g["instance_id"])
        missing = set(gold_by_id) - ids
        extra = ids - set(gold_by_id)
        if missing:
            problems.append(f"{method} run {run}: {len(missing)} instance(s) missing, e.g. {sorted(missing)[:3]}")
        if extra:
            problems.append(f"{method} run {run}: {len(extra)} unknown instance(s), e.g. {sorted(extra)[:3]}")
        known = g[g["instance_id"].isin(gold_by_id)]
        wrong = known[known["gold"] != known["instance_id"].map(gold_by_id)]
        if len(wrong):
            problems.append(f"{method} run {run}: {len(wrong)} row(s) with a gold label that differs "
                            f"from the instance file, e.g. {wrong['instance_id'].head(3).tolist()}")
    return problems


# --------------------------------------------------------------------------
# scoring a whole file
# --------------------------------------------------------------------------
def score_runs(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Score every (method, run_id). Returns one row per run and the confusion matrices."""
    rows, matrices = [], {}
    for (method, run), g in df.groupby(["method", "run_id"], sort=True):
        m = micro_scores(g["gold"], g["pred"])
        per = per_label_scores(g["gold"], g["pred"])
        row = {
            "method": method,
            "run_id": run,
            "n_instances": len(g),
            "micro_precision": m["precision"],
            "micro_recall": m["recall"],
            "micro_f1": m["f1"],
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
        }
        for label in POSITIVE:
            row[f"f1_{label}"] = per.loc[label, "f1"]
        if "valid" in g.columns and g["valid"].notna().any():
            row["validity_rate"] = float(g["valid"].dropna().astype(bool).mean())
        if "seconds" in g.columns and g["seconds"].notna().any():
            row["mean_seconds"] = float(g["seconds"].dropna().mean())
            row["total_seconds"] = float(g["seconds"].dropna().sum())
        rows.append(row)
        matrices[(method, run)] = {"per_label": per, "confusion": confusion(g["gold"], g["pred"])}
    return pd.DataFrame(rows), matrices


def summarise_methods(by_run: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample standard deviation across runs, for methods with 2+ runs."""
    metric_cols = [c for c in by_run.columns if c.startswith(("micro_", "f1_", "validity", "mean_seconds"))]
    out = []
    for method, g in by_run.groupby("method", sort=True):
        if len(g) < 2:
            continue
        row = {"method": method, "n_runs": len(g)}
        for c in metric_cols:
            row[f"{c}_mean"] = float(g[c].mean())
            row[f"{c}_std"] = float(g[c].std(ddof=1))
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def _fmt(x: float) -> str:
    return f"{x:.3f}"


def print_report(by_run: pd.DataFrame, matrices: dict, summary: pd.DataFrame, show_matrix: bool = True) -> None:
    for _, r in by_run.iterrows():
        key = (r["method"], r["run_id"])
        print("=" * 64)
        print(f"{r['method']}  (run {r['run_id']}, {r['n_instances']} instances)")
        print(f"  micro  P={_fmt(r['micro_precision'])}  R={_fmt(r['micro_recall'])}  "
              f"F1={_fmt(r['micro_f1'])}   (TP={r['tp']} FP={r['fp']} FN={r['fn']})")
        per = matrices[key]["per_label"]
        for label in POSITIVE:
            p = per.loc[label]
            print(f"  {label:<10} P={_fmt(p['precision'])}  R={_fmt(p['recall'])}  "
                  f"F1={_fmt(p['f1'])}  support={int(p['support'])}")
        if "validity_rate" in r and pd.notna(r.get("validity_rate")):
            print(f"  valid outputs: {r['validity_rate']:.1%}")
        if "mean_seconds" in r and pd.notna(r.get("mean_seconds")):
            print(f"  time: {r['mean_seconds']:.3f} s per instance, {r['total_seconds']:.1f} s in total")
        if show_matrix:
            print("  confusion matrix (rows = gold, columns = prediction):")
            cm = matrices[key]["confusion"].copy()
            cm.index = [i.replace("gold_", "") for i in cm.index]
            short = {"mechanism": "mech", "effect": "eff", "advise": "adv", "int": "int", "negative": "neg"}
            cm.columns = [short[c.replace("pred_", "")] for c in cm.columns]
            for line in cm.to_string().splitlines():
                print("    " + line)
    if len(summary):
        print("=" * 64)
        print("Across runs (mean ± sample std):")
        for _, s in summary.iterrows():
            print(f"  {s['method']} ({s['n_runs']} runs): micro F1 = "
                  f"{s['micro_f1_mean']:.3f} ± {s['micro_f1_std']:.3f}")


def save_outputs(out_dir: Path, by_run: pd.DataFrame, matrices: dict, summary: pd.DataFrame, plots: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_run.to_csv(out_dir / "results_by_run.csv", index=False, float_format="%.4f")
    if len(summary):
        summary.to_csv(out_dir / "results_summary.csv", index=False, float_format="%.4f")
    for (method, run), m in matrices.items():
        stem = f"{method}_run{run}".replace("/", "-").replace(" ", "_")
        m["confusion"].to_csv(out_dir / f"confusion_{stem}.csv")
        m["per_label"].to_csv(out_dir / f"per_label_{stem}.csv", float_format="%.4f")
        if plots:
            _plot_confusion(m["confusion"], out_dir / f"confusion_{stem}.png", f"{method} (run {run})")
    with open(out_dir / "results_by_run.json", "w") as f:
        json.dump(by_run.to_dict("records"), f, indent=2)


def _plot_confusion(cm: pd.DataFrame, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    data = cm.values
    ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=35, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title)
    vmax = data.max() if data.size else 0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, str(data[i, j]), ha="center", va="center",
                    color="white" if vmax and data[i, j] > vmax / 2 else "black", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score DDI predictions files with the shared team metrics.")
    ap.add_argument("predictions", nargs="+", help="predictions files or folders")
    ap.add_argument("--out", help="folder for CSV/JSON results (and PNGs with --plots)")
    ap.add_argument("--plots", action="store_true", help="also save confusion-matrix PNGs (needs --out)")
    ap.add_argument("--instances", help="instance file to check coverage and gold labels against")
    ap.add_argument("--id-col", default="instance_id", help="ID column in --instances (default: instance_id)")
    ap.add_argument("--label-col", default="label", help="label column in --instances (default: label)")
    ap.add_argument("--no-matrix", action="store_true", help="do not print confusion matrices")
    args = ap.parse_args(argv)

    try:
        df = load_predictions(args.predictions)
        if args.instances:
            problems = check_coverage(df, args.instances, args.id_col, args.label_col)
            if problems:
                print("Coverage check FAILED:", file=sys.stderr)
                for p in problems:
                    print("  - " + p, file=sys.stderr)
                return 2
            print("Coverage check passed: every run predicts every instance once, with matching gold labels.")
        by_run, matrices = score_runs(df)
        summary = summarise_methods(by_run)
    except EvaluationError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print_report(by_run, matrices, summary, show_matrix=not args.no_matrix)
    if args.out:
        save_outputs(Path(args.out), by_run, matrices, summary, args.plots)
        print(f"\nSaved results to {args.out}/")
    elif args.plots:
        print("Note: --plots needs --out, so no PNGs were saved.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
