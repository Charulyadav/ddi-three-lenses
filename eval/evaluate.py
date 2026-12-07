#!/usr/bin/env python3
"""Shared evaluation script for the DDI 2013 project (owner: Tejas).

Every number in the report comes from this script. It follows
docs/predictions_format: one CSV per run in preds/, named
<method>_<run_id>.csv, with the columns

    instance_id, gold, pred, method, run_id

Gold labels are read from the shared instance file, not from the
predictions file. The gold column in a predictions file is only compared
against it, and any mismatch is reported.

Metrics, for every (method, run_id):
  * micro precision, recall and F1 over the four interaction types
    (mechanism, effect, advise, int). Rows where gold and prediction are
    both "negative" are not counted. A wrong interaction type counts as one
    false positive (predicted type) and one false negative (gold type).
  * precision, recall, F1 and support for each interaction type
  * macro F1: the unweighted mean of the four per-type F1 scores, so the
    rare int class counts as much as the others
  * detection precision, recall and F1: whether an interaction is found at
    all, ignoring its type (the other official DDI 2013 score). A wrong
    interaction type still counts as a detected interaction.
  * a 5 x 5 confusion matrix (rows = gold, columns = prediction)
Runs that differ only by a _seed<N> suffix (bioclinical-modernbert_seed1,
_seed2, _seed3) are also summarised as mean and sample standard deviation.

Usage (from the repository root)
  python eval/evaluate.py                         # all files in preds/
  python eval/evaluate.py preds/llm_zeroshot-gpt.csv
  python eval/evaluate.py preds/ --out results/eval --plots
  python eval/evaluate.py preds/ --instances data/processed/<test file>

The functions micro_scores(), micro_f1(), per_label_scores(), macro_f1(),
detection_scores() and confusion() can be imported, for example for bootstrap confidence intervals:
  from eval.evaluate import micro_f1
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

POSITIVE = ["mechanism", "effect", "advise", "int"]
LABELS = POSITIVE + ["negative"]
METHODS = ["classical", "transformer", "llm"]
REQUIRED_COLUMNS = ["instance_id", "gold", "pred", "method", "run_id"]
RUN_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
SEED_SUFFIX = re.compile(r"_seed\d+$")

DEFAULT_PREDS = "preds"
DEFAULT_INSTANCE_DIR = "data/processed"
READABLE = {".csv", ".tsv", ".jsonl", ".json", ".parquet"}
ID_CANDIDATES = ["instance_id", "id", "pair_id"]
LABEL_CANDIDATES = ["label", "gold", "relation", "ddi_type", "type", "interaction"]

# Only used for the instance file, in case it stores labels in another spelling.
# Predictions files must use the exact lowercase labels.
REFERENCE_ALIASES = {"advice": "advise", "false": "negative", "none": "negative", "no_relation": "negative"}


class EvaluationError(ValueError):
    """Raised when a file breaks the team format."""


# --------------------------------------------------------------------------
# metrics (plain numpy, fast enough for bootstrapping)
# --------------------------------------------------------------------------
def _safe_div(a: float, b: float) -> float:
    """Return a / b as a float, or 0.0 when b is zero."""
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
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
    }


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


def macro_f1(gold: Sequence[str], pred: Sequence[str]) -> float:
    """Unweighted mean of the per-type F1 over the four interaction types."""
    return float(per_label_scores(gold, pred)["f1"].mean())


def detection_scores(gold: Sequence[str], pred: Sequence[str]) -> dict:
    """Detection P/R/F1: an interaction found or not, whatever its type."""
    g = np.asarray(gold, dtype=object)
    p = np.asarray(pred, dtype=object)
    if g.shape != p.shape:
        raise EvaluationError("gold and pred must have the same length")
    gold_pos = np.isin(g, POSITIVE)
    pred_pos = np.isin(p, POSITIVE)
    tp = int(np.sum(gold_pos & pred_pos))
    fp = int(np.sum(pred_pos & ~gold_pos))
    fn = int(np.sum(gold_pos & ~pred_pos))
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
    }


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
# reading files
# --------------------------------------------------------------------------
def read_table(path: Path) -> pd.DataFrame:
    """Read a .csv, .tsv, .jsonl, .json or .parquet file into a DataFrame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_values=[""])
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True, dtype=False)
    if suffix == ".json":
        return pd.read_json(path, dtype=False)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise EvaluationError(f"Unsupported file type: {path}")


def _check_labels_exact(values: pd.Series, where: str) -> None:
    """Predictions files must use the exact lowercase labels."""
    vals = values.astype(object)
    bad_mask = ~vals.isin(LABELS)
    if bad_mask.any():
        bad = sorted({str(v) for v in vals[bad_mask]})
        hints = []
        for b in bad[:5]:
            fixed = REFERENCE_ALIASES.get(b.strip().lower(), b.strip().lower())
            if fixed in LABELS:
                hints.append(f"'{b}' should be '{fixed}'")
        msg = f"{where}: {int(bad_mask.sum())} label(s) are not allowed: {bad[:8]}. Allowed: {LABELS}."
        if hints:
            msg += " Hint: " + "; ".join(hints) + "."
        raise EvaluationError(msg)


def _normalise_reference_labels(values: pd.Series, where: str) -> pd.Series:
    """Lowercase and map label aliases in the instance file; raise on empty or unknown labels."""
    if values.isna().any():
        raise EvaluationError(f"{where}: {int(values.isna().sum())} empty label(s).")
    out = values.astype(str).str.strip().str.lower().replace(REFERENCE_ALIASES)
    bad = sorted(set(out) - set(LABELS))
    if bad:
        raise EvaluationError(f"{where}: unexpected labels {bad}. Allowed: {LABELS}.")
    return out


def expand_paths(paths: Iterable[str]) -> list[Path]:
    """Accept files and folders; a folder contributes its .csv files."""
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(x for x in p.iterdir() if x.suffix.lower() == ".csv"))
        elif p.exists():
            out.append(p)
        else:
            raise EvaluationError(f"File or folder not found: {p}")
    if not out:
        raise EvaluationError("No predictions files found.")
    return out


def load_predictions(paths: Iterable[str]) -> tuple[pd.DataFrame, list[str]]:
    """Read and check predictions files. Returns the combined table and warnings."""
    frames, warnings = [], []
    for path in expand_paths(paths):
        df = read_table(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise EvaluationError(f"{path.name}: missing column(s) {missing}. Required, in order: {REQUIRED_COLUMNS}.")
        if list(df.columns[:5]) != REQUIRED_COLUMNS:
            warnings.append(f"{path.name}: columns are not in the agreed order {REQUIRED_COLUMNS}.")
        for col in REQUIRED_COLUMNS:
            if df[col].isna().any():
                raise EvaluationError(f"{path.name}: {int(df[col].isna().sum())} empty value(s) in column '{col}'.")
        df = df[REQUIRED_COLUMNS].copy()
        for col in ("instance_id", "method", "run_id"):
            df[col] = df[col].astype(str).str.strip()
        bad_methods = sorted(set(df["method"]) - set(METHODS))
        if bad_methods:
            raise EvaluationError(f"{path.name}: method must be one of {METHODS}, found {bad_methods}.")
        bad_runs = sorted(r for r in set(df["run_id"]) if not RUN_ID_PATTERN.match(r))
        if bad_runs:
            raise EvaluationError(f"{path.name}: run_id must be lowercase with no spaces, found {bad_runs}.")
        _check_labels_exact(df["pred"], f"{path.name}, column 'pred'")
        _check_labels_exact(df["gold"], f"{path.name}, column 'gold'")
        runs = df[["method", "run_id"]].drop_duplicates()
        if len(runs) > 1:
            warnings.append(f"{path.name}: holds {len(runs)} runs; the format asks for one file per run.")
        elif len(runs) == 1:
            expected = f"{runs.iloc[0]['method']}_{runs.iloc[0]['run_id']}.csv"
            if path.name != expected:
                warnings.append(f"{path.name}: expected the file name {expected}.")
        df["source_file"] = path.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    dup = df.duplicated(["method", "run_id", "instance_id"], keep=False)
    if dup.any():
        ex = df.loc[dup, ["method", "run_id", "instance_id"]].head(3).to_dict("records")
        raise EvaluationError(f"{int(dup.sum())} rows repeat an instance_id within one run, e.g. {ex}.")
    return df, warnings


# --------------------------------------------------------------------------
# the instance file (source of the gold labels)
# --------------------------------------------------------------------------
def _detect(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    """Return the first candidate column name present in columns, or None."""
    for c in candidates:
        if c in columns:
            return c
    return None


def load_instances(path: Path, id_col: str | None = None, label_col: str | None = None,
                   split: str | None = "test") -> tuple[dict, str]:
    """Return {instance_id: gold label} and a one-line note on what was read."""
    df = read_table(path)
    id_col = id_col or _detect(df.columns, ID_CANDIDATES)
    label_col = label_col or _detect(df.columns, LABEL_CANDIDATES)
    if id_col not in df.columns or label_col not in df.columns:
        raise EvaluationError(
            f"{path}: could not find the ID and label columns. Found {list(df.columns)}. "
            f"Pass them with --id-col and --label-col."
        )
    note = f"gold labels from {path} (columns '{id_col}' and '{label_col}'"
    if split and "split" in df.columns and (df["split"].astype(str) == split).any():
        df = df[df["split"].astype(str) == split]
        note += f", split = {split}"
    note += f", {len(df)} instances)"
    ids = df[id_col].astype(str).str.strip()
    if ids.duplicated().any():
        raise EvaluationError(f"{path}: instance IDs repeat, e.g. {ids[ids.duplicated()].head(3).tolist()}.")
    labels = _normalise_reference_labels(df[label_col], f"{path}, column '{label_col}'")
    return dict(zip(ids, labels)), note


def find_instance_file(folder: str = DEFAULT_INSTANCE_DIR) -> Path:
    """Find the test instance file in data/processed when --instances is not given."""
    base = Path(folder)
    if not base.is_dir():
        raise EvaluationError(f"No --instances given and {folder}/ does not exist. Pass --instances <test file>.")
    candidates = sorted(p for p in base.rglob("*") if p.suffix.lower() in READABLE and "test" in p.name.lower())
    usable = []
    for p in candidates:
        try:
            cols = read_table(p).columns
        except Exception:
            continue
        if _detect(cols, ID_CANDIDATES) and _detect(cols, LABEL_CANDIDATES):
            usable.append(p)
    if not usable:
        raise EvaluationError(f"Could not find a test instance file in {folder}/. Pass --instances <test file>.")
    return usable[0]


def attach_gold(df: pd.DataFrame, gold_by_id: dict, allow_partial: bool = False) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Replace each row's gold with the instance file's label and check coverage.

    Returns (table, problems, warnings). Problems stop the scoring.
    """
    problems, warnings = [], []
    ref_ids = set(gold_by_id)
    for (method, run), g in df.groupby(["method", "run_id"], sort=True):
        ids = set(g["instance_id"])
        unknown = ids - ref_ids
        missing = ref_ids - ids
        if unknown:
            problems.append(f"{method} {run}: {len(unknown)} instance_id(s) not in the instance file, e.g. {sorted(unknown)[:3]}")
        if missing:
            msg = f"{method} {run}: {len(missing)} of {len(ref_ids)} test instances have no prediction, e.g. {sorted(missing)[:3]}"
            (warnings if allow_partial else problems).append(msg)
    out = df.copy()
    ref = out["instance_id"].map(gold_by_id)
    mismatch = ref.notna() & (ref != out["gold"])
    if mismatch.any():
        ex = out.loc[mismatch, "instance_id"].head(3).tolist()
        warnings.append(f"{int(mismatch.sum())} row(s) have a gold column that differs from the instance file, e.g. {ex}. "
                        f"Scores use the instance file.")
    out["gold"] = ref.where(ref.notna(), out["gold"])
    return out, problems, warnings


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def score_runs(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Score every (method, run_id). Returns one row per run and per-run details."""
    rows, details = [], {}
    for (method, run), g in df.groupby(["method", "run_id"], sort=True):
        m = micro_scores(g["gold"], g["pred"])
        per = per_label_scores(g["gold"], g["pred"])
        row = {
            "method": method, "run_id": run, "n_instances": len(g),
            "micro_precision": m["precision"], "micro_recall": m["recall"], "micro_f1": m["f1"],
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
        }
        for label in POSITIVE:
            row[f"f1_{label}"] = per.loc[label, "f1"]
        d = detection_scores(g["gold"], g["pred"])
        row["macro_f1"] = float(per["f1"].mean())
        row["detection_precision"], row["detection_recall"], row["detection_f1"] = d["precision"], d["recall"], d["f1"]
        rows.append(row)
        details[(method, run)] = {"per_label": per, "confusion": confusion(g["gold"], g["pred"])}
    return pd.DataFrame(rows), details


def summarise_seeds(by_run: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample std for runs that differ only by a _seed<N> suffix."""
    if by_run.empty:
        return pd.DataFrame()
    tmp = by_run.copy()
    tmp["has_seed"] = tmp["run_id"].str.contains(SEED_SUFFIX)
    tmp["run_group"] = tmp["run_id"].str.replace(SEED_SUFFIX, "", regex=True)
    metric_cols = [c for c in by_run.columns if c.startswith(("micro_", "f1_", "macro_", "detection_"))]
    out = []
    for (method, group), g in tmp[tmp["has_seed"]].groupby(["method", "run_group"], sort=True):
        if len(g) < 2:
            continue
        row = {"method": method, "run_group": group, "n_seeds": len(g)}
        for c in metric_cols:
            row[f"{c}_mean"] = float(g[c].mean())
            row[f"{c}_std"] = float(g[c].std(ddof=1))
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
SHORT = {"mechanism": "mech", "effect": "eff", "advise": "adv", "int": "int", "negative": "neg"}


def print_report(by_run: pd.DataFrame, details: dict, seeds: pd.DataFrame, show_matrix: bool = True) -> None:
    """Print each run's scores, per-label results and confusion matrix, then the seed averages."""
    for _, r in by_run.iterrows():
        key = (r["method"], r["run_id"])
        print("=" * 66)
        print(f"{r['method']} / {r['run_id']}   ({r['n_instances']} instances)")
        print(f"  micro  P={r['micro_precision']:.3f}  R={r['micro_recall']:.3f}  F1={r['micro_f1']:.3f}"
              f"   (TP={r['tp']} FP={r['fp']} FN={r['fn']})")
        print(f"  macro F1={r['macro_f1']:.3f}   detection P={r['detection_precision']:.3f}  "
              f"R={r['detection_recall']:.3f}  F1={r['detection_f1']:.3f}")
        per = details[key]["per_label"]
        for label in POSITIVE:
            p = per.loc[label]
            print(f"  {label:<10} P={p['precision']:.3f}  R={p['recall']:.3f}  F1={p['f1']:.3f}  support={int(p['support'])}")
        if show_matrix:
            print("  confusion matrix (rows = gold, columns = prediction):")
            cm = details[key]["confusion"].copy()
            cm.index = [i.replace("gold_", "") for i in cm.index]
            cm.columns = [SHORT[c.replace("pred_", "")] for c in cm.columns]
            for line in cm.to_string().splitlines():
                print("    " + line)
    if len(seeds):
        print("=" * 66)
        print("Across seeds (mean ± sample std):")
        for _, s in seeds.iterrows():
            print(f"  {s['method']} / {s['run_group']} ({s['n_seeds']} seeds): micro F1 = "
                  f"{s['micro_f1_mean']:.3f} ± {s['micro_f1_std']:.3f}, macro F1 = {s['macro_f1_mean']:.3f}, "
                  f"detection F1 = {s['detection_f1_mean']:.3f}")


def save_outputs(out_dir: Path, by_run: pd.DataFrame, details: dict, seeds: pd.DataFrame, plots: bool) -> None:
    """Save the per-run results, seed summary, confusion matrices and per-label scores to out_dir.

    With plots=True, also saves a confusion-matrix PNG per run.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    by_run.to_csv(out_dir / "results_by_run.csv", index=False, float_format="%.4f")
    with open(out_dir / "results_by_run.json", "w") as f:
        json.dump(by_run.to_dict("records"), f, indent=2)
    if len(seeds):
        seeds.to_csv(out_dir / "results_seeds.csv", index=False, float_format="%.4f")
    for (method, run), d in details.items():
        stem = f"{method}_{run}"
        d["confusion"].to_csv(out_dir / f"confusion_{stem}.csv")
        d["per_label"].to_csv(out_dir / f"per_label_{stem}.csv", float_format="%.4f")
        if plots:
            _plot_confusion(d["confusion"], out_dir / f"confusion_{stem}.png", f"{method} / {run}")


def _plot_confusion(cm: pd.DataFrame, path: Path, title: str) -> None:
    """Draw the confusion matrix as a heatmap with counts and save it as a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = cm.values
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=35, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title)
    vmax = data.max() if data.size else 0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, str(data[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if vmax and data[i, j] > vmax / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: load, check and score predictions files. Returns the exit code."""
    ap = argparse.ArgumentParser(description="Score DDI predictions files with the shared team metrics.")
    ap.add_argument("predictions", nargs="*", default=[DEFAULT_PREDS],
                    help="predictions files or folders (default: preds/)")
    ap.add_argument("--instances", help=f"instance file with the gold labels (default: the test file found in {DEFAULT_INSTANCE_DIR}/)")
    ap.add_argument("--id-col", help="ID column in the instance file (default: detected)")
    ap.add_argument("--label-col", help="label column in the instance file (default: detected)")
    ap.add_argument("--split", default="test", help="if the instance file has a 'split' column, keep this split (default: test)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="score runs that cover only some instances (for dry runs); missing rows become warnings")
    ap.add_argument("--gold-from-preds", action="store_true",
                    help="use the gold column of the predictions files instead of an instance file (quick checks only)")
    ap.add_argument("--out", help="folder for CSV/JSON results (and PNGs with --plots)")
    ap.add_argument("--plots", action="store_true", help="also save confusion-matrix PNGs (needs --out)")
    ap.add_argument("--no-matrix", action="store_true", help="do not print confusion matrices")
    args = ap.parse_args(argv)

    try:
        df, warnings = load_predictions(args.predictions)
        if args.gold_from_preds:
            warnings.append("Using the gold column of the predictions files. Official scores must use the instance file.")
        else:
            path = Path(args.instances) if args.instances else find_instance_file()
            gold_by_id, note = load_instances(path, args.id_col, args.label_col, args.split)
            print(f"Using {note}.")
            df, problems, more = attach_gold(df, gold_by_id, args.allow_partial)
            warnings.extend(more)
            if problems:
                for w in warnings:
                    print("Warning: " + w, file=sys.stderr)
                print("Coverage check failed:", file=sys.stderr)
                for p in problems:
                    print("  - " + p, file=sys.stderr)
                return 2
        by_run, details = score_runs(df)
        seeds = summarise_seeds(by_run)
    except EvaluationError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    for w in warnings:
        print("Warning: " + w, file=sys.stderr)
    print_report(by_run, details, seeds, show_matrix=not args.no_matrix)
    if args.out:
        save_outputs(Path(args.out), by_run, details, seeds, args.plots)
        print(f"\nSaved results to {args.out}/")
    elif args.plots:
        print("Note: --plots needs --out, so no PNGs were saved.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
