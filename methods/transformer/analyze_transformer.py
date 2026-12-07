"""Day 4-5 analysis of the transformer runs (CPU only, reads prediction files).

Writes to results/transformer_analysis/:
  summary_by_group.csv      every transformer seed group in preds/: mean/std of micro P/R/F1 and per-class F1
  two_by_two.csv            architecture x domain (4 models, entity markers)
  markers_vs_placeholders.csv
  learning_curve.csv        main model on the shared subsets (preds/transformer_analysis/*_lc*), plus 100%,
                            for two protocols: fixed 5 epochs, and matched optimizer steps (tag "steps")
  epochs_check.csv          same model and seeds with 5 vs 10 max epochs (tag "ep10"), if those runs exist
  coverage_buckets.csv      F1 by how many target drugs were seen in training, for EVERY run in preds/
                            (classical, transformer, LLM), with 95% bootstrap CIs
  name_swap.csv             prediction flips and F1 change on the name-swapped test set

All scores use the shared eval script's metric functions (eval/evaluate.py) and the team's
bootstrap code (methods/classical/stats.py).

Run from the repo root:
  python methods/transformer/analyze_transformer.py
"""
import argparse
import csv
import glob
import importlib.util
import json
import os
import re
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "methods", "classical"))
from data import read_jsonl, split_train_val  # noqa: E402
from memorization import coverage, coverage_buckets, interaction_pairs, target_names  # noqa: E402
import stats  # noqa: E402  (methods/classical/stats.py)

# load eval/evaluate.py by path (the name "evaluate" clashes with a pip package)
_spec = importlib.util.spec_from_file_location("team_eval", os.path.join(REPO, "eval", "evaluate.py"))
team_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(team_eval)

POSITIVE = team_eval.POSITIVE
MAIN = "bioclinical-modernbert"
TWO_BY_TWO = [  # (model key, architecture, domain)
    ("bert", "BERT", "general"), ("biobert", "BERT", "biomedical"),
    ("modernbert", "ModernBERT", "general"), ("bioclinical-modernbert", "ModernBERT", "biomedical")]
SEED_RE = re.compile(r"_seed(\d+)$")
LC_PROTOCOLS = [("fixed 5 epochs", ""), ("matched steps", "steps_")]  # (name, run ID prefix)
EPOCH_TAG = "ep10"  # ModernBERT-base rerun with a 10-epoch budget


def read_preds(path):
    """Read a predictions CSV. Returns ({instance_id: predicted label}, method name of the file)."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["instance_id"]: r["pred"] for r in rows}, rows[0]["method"] if rows else ""


def scores(gold, pred):
    """Micro P/R/F1 and per-class F1 (keys f1_<label>) of predictions against the gold labels."""
    m = team_eval.micro_scores(gold, pred)
    out = {"p": m["precision"], "r": m["recall"], "f1": m["f1"]}
    per = team_eval.per_label_scores(gold, pred)
    for lab in POSITIVE:
        out[f"f1_{lab}"] = float(per.loc[lab, "f1"])
    return out


def mean_std(values):
    """Mean and sample std of the values, rounded to 4 places (blank strings when not computable)."""
    values = list(values)
    if not values:
        return "", ""
    return round(statistics.mean(values), 4), (round(statistics.stdev(values), 4) if len(values) > 1 else "")


def write_csv(path, rows):
    """Write a list of dict rows to a CSV, using the union of their keys as columns (no file if empty)."""
    if not rows:
        return
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def show(title, rows, cols):
    """Print the given columns of the rows as a simple table under a title."""
    if not rows:
        return
    print(f"\n== {title}")
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r.get(c, "")) for c in cols))


def group_runs(paths, test_ids, gold):
    """{group: [(seed, run_id, preds dict)]} for files named <method>_<group>_seed<N>.csv."""
    groups = defaultdict(list)
    for p in paths:
        run_id = os.path.basename(p)[len("transformer_"):-4]
        m = SEED_RE.search(run_id)
        if not m:
            continue
        preds, _ = read_preds(p)
        if set(preds) != set(test_ids):
            print(f"skip {p}: not a full test-set predictions file")
            continue
        groups[run_id[:m.start()]].append((int(m.group(1)), run_id, preds))
    return groups


def summarize_group(name, runs, test_ids, gold):
    """One summary row for a seed group: mean and std of micro P/R/F1 and per-class F1 over its seeds."""
    per_run = [scores(gold, [preds[i] for i in test_ids]) for _, _, preds in runs]
    row = {"group": name, "n_seeds": len(runs), "seeds": " ".join(str(s) for s, _, _ in sorted(runs))}
    for k in ["p", "r", "f1"] + [f"f1_{lab}" for lab in POSITIVE]:
        row[f"{k}_mean"], row[f"{k}_std"] = mean_std(r[k] for r in per_run)
    return row


def main():
    """Build every analysis table from the prediction files and write the CSVs to --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_dir", default="preds")
    ap.add_argument("--analysis_dir", default="preds/transformer_analysis")
    ap.add_argument("--log_dir", default="results/transformer_logs")
    ap.add_argument("--swap_file", default="data/analysis/name_swap_test.jsonl")
    ap.add_argument("--out", default="results/transformer_analysis")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    test = read_jsonl("data/processed/ddi_test_instances.jsonl")
    test_ids = [x["instance_id"] for x in test]
    gold_by_id = {x["instance_id"]: x["label"] for x in test}
    gold = [gold_by_id[i] for i in test_ids]

    # ---------- seed groups in preds/ ----------
    groups = group_runs(sorted(glob.glob(os.path.join(args.preds_dir, "transformer_*.csv"))), test_ids, gold)
    summary = {g: summarize_group(g, runs, test_ids, gold) for g, runs in sorted(groups.items())}
    write_csv(os.path.join(args.out, "summary_by_group.csv"), list(summary.values()))
    cols = ["group", "n_seeds", "f1_mean", "f1_std", "p_mean", "r_mean", "f1_int_mean"]
    show("seed groups (test micro F1)", list(summary.values()), cols)

    rows = []
    for key, arch, domain in TWO_BY_TWO:
        s = summary.get(f"{key}_markers")
        if s:
            rows.append({"model": key, "architecture": arch, "pretraining": domain, **s})
    write_csv(os.path.join(args.out, "two_by_two.csv"), rows)
    show("architecture x domain (entity markers)", rows, ["model", "architecture", "pretraining"] + cols[1:])

    rows = [summary[g] for g in (f"{MAIN}_markers", f"{MAIN}_placeholder") if g in summary]
    write_csv(os.path.join(args.out, "markers_vs_placeholders.csv"), rows)
    show("markers vs placeholders (main model)", rows, cols)

    # ---------- learning curve ----------
    # two protocols on the same subsets: fixed 5 epochs (Day 5) and matched optimizer steps
    # (tag "steps": more epochs for smaller subsets, see data.matched_step_epochs)
    def log_of(run_id):
        """Training log (JSON) of a run, or an empty dict if the run has no log file."""
        path = os.path.join(args.log_dir, f"{run_id}.json")
        return json.load(open(path)) if os.path.exists(path) else {}

    lc_rows = []
    for protocol, prefix in LC_PROTOCOLS:
        found = sorted(glob.glob(os.path.join(args.analysis_dir, f"transformer_{prefix}{MAIN}_markers_lc*_seed*.csv")))
        if not found:
            continue
        for p in found:
            run_id = os.path.basename(p)[len("transformer_"):-4]
            m = re.search(r"_lc(\d+)s(\d+)_seed(\d+)$", run_id)
            preds, _ = read_preds(p)
            log = log_of(run_id)
            lc_rows.append({"protocol": protocol, "pct": int(m.group(1)), "subset_seed": int(m.group(2)),
                            "train_seed": int(m.group(3)), "n_train": log.get("train_sizes", {}).get("train_used", ""),
                            "max_epochs": log.get("args", {}).get("epochs", ""), "best_epoch": log.get("best_epoch", ""),
                            "run_id": run_id, **scores(gold, [preds[i] for i in test_ids])})
        for seed, run_id, preds in sorted(groups.get(f"{MAIN}_markers", [])):  # 100%: same runs for both
            log = log_of(run_id)
            lc_rows.append({"protocol": protocol, "pct": 100, "subset_seed": "", "train_seed": seed, "n_train": 25478,
                            "max_epochs": log.get("args", {}).get("epochs", ""), "best_epoch": log.get("best_epoch", ""),
                            "run_id": run_id, **scores(gold, [preds[i] for i in test_ids])})
    lc_rows.sort(key=lambda r: (r["protocol"], r["pct"], str(r["subset_seed"]), r["train_seed"]))
    lc_summary = []
    for protocol, pct in sorted({(r["protocol"], r["pct"]) for r in lc_rows}):
        sel = [r for r in lc_rows if r["protocol"] == protocol and r["pct"] == pct]
        f1m, f1s = mean_std(r["f1"] for r in sel)
        lc_summary.append({"protocol": protocol, "pct": pct, "n_runs": len(sel), "f1_mean": f1m, "f1_std": f1s,
                           "n_train": sel[0]["n_train"], "max_epochs": sel[0]["max_epochs"],
                           "best_epoch_mean": round(statistics.mean(r["best_epoch"] for r in sel if r["best_epoch"] != ""), 1)
                           if any(r["best_epoch"] != "" for r in sel) else ""})
    write_csv(os.path.join(args.out, "learning_curve.csv"),
              [{**r, "level": "run"} for r in lc_rows] + [{**r, "level": "mean"} for r in lc_summary])
    show("learning curve (main model, markers)", lc_summary,
         ["protocol", "pct", "n_train", "max_epochs", "best_epoch_mean", "n_runs", "f1_mean", "f1_std"])

    # ---------- epoch budget check: same model and seeds, 5 vs 10 max epochs ----------
    ep_rows = []
    for g in sorted(groups):
        if not g.startswith(f"{EPOCH_TAG}_"):
            continue
        base = g[len(EPOCH_TAG) + 1:]
        for name in (base, g):
            if name in summary:
                runs = groups[name]
                best = [log_of(r).get("best_epoch") for _, r, _ in runs]
                ep_rows.append({**summary[name], "max_epochs": log_of(runs[0][1]).get("args", {}).get("epochs", ""),
                                "best_epochs": " ".join(str(b) for b in best)})
    if ep_rows:
        write_csv(os.path.join(args.out, "epochs_check.csv"), ep_rows)
        show("epoch budget check (5 vs 10 max epochs)", ep_rows,
             ["group", "max_epochs", "best_epochs", "n_seeds", "f1_mean", "f1_std", "f1_int_mean"])

    # ---------- coverage buckets, every run in preds/ ----------
    train, _, _ = split_train_val(read_jsonl("data/processed/ddi_train_instances.jsonl"), "data/splits/val_docs.txt")
    cov = coverage(test, target_names(train), interaction_pairs(train))
    bucket_ids = coverage_buckets(test_ids, cov)
    cov_rows = []
    for p in sorted(glob.glob(os.path.join(args.preds_dir, "*.csv"))):
        preds, method = read_preds(p)
        if set(preds) != set(test_ids):
            continue
        run_id = os.path.basename(p)[len(method) + 1:-4]
        if "smoke" in run_id or "check" in run_id:  # pipeline checks, not results
            continue
        for b, ids in bucket_ids.items():
            g = [gold_by_id[i] for i in ids]
            pr = [preds[i] for i in ids]
            W = stats.resample_weights(len(ids), n_boot=args.n_boot, seed=0)
            f1, lo, hi = stats.bootstrap_ci(g, pr, W)
            cov_rows.append({"method": method, "run_id": run_id, "bucket": b, "n_pairs": len(ids),
                             "n_interactions": sum(x != "negative" for x in g),
                             "f1": round(f1, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    # seed-group means
    by_group = defaultdict(list)
    for r in cov_rows:
        m = SEED_RE.search(r["run_id"])
        if m:
            by_group[(r["method"], r["run_id"][:m.start()], r["bucket"])].append(r)
    for (method, grp, b), rs in sorted(by_group.items()):
        if len(rs) < 2:
            continue
        f1m, f1s = mean_std(r["f1"] for r in rs)
        cov_rows.append({"method": method, "run_id": f"{grp} (mean of {len(rs)} seeds)", "bucket": b,
                         "n_pairs": rs[0]["n_pairs"], "n_interactions": rs[0]["n_interactions"],
                         "f1": f1m, "f1_std": f1s})
    write_csv(os.path.join(args.out, "coverage_buckets.csv"), cov_rows)
    show("coverage buckets (seed-group means and single runs)",
         [r for r in cov_rows if r["bucket"] != "all" and ("mean of" in str(r["run_id"]) or r["method"] != "transformer")],
         ["method", "run_id", "bucket", "n_interactions", "f1", "f1_std", "ci_low", "ci_high"])

    # ---------- name swap ----------
    swap = {x["instance_id"]: x for x in read_jsonl(args.swap_file)} if os.path.exists(args.swap_file) else {}
    swapped_ids = [i for i in test_ids if swap.get(i, {}).get("swapped")]
    ns_rows = []
    for p in sorted(glob.glob(os.path.join(args.analysis_dir, "transformer_*_nameswap.csv"))):
        run_id = os.path.basename(p)[len("transformer_"):-len("_nameswap.csv")]
        orig_path = os.path.join(args.preds_dir, f"transformer_{run_id}.csv")
        if not os.path.exists(orig_path):
            continue
        orig, _ = read_preds(orig_path)
        new, _ = read_preds(p)
        row = {"run_id": run_id, "n_swapped": len(swapped_ids)}
        for name, ids in (("all", swapped_ids),
                          ("gold interaction", [i for i in swapped_ids if gold_by_id[i] != "negative"]),
                          ("both drugs seen", [i for i in swapped_ids if cov[i]["n_seen"] == 2]),
                          ("not both seen", [i for i in swapped_ids if cov[i]["n_seen"] < 2])):
            row[f"flip_rate_{name}"] = round(sum(orig[i] != new[i] for i in ids) / max(1, len(ids)), 4)
        g = [gold_by_id[i] for i in swapped_ids]
        f_orig = team_eval.micro_scores(g, [orig[i] for i in swapped_ids])["f1"]
        f_new = team_eval.micro_scores(g, [new[i] for i in swapped_ids])["f1"]
        row.update({"f1_original": round(f_orig, 4), "f1_swapped": round(f_new, 4), "f1_change": round(f_new - f_orig, 4)})
        ns_rows.append(row)
    by_group = defaultdict(list)
    for r in ns_rows:
        m = SEED_RE.search(r["run_id"])
        by_group[r["run_id"][:m.start()] if m else r["run_id"]].append(r)
    ns_summary = []
    for grp, rs in sorted(by_group.items()):
        out = {"run_id": f"{grp} (mean of {len(rs)} seeds)"}
        for k in [k for k in rs[0] if k.startswith(("flip_rate", "f1_"))]:
            out[k], out[k + "_std"] = mean_std(r[k] for r in rs)
        ns_summary.append(out)
    write_csv(os.path.join(args.out, "name_swap.csv"), ns_rows + ns_summary)
    show("name swap (flip rate = share of swapped pairs whose prediction changed)", ns_summary,
         ["run_id", "flip_rate_all", "flip_rate_gold interaction", "flip_rate_both drugs seen",
          "flip_rate_not both seen", "f1_original", "f1_swapped", "f1_change", "f1_change_std"])


if __name__ == "__main__":
    main()
