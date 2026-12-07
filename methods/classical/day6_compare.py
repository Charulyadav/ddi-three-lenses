"""Day 6: cross-method comparison (classical vs transformer vs LLM).

Runs are named as <method>:<run_id> and read from preds/<method>_<run_id>.csv.
A run_id may also be a seed group (e.g. bioclinical-modernbert): it then expands
to every preds/<method>_<group>_seed<N>.csv, and each seed is tested separately.

  1. significance  95% bootstrap CI of micro F1 per run (pair- and document-level)
                   and paired bootstrap tests for every pair of methods
                   (methods/classical/stats.py, same metric as eval/evaluate.py).
  2. who_is_right  (one run per method; for a seed group, the median-F1 seed)
                   for every test pair, which methods get it right: counts per
                   pattern (all / two / one / none), per gold label, plus lists of
                   the pairs only one method gets right and that no method gets right;
                   pairwise agreement (raw and Cohen's kappa); F1 per method on the
                   Day 5 subsets (negation, other drugs, long sentences, MedLine, ...).
  3. ensemble      (optional) majority vote of the three methods. Tie-break fixed in
                   advance, not tuned on test: if all three disagree, take the
                   prediction of the first run given on the command line.

All scores use eval/evaluate.py's micro_scores; files are first checked with its
load_predictions (format) and attach_gold (coverage).

Usage (repo root):
  .venv/bin/python methods/classical/day6_compare.py \
      --runs classical:xgboost_weighted transformer:<run_id or seed group> llm:<run_id>
Options: --preds-dir DIR (default preds/), --out DIR (default results/comparison/),
         --n-boot N (default 2000), --skip-ensemble
"""
import argparse
import csv
import glob
import itertools
import json
import os
import re
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import LABELS, REPO  # noqa: E402
from preprocess import load_instances, load_parsed  # noqa: E402
import stats  # noqa: E402
from subsets import test_subsets  # noqa: E402

sys.path.insert(0, REPO)
from eval.evaluate import attach_gold, load_predictions, micro_scores  # noqa: E402

POSITIVE = LABELS[:4]


# --------------------------------------------------------------------------
def expand_runs(specs, preds_dir):
    """['transformer:bert_seed1', 'transformer:modernbert', ...] -> [(method, run_id, path), ...]"""
    out = []
    for spec in specs:
        method, run = spec.split(":", 1)
        path = os.path.join(preds_dir, f"{method}_{run}.csv")
        if os.path.exists(path):
            out.append((method, run, path))
            continue
        seeds = sorted(glob.glob(os.path.join(preds_dir, f"{method}_{run}_seed*.csv")),
                       key=lambda p: int(re.search(r"_seed(\d+)\.csv$", p).group(1)))
        if not seeds:
            raise SystemExit(f"No predictions for {spec}: expected {path} or {method}_{run}_seed<N>.csv")
        out += [(method, os.path.basename(p)[len(method) + 1:-4], p) for p in seeds]
    return out


def load_runs(runs, test):
    """Load each run's predictions, check format and coverage against the test gold labels.

    Returns {'method:run_id': {instance_id: pred}}.
    """
    gold_by_id = {i: r["label"] for i, r in test.items()}
    preds = {}
    for method, run_id, path in runs:
        df, warnings = load_predictions([path])
        df, problems, w2 = attach_gold(df, gold_by_id)
        if problems:
            raise SystemExit(f"{os.path.basename(path)}: " + "; ".join(problems))
        for w in warnings + w2:
            print("warning:", w)
        preds[f"{method}:{run_id}"] = dict(zip(df["instance_id"], df["pred"]))
    return preds


def write_csv(path, rows):
    """Write a list of row dicts to a CSV file (header from the first row); do nothing if it is empty."""
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def kappa(a, b):
    """Return (raw agreement, Cohen's kappa) between two lists of labels."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == l)) * float(np.mean(b == l)) for l in LABELS)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


# --------------------------------------------------------------------------
def significance(preds, ids, gold, docs, out, n_boot):
    """Write bootstrap CIs of micro F1 for every run and paired bootstrap tests between runs of different methods."""
    W_inst = stats.resample_weights(len(ids), n_boot=n_boot, seed=0)
    W_doc = stats.resample_weights(len(ids), groups=docs, n_boot=n_boot, seed=0)
    P = {k: [v[i] for i in ids] for k, v in preds.items()}

    ci = []
    for k, p in P.items():
        f1, lo, hi = stats.bootstrap_ci(gold, p, W_inst)
        _, dlo, dhi = stats.bootstrap_ci(gold, p, W_doc)
        s = micro_scores(gold, p)
        ci.append({"run": k, "micro_p": round(s["precision"], 4), "micro_r": round(s["recall"], 4),
                   "micro_f1": round(f1, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                   "doc_ci_low": round(dlo, 4), "doc_ci_high": round(dhi, 4)})
        print(f"  {k:45s} F1 {f1:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  (documents [{dlo:.4f}, {dhi:.4f}])")
    write_csv(os.path.join(out, "bootstrap_ci.csv"), ci)

    tests = []
    for a, b in itertools.combinations(P, 2):
        if a.split(":")[0] == b.split(":")[0]:
            continue  # only between methods
        d, lo, hi, p = stats.paired_test(gold, P[a], P[b], W_inst)
        _, _, _, dp = stats.paired_test(gold, P[a], P[b], W_doc)
        tests.append({"a": a, "b": b, "f1_diff": round(d, 4), "diff_ci_low": round(lo, 4),
                      "diff_ci_high": round(hi, 4), "p_value": round(p, 4), "doc_p_value": round(dp, 4)})
        print(f"  {a} - {b}: {d:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p={p:.3f}  (documents p={dp:.3f})")
    write_csv(os.path.join(out, "significance.csv"), tests)


def pick_one_per_method(preds, ids, gold):
    """For pattern/ensemble analyses: one run per method. With several seeds, the seed
    with the median test micro F1 (lower median for an even count) represents the
    group, so neither the luckiest nor the unluckiest seed drives the analysis."""
    by_method = {}
    for k in preds:
        by_method.setdefault(k.split(":")[0], []).append(k)
    chosen = {}
    for m, runs in by_method.items():
        ranked = sorted(runs, key=lambda k: micro_scores(gold, [preds[k][i] for i in ids])["f1"])
        chosen[m] = ranked[(len(ranked) - 1) // 2]
    return chosen


def who_is_right(preds, test, parsed, ids, out):
    """With one run per method, count which methods get each test pair right; write agreement and subset scores.

    Returns the chosen run for each method.
    """
    chosen = pick_one_per_method(preds, ids, [test[i]["label"] for i in ids])
    methods = list(chosen)
    print("  runs used:", ", ".join(chosen.values()))
    right = {m: {i: preds[chosen[m]][i] == test[i]["label"] for i in ids} for m in methods}

    def pattern(i):
        """Name which methods get pair i right ('all right', 'all wrong' or 'only ... right')."""
        ok = [m for m in methods if right[m][i]]
        if len(ok) == len(methods):
            return "all right"
        if not ok:
            return "all wrong"
        return "only " + " + ".join(ok) + " right"

    rows = []
    for scope, sel in [("all pairs", ids),
                       ("gold interactions", [i for i in ids if test[i]["label"] != "negative"])] + \
                      [(f"gold {l}", [i for i in ids if test[i]["label"] == l]) for l in POSITIVE]:
        c = Counter(pattern(i) for i in sel)
        for pat, n in sorted(c.items(), key=lambda x: -x[1]):
            rows.append({"scope": scope, "pattern": pat, "pairs": n, "share": round(n / len(sel), 4)})
    write_csv(os.path.join(out, "who_is_right.csv"), rows)
    for r in rows:
        if r["scope"] == "gold interactions":
            print(f"  gold interactions, {r['pattern']:40s} {r['pairs']:4d} ({r['share']:.1%})")

    detail = []
    for i in ids:
        pat = pattern(i)
        if pat == "all right":
            continue
        detail.append({"instance_id": i, "pattern": pat, "gold": test[i]["label"],
                       **{f"pred_{m}": preds[chosen[m]][i] for m in methods},
                       "e1": test[i]["e1"]["text"], "e2": test[i]["e2"]["text"],
                       "placeholder": test[i]["sentence_placeholder"]})
    write_csv(os.path.join(out, "pairs_by_pattern.csv"), detail)

    agree = []
    for a, b in itertools.combinations(methods, 2):
        po, k = kappa([preds[chosen[a]][i] for i in ids], [preds[chosen[b]][i] for i in ids])
        agree.append({"a": chosen[a], "b": chosen[b], "agreement": round(po, 4), "cohen_kappa": round(k, 4)})
        print(f"  agreement {chosen[a]} vs {chosen[b]}: {po:.3f} (kappa {k:.3f})")
    write_csv(os.path.join(out, "agreement.csv"), agree)

    subsets, _ = test_subsets(test, parsed)
    sub_rows = []
    for name, fn in subsets.items():
        sel = [i for i in ids if fn(i)]
        g = [test[i]["label"] for i in sel]
        row = {"subset": name, "pairs": len(sel), "positive_pairs": sum(x != "negative" for x in g)}
        for m in methods:
            row[f"{chosen[m]}_f1"] = round(micro_scores(g, [preds[chosen[m]][i] for i in sel])["f1"], 4)
        sub_rows.append(row)
    write_csv(os.path.join(out, "subsets_by_method.csv"), sub_rows)
    return chosen


def ensemble(preds, chosen, test, ids, out):
    """Score a majority vote of the chosen runs (ties go to the first run) and write its predictions and scores."""
    order = list(chosen.values())  # tie-break: first run on the command line
    pred = []
    for i in ids:
        votes = Counter(preds[k][i] for k in order)
        top, n = votes.most_common(1)[0]
        pred.append(top if n >= 2 else preds[order[0]][i])
    gold = [test[i]["label"] for i in ids]
    s = micro_scores(gold, pred)
    print(f"  majority vote of {', '.join(order)}: P {s['precision']:.4f}  R {s['recall']:.4f}  F1 {s['f1']:.4f}"
          f"  (tie-break: {order[0]})")
    with open(os.path.join(out, "ensemble_majority.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance_id", "gold", "pred", "members", "tie_break"])
        for i, p in zip(ids, pred):
            w.writerow([i, test[i]["label"], p, "|".join(order), order[0]])
    json.dump({"members": order, "tie_break": order[0], "micro_p": s["precision"], "micro_r": s["recall"],
               "micro_f1": s["f1"]}, open(os.path.join(out, "ensemble_majority.json"), "w"), indent=2)


# --------------------------------------------------------------------------
def main(argv=None):
    """Parse the command line and run the significance, who-is-right and optional ensemble analyses."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="<method>:<run_id or seed group>")
    ap.add_argument("--preds-dir", default=os.path.join(REPO, "preds"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "comparison"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-ensemble", action="store_true")
    args = ap.parse_args(argv)
    if not os.path.exists(os.path.join(HERE, "cache", "test_parsed.jsonl")):
        sys.exit("Missing methods/classical/cache/test_parsed.jsonl: run  python methods/classical/preprocess.py  first.")

    test = {r["instance_id"]: r for r in load_instances("test")}
    parsed = {r["instance_id"]: r for r in load_parsed("test")}
    ids = list(test)
    gold = [test[i]["label"] for i in ids]
    docs = [test[i]["document_id"] for i in ids]

    runs = expand_runs(args.runs, args.preds_dir)
    preds = load_runs(runs, test)
    os.makedirs(args.out, exist_ok=True)

    print("1. Significance")
    significance(preds, ids, gold, docs, args.out, args.n_boot)
    print("2. Who gets what right")
    chosen = who_is_right(preds, test, parsed, ids, args.out)
    if not args.skip_ensemble and len(chosen) >= 3:
        print("3. Ensemble (optional)")
        ensemble(preds, chosen, test, ids, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
