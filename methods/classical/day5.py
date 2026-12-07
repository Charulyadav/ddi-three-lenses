"""Day 5: analysis of the classical method (final Day 3 models, no retraining).

  features   top-weighted features per relation type (Logistic Regression and
             Linear SVM coefficients) and XGBoost feature importance (gain),
             overall and summed per feature group.
  bootstrap  95% bootstrap CIs for test micro F1 (instance- and document-level)
             and paired bootstrap tests between the three classifiers; fills the
             CI columns of results/master_results.csv.
  errors     error analysis on the test predictions: most frequent confusions,
             scores on subsets (negation, several other drugs, long sentences,
             drugs far apart, DrugBank vs MedLine), and example errors.

Metrics come from eval/evaluate.py (micro_scores / per_label_scores / confusion).
Outputs go to results/classical/day5/.

Run from the repo root:  .venv/bin/python methods/classical/day5.py [features|bootstrap|errors]
"""
import csv
import json
import os
import pickle
import random
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import LABELS, PREDS, REPO, RESULTS  # noqa: E402
from preprocess import load_instances, load_parsed  # noqa: E402
import stats  # noqa: E402
from subsets import test_subsets  # noqa: E402

sys.path.insert(0, REPO)
from eval.evaluate import confusion, micro_scores  # noqa: E402

OUT = os.path.join(RESULTS, "day5")
MODELS = ["logreg", "linsvm", "xgboost"]
RUN = {m: f"{m}_weighted" for m in MODELS}
POSITIVE = LABELS[:4]


def load_model(name):
    """Load a classifier's saved final model and feature builder from results/classical/models/."""
    path = os.path.join(RESULTS, "models", f"{RUN[name]}.pkl")
    if not os.path.exists(path):
        sys.exit(f"Missing results/classical/models/{RUN[name]}.pkl: run  python methods/classical/final_train.py  first.")
    with open(path, "rb") as f:
        return pickle.load(f)


def load_preds(name):
    """Return {instance_id: predicted label} from a classifier's saved test predictions in preds/."""
    rows = list(csv.DictReader(open(os.path.join(PREDS, f"classical_{RUN[name]}.csv"))))
    return {r["instance_id"]: r["pred"] for r in rows}


def write_csv(path, rows):
    """Write a list of row dicts to a CSV file, with the first row's keys as the header."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------
def features(top_k=15):
    """Write the top-weighted features per relation type (linear models) and XGBoost gain, overall and per group."""
    rows, groups = [], []
    for name in ["logreg", "linsvm"]:
        obj = load_model(name)
        model, names = obj["model"], np.array(obj["features"].feature_names())
        for ci, label in enumerate(LABELS):
            if label == "negative":
                continue
            k = list(model.classes_).index(ci)
            coef = model.coef_[k]
            for rank, j in enumerate(np.argsort(-coef)[:top_k], 1):
                g, f = names[j].split("::", 1)
                rows.append({"model": name, "label": label, "rank": rank, "group": g,
                             "feature": f, "weight": round(float(coef[j]), 4)})
    write_csv(os.path.join(OUT, "top_features_linear.csv"), rows)

    obj = load_model("xgboost")
    names = obj["features"].feature_names()
    gain = obj["model"].get_booster().get_score(importance_type="gain")
    total = obj["model"].get_booster().get_score(importance_type="total_gain")
    imp = sorted(((names[int(k[1:])], v, total[k]) for k, v in gain.items()), key=lambda x: -x[2])
    xrows = [{"rank": i, "group": n.split("::")[0], "feature": n.split("::", 1)[1],
              "total_gain": round(t, 1), "mean_gain": round(v, 2)} for i, (n, v, t) in enumerate(imp[:40], 1)]
    write_csv(os.path.join(OUT, "top_features_xgboost.csv"), xrows)
    by_group = Counter()
    for n, _, t in imp:
        by_group[n.split("::")[0]] += t
    tot = sum(by_group.values())
    groups = [{"group": g, "share_of_total_gain": round(v / tot, 4),
               "features_used": sum(1 for n, *_ in imp if n.startswith(g + "::"))}
              for g, v in by_group.most_common()]
    write_csv(os.path.join(OUT, "xgboost_gain_by_group.csv"), groups)

    for name in ["logreg", "linsvm"]:
        print(f"\n== {name}: top 8 features per type")
        for label in POSITIVE:
            top = [f"{r['feature']} ({r['group'].split('_')[0]})" for r in rows
                   if r["model"] == name and r["label"] == label][:8]
            print(f"  {label:9s}: " + ", ".join(top))
    print("\n== xgboost: share of total gain by group")
    for g in groups:
        print(f"  {g['group']:14s} {g['share_of_total_gain']:.3f}  ({g['features_used']} features used)")
    print("  top 10:", ", ".join(f"{r['feature']} ({r['group']})" for r in xrows[:10]))


# --------------------------------------------------------------------------
def bootstrap(n_boot=2000):
    """Bootstrap CIs and paired bootstrap tests for the three classifiers; fill the CI columns of master_results.csv."""
    test = load_instances("test")
    ids = [r["instance_id"] for r in test]
    gold = [r["label"] for r in test]
    preds = {m: [load_preds(m)[i] for i in ids] for m in MODELS}
    W_inst = stats.resample_weights(len(ids), n_boot=n_boot, seed=0)
    W_doc = stats.resample_weights(len(ids), groups=[r["document_id"] for r in test], n_boot=n_boot, seed=0)

    ci_rows = []
    for m in MODELS:
        f1, lo, hi = stats.bootstrap_ci(gold, preds[m], W_inst)
        _, dlo, dhi = stats.bootstrap_ci(gold, preds[m], W_doc)
        assert abs(f1 - micro_scores(gold, preds[m])["f1"]) < 1e-12
        ci_rows.append({"run_id": RUN[m], "micro_f1": round(f1, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                        "doc_ci_low": round(dlo, 4), "doc_ci_high": round(dhi, 4)})
        print(f"{m:8s} F1 {f1:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  (document-level [{dlo:.4f}, {dhi:.4f}])")
    write_csv(os.path.join(OUT, "bootstrap_ci.csv"), ci_rows)

    test_rows = []
    for a, b in [("xgboost", "linsvm"), ("xgboost", "logreg"), ("linsvm", "logreg")]:
        d, lo, hi, p = stats.paired_test(gold, preds[a], preds[b], W_inst)
        _, dlo, dhi, dp = stats.paired_test(gold, preds[a], preds[b], W_doc)
        test_rows.append({"a": RUN[a], "b": RUN[b], "f1_diff": round(d, 4), "diff_ci_low": round(lo, 4),
                          "diff_ci_high": round(hi, 4), "p_value": round(p, 4), "doc_p_value": round(dp, 4)})
        print(f"{a} - {b}: {d:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p={p:.3f}  (document-level p={dp:.3f})")
    write_csv(os.path.join(OUT, "significance.csv"), test_rows)

    # fill CI columns of the master results table
    path = os.path.join(REPO, "results", "master_results.csv")
    fields = open(path).readline().strip().split(",")
    rows = list(csv.DictReader(open(path)))
    by_run = {r["run_id"]: r for r in ci_rows}
    for r in rows:
        if r["method"] == "classical" and r["run_id"] in by_run:
            r["f1_ci_low"], r["f1_ci_high"] = by_run[r["run_id"]]["ci_low"], by_run[r["run_id"]]["ci_high"]
            r["notes"] = r["notes"].replace(
                "CI to be added (Day 5 bootstrap)",
                f"95% CI: paired instance-level bootstrap, {n_boot} resamples (methods/classical/stats.py)")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("updated", path)


# --------------------------------------------------------------------------
def errors(n_examples=6):
    """Error analysis of the test predictions: subset scores, frequent confusions, error lists and example errors."""
    if not os.path.exists(os.path.join(HERE, "cache", "test_parsed.jsonl")):
        sys.exit("Missing methods/classical/cache/test_parsed.jsonl: run  python methods/classical/preprocess.py  first.")
    test = {r["instance_id"]: r for r in load_instances("test")}
    parsed = {r["instance_id"]: r for r in load_parsed("test")}
    ids = list(test)
    gold = [test[i]["label"] for i in ids]
    preds = {m: load_preds(m) for m in MODELS}

    subsets, long_cut = test_subsets(test, parsed)
    sub_rows = []
    for name, fn in subsets.items():
        sel = [i for i in ids if fn(i)]
        g = [test[i]["label"] for i in sel]
        row = {"subset": name, "pairs": len(sel), "positive_pairs": sum(x != "negative" for x in g)}
        for m in MODELS:
            s = micro_scores(g, [preds[m][i] for i in sel])
            row[f"{m}_p"], row[f"{m}_r"], row[f"{m}_f1"] = (round(s[k], 4) for k in ("precision", "recall", "f1"))
        sub_rows.append(row)
        print(f"{name:42s} n={row['pairs']:5d} pos={row['positive_pairs']:4d}  "
              + "  ".join(f"{m} {row[f'{m}_f1']:.3f}" for m in MODELS))
    write_csv(os.path.join(OUT, "error_subsets.csv"), sub_rows)

    # most frequent confusions for the best model, plus agreement across models
    best = "xgboost"
    cm = confusion(gold, [preds[best][i] for i in ids])
    conf_rows = []
    for g in LABELS:
        for p in LABELS:
            if g != p and cm.loc[f"gold_{g}", f"pred_{p}"] > 0:
                conf_rows.append({"gold": g, "pred": p, "count": int(cm.loc[f"gold_{g}", f"pred_{p}"])})
    conf_rows.sort(key=lambda r: -r["count"])
    write_csv(os.path.join(OUT, "confusions_xgboost.csv"), conf_rows)
    print("\nxgboost most frequent errors:", ", ".join(f"{r['gold']}->{r['pred']} {r['count']}" for r in conf_rows[:8]))

    all_wrong = [i for i in ids if test[i]["label"] != "negative" and all(preds[m][i] != test[i]["label"] for m in MODELS)]
    pos = sum(test[i]["label"] != "negative" for i in ids)
    print(f"positive pairs missed or mistyped by all three models: {len(all_wrong)} of {pos}")

    # full error list (best model) and a small, reproducible sample per category
    err_rows = []
    for i in ids:
        g, p = test[i]["label"], preds[best][i]
        if g == p:
            continue
        err_rows.append({"instance_id": i, "gold": g, "pred": p,
                         "wrong_in_all_3": all(preds[m][i] != g for m in MODELS),
                         "e1": test[i]["e1"]["text"], "e2": test[i]["e2"]["text"],
                         "sentence": test[i]["sentence"], "placeholder": test[i]["sentence_placeholder"]})
    write_csv(os.path.join(OUT, "errors_xgboost.csv"), err_rows)

    cats = [("int", "effect"), ("mechanism", "negative"), ("effect", "negative"), ("advise", "negative"),
            ("negative", "effect"), ("negative", "mechanism"), ("effect", "mechanism")]
    rng = random.Random(0)
    lines = ["# Example errors (XGBoost, test set)", "",
             "Random sample (seed 0) per error type, from `errors_xgboost.csv`. "
             "DRUG1/DRUG2 are the target pair, DRUG0 are other drugs.", ""]
    for g, p in cats:
        pool = [r for r in err_rows if r["gold"] == g and r["pred"] == p]
        lines += [f"## gold `{g}` → predicted `{p}` ({len(pool)} errors)", ""]
        for r in rng.sample(pool, min(n_examples, len(pool))):
            lines.append(f"- **{r['e1']}** / **{r['e2']}**: {r['placeholder']}")
        lines.append("")
    open(os.path.join(OUT, "error_examples.md"), "w").write("\n".join(lines))
    nopath = [i for i in ids if not parsed[i]["dep_path"]]
    json.dump({"long_sentence_cutoff_tokens": long_cut, "positives_wrong_in_all_3": len(all_wrong),
               "test_positives": pos, "no_dep_path_pairs": len(nopath),
               "no_dep_path_positive_pairs": sum(test[i]["label"] != "negative" for i in nopath),
               "no_dep_path_false_positives": {m: sum(preds[m][i] != "negative" for i in nopath) for m in MODELS}}, open(os.path.join(OUT, "error_summary.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for cmd in sys.argv[1:] or ["features", "bootstrap", "errors"]:
        {"features": features, "bootstrap": bootstrap, "errors": errors}[cmd]()
