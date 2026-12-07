"""Day 5 analysis of the LLM runs (Tejas): zero-shot vs few-shot vs LoRA fine-tuned.

Everything is scored with the shared eval script (eval/evaluate.py) and the shared
bootstrap code (methods/classical/stats.py), so the numbers match the master table.

Writes results/llm_analysis/:
  metrics.csv            micro P/R/F1 + 95% CI, per-label F1, validity, time and GPU per run
  per_label.csv          precision, recall, F1 and support per run and label
  confusion_<run>.csv    5x5 confusion matrix (rows = gold, columns = prediction)
  pred_distribution.csv  how often each run predicts each label, next to the gold counts
  paired_tests.csv       paired bootstrap test for every pair of runs (F1 difference, CI, p)
  agreement.csv          agreement, Cohen's kappa and who-gets-what-right for every pair of runs
  invalid_answers.csv    the invalid answers per run, how often, and their gold labels
  lenient.csv            sensitivity check: F1 if near-miss labels ('advice') were accepted
  by_source.csv          micro P/R/F1 on DrugBank and MedLine pairs separately
  per_label_f1.png, confusion_<run>.png   figures (skipped with --no-figures)
  day5_summary.md        the comparison in words and tables, generated from the files above
(Day 4's few-shot examples and output checks: day4_fewshot.md, check_outputs.py.)

Usage (repo root):
  python methods/llm/analyze_llm.py
  python methods/llm/analyze_llm.py --runs zeroshot-qwen1.5b fewshot-qwen1.5b ft-qwen1.5b_seed1 --no-figures
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = ["zeroshot-qwen1.5b", "fewshot-qwen1.5b", "ft-qwen1.5b_seed1"]
NAMES = {"zeroshot-qwen1.5b": "zero-shot", "fewshot-qwen1.5b": "few-shot", "ft-qwen1.5b_seed1": "LoRA fine-tuned"}
POSITIVE = ["mechanism", "effect", "advise", "int"]
LABELS = POSITIVE + ["negative"]
NEAR_MISS = {"advice": "advise"}        # spelling the prompted model used instead of the DDI label
_LABEL_IN_JSON = re.compile(r'"label"\s*:\s*"([^"]*)"', re.IGNORECASE)


def _load_module(name: str, path: Path):
    """Load the Python file at path as a module called name and return it."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- pure helpers (tested)
def kappa(a, b, labels=LABELS) -> tuple[float, float]:
    """Raw agreement and Cohen's kappa between two prediction lists."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == l)) * float(np.mean(b == l)) for l in labels)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def who_is_right(gold, pa, pb) -> dict:
    """Counts of pairs both runs get right, only one gets right, or neither; overall and on interactions."""
    g, a, b = (np.asarray(x, dtype=object) for x in (gold, pa, pb))
    ra, rb, pos = a == g, b == g, np.isin(g, POSITIVE)
    out = {}
    for tag, mask in (("all", np.ones(len(g), bool)), ("interactions", pos)):
        out[f"both_right_{tag}"] = int(np.sum(ra & rb & mask))
        out[f"only_a_{tag}"] = int(np.sum(ra & ~rb & mask))
        out[f"only_b_{tag}"] = int(np.sum(~ra & rb & mask))
        out[f"neither_{tag}"] = int(np.sum(~ra & ~rb & mask))
    return out


def lenient_label(raw, strict_pred: str, valid: bool) -> str:
    """The prediction if near-miss labels were accepted (valid answers keep their label)."""
    if valid or not raw:
        return strict_pred
    m = _LABEL_IN_JSON.search(str(raw))
    if not m:
        return strict_pred
    label = m.group(1).strip().lower()
    label = NEAR_MISS.get(label, label)
    return label if label in LABELS else strict_pred


# ---------------------------------------------------------------- loading
def load_run(run_id: str, ids: list[str]) -> dict:
    """Load one LLM run: its predictions in the order of ids, its log by instance ID, and its train/config JSON."""
    preds = pd.read_csv(REPO / "preds" / f"llm_{run_id}.csv", dtype=str)
    pred = dict(zip(preds["instance_id"], preds["pred"]))
    missing = [i for i in ids if i not in pred]
    if missing:
        raise SystemExit(f"preds/llm_{run_id}.csv lacks {len(missing)} test pairs, e.g. {missing[:3]}")
    log_dir = REPO / "results" / "llm_logs"
    rows = [json.loads(l) for l in open(log_dir / f"{run_id}.jsonl", encoding="utf-8") if l.strip()]
    log = {r["instance_id"]: r for r in rows}
    train = json.loads((log_dir / f"{run_id}.train.json").read_text())
    config = json.loads((log_dir / f"{run_id}.config.json").read_text())
    return {"pred": [pred[i] for i in ids], "log": log, "train": train, "config": config}


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    """Command-line entry point: score and compare the LLM runs and write the analysis files. Returns 0."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="LLM run ids (preds/llm_<run_id>.csv)")
    ap.add_argument("--instances", default=str(REPO / "data" / "processed" / "ddi_test_instances.jsonl"))
    ap.add_argument("--out", default=str(REPO / "results" / "llm_analysis"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    ev = _load_module("team_eval", REPO / "eval" / "evaluate.py")
    stats = _load_module("team_stats", REPO / "methods" / "classical" / "stats.py")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    test = [json.loads(l) for l in open(args.instances, encoding="utf-8") if l.strip()]
    test = [r for r in test if r.get("split", "test") == "test"]
    ids = [r["instance_id"] for r in test]
    gold = [r["label"] for r in test]
    source = [r.get("source", "unknown") for r in test]
    W = stats.resample_weights(len(ids), n_boot=args.n_boot, seed=0)     # same settings as stats.py users
    runs = {rid: load_run(rid, ids) for rid in args.runs}
    name = lambda rid: NAMES.get(rid, rid)

    # 1. metrics + per-label + confusion
    metrics, per_label = [], []
    for rid, r in runs.items():
        m = ev.micro_scores(gold, r["pred"])
        f1, lo, hi = stats.bootstrap_ci(gold, r["pred"], W)
        pl = ev.per_label_scores(gold, r["pred"])          # indexed by label
        asked = [r["log"][i] for i in ids if not r["log"][i].get("skipped")]
        invalid = [x for x in asked if not x["valid"]]
        secs = r["train"].get("test_inference_time_sec") or 0.0
        metrics.append({
            "run_id": rid, "run": name(rid), "gpu": r["train"].get("gpu"),
            "micro_p": round(m["precision"], 4), "micro_r": round(m["recall"], 4), "micro_f1": round(f1, 4),
            "f1_ci_low": round(lo, 4), "f1_ci_high": round(hi, 4), "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
            **{f"f1_{l}": round(float(pl.loc[l, "f1"]), 4) for l in POSITIVE},
            "validity": round(1 - len(invalid) / max(1, len(asked)), 4), "n_invalid": len(invalid),
            "seconds_per_pair": round(secs / max(1, len(asked)), 4), "inference_min": round(secs / 60, 1),
            "train_min": round(r["train"].get("train_time_min") or 0.0, 1),
        })
        for l in POSITIVE:
            per_label.append({"run_id": rid, "run": name(rid), "label": l,
                              **{k: round(float(pl.loc[l, k]), 4) if k != "support" else int(pl.loc[l, k])
                                 for k in ("precision", "recall", "f1", "support")}})
        ev.confusion(gold, r["pred"]).to_csv(out / f"confusion_{rid}.csv")
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(per_label).to_csv(out / "per_label.csv", index=False)

    # 2. predicted-label distribution
    dist = pd.DataFrame({"label": LABELS, "gold": [Counter(gold)[l] for l in LABELS]})
    for rid, r in runs.items():
        dist[name(rid)] = [Counter(r["pred"])[l] for l in LABELS]
    dist.to_csv(out / "pred_distribution.csv", index=False)

    # 3. paired tests + agreement for every pair of runs
    tests, agree = [], []
    for a, b in itertools.combinations(runs, 2):
        delta, dlo, dhi, p = stats.paired_test(gold, runs[a]["pred"], runs[b]["pred"], W)
        tests.append({"run_a": name(a), "run_b": name(b), "f1_a_minus_b": round(delta, 4),
                      "ci_low": round(dlo, 4), "ci_high": round(dhi, 4),
                      "p_value": round(p, 4), "p_note": f"< {2 / args.n_boot:g}" if p == 0 else ""})   # two-sided
        po, k = kappa(runs[a]["pred"], runs[b]["pred"])
        agree.append({"run_a": name(a), "run_b": name(b), "agreement": round(po, 4), "kappa": round(k, 4),
                      **who_is_right(gold, runs[a]["pred"], runs[b]["pred"])})
    pd.DataFrame(tests).to_csv(out / "paired_tests.csv", index=False)
    pd.DataFrame(agree).to_csv(out / "agreement.csv", index=False)

    # 4. invalid answers and the lenient sensitivity check
    inv_rows, lenient = [], []
    for rid, r in runs.items():
        groups = {}
        for i, g in zip(ids, gold):
            x = r["log"][i]
            if x.get("skipped") or x["valid"]:
                continue
            key = " ".join(str(x.get("raw") or "").split())[:80]
            groups.setdefault(key, Counter())[g] += 1
        for key, c in sorted(groups.items(), key=lambda kv: -sum(kv[1].values())):
            inv_rows.append({"run": name(rid), "raw_answer": key, "count": sum(c.values()),
                             "gold_labels": ", ".join(f"{l} {n}" for l, n in c.most_common())})
        len_pred = [lenient_label(r["log"][i].get("raw"), p, r["log"][i]["valid"]) for i, p in zip(ids, r["pred"])]
        lenient.append({"run": name(rid), "strict_f1": round(ev.micro_scores(gold, r["pred"])["f1"], 4),
                        "lenient_f1": round(ev.micro_scores(gold, len_pred)["f1"], 4),
                        "answers_changed": int(sum(a != b for a, b in zip(r["pred"], len_pred)))})
    pd.DataFrame(inv_rows, columns=["run", "raw_answer", "count", "gold_labels"]).to_csv(out / "invalid_answers.csv", index=False)
    pd.DataFrame(lenient).to_csv(out / "lenient.csv", index=False)

    # 5. by source (DrugBank vs MedLine)
    by_src = []
    for rid, r in runs.items():
        for src in sorted(set(source)):
            idx = [k for k, s in enumerate(source) if s == src]
            g = [gold[k] for k in idx]
            m = ev.micro_scores(g, [r["pred"][k] for k in idx])
            by_src.append({"run": name(rid), "source": src, "pairs": len(idx),
                           "interactions": sum(x in POSITIVE for x in g),
                           "micro_p": round(m["precision"], 4), "micro_r": round(m["recall"], 4),
                           "micro_f1": round(m["f1"], 4)})
    pd.DataFrame(by_src).to_csv(out / "by_source.csv", index=False)

    # 7. figures
    if not args.no_figures:
        try:
            _figures(out, pd.DataFrame(per_label), runs, gold, ev, name)
        except ImportError:
            print("matplotlib not installed: figures skipped (tables are complete)")

    # 8. summary
    (out / "day5_summary.md").write_text(_summary(metrics_df, dist, pd.DataFrame(tests), pd.DataFrame(agree),
                                             pd.DataFrame(inv_rows), pd.DataFrame(lenient), pd.DataFrame(by_src),
                                             args.n_boot), encoding="utf-8")
    print(metrics_df[["run", "micro_p", "micro_r", "micro_f1", "f1_ci_low", "f1_ci_high", "validity",
                      "seconds_per_pair", "gpu"]].to_string(index=False))
    print(f"\nWrote {len(list(out.iterdir()))} files to {out.relative_to(REPO) if out.is_relative_to(REPO) else out}")
    return 0


def _figures(out: Path, per_label: pd.DataFrame, runs: dict, gold, ev, name) -> None:
    """Save the per-label F1 bar chart and one confusion-matrix heatmap per run to out."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    run_names = list(dict.fromkeys(per_label["run"]))
    width = 0.8 / len(run_names)
    greys = ["#bdbdbd", "#8c8c8c", "#2f6fdb"]
    for k, rn in enumerate(run_names):
        sub = per_label[per_label["run"] == rn].set_index("label").loc[POSITIVE]
        xs = np.arange(len(POSITIVE)) + (k - (len(run_names) - 1) / 2) * width
        bars = ax.bar(xs, sub["f1"], width, label=rn, color=greys[k % len(greys)])
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in sub["f1"]], fontsize=7, padding=2)
    ax.set_xticks(np.arange(len(POSITIVE)), POSITIVE)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 on the test set")
    ax.set_title("Per-label F1: fine-tuning helps every label; int stays hardest", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "per_label_f1.png", dpi=200)
    plt.close(fig)

    for rid, r in runs.items():
        cm = ev.confusion(gold, r["pred"]).to_numpy()
        fig, ax = plt.subplots(figsize=(4.6, 4.0))
        ax.imshow(np.log1p(cm), cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                    color="white" if np.log1p(v) > np.log1p(cm.max()) * 0.6 else "black")
        ax.set_xticks(range(len(LABELS)), LABELS, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("gold")
        ax.set_title(f"Confusion matrix: {name(rid)}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{rid}.png", dpi=200)
        plt.close(fig)


def _md_table(df: pd.DataFrame) -> str:
    """Return the DataFrame as a Markdown table string."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _summary(metrics, dist, tests, agree, invalid, lenient, by_src, n_boot) -> str:
    """Build the Markdown text of day5_summary.md from the analysis tables."""
    m = metrics.set_index("run")
    parts = ["# Day 5 (Tejas): zero-shot vs few-shot vs LoRA fine-tuned", "",
             "Generated by `methods/llm/analyze_llm.py` from `preds/llm_*.csv` and `results/llm_logs/`, "
             "scored with `eval/evaluate.py`; 95% CIs and paired tests use `methods/classical/stats.py` "
             f"(instance-level bootstrap, {n_boot} resamples, seed 0). Test set: 5,716 pairs, 979 interactions.", ""]
    if {"zero-shot", "few-shot"} <= set(m.index):
        z, f = m.loc["zero-shot"], m.loc["few-shot"]
        t = tests[(tests.run_a == "zero-shot") & (tests.run_b == "few-shot")]
        line = (f"**Zero-shot vs few-shot.** Adding one example per label lowers micro F1 from {z.micro_f1:.3f} "
                f"to {f.micro_f1:.3f}")
        if len(t):
            t = t.iloc[0]
            pv = f"p {t.p_note}" if t.p_note else f"p = {t.p_value:.3f}"
            line += (f" (zero-shot minus few-shot {t.f1_a_minus_b:+.3f}, 95% CI {t.ci_low:+.3f} to "
                     f"{t.ci_high:+.3f}, paired bootstrap {pv})")
        line += (f". Precision drops from {z.micro_p:.3f} to {f.micro_p:.3f} and recall from {z.micro_r:.3f} "
                 f"to {f.micro_r:.3f}. Validity is similar ({z.validity:.1%} vs {f.validity:.1%}).")
        parts += [line, ""]
    parts += ["## Scores", "", _md_table(metrics[["run", "micro_p", "micro_r", "micro_f1", "f1_ci_low", "f1_ci_high",
                                                 "f1_mechanism", "f1_effect", "f1_advise", "f1_int"]]), "",
              "## Validity and time", "", _md_table(metrics[["run", "validity", "n_invalid", "seconds_per_pair",
                                                             "inference_min", "train_min", "gpu"]]), "",
              "Times on different GPUs (T4 vs L4) are not directly comparable.", "",
              "## What each run predicts", "", _md_table(dist), "",
              "## Paired bootstrap tests (F1 of run a minus run b)", "", _md_table(tests), "",
              "## Agreement and who gets what right", "", _md_table(agree), "",
              "## Invalid answers", "", _md_table(invalid) if len(invalid) else "None.", "",
              "## Sensitivity: accepting near-miss labels", "",
              "Official scores count invalid answers as `negative`. This check maps near-miss labels "
              "(`advice` to `advise`) to see how much strict validation costs.", "", _md_table(lenient), "",
              "## DrugBank vs MedLine", "", _md_table(by_src), "",
              "The few-shot examples, the output checks and the inference-time log are in `day4_fewshot.md`.", ""]
    return "\n".join(parts)


if __name__ == "__main__":
    sys.exit(main())
