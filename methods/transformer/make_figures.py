"""Day 6 (Charul): combined comparison figures for the report and slides.

Reads only files already in the repo (no GPU):
  results/master_results.csv, results/transformer_analysis/*.csv, results/classical/learning_curve.csv,
  results/comparison/coverage/coverage_by_method.csv, and for fig 7 three prediction files in preds/
Writes PNG files to results/figures/:
  fig1_main_results      test micro F1 of every method and model
  fig2_two_by_two        architecture x domain pretraining, seed by seed
  fig3_learning_curve    transformer vs classical on the shared subsets
  fig4_per_class         per-class F1 of the best run of each method
  fig5_coverage          F1 by how many target drugs were seen in training
  fig6_name_swap         prediction flips when the two drug names are swapped
  fig7_confusion         confusion matrices of XGBoost, the median transformer seed and the fine-tuned LLM

One color per method in every figure (classical blue, transformer orange, LLM aqua; palette
checked for color-vision deficiency). Values are printed on the marks, so color is never the
only cue. Run from the repo root:
  python methods/transformer/make_figures.py
"""
import argparse
import csv
import os
import statistics
from decimal import ROUND_HALF_UP, Decimal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

COLOR = {"classical": "#257de0", "transformer": "#f47230", "llm": "#00b894"}
GENERAL = "#9c9c9c"   # general-domain pretraining in the 2x2 (a neutral, not a method color)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = ["mechanism", "effect", "advise", "int"]
ALL_LABELS = LABELS + ["negative"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def read_csv(path):
    """Read a CSV file into a list of dict rows."""
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(value, places=3):
    """Round half up from the value as written in the CSV (a float of "0.6705" is 0.67049..., which
    plain formatting turns into 0.670; the eval script's exact 0.67053 rounds to 0.671)."""
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def save(fig, out, name):
    """Save the figure as <out>/<name>.png (200 dpi) and close it."""
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(out, name) + ".png")


def seed_f1(master, group):
    """Test F1 of every seed row of a transformer group in master_results.csv."""
    return [float(r["micro_f1"]) for r in master
            if r["method"] == "transformer" and r["run_id"].startswith(group + "_seed")]


# ---------------------------------------------------------------- shared helpers for figs 1, 2, 5
CI_HANDLE = Line2D([], [], color=INK, lw=1.2, label="95% CI over test pairs (transformer: typical CI of one run)")
SEED_HANDLE = Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=INK, label="one training run (seed)")


def seed_rows(master, group):
    """Seed rows of one transformer group in master_results.csv."""
    return [r for r in master if r["method"] == "transformer" and r["run_id"].startswith(group + "_seed")]


def seed_summary(rows, f1_key="micro_f1", lo_key="f1_ci_low", hi_key="f1_ci_high"):
    """Mean F1 over seeds, the average single-run CI placed around that mean, and the seed values."""
    f1 = [float(r[f1_key]) for r in rows]
    m = statistics.mean(f1)
    lo = statistics.mean(float(r[f1_key]) - float(r[lo_key]) for r in rows)
    hi = statistics.mean(float(r[hi_key]) - float(r[f1_key]) for r in rows)
    return m, m - lo, m + hi, f1


def bar_with_spread(ax, x, f1, lo, hi, seeds, color, width, horizontal=False):
    """Bar from 0, a thin black CI line, and white seed dots. Returns the far end of the marks."""
    if horizontal:
        ax.barh(x, f1, height=width, color=color, zorder=2)
        ax.plot([lo, hi], [x, x], color=INK, lw=1.2, zorder=3)
        if seeds:
            ax.scatter(seeds, [x] * len(seeds), s=16, color="white", edgecolor=INK, lw=0.8, zorder=4)
    else:
        ax.bar(x, f1, width=width, color=color, zorder=2)
        ax.plot([x, x], [lo, hi], color=INK, lw=1.2, zorder=3)
        if seeds:
            ax.scatter([x] * len(seeds), seeds, s=16, color="white", edgecolor=INK, lw=0.8, zorder=4)
    return max([hi] + list(seeds))


# ---------------------------------------------------------------- fig 1
def fig_main(master, out):
    """Figure 1: test micro F1 of every model as bars, with 95% CIs over test pairs and seed dots."""
    rows = []  # (label, method, f1, lo, hi, seeds, value as written)
    for rid, label in (("logreg_weighted", "Logistic regression"), ("linsvm_weighted", "Linear SVM"),
                       ("xgboost_weighted", "XGBoost")):
        r = next(r for r in master if r["run_id"] == rid)
        rows.append((label, "classical", float(r["micro_f1"]), float(r["f1_ci_low"]), float(r["f1_ci_high"]), [], r["micro_f1"]))
    for group, label in (("bert_markers", "BERT-base (3 seeds)"), ("biobert_markers", "BioBERT (3 seeds)"),
                         ("modernbert_markers", "ModernBERT-base, 5 epochs (3 seeds)"),
                         ("ep10_modernbert_markers", "ModernBERT-base, 10 epochs (3 seeds)"),
                         ("bioclinical-modernbert_markers", "BioClinical ModernBERT (5 seeds)")):
        m, lo, hi, v = seed_summary(seed_rows(master, group))
        rows.append((label, "transformer", m, lo, hi, v, f"{m:.3f}"))
    for rid, label in (("zeroshot-qwen1.5b", "Qwen2.5-1.5B zero-shot"), ("fewshot-qwen1.5b", "Qwen2.5-1.5B few-shot"),
                       ("ft-qwen1.5b_seed1", "Qwen2.5-1.5B LoRA fine-tuned")):
        r = next(r for r in master if r["run_id"] == rid)
        rows.append((label, "llm", float(r["micro_f1"]), float(r["f1_ci_low"]), float(r["f1_ci_high"]), [], r["micro_f1"]))

    # a gap between method groups
    ys, y, prev = [], 0.0, None
    for r in rows:
        if prev is not None and r[1] != prev:
            y += 0.6
        ys.append(-y)
        y += 1
        prev = r[1]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for yi, (label, method, f1, lo, hi, seeds, raw) in zip(ys, rows):
        end = bar_with_spread(ax, yi, f1, lo, hi, seeds, COLOR[method], 0.68, horizontal=True)
        ax.text(end + 0.012, yi, fmt(raw), va="center", fontsize=8.5)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Test micro F1 (4 interaction types; higher is better)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Test micro F1 of every model", loc="left", pad=56)
    handles = [Patch(color=COLOR["classical"], label="Classical"),
               Patch(color=COLOR["transformer"], label="Fine-tuned transformer (bar = mean over seeds)"),
               Patch(color=COLOR["llm"], label="LLM"), CI_HANDLE, SEED_HANDLE]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5)
    save(fig, out, "fig1_main_results")


# ---------------------------------------------------------------- fig 2
def fig_two_by_two(master, out):
    """Figure 2: architecture (BERT / ModernBERT) x pretraining domain, bars = seed means, dots = seeds."""
    bars = [  # (x, group, color, hatch, tick label)
        (0.0, "bert_markers", GENERAL, None, "BERT-base\n(general)"),
        (1.0, "biobert_markers", COLOR["transformer"], None, "BioBERT\n(biomedical)"),
        (2.6, "modernbert_markers", GENERAL, None, "ModernBERT-\nbase\n(general)"),
        (3.6, "ep10_modernbert_markers", GENERAL, "///", "ModernBERT-\nbase\n10 epochs"),
        (4.6, "bioclinical-modernbert_markers", COLOR["transformer"], None, "BioClinical\nModernBERT\n(biomedical)")]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    means = {}
    for x, group, color, hatch, _ in bars:
        v = seed_f1(master, group)
        m = statistics.mean(v)
        means[group] = m
        ax.bar(x, m, width=0.7, color=color, hatch=hatch, edgecolor="white" if hatch else color, lw=0, zorder=2)
        ax.scatter([x] * len(v), v, s=18, color="white", edgecolor=INK, lw=0.8, zorder=4)
        ax.text(x, max(v) + 0.015, f"{m:.3f}", ha="center", va="bottom", fontsize=8.5)
    for xc, gen, bio in ((0.5, "bert_markers", "biobert_markers"),
                         (3.6, "modernbert_markers", "bioclinical-modernbert_markers")):
        d = means[bio] - means[gen]
        ax.text(xc, 0.95, f"biomedical {'+' if d >= 0 else '−'}{abs(d):.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.text(0.5, -0.24, "BERT architecture", ha="center", fontsize=9.5, transform=ax.get_xaxis_transform())
    ax.text(3.6, -0.24, "ModernBERT architecture", ha="center", fontsize=9.5, transform=ax.get_xaxis_transform())
    ax.set_xticks([b[0] for b in bars], [b[4] for b in bars], fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, 5.2)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Test micro F1")
    ax.grid(axis="x", visible=False)
    ax.set_title("Architecture or domain? Same settings, entity markers", loc="left", pad=42)
    handles = [Patch(color=GENERAL, label="general-domain pretraining"),
               Patch(color=COLOR["transformer"], label="biomedical pretraining"),
               Patch(facecolor=GENERAL, hatch="///", edgecolor="white", label="ModernBERT-base trained 10 epochs (check)"),
               SEED_HANDLE]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5)
    save(fig, out, "fig2_two_by_two")


# ---------------------------------------------------------------- fig 3
def fig_learning_curve(tr_lc, cl_lc, out):
    """Figure 3: transformer vs classical test F1 on the shared 10/25/50/100% training subsets."""
    pcts = [10, 25, 50, 100]
    xs = {p: i for i, p in enumerate(pcts)}
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    series = []
    for protocol, ls, alpha, name in (("matched steps", "-", 1.0, "BioClinical ModernBERT"),
                                      ("fixed 5 epochs", (0, (3, 2)), 0.55, "BioClinical ModernBERT, fixed 5 epochs")):
        rows = {int(r["pct"]): r for r in tr_lc if r["level"] == "mean" and r["protocol"] == protocol}
        series.append((name, "transformer", ls, alpha, [(p, float(rows[p]["f1_mean"]), float(rows[p]["f1_std"]))
                                                         for p in pcts]))
    for model, ls, name in (("xgboost", "-", "XGBoost"), ("linsvm", (0, (3, 2)), "Linear SVM")):
        pts = []
        for p in pcts:
            v = [float(r["test_f1"]) for r in cl_lc if r["model"] == model and int(r["pct"]) == p]
            pts.append((p, statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0))
        series.append((name, "classical", ls, 1.0, pts))
    for name, method, ls, alpha, pts in series:
        x = [xs[p] for p, _, _ in pts]
        m = [f for _, f, _ in pts]
        s = [d for _, _, d in pts]
        ax.fill_between(x, [a - b for a, b in zip(m, s)], [a + b for a, b in zip(m, s)],
                        color=COLOR[method], alpha=0.10 * alpha, lw=0)
        ax.plot(x, m, ls=ls, lw=2, color=COLOR[method], alpha=alpha, marker="o", ms=6, mec="white", mew=1.2)
    end = {"BioClinical ModernBERT": 0.0, "XGBoost": 0.016, "Linear SVM": -0.016}
    for name, _, _, _, pts in series:
        if name in end:
            ax.text(3.1, pts[-1][1] + end[name], name, va="center", fontsize=7.5)
    above = {"main": {50: True, 100: True}, "xgb": {10: True, 25: True}}
    for key, idx in (("main", 0), ("xgb", 2)):
        for p, f, _ in series[idx][4]:
            if key == "xgb" and p == 100:
                continue
            up = above[key].get(p, False)
            ax.text(xs[p], f + (0.03 if up else -0.05), f"{f:.2f}", ha="center", fontsize=8)
    f10 = series[1][4][0][1]
    ax.text(xs[10], f10 - 0.05, f"{f10:.2f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(pcts)), [f"{p}%" for p in pcts])
    ax.set_xlim(-0.3, 4.2)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("Share of the training set (shared subsets, mean of 3 subset seeds; band = ± std)")
    ax.set_ylabel("Test micro F1")
    ax.grid(axis="x", visible=False)
    ax.set_title("Learning curve: transformer vs classical", loc="left")
    handles = [Line2D([], [], color=COLOR["transformer"], lw=2, label="transformer, same steps at every size"),
               Line2D([], [], color=COLOR["transformer"], lw=2, ls=(0, (3, 2)), alpha=0.55, label="transformer, fixed 5 epochs"),
               Line2D([], [], color=COLOR["classical"], lw=2, label="XGBoost"),
               Line2D([], [], color=COLOR["classical"], lw=2, ls=(0, (3, 2)), label="Linear SVM")]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5)
    save(fig, out, "fig3_learning_curve")


# ---------------------------------------------------------------- fig 4
def fig_per_class(master, out):
    """Figure 4: per-class test F1 of XGBoost, BioClinical ModernBERT (5 seeds) and the fine-tuned LLM."""
    by_id = {r["run_id"]: r for r in master}
    tr = [r for r in master if r["method"] == "transformer" and r["run_id"].startswith("bioclinical-modernbert_markers_seed")]
    runs = [("XGBoost", "classical", {k: float(by_id["xgboost_weighted"][f"f1_{k}"]) for k in LABELS}, None),
            ("BioClinical ModernBERT (5 seeds)", "transformer",
             {k: statistics.mean(float(r[f"f1_{k}"]) for r in tr) for k in LABELS},
             {k: statistics.stdev(float(r[f"f1_{k}"]) for r in tr) for k in LABELS}),
            ("Qwen2.5-1.5B LoRA fine-tuned", "llm", {k: float(by_id["ft-qwen1.5b_seed1"][f"f1_{k}"]) for k in LABELS}, None)]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    w, gap = 0.26, 0.02
    for j, (name, method, vals, std) in enumerate(runs):
        xs = [i + (j - 1) * (w + gap) for i in range(len(LABELS))]
        hs = [vals[k] for k in LABELS]
        ax.bar(xs, hs, width=w, color=COLOR[method], label=name, edgecolor="white", lw=0)
        if std:
            ax.errorbar(xs, hs, yerr=[std[k] for k in LABELS], fmt="none", ecolor=INK2, elinewidth=1, capsize=0)
        for x, h in zip(xs, hs):
            ax.text(x, h + (0.06 if std else 0.015), f"{h:.2f}", ha="center", fontsize=7.5)
    counts = {"mechanism": 302, "effect": 360, "advise": 221, "int": 96}
    ax.set_xticks(range(len(LABELS)), [f"{k}\n({counts[k]} test pairs)" for k in LABELS])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Test F1")
    ax.grid(axis="x", visible=False)
    ax.set_title("Per-class F1: int is hard for every method", loc="left")
    ax.legend(loc="upper center", fontsize=7.5, ncol=3, bbox_to_anchor=(0.5, 1.02))
    save(fig, out, "fig4_per_class")


# ---------------------------------------------------------------- fig 5
def fig_coverage(cov, out):
    """Figure 5: test F1 per drug-coverage bucket as bars, with 95% CIs over test pairs and seed dots."""
    buckets = [("neither drug seen", "neither drug\nseen"), ("one drug seen", "one drug\nseen"),
               ("both drugs seen", "both drugs\nseen"),
               ("exact pair is a train interaction", "exact pair was a\ntrain interaction\n(subset of both seen)")]
    idx = {(r["bucket"], r["run"]): r for r in cov}
    runs = [("classical", "classical"), ("transformer", "transformer"), ("llm", "llm")]
    xs_b = [0, 1, 2, 3.45]
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    w = 0.26
    for (b, _), xb in zip(buckets, xs_b):
        for j, (run, method) in enumerate(runs):
            x = xb + (j - 1) * (w + 0.02)
            if run == "transformer":
                seeds = [idx[(b, f"transformer:seed{k}")] for k in range(1, 6)]
                f1, lo, hi, v = seed_summary(seeds, "f1", "ci_low", "ci_high")
            else:
                r = idx[(b, run)]
                f1, lo, hi, v = float(r["f1"]), float(r["ci_low"]), float(r["ci_high"]), []
            end = bar_with_spread(ax, x, f1, lo, hi, v, COLOR[method], w)
            ax.text(x, end + 0.012, f"{f1:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.axvline(2.72, color=INK2, lw=0.8, ls=(0, (3, 3)))
    n_int = {b: idx[(b, "classical")]["n_interactions"] for b, _ in buckets}
    ax.set_xticks(xs_b, [f"{lab}\n({n_int[b]} interactions)" for b, lab in buckets], fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 4.0)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Test micro F1")
    ax.set_xlabel("How many of the two target drugs appear in the training set")
    ax.grid(axis="x", visible=False)
    ax.set_title("F1 by whether the target drugs were seen in training", loc="left", pad=56)
    handles = [Patch(color=COLOR["classical"], label="XGBoost"),
               Patch(color=COLOR["transformer"], label="BioClinical ModernBERT (bar = mean of 5 seeds)"),
               Patch(color=COLOR["llm"], label="Qwen2.5-1.5B LoRA fine-tuned"), CI_HANDLE, SEED_HANDLE]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5)
    save(fig, out, "fig5_coverage")


# ---------------------------------------------------------------- fig 6
def fig_name_swap(ns, out):
    """Figure 6: share of predictions that change on the name-swapped test set, per model."""
    models = [("bert_markers", "BERT-base"), ("biobert_markers", "BioBERT"), ("modernbert_markers", "ModernBERT-base"),
              ("bioclinical-modernbert_markers", "BioClinical\nModernBERT")]
    rows = {r["run_id"].split(" (")[0]: r for r in ns if "(mean of" in r["run_id"]}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    w = 0.36
    for j, (key, name, shade) in enumerate((("flip_rate_all", "all swapped pairs", 0.45),
                                             ("flip_rate_gold interaction", "gold interactions only", 1.0))):
        xs = [i + (j - 0.5) * (w + 0.02) for i in range(len(models))]
        hs = [100 * float(rows[m][key]) for m, _ in models]
        ax.bar(xs, hs, width=w, color=COLOR["transformer"], alpha=shade, label=name, lw=0)
        for x, h in zip(xs, hs):
            ax.text(x, h + 0.3, f"{h:.1f}%", ha="center", fontsize=7.5)
    seeds = {m: rows[m]["run_id"].split("mean of ")[1].rstrip(")") for m, _ in models}
    ax.set_xticks(range(len(models)), [f"{n}\n({seeds[m]})" for m, n in models])
    ax.set_ylabel("Predictions that change (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Name swap: replacing both drug names rarely changes the prediction", loc="left")
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, out, "fig6_name_swap")


# ---------------------------------------------------------------- fig 7
CONFUSION_RUNS = [  # (prediction file, panel title, method color)
    ("preds/classical_xgboost_weighted.csv", "Classical (XGBoost)", "classical"),
    ("preds/transformer_bioclinical-modernbert_markers_seed4.csv", "Transformer (BioClinical ModernBERT, seed 4)",
     "transformer"),
    ("preds/llm_ft-qwen1.5b_seed1.csv", "LLM (Qwen2.5-1.5B fine-tuned)", "llm"),
]


def confusion_counts(path):
    """Count (gold, pred) pairs in one prediction file; returns a 5x5 list of lists in ALL_LABELS order."""
    index = {lab: i for i, lab in enumerate(ALL_LABELS)}
    m = [[0] * len(ALL_LABELS) for _ in ALL_LABELS]
    for r in read_csv(path):
        m[index[r["gold"]]][index[r["pred"]]] += 1
    return m


def fig_confusion(out):
    """Figure 7: test-set confusion matrices for XGBoost, the median transformer seed and the fine-tuned LLM.

    Each cell shows the number of pairs and its share of the gold row; color = row share."""
    from matplotlib.colors import LinearSegmentedColormap
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True)
    for k, (ax, (path, title, method)) in enumerate(zip(axes, CONFUSION_RUNS)):
        m = confusion_counts(path)
        share = [[c / sum(row) for c in row] for row in m]
        cmap = LinearSegmentedColormap.from_list(method, ["#ffffff", COLOR[method]])
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i, row in enumerate(m):
            for j, c in enumerate(row):
                dark = share[i][j] > 0.55
                ax.text(j, i - 0.12, f"{c:,}", ha="center", va="center", fontsize=8.5,
                        fontweight="bold" if i == j else "normal", color="white" if dark else INK)
                ax.text(j, i + 0.22, f"{100 * share[i][j]:.0f}%", ha="center", va="center", fontsize=6.5,
                        color="white" if dark else INK2)
        ax.set_xticks(range(len(ALL_LABELS)), ALL_LABELS, rotation=35, ha="right")
        ax.set_yticks(range(len(ALL_LABELS)), ALL_LABELS)
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_xlabel("Predicted label")
        if k == 0:
            ax.set_ylabel("Gold label")
    fig.suptitle("Confusion matrices on the test set (5,716 pairs)", x=0.01, ha="left", fontsize=11)
    fig.text(0.01, -0.09, "Cell = number of pairs, with its share of the gold row below. Color = row share.",
             fontsize=7.5, color=INK2)
    save(fig, out, "fig7_confusion")


def main():
    """Read the result files and write all seven figures to --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    master = read_csv("results/master_results.csv")
    fig_main(master, args.out)
    fig_two_by_two(master, args.out)
    fig_learning_curve(read_csv("results/transformer_analysis/learning_curve.csv"),
                       read_csv("results/classical/learning_curve.csv"), args.out)
    fig_per_class(master, args.out)
    fig_coverage(read_csv("results/comparison/coverage/coverage_by_method.csv"), args.out)
    fig_name_swap(read_csv("results/transformer_analysis/name_swap.csv"), args.out)
    fig_confusion(args.out)


if __name__ == "__main__":
    main()
