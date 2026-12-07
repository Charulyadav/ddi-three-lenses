"""Day 6 (Charul): combined comparison figures for the report and slides.

Reads only result files already in the repo (no predictions, no GPU):
  results/master_results.csv, results/transformer_analysis/*.csv, results/classical/learning_curve.csv,
  results/comparison/coverage/coverage_by_method.csv
Writes PNG files to results/figures/:
  fig1_main_results      test micro F1 of every method and model
  fig2_two_by_two        architecture x domain pretraining, seed by seed
  fig3_learning_curve    transformer vs classical on the shared subsets
  fig4_per_class         per-class F1 of the best run of each method
  fig5_coverage          F1 by how many target drugs were seen in training
  fig6_name_swap         prediction flips when the two drug names are swapped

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

COLOR = {"classical": "#257de0", "transformer": "#f47230", "llm": "#00b894"}
GENERAL = "#9c9c9c"   # general-domain pretraining in the 2x2 (a neutral, not a method color)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = ["mechanism", "effect", "advise", "int"]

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


# ---------------------------------------------------------------- fig 1
def fig_main(master, out):
    """Figure 1: test micro F1 of every method and model, with CIs or seed spread."""
    rows = []  # (label, method, f1, low, high, seed values, value as written in the CSV)
    for r in master:
        if r["method"] == "classical":
            rows.append((r["run_id"].replace("_weighted", "").replace("linsvm", "Linear SVM")
                         .replace("logreg", "Logistic regression").replace("xgboost", "XGBoost"),
                         "classical", float(r["micro_f1"]), float(r["f1_ci_low"]), float(r["f1_ci_high"]), [], r["micro_f1"]))
    for group, label in (("bert_markers", "BERT-base"), ("biobert_markers", "BioBERT"),
                         ("modernbert_markers", "ModernBERT-base (5 ep)"),
                         ("ep10_modernbert_markers", "ModernBERT-base (10 ep)"),
                         ("bioclinical-modernbert_markers", "BioClinical ModernBERT")):
        v = seed_f1(master, group)
        m, s = statistics.mean(v), statistics.stdev(v)
        rows.append((label, "transformer", m, m - s, m + s, v, f"{m:.3f}"))
    for r in master:
        if r["method"] == "llm":
            label = {"zeroshot-qwen1.5b": "Qwen2.5-1.5B zero-shot", "fewshot-qwen1.5b": "Qwen2.5-1.5B few-shot",
                     "ft-qwen1.5b_seed1": "Qwen2.5-1.5B LoRA fine-tuned"}.get(r["run_id"], r["run_id"])
            rows.append((label, "llm", float(r["micro_f1"]), float(r["f1_ci_low"]), float(r["f1_ci_high"]), [], r["micro_f1"]))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    y = list(range(len(rows)))[::-1]
    for yi, (label, method, f1, lo, hi, seeds, raw) in zip(y, rows):
        ax.plot([lo, hi], [yi, yi], color=COLOR[method], lw=2, solid_capstyle="round")
        if seeds:
            ax.scatter(seeds, [yi] * len(seeds), s=14, color="white", edgecolor=COLOR[method], lw=1, zorder=3)
        ax.scatter([f1], [yi], s=55, color=COLOR[method], edgecolor="white", lw=1.5, zorder=4)
        ax.text(max(hi, max(seeds) if seeds else hi) + 0.012, yi, fmt(raw), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 0.95)
    ax.set_xlabel("Test micro F1 (4 positive classes)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Test micro F1 by method", loc="left")
    handles = [Line2D([], [], marker="o", ls="-", lw=2, ms=7, color=COLOR[m], label=n)
               for m, n in (("classical", "Classical (95% CI)"), ("transformer", "Fine-tuned transformer (mean ± std over seeds; rings = seeds)"),
                            ("llm", "Prompted / fine-tuned LLM (95% CI)"))]
    ax.legend(handles=handles, loc="upper left", fontsize=7.5)
    save(fig, out, "fig1_main_results")


# ---------------------------------------------------------------- fig 2
def fig_two_by_two(master, out):
    """Figure 2: seed-level test F1 for architecture (BERT / ModernBERT) x pretraining domain."""
    cells = [("BERT", "general", "bert_markers", "BERT-base"), ("BERT", "biomedical", "biobert_markers", "BioBERT"),
             ("ModernBERT", "general", "modernbert_markers", "ModernBERT-base"),
             ("ModernBERT", "biomedical", "bioclinical-modernbert_markers", "BioClinical\nModernBERT")]
    xpos = {("BERT", "general"): 0, ("BERT", "biomedical"): 1, ("ModernBERT", "general"): 2.6,
            ("ModernBERT", "biomedical"): 3.6}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for arch, dom, group, label in cells:
        x = xpos[(arch, dom)]
        col = COLOR["transformer"] if dom == "biomedical" else GENERAL
        v = seed_f1(master, group)
        m = statistics.mean(v)
        ax.scatter([x] * len(v), v, s=22, color="white", edgecolor=col, lw=1.2, zorder=3)
        ax.plot([x - 0.22, x + 0.22], [m, m], color=col, lw=2.5, solid_capstyle="round", zorder=4)
        ax.text(x + 0.27, m, f"{m:.3f}", va="center", fontsize=8.5)
        ax.text(x, 0.535, label, ha="center", va="top", fontsize=8)
    v10 = seed_f1(master, "ep10_modernbert_markers")  # epoch-budget check
    x = xpos[("ModernBERT", "general")] - 0.55
    m10 = statistics.mean(v10)
    ax.scatter([x] * len(v10), v10, s=22, color="white", edgecolor=GENERAL, lw=1.2, zorder=3, linestyle=(0, (2, 1)))
    ax.plot([x - 0.18, x + 0.18], [m10, m10], color=GENERAL, lw=2.5, ls=(0, (2, 1)), zorder=4)
    ax.text(x - 0.24, m10, f"{m10:.3f}", ha="right", va="center", fontsize=8.5)
    ax.set_xticks([0.5, 3.1], ["BERT architecture", "ModernBERT architecture"])
    ax.tick_params(axis="x", length=0, pad=26)
    ax.set_xlim(-1.0, 4.4)
    ax.set_ylim(0.54, 0.88)
    ax.set_ylabel("Test micro F1")
    ax.grid(axis="x", visible=False)
    ax.set_title("Architecture or domain? Same settings, entity markers", loc="left")
    handles = [Line2D([], [], color=GENERAL, lw=2.5, label="general-domain pretraining"),
               Line2D([], [], color=COLOR["transformer"], lw=2.5, label="biomedical pretraining"),
               Line2D([], [], color=GENERAL, lw=2.5, ls=(0, (2, 1)), label="ModernBERT-base, 10 epochs"),
               Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=INK2, label="single seed")]
    ax.legend(handles=handles, loc="upper left", fontsize=7.5, ncol=2, bbox_to_anchor=(0, 1.03))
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
    """Figure 5: test F1 per drug-coverage bucket for the three methods."""
    buckets = [("one drug seen", "one drug\nseen"), ("both drugs seen", "both drugs\nseen"),
               ("neither drug seen", "neither drug\nseen"), ("exact pair is a train interaction", "exact pair is a\ntrain interaction")]
    tr_mean = "transformer:mean of 5 seeds"
    runs = [("classical", "classical", "XGBoost (95% CI over pairs)"),
            (tr_mean, "transformer", "BioClinical ModernBERT (mean ± std over 5 seeds; rings = seeds)"),
            ("llm", "llm", "Qwen2.5-1.5B LoRA fine-tuned (95% CI over pairs)")]
    idx = {(r["bucket"], r["run"]): r for r in cov}
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    off = 0.24
    for j, (run, method, name) in enumerate(runs):
        for i, (b, _) in enumerate(buckets):
            r = idx[(b, run)]
            x = i + (j - 1) * off
            f1 = float(r["f1"])
            if run == tr_mean:
                sd = float(r["f1_std"])
                lo, hi = f1 - sd, f1 + sd
                seeds = [float(idx[(b, f"transformer:seed{k}")]["f1"]) for k in range(1, 6)]
                ax.scatter([x] * len(seeds), seeds, s=12, color="white", edgecolor=COLOR[method], lw=1, zorder=2)
                top = max(hi, max(seeds))
            else:
                lo, hi = float(r["ci_low"]), float(r["ci_high"])
                top = hi
            ax.plot([x, x], [lo, hi], color=COLOR[method], lw=2, solid_capstyle="round", zorder=1)
            ax.scatter([x], [f1], s=45, color=COLOR[method], edgecolor="white", lw=1.2, zorder=3,
                       label=name if i == 0 else None)
            ax.text(x, top + 0.015, fmt(r["f1"], 2), ha="center", fontsize=7.5)
    n_int = {b: int(idx[(b, "classical")]["n_interactions"]) for b, _ in buckets}
    ax.set_xticks(range(len(buckets)), [f"{lab}\n({n_int[b]} interactions)" for b, lab in buckets])
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("Test micro F1")
    ax.grid(axis="x", visible=False)
    ax.set_title("F1 by whether the target drugs were seen in training", loc="left")
    ax.legend(loc="lower left", fontsize=7.5)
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


def main():
    """Read the result CSVs and write all six figures to --out."""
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


if __name__ == "__main__":
    main()
