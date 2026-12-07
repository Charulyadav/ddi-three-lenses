"""Day 5 report figures (static PNGs for the report, light background).

  top_features_logreg.png  top 10 Logistic Regression weights for each relation type
  learning_curve.png       test micro F1 vs. training size (mean +/- std over 3 seeds)

Reads results/classical/day5/top_features_linear.csv and results/classical/learning_curve.csv.
Run from the repo root:  .venv/bin/python methods/classical/day5_figures.py
"""
import csv
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(REPO, "results", "classical")
OUT = os.path.join(RES, "day5", "figures")

# reference palette (light): surface, text tokens, categorical slots 1-2, grid
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2 = "#2a78d6", "#eb6834"
GROUP_TAG = {"sent_tfidf": "sent", "between_tfidf": "between", "dep_path": "path",
             "trigger_neg": "trigger", "dist_count": "dist"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
    "text.color": TEXT, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
})


def top_features(k=10):
    """Plot the top-k Logistic Regression weights for each relation type (top_features_logreg.png)."""
    rows = [r for r in csv.DictReader(open(os.path.join(RES, "day5", "top_features_linear.csv")))
            if r["model"] == "logreg" and int(r["rank"]) <= k]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    for ax, label in zip(axes.flat, ["mechanism", "effect", "advise", "int"]):
        sel = sorted((r for r in rows if r["label"] == label), key=lambda r: int(r["rank"]))[::-1]
        names = [f"{r['feature']}  [{GROUP_TAG[r['group']]}]" for r in sel]
        vals = [float(r["weight"]) for r in sel]
        ax.barh(range(len(sel)), vals, height=0.55, color=S1, edgecolor=SURFACE, linewidth=2)
        ax.set_yticks(range(len(sel)), names)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_title(label, loc="left", fontsize=10, fontweight="bold", color=TEXT)
        ax.set_xlabel("weight")
        for i, v in enumerate(vals):
            if i == len(vals) - 1:  # label only the largest bar
                ax.text(v, i, f" {v:.1f}", va="center", fontsize=8, color=TEXT2)
    fig.suptitle("Logistic Regression: highest-weighted features per relation type", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.text(0.01, 0.005, "[sent] whole-sentence TF-IDF  [between] words between the drugs  "
             "[path] dependency path  [trigger] trigger/negation counts  [dist] distance/drug count\n"
             "drug1 / drug2 = the target pair, drug0 = other drugs (placeholders, lowercased)", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(os.path.join(OUT, "top_features_logreg.png"), dpi=200)
    plt.close(fig)


def learning_curve():
    """Plot test micro F1 against training size for XGBoost and Linear SVM, mean +/- std over seeds (learning_curve.png)."""
    rows = list(csv.DictReader(open(os.path.join(RES, "learning_curve.csv"))))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for model, color, label in [("xgboost", S1, "XGBoost"), ("linsvm", S2, "Linear SVM")]:
        xs, means, sds = [], [], []
        for pct in ["10", "25", "50", "100"]:
            v = [float(r["test_f1"]) for r in rows if r["model"] == model and r["pct"] == pct]
            xs.append(int([r["n_train"] for r in rows if r["model"] == model and r["pct"] == pct][0]))
            means.append(st.mean(v))
            sds.append(st.stdev(v) if len(v) > 1 else 0.0)
        ax.fill_between(xs, [m - s for m, s in zip(means, sds)], [m + s for m, s in zip(means, sds)],
                        color=color, alpha=0.12, linewidth=0)
        ax.plot(xs, means, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=2, label=label)
        ax.text(xs[-1] * 1.04, means[-1] + (0.004 if model == "xgboost" else -0.006), label,
                va="center", fontsize=9, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks([2780, 6948, 13897, 27792], ["10%\n2,780", "25%\n6,948", "50%\n13,897", "100%\n27,792"])
    ax.minorticks_off()
    ax.set_xlim(2300, 46000)
    ax.set_ylabel("test micro F1")
    ax.set_xlabel("training pairs (log scale)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("Classical models: learning curve (mean ± std over 3 seeds)", loc="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "learning_curve.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    top_features()
    learning_curve()
    print("wrote", OUT)
