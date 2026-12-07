#!/usr/bin/env python3
"""Day 6: what kinds of errors each method makes (owner: Tejas).

Pavani's methods/classical/day6_compare.py answers *who* gets each pair right
(results/comparison/). This script answers *what kind* of error each method
makes, on all 5,716 test pairs, including the 4,737 negative pairs:

  1. error_types.csv          missed interactions, false alarms and wrong types per
                              method, plus the errors only that method makes and the
                              errors all methods share
  2. false_alarms.csv         where the false alarms come from: pairs that repeat the drug
                              names of a real interaction in the same sentence ("right drugs,
                              wrong mention"), other pairs in sentences with an interaction,
                              and sentences with none; plus F1 without the repeated-mention
                              pairs (a sensitivity check, not an official score)
  3. errors_by_length.csv,    the same error kinds by sentence length and by number
     errors_by_drugs.csv      of drugs in the sentence, with micro F1
  4. wrong_type_confusions.csv  which interaction types get swapped
  5. llm_runs_error_types.csv error kinds for every LLM run (zero-shot, few-shot, fine-tuned)
  6. examples/                the LLM's false alarms on repeated mentions (with the real
                              interaction in the same sentence) and the errors only the LLM makes
  7. README.md               all tables on one page, with the main numbers in words

The runs are the same as Pavani's Day 6 so the two analyses line up: XGBoost,
the median-F1 seed of BioClinical ModernBERT with markers (seed 4) and the
fine-tuned LLM. Precision, recall and F1 come from eval/evaluate.py (team rule:
one eval script for every number); the rest are counts over the same files.

Usage (repository root):
  python3 methods/llm/day6_errors.py
  python3 methods/llm/day6_errors.py --plots
  python3 methods/llm/day6_errors.py --runs classical:linsvm_weighted transformer:biobert_markers llm:ft-qwen1.5b_seed1
A run is <method>:<run_id> (preds/<method>_<run_id>.csv) or <method>:<seed group>,
which uses the group's median-F1 seed (lower median for an even count), as Pavani does.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = ["classical:xgboost_weighted", "transformer:bioclinical-modernbert_markers", "llm:ft-qwen1.5b_seed1"]
KINDS = ["missed", "false_alarm", "wrong_type"]
KIND_NAMES = {"missed": "missed interaction", "false_alarm": "false alarm", "wrong_type": "wrong type"}
LENGTH_BUCKETS = [(0, 24, "<25 words"), (25, 39, "25-39 words"), (40, 54, "40-54 words"), (55, 10**6, "55+ words")]
DRUG_BUCKETS = [(0, 2, "2 drugs"), (3, 4, "3-4 drugs"), (5, 7, "5-7 drugs"), (8, 10**6, "8+ drugs")]
DISPLAY = {"classical": "Classical", "transformer": "Transformer", "llm": "LLM"}
LLM_RUN_ORDER = ["zeroshot", "fewshot", "ft"]


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_eval(root: Path = ROOT):
    """Load eval/evaluate.py by file path and return it as a module; exit if it is missing."""
    path = root / "eval" / "evaluate.py"
    if not path.exists():
        raise SystemExit(f"Could not find {path}. Run this from inside the ddi-three-lenses repository.")
    spec = importlib.util.spec_from_file_location("team_evaluate", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def expand_run(spec: str, preds_dir: Path) -> list[tuple[str, str, Path]]:
    """'method:run' -> [(method, run_id, path)]; a seed group expands to all its seeds."""
    if ":" not in spec:
        raise SystemExit(f"A run is <method>:<run_id>, for example llm:ft-qwen1.5b_seed1 (got {spec!r})")
    method, run = spec.split(":", 1)
    path = preds_dir / f"{method}_{run}.csv"
    if path.exists():
        return [(method, run, path)]
    seeds = sorted(glob.glob(str(preds_dir / f"{method}_{run}_seed*.csv")),
                   key=lambda p: int(re.search(r"_seed(\d+)\.csv$", p).group(1)))
    if not seeds:
        raise SystemExit(f"No predictions for {spec}: expected {path.name} or {method}_{run}_seed<N>.csv in {preds_dir}/")
    return [(method, Path(p).name[len(method) + 1:-4], Path(p)) for p in seeds]


def load_file(ev, path: Path, gold_by_id: dict) -> pd.DataFrame:
    """Load one predictions file, replace gold with the instance file's labels, and index it by instance_id.

    Exits if the coverage check fails.
    """
    df, _warnings = ev.load_predictions([str(path)])
    df, problems, _more = ev.attach_gold(df, gold_by_id, False)
    if problems:
        raise SystemExit(f"{path.name}: " + "; ".join(map(str, problems)))
    return df.set_index("instance_id")


def median_seed(ev, runs: list[tuple[str, str, Path]], frames: dict) -> str:
    """The run with the median micro F1 (lower median for an even count)."""
    scored = sorted((ev.micro_scores(frames[r]["gold"], frames[r]["pred"])["f1"], r) for _, r, _ in runs)
    return scored[(len(scored) - 1) // 2][1]


def load_instances(path: Path) -> pd.DataFrame:
    """Read the test instances and return per-pair context: sentence, drug names and IDs, counts, source."""
    raw = pd.read_json(path, lines=True, dtype=False) if path.suffix == ".jsonl" else pd.read_csv(path, dtype=str)
    if "split" in raw.columns and (raw["split"] == "test").any():
        raw = raw[raw["split"] == "test"]
    df = raw.set_index("instance_id")
    info = pd.DataFrame(index=df.index)
    info["sentence_id"] = df["sentence_id"] if "sentence_id" in df else df.index.str.replace(r"\.p\d+$", "", regex=True)
    info["sentence"] = df["sentence"].astype(str).str.strip() if "sentence" in df else ""
    for k in ("1", "2"):
        ent = df[f"e{k}"] if f"e{k}" in df else pd.Series([{}] * len(df), index=df.index)
        info[f"drug{k}"] = [e.get("text") if isinstance(e, dict) else None for e in ent]
        info[f"drug{k}_id"] = [e.get("id") if isinstance(e, dict) else None for e in ent]
    if "n_entities" in df:
        info["n_drugs"] = pd.to_numeric(df["n_entities"], errors="coerce").fillna(2).astype(int)
    else:  # n drugs give n(n-1)/2 pairs
        k = info.groupby("sentence_id")["sentence"].transform("size")
        info["n_drugs"] = np.round((1 + np.sqrt(1 + 8 * k)) / 2).astype(int)
    info["n_words"] = info["sentence"].str.split().str.len().fillna(0).astype(int)
    info["source"] = df["source"] if "source" in df else info.index.str.extract(r"DDI-(\w+)\.", expand=False).values
    return info


def bucket(value: int, buckets) -> str:
    """Return the name of the (low, high, name) bucket that contains value."""
    return next(name for lo, hi, name in buckets if lo <= value <= hi)


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
def kind_of(gold: str, pred: str) -> str:
    """Classify one prediction as correct, missed, false_alarm or wrong_type."""
    if gold == pred:
        return "correct"
    if pred == "negative":
        return "missed"
    if gold == "negative":
        return "false_alarm"
    return "wrong_type"


def build_table(info: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """One row per test pair: gold, each method's prediction and error kind, sentence context."""
    t = info.copy()
    first = next(iter(preds.values()))
    t["gold"] = first["gold"].reindex(t.index)
    for m, df in preds.items():
        t[m] = df["pred"].reindex(t.index)
        t[f"kind_{m}"] = [kind_of(g, p) for g, p in zip(t["gold"], t[m])]
    pos = t["gold"] != "negative"
    t["sentence_interactions"] = pos.groupby(t["sentence_id"]).transform("sum").astype(int)
    t["other_interaction_in_sentence"] = (t["sentence_interactions"] - pos.astype(int)) > 0
    # drugs that take part in a real interaction in the same sentence
    real = t[pos]
    ents = (pd.concat([real[["sentence_id", "drug1_id"]].rename(columns={"drug1_id": "e"}),
                       real[["sentence_id", "drug2_id"]].rename(columns={"drug2_id": "e"})])
            .groupby("sentence_id")["e"].agg(set))
    sets = t["sentence_id"].map(ents)
    t["drugs_in_real_interaction"] = [
        (int(d1 in s) + int(d2 in s)) if isinstance(s, set) else 0
        for d1, d2, s in zip(t["drug1_id"], t["drug2_id"], sets)]
    keys = pd.Series([frozenset((str(a).lower().strip(), str(b).lower().strip()))
                      for a, b in zip(t["drug1"], t["drug2"])], index=t.index)
    real_keys = keys[pos].groupby(t.loc[pos, "sentence_id"]).agg(set)
    t["repeated_mention"] = (~pos) & pd.Series(
        [k in real_keys.get(sid, set()) for k, sid in zip(keys, t["sentence_id"])], index=t.index)
    labels = real.groupby("sentence_id")["gold"].agg(lambda s: sorted(set(s)))
    t["sentence_labels"] = t["sentence_id"].map(labels)
    pairs = real.assign(txt=real["drug1"].astype(str) + " - " + real["drug2"].astype(str) + ": " + real["gold"])
    t["real_interactions_in_sentence"] = t["sentence_id"].map(pairs.groupby("sentence_id")["txt"].agg("; ".join)).fillna("")
    t["length_bucket"] = [bucket(n, LENGTH_BUCKETS) for n in t["n_words"]]
    t["drugs_bucket"] = [bucket(n, DRUG_BUCKETS) for n in t["n_drugs"]]
    return t


def error_types(ev, t: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Per method: scores, counts of each error kind, and errors unique to it or shared by all methods."""
    wrong = {m: t[f"kind_{m}"] != "correct" for m in methods}
    rows = []
    for m in methods:
        others_right = np.logical_and.reduce([~wrong[o] for o in methods if o != m]) if len(methods) > 1 else True
        all_wrong = np.logical_and.reduce([wrong[o] for o in methods])
        s = ev.micro_scores(t["gold"].tolist(), t[m].tolist())
        row = {"method": m, "precision": s["precision"], "recall": s["recall"], "micro_f1": s["f1"],
               "correct_interactions": s["tp"], "errors": int(wrong[m].sum())}
        for k in KINDS:
            row[k] = int((t[f"kind_{m}"] == k).sum())
        row["only_this_method_wrong"] = int((wrong[m] & others_right).sum())
        for k in KINDS:
            row[f"only_this_method_{k}"] = int(((t[f"kind_{m}"] == k) & others_right).sum())
        row["all_methods_wrong"] = int(all_wrong.sum())
        for k in KINDS:
            row[f"all_methods_wrong_{k}"] = int(((t[f"kind_{m}"] == k) & all_wrong).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def false_alarm_table(ev, t: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Where each method's false alarms come from, and F1 without the repeated-mention pairs."""
    neg = t["gold"] == "negative"
    repeated = t["repeated_mention"]
    busy_other = neg & t["other_interaction_in_sentence"] & ~repeated
    quiet = neg & ~t["other_interaction_in_sentence"]
    keep = ~repeated
    rows = []
    for m in methods:
        fa = neg & (t[m] != "negative")
        full = ev.micro_scores(t["gold"].tolist(), t[m].tolist())
        sub = ev.micro_scores(t.loc[keep, "gold"].tolist(), t.loc[keep, m].tolist())
        rows.append({
            "method": m,
            "false_alarms": int(fa.sum()),
            "repeated_mention_pairs": int(repeated.sum()),
            "false_alarms_on_repeated_mentions": int((fa & repeated).sum()),
            "rate_on_repeated_mentions_pct": round(100 * (fa & repeated).sum() / max(repeated.sum(), 1), 1),
            "share_of_false_alarms_pct": round(100 * (fa & repeated).sum() / max(fa.sum(), 1), 1),
            "rate_other_pairs_in_sentence_with_interaction_pct": round(100 * (fa & busy_other).sum() / max(busy_other.sum(), 1), 1),
            "rate_in_sentence_without_interaction_pct": round(100 * (fa & quiet).sum() / max(quiet.sum(), 1), 1),
            "micro_precision": full["precision"],
            "micro_f1": full["f1"],
            "precision_without_repeated_mentions": sub["precision"],
            "f1_without_repeated_mentions": sub["f1"],
        })
    return pd.DataFrame(rows)


def errors_by(ev, t: pd.DataFrame, methods: list[str], col: str, order: list[str]) -> pd.DataFrame:
    """Per bucket of column col: pair counts, each method's micro F1 and its counts of each error kind."""
    rows = []
    for b in order:
        g = t[t[col] == b]
        if g.empty:
            continue
        row = {"bucket": b, "pairs": len(g), "interactions": int((g["gold"] != "negative").sum())}
        for m in methods:
            row[f"f1_{m}"] = ev.micro_scores(g["gold"].tolist(), g[m].tolist())["f1"]
        for m in methods:
            for k in KINDS:
                row[f"{k}_{m}"] = int((g[f"kind_{m}"] == k).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def wrong_type_confusions(t: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Count (gold, predicted) swaps among wrong-type errors per method, most common first."""
    rows = []
    for m in methods:
        w = t[t[f"kind_{m}"] == "wrong_type"]
        for (g, p), n in w.groupby(["gold", m]).size().items():
            rows.append({"method": m, "gold": g, "predicted": p, "pairs": int(n)})
    out = pd.DataFrame(rows, columns=["method", "gold", "predicted", "pairs"])
    if out.empty:
        return out
    wide = out.pivot_table(index=["gold", "predicted"], columns="method", values="pairs", fill_value=0, aggfunc="sum")
    wide = wide.reindex(columns=methods, fill_value=0).astype(int)
    wide["total"] = wide.sum(axis=1)
    wide = wide.reset_index()
    # ties broken by gold then predicted label, so the order is the same on every run
    return wide.sort_values(["total", "gold", "predicted"], ascending=[False, True, True],
                            kind="mergesort").reset_index(drop=True)


def llm_run_table(ev, preds_dir: Path, gold_by_id: dict) -> pd.DataFrame:
    """Scores and error-kind counts for every LLM predictions file in preds_dir (smoke/test runs skipped)."""
    rows = []
    for path in sorted(preds_dir.glob("llm_*.csv")):
        if any(x in path.name for x in ("smoke", "check", "dummy", "example")):
            continue
        try:
            df = load_file(ev, path, gold_by_id)
        except SystemExit:
            continue
        kinds = pd.Series([kind_of(g, p) for g, p in zip(df["gold"], df["pred"])])
        s = ev.micro_scores(df["gold"].tolist(), df["pred"].tolist())
        rows.append({"run_id": df["run_id"].iloc[0], "precision": s["precision"], "recall": s["recall"],
                     "micro_f1": s["f1"], "correct_interactions": s["tp"],
                     **{k: int((kinds == k).sum()) for k in KINDS}})
    out = pd.DataFrame(rows)
    if not out.empty:
        rank = [next((i for i, k in enumerate(LLM_RUN_ORDER) if r.startswith(k)), len(LLM_RUN_ORDER)) for r in out["run_id"]]
        out = out.assign(_r=rank).sort_values(["_r", "run_id"]).drop(columns="_r").reset_index(drop=True)
    return out


def negatives_seen(root: Path = ROOT):
    """(negatives used, training negatives) for LLM fine-tuning with 1 negative per interaction."""
    train, val = root / "data" / "processed" / "ddi_train_instances.jsonl", root / "data" / "splits" / "val_docs.txt"
    if not (train.exists() and val.exists()):
        return None
    tr = pd.read_json(train, lines=True, dtype=False)
    with open(val, encoding="utf-8") as fh:
        docs = {line.strip() for line in fh if line.strip()}
    if "document_id" in tr:
        tr = tr[~tr["document_id"].isin(docs)]
    is_pos = tr["label"] != "negative"
    pos, neg = int(is_pos.sum()), int((~is_pos).sum())
    repeated = 0
    if {"e1", "e2", "sentence_id"} <= set(tr.columns):
        keys = pd.Series([frozenset((str(a.get("text", "")).lower().strip(), str(b.get("text", "")).lower().strip()))
                          for a, b in zip(tr["e1"], tr["e2"])], index=tr.index)
        real = keys[is_pos].groupby(tr.loc[is_pos, "sentence_id"]).agg(set)
        repeated = int(((~is_pos) & pd.Series([k in real.get(sid, set()) for k, sid in zip(keys, tr["sentence_id"])],
                                              index=tr.index)).sum())
    return {"used": min(pos, neg), "negatives": neg, "repeated": repeated}


def examples(t: pd.DataFrame, methods: list[str], mask) -> pd.DataFrame:
    """Return the pairs selected by mask with their context and each method's prediction."""
    cols = (["sentence_id", "source", "gold"] + methods +
            ["drug1", "drug2", "real_interactions_in_sentence", "sentence", "n_drugs", "n_words"])
    out = t.loc[mask, cols].rename(columns={m: f"pred_{m}" for m in methods})
    return out.reset_index()


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def md_table(df: pd.DataFrame, floats: int = 3) -> str:
    """Return the DataFrame as a Markdown table, with floats rounded (1 decimal for *pct columns)."""
    if df is None or df.empty:
        return "_(none)_\n"
    cols = list(map(str, df.columns))
    def fmt(v, c):
        """Format one cell value for the Markdown table."""
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{1 if c.endswith('pct') else floats}f}"
        return str(v).replace("|", "/")
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v, c) for v, c in zip(row, cols)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def ratio(a: float, b: float) -> str:
    """Return a / b formatted like '2.5x', or 'n/a' when b is zero."""
    return f"{a / b:.1f}x" if b else "n/a"


def seed_range_note(t: pd.DataFrame, seed_groups: dict, chosen: dict) -> str | None:
    """How the repeated-mention false alarms vary across the seeds of a seed group."""
    parts = []
    rep = t["repeated_mention"]
    for method, frames in seed_groups.items():
        counts = {run: int((df["pred"].reindex(t.index)[rep] != "negative").sum()) for run, df in frames.items()}
        lo, hi = min(counts.values()), max(counts.values())
        parts.append(f"across all {len(counts)} seeds of the {method} it is {lo}-{hi} of {int(rep.sum())} "
                     f"(the analysed seed {chosen[method].rsplit('_seed', 1)[-1]}: {counts[chosen[method]]})")
    return ("- The median seed is not a lucky pick: " + "; ".join(parts) + ".") if parts else None


def example_sentence(t: pd.DataFrame, methods: list[str]) -> str | None:
    """One short repeated-mention false alarm of the LLM that the other methods get right."""
    if "llm" not in methods:
        return None
    mask = t["repeated_mention"] & (t["llm"] != "negative")
    for m in methods:
        if m != "llm":
            mask &= t[m] == "negative"
    cand = t[mask]
    if cand.empty:
        return None
    r = cand.loc[cand["sentence"].str.len().idxmin()]
    return (f"Example ({r.name}): \"{r['sentence']}\" The real interaction is "
            f"{r['real_interactions_in_sentence']}. The pair {r['drug1']} - {r['drug2']} uses another mention of the "
            f"same drugs and is negative; the LLM says {r['llm']}, the other methods say negative.")


def write_summary(path: Path, chosen: dict, et: pd.DataFrame, fa: pd.DataFrame, by_len: pd.DataFrame,
                  by_drugs: pd.DataFrame, conf: pd.DataFrame, llm_runs: pd.DataFrame, methods: list[str],
                  t: pd.DataFrame, seed_note: str | None = None) -> None:
    """Write the README.md summary: all result tables plus the main findings in words."""
    e = et.set_index("method")
    f = fa.set_index("method")
    lines = ["# Day 6: what kinds of errors each method makes", "",
             "Owner: Tejas. Generated by `methods/llm/day6_errors.py`. Same runs as Pavani's Day 6 "
             "comparison (`results/comparison/`), which shows *who* gets each pair right; this page shows "
             "*what kind* of error each method makes, on all 5,716 test pairs. Scores come from "
             "`eval/evaluate.py`.", "",
             "Runs: " + ", ".join(f"{m} = `{r}`" for m, r in chosen.items()) + ".", "",
             "Error kinds: **missed** = a real interaction predicted as negative; **false alarm** = a "
             "negative pair predicted as an interaction; **wrong type** = an interaction with the wrong label.", "",
             "## 1. Error kinds per method", "",
             md_table(et[["method", "precision", "recall", "micro_f1", "errors"] + KINDS
                         + ["only_this_method_wrong", "all_methods_wrong"]])]
    if {"llm", "transformer", "classical"} <= set(methods):
        lines += [
            f"- The fine-tuned LLM makes **{e.at['llm', 'false_alarm']} false alarms**, "
            f"{ratio(e.at['llm', 'false_alarm'], e.at['transformer', 'false_alarm'])} the transformer "
            f"({e.at['transformer', 'false_alarm']}) and {ratio(e.at['llm', 'false_alarm'], e.at['classical', 'false_alarm'])} "
            f"the classical model ({e.at['classical', 'false_alarm']}).",
            f"- It misses the fewest interactions: {e.at['llm', 'missed']}, against {e.at['transformer', 'missed']} "
            f"(transformer) and {e.at['classical', 'missed']} (classical). So its F1 gap to the transformer comes "
            f"from precision, not recall.",
            f"- Wrong types are about the same for all three ({', '.join(str(e.at[m, 'wrong_type']) for m in methods)}).",
            ""]
    lines += ["## 2. False alarms: right drugs, wrong mention", ""]
    rep_n = int(f["repeated_mention_pairs"].iloc[0]) if not f.empty else 0
    ex = example_sentence(t, methods)
    lines += [f"{rep_n} negative test pairs repeat the drug names of a real interaction in the same sentence: "
              "the same two drugs, but at least one of them is another mention. The DDI annotation labels "
              "the mentions in the statement of the interaction, and every method is told which mentions "
              "the pair is about (markers, placeholders or `<DRUG1>`/`<DRUG2>` tags)."]
    if ex:
        lines += ["", ex]
    lines += ["", md_table(fa[["method", "false_alarms", "false_alarms_on_repeated_mentions",
                               "rate_on_repeated_mentions_pct", "share_of_false_alarms_pct",
                               "rate_other_pairs_in_sentence_with_interaction_pct",
                               "rate_in_sentence_without_interaction_pct"]])]
    if {"llm", "transformer"} <= set(f.index):
        r, tr_ = f.loc["llm"], f.loc["transformer"]
        others = "; ".join(f"{m} {f.at[m, 'rate_on_repeated_mentions_pct']:.0f}% "
                           f"({int(f.at[m, 'false_alarms_on_repeated_mentions'])})" for m in methods if m != "llm")
        lines += [
            f"- The LLM labels **{r['rate_on_repeated_mentions_pct']:.0f}%** of these pairs as interactions "
            f"({int(r['false_alarms_on_repeated_mentions'])} of {rep_n}); {others}. They make up "
            f"{r['share_of_false_alarms_pct']:.0f}% of the LLM's false alarms.",
            *([seed_note] if seed_note else []),
            f"- On all other negative pairs the LLM is no worse in sentences that contain an interaction "
            f"({r['rate_other_pairs_in_sentence_with_interaction_pct']:.1f}%) than in sentences without one "
            f"({r['rate_in_sentence_without_interaction_pct']:.1f}%). So it does not confuse neighbouring pairs in "
            f"general: it fails specifically when the same drug names come back.",
            f"- Sensitivity check, not an official score: without the {rep_n} repeated-mention pairs, micro F1 goes "
            + ", ".join(f"{m} {f.at[m, 'micro_f1']:.3f} -> {f.at[m, 'f1_without_repeated_mentions']:.3f}" for m in methods)
            + f". The gap between the transformer and the LLM shrinks from "
            f"{tr_['micro_f1'] - r['micro_f1']:+.3f} to {tr_['f1_without_repeated_mentions'] - r['f1_without_repeated_mentions']:+.3f}.",
        ]
        seen = negatives_seen()
        if seen and seen["negatives"]:
            share = seen["used"] / seen["negatives"]
            lines.append(
                f"- The tags mark the right mentions, so the LLM answers about the drug names rather than the marked "
                f"positions. A likely reason (not tested): fine-tuning drew 1 random negative per interaction, so it saw "
                f"{seen['used']:,} of {seen['negatives']:,} training negatives ({100 * share:.1f}%), and only about "
                f"{round(seen['repeated'] * share):,} of the {seen['repeated']:,} repeated-mention negatives. The "
                f"transformer and the classical model trained on every negative, with class weights. More negatives, or extra repeated-mention negatives, are the "
                f"obvious next experiment.")
        lines += ["- Examples: `examples/llm_repeated_mention_false_alarms.csv` (each row lists the real interaction "
                  "in the same sentence).", ""]
    def compact(df):
        """Keep only the bucket, count, F1, false-alarm and missed columns that exist in df."""
        keep = ["bucket", "pairs", "interactions"] + [f"f1_{m}" for m in methods] + \
               [f"false_alarm_{m}" for m in methods] + [f"missed_{m}" for m in methods]
        return df[[c for c in keep if c in df.columns]]
    lines += ["## 3. By sentence length", "", md_table(compact(by_len)),
              "## 4. By number of drugs in the sentence", "", md_table(compact(by_drugs)),
              "Long sentences and sentences with many drugs hold most of the negative pairs, so that is where "
              "false alarms add up. Wrong-type counts per bucket are in the CSV files. Buckets with few "
              "interactions give noisy F1.", "",
              "## 5. Which interaction types get swapped (wrong type)", "", md_table(conf.head(10)),
              (f"`{conf.iloc[0]['gold']}` read as `{conf.iloc[0]['predicted']}` is the most common swap for every "
               f"method ({', '.join(f'{m} {int(conf.iloc[0][m])}' for m in methods)}). Pavani's comparison shows "
               f"many of these are pairs all three methods get wrong, which points at the int/effect boundary "
               f"in the annotation." if not conf.empty else ""), "",
              "## 6. All LLM runs", "", md_table(llm_runs),
              "Prompting without training fails mainly through false alarms; fine-tuning cuts them sharply "
              "but they stay the LLM's main error.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_kinds(et: pd.DataFrame, fa: pd.DataFrame, path: Path) -> None:
    """Save a two-panel bar chart: error kinds per method and false-alarm rates on negative pairs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = [DISPLAY.get(m, m) for m in et["method"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(methods))
    w = 0.26
    colors = {"missed": "#4C78A8", "false_alarm": "#E45756", "wrong_type": "#B279A2"}
    for i, k in enumerate(KINDS):
        vals = et[k].values
        axes[0].bar(x + (i - 1) * w, vals, w, label=KIND_NAMES[k], color=colors[k])
        for xi, v in zip(x + (i - 1) * w, vals):
            axes[0].text(xi, v, str(int(v)), ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x, methods)
    axes[0].set_ylabel("test pairs")
    axes[0].set_title("Error kinds (5,716 test pairs)")
    axes[0].legend(frameon=False, fontsize=8)
    a = fa["rate_on_repeated_mentions_pct"].values
    b = fa["rate_in_sentence_without_interaction_pct"].values
    axes[1].bar(x - 0.2, a, 0.4, label="repeats the drugs of a real interaction", color="#E45756")
    axes[1].bar(x + 0.2, b, 0.4, label="sentence has no interaction", color="#F2B5B4")
    for xi, v in list(zip(x - 0.2, a)) + list(zip(x + 0.2, b)):
        axes[1].text(xi, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x, methods)
    axes[1].set_ylabel("false alarms (% of negative pairs)")
    axes[1].set_title("False alarms on negative pairs")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    """Command-line entry point: run the whole error analysis and write all outputs. Returns 0."""
    ap = argparse.ArgumentParser(description="Day 6: kinds of errors per method (adds to Pavani's day6_compare.py).")
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="<method>:<run_id or seed group> (default: Pavani's Day 6 runs)")
    ap.add_argument("--preds", default=str(ROOT / "preds"))
    ap.add_argument("--instances", default=str(ROOT / "data" / "processed" / "ddi_test_instances.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "comparison" / "errors"))
    ap.add_argument("--plots", action="store_true", help="also save error_kinds.png")
    args = ap.parse_args(argv)

    ev = load_eval()
    preds_dir, inst_path = Path(args.preds), Path(args.instances)
    gold_by_id, note = ev.load_instances(inst_path, None, None, "test")
    print(f"Test pairs: {note}")

    chosen, preds, seed_groups = {}, {}, {}
    for spec in args.runs:
        runs = expand_run(spec, preds_dir)
        frames = {r: load_file(ev, p, gold_by_id) for _, r, p in runs}
        run = runs[0][1] if len(runs) == 1 else median_seed(ev, runs, frames)
        method = runs[0][0]
        if method in chosen:
            raise SystemExit(f"Two runs given for {method}; give one per method.")
        chosen[method], preds[method] = run, frames[run]
        if len(runs) > 1:
            seed_groups[method] = frames
        extra = f" (median of {len(runs)} seeds)" if len(runs) > 1 else ""
        print(f"  {method:<12} {run}{extra}")
    methods = list(chosen)

    info = load_instances(inst_path)
    t = build_table(info, preds)
    et = error_types(ev, t, methods)
    fa = false_alarm_table(ev, t, methods)
    by_len = errors_by(ev, t, methods, "length_bucket", [b[2] for b in LENGTH_BUCKETS])
    by_drugs = errors_by(ev, t, methods, "drugs_bucket", [b[2] for b in DRUG_BUCKETS])
    conf = wrong_type_confusions(t, methods)
    llm_runs = llm_run_table(ev, preds_dir, gold_by_id)

    out = Path(args.out)
    (out / "examples").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"method": m, "run_id": r} for m, r in chosen.items()]).to_csv(out / "runs.csv", index=False)
    et.to_csv(out / "error_types.csv", index=False, float_format="%.4f")
    fa.to_csv(out / "false_alarms.csv", index=False, float_format="%.4f")
    by_len.to_csv(out / "errors_by_length.csv", index=False, float_format="%.4f")
    by_drugs.to_csv(out / "errors_by_drugs.csv", index=False, float_format="%.4f")
    conf.to_csv(out / "wrong_type_confusions.csv", index=False)
    llm_runs.to_csv(out / "llm_runs_error_types.csv", index=False, float_format="%.4f")
    if "llm" in methods:
        others_right = np.logical_and.reduce([t[f"kind_{m}"] == "correct" for m in methods if m != "llm"])
        examples(t, methods, (t["kind_llm"] == "false_alarm") & t["repeated_mention"]).to_csv(
            out / "examples" / "llm_repeated_mention_false_alarms.csv", index=False)
        examples(t, methods, (t["kind_llm"] != "correct") & others_right).to_csv(
            out / "examples" / "llm_only_errors.csv", index=False)
    seed_note = seed_range_note(t, seed_groups, chosen)
    write_summary(out / "README.md", chosen, et, fa, by_len, by_drugs, conf, llm_runs, methods, t, seed_note)
    if args.plots:
        plot_kinds(et, fa, out / "error_kinds.png")

    print("\nError kinds on all test pairs (missed / false alarm / wrong type):")
    for _, r in et.iterrows():
        print(f"  {r['method']:<12} F1={r['micro_f1']:.3f}  errors={r['errors']:>4} = "
              f"{r['missed']} / {r['false_alarm']} / {r['wrong_type']}   only this method: {r['only_this_method_wrong']}")
    print(f"\nFalse alarms on the {int(fa['repeated_mention_pairs'].iloc[0])} pairs that repeat the drugs of a real interaction:")
    for _, r in fa.iterrows():
        print(f"  {r['method']:<12} {r['false_alarms_on_repeated_mentions']:>4} ({r['rate_on_repeated_mentions_pct']:.0f}%), "
              f"{r['share_of_false_alarms_pct']:.0f}% of its false alarms;  F1 without them "
              f"{r['micro_f1']:.3f} -> {r['f1_without_repeated_mentions']:.3f}")
    print(f"\nSaved to {out}/ (start with README.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
