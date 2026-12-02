#!/usr/bin/env python3
"""Three Lenses on Drug-Drug Interaction Extraction: project demo.

Run from the repository root:

  python demo.py                       guided tour of the whole project (no input needed)
  python demo.py --interactive         interactive menu
  python demo.py --summary             headline results of the whole project
  python demo.py --sentence "[[Aspirin]] increases the bleeding risk of [[warfarin]]."
                                       classify a sentence of your own (live, classical models)
  python demo.py --example random      a random test pair: all three methods side by side
  python demo.py --example random --label int
  python demo.py --example DDI-DrugBank.d610.s0.p3

What runs live and what is replayed:
  * Classical models (Logistic Regression, Linear SVM, XGBoost) run LIVE on any sentence. They
    need the trained models in results/classical/models/ (local, git-ignored); rebuild them with
    methods/classical/preprocess.py then methods/classical/final_train.py.
  * The fine-tuned transformer and LLM were trained on Kaggle/Colab GPUs and their weights are
    not in the repo, so for them the demo replays their REAL test-set predictions from preds/.

Input format for your own sentence: wrap the two target drugs in [[ ]]. Other drugs in the
sentence can be wrapped in {{ }} (optional; they become DRUG0, as in the training data).
"""
import argparse
import csv
import json
import os
import pickle
import random
import re
import sys
from collections import Counter

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(REPO, "methods", "classical"), REPO]

LABELS = ["mechanism", "effect", "advise", "int", "negative"]
MEANING = {
    "mechanism": "one drug changes how the body absorbs, metabolizes or clears the other",
    "effect": "taken together they cause a (pharmacodynamic) effect",
    "advise": "a recommendation or warning about using them together",
    "int": "an interaction is stated, without details",
    "negative": "no interaction between this pair",
}
CLASSICAL = [("logreg", "Logistic Regression"), ("linsvm", "Linear SVM"), ("xgboost", "XGBoost")]
SHOWCASE = [  # (label, predictions file or seed-group prefix)
    ("Classical: XGBoost", "classical_xgboost_weighted.csv"),
    ("Transformer: BioClinical ModernBERT (median seed 4)", "transformer_bioclinical-modernbert_markers_seed4.csv"),
    ("LLM: Qwen2.5-1.5B, LoRA fine-tuned", "llm_ft-qwen1.5b_seed1.csv"),
]
TRANSFORMER_SEEDS = "transformer_bioclinical-modernbert_markers_seed{}.csv"


def rule(title=""):
    print("\n" + ("─" * 4 + f" {title} " if title else "") + "─" * max(0, 72 - len(title) - 6))


def f3(x):
    """3-decimal string, rounding halves up (0.6705 -> 0.671, as in the report)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def path(*parts):
    return os.path.join(REPO, *parts)


# --------------------------------------------------------------------------
# 1. Live prediction on your own sentence (classical models)
# --------------------------------------------------------------------------
_NLP = None


def nlp():
    global _NLP
    if _NLP is None:
        import preprocess
        print("Loading the scispaCy parser (a few seconds)...")
        _NLP = preprocess.load_nlp()
    return _NLP


def to_placeholder(marked):
    """'[[Aspirin]] raises {{heparin}} and [[warfarin]] levels' -> (placeholder text, drug1, drug2)."""
    targets = re.findall(r"\[\[(.+?)\]\]", marked)
    if len(targets) != 2:
        raise ValueError("Mark exactly two target drugs with [[ ]], e.g. "
                         "\"[[Aspirin]] increases the bleeding risk of [[warfarin]].\"")
    names = iter(["DRUG1", "DRUG2"])
    text = re.sub(r"\[\[(.+?)\]\]", lambda m: f" {next(names)} ", marked)
    text = re.sub(r"\{\{(.+?)\}\}", " DRUG0 ", text)
    return " ".join(text.split()), targets[0], targets[1]


def load_classical():
    models = {}
    for key, _ in CLASSICAL:
        f = path("results", "classical", "models", f"{key}_weighted.pkl")
        if os.path.exists(f):
            with open(f, "rb") as fh:
                models[key] = pickle.load(fh)
    return models


def explain_linear(obj, X, label_idx, k=5):
    model, names = obj["model"], obj["features"].feature_names()
    row = list(model.classes_).index(label_idx)
    contrib = X.multiply(model.coef_[row]).tocsr()
    pairs = sorted(zip(contrib.indices, contrib.data), key=lambda p: -p[1])[:k]
    return [(names[j].split("::", 1)[1], names[j].split("::")[0], v) for j, v in pairs if v > 0]


def classify(marked):
    import preprocess
    text, d1, d2 = to_placeholder(marked)
    models = load_classical()
    if not models:
        print("No trained classical models found in results/classical/models/.\n"
              "Build them with:  python methods/classical/preprocess.py && python methods/classical/final_train.py")
        return
    row = preprocess.doc_to_row(nlp()(text))
    rule("Your sentence")
    print(f"  {marked}")
    print(f"  target pair: {d1}  +  {d2}")
    print(f"  model input: {text}")
    print(f"  dependency path: {' '.join(row['dep_path']) or '(none: parser split the sentence)'}")
    rule("Live predictions (classical models)")
    votes = []
    for key, name in CLASSICAL:
        if key not in models:
            continue
        obj = models[key]
        X = obj["features"].transform([row])
        p = int(obj["model"].predict(X)[0])
        votes.append(LABELS[p])
        conf = ""
        if hasattr(obj["model"], "predict_proba"):
            conf = f"  (confidence {obj['model'].predict_proba(X)[0][list(obj['model'].classes_).index(p)]:.0%})"
        print(f"  {name:20s} -> {LABELS[p]:10s}{conf}")
        if key in ("logreg", "linsvm") and LABELS[p] != "negative":
            why = explain_linear(obj, X, p)
            if why:
                print("  " + " " * 22 + "because of: " + ", ".join(f"'{f}' [{g.split('_')[0]}]" for f, g, _ in why))
    top, n = Counter(votes).most_common(1)[0]
    rule("Answer")
    print(f"  {d1} + {d2}: {top.upper()}  ({n} of {len(votes)} classical models agree)")
    print(f"  meaning: {MEANING[top]}")
    print("\n  Note: the transformer and LLM weights are not in the repo, so they can't run live here.\n"
          "  Try  python demo.py --example random  to see all three methods on real test pairs.")


# --------------------------------------------------------------------------
# 2. A test-set pair: all three methods side by side (real saved predictions)
# --------------------------------------------------------------------------
def read_preds(fname):
    f = path("preds", fname)
    if not os.path.exists(f):
        return None
    with open(f) as fh:
        return {r["instance_id"]: r["pred"] for r in csv.DictReader(fh)}


def example(which="random", label=None, seed=None):
    test = {}
    with open(path("data", "processed", "ddi_test_instances.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            test[r["instance_id"]] = r
    if which == "random":
        pool = [i for i, r in test.items() if label is None or r["label"] == label]
        if not pool:
            raise SystemExit(f"No test pairs with label {label!r}. Labels: {', '.join(LABELS)}")
        iid = random.Random(seed).choice(pool)
    elif which in test:
        iid = which
    else:
        raise SystemExit(f"Unknown instance id {which!r} (use an id from data/processed/ddi_test_instances.jsonl)")
    r = test[iid]
    rule(f"Test pair {iid}")
    print(f"  {r['sentence']}")
    print(f"  target pair: {r['e1']['text']}  +  {r['e2']['text']}    ({r['source']})")
    print(f"  GOLD label:  {r['label'].upper()}  ({MEANING[r['label']]})")
    rule("What each method predicted")
    for name, fname in SHOWCASE:
        p = read_preds(fname)
        if p is None:
            print(f"  {name:52s} (predictions file missing)")
            continue
        mark = "✓" if p[iid] == r["label"] else "✗"
        print(f"  {mark} {name:50s} -> {p[iid]}")
    seeds = [read_preds(TRANSFORMER_SEEDS.format(s)) for s in range(1, 6)]
    seeds = [s[iid] for s in seeds if s]
    if seeds:
        c = Counter(seeds)
        print(f"    transformer across its 5 seeds: " + ", ".join(f"{k} ×{v}" for k, v in c.most_common()))
    print(f"\n  Live classical models on the same sentence:")
    classify_placeholder(r)


def classify_placeholder(r):
    """Run the classical models live on a test pair's placeholder sentence."""
    import preprocess
    models = load_classical()
    if not models:
        print("    (no local classical models; see python demo.py --help)")
        return
    row = preprocess.doc_to_row(nlp()(r["sentence_placeholder"]))
    for key, name in CLASSICAL:
        if key in models:
            X = models[key]["features"].transform([row])
            p = LABELS[int(models[key]["model"].predict(X)[0])]
            print(f"    {'✓' if p == r['label'] else '✗'} {name:20s} -> {p}")


# --------------------------------------------------------------------------
# 3. Project summary (read from the result files)
# --------------------------------------------------------------------------
def summary():
    with open(path("results", "master_results.csv")) as fh:
        master = {r["run_id"]: r for r in csv.DictReader(fh)}
    with open(path("data", "processed", "class_counts.json")) as fh:
        counts = json.load(fh)

    rule("The task")
    print("  Read a biomedical sentence, take one pair of drugs in it, and say how they interact:")
    for lab in LABELS:
        print(f"    {lab:10s} {MEANING[lab]}")
    tr, te = counts["train"], counts["test"]
    print(f"\n  Data: DDI Extraction 2013 corpus. Train {tr['instances']:,} pairs ({tr['positive']:,} interactions), "
          f"test {te['instances']:,} pairs ({te['positive']:,} interactions).")
    print("  Metric: micro F1 over the four interaction types (the official DDI 2013 score).")

    rule("Three lenses, same data, same evaluation script")
    rows = [
        ("Classical", "XGBoost", "xgboost_weighted"),
        ("Classical", "Linear SVM", "linsvm_weighted"),
        ("Classical", "Logistic Regression", "logreg_weighted"),
        ("Transformer", "BioClinical ModernBERT (5-seed mean)", "bioclinical-modernbert_markers_mean5"),
        ("Transformer", "BERT-base (3-seed mean)", "bert_markers_mean3"),
        ("Transformer", "BioBERT (3-seed mean)", "biobert_markers_mean3"),
        ("LLM", "Qwen2.5-1.5B, LoRA fine-tuned", "ft-qwen1.5b_seed1"),
        ("LLM", "Qwen2.5-1.5B, zero-shot", "zeroshot-qwen1.5b"),
        ("LLM", "Qwen2.5-1.5B, few-shot", "fewshot-qwen1.5b"),
    ]
    print(f"  {'Method':12s} {'Model':40s} {'P':>6s} {'R':>6s} {'F1':>6s}  {'train':>9s}")
    for method, name, rid in rows:
        m = master.get(rid)
        if not m:
            continue
        t = m.get("train_time_min") or ""
        t = f"{float(t):.1f} min" if t not in ("", "0", "0.0", "0.00") else "none"
        print(f"  {method:12s} {name:40s} {f3(m['micro_p']):>6s} {f3(m['micro_r']):>6s} "
              f"{f3(m['micro_f1']):>6s}  {t:>9s}")

    sig = path("results", "comparison", "significance.csv")
    if os.path.exists(sig):
        rule("Is the difference real? (paired bootstrap, p < 0.05)")
        with open(sig) as fh:
            tests = list(csv.DictReader(fh))

        def count(a, b):
            sel = [t for t in tests if a in t["a"] and b in t["b"]]
            better = sum(float(t["f1_diff"]) > 0 and float(t["p_value"]) < 0.05 for t in sel)
            worse = sum(float(t["f1_diff"]) < 0 and float(t["p_value"]) < 0.05 for t in sel)
            return len(sel), better, worse
        n, b, w = count("transformer", "classical")
        print(f"  transformer vs classical: transformer significantly better in {b} of {n} seeds")
        n, b, w = count("transformer", "llm")
        print(f"  transformer vs fine-tuned LLM: better in {b} of {n} seeds, worse in {w}  -> depends on the seed")
        n, b, w = count("classical", "llm")
        print(f"  fine-tuned LLM vs classical: LLM significantly better" if w else "  classical vs LLM: see significance.csv")

    sub = path("results", "comparison", "subsets_by_method.csv")
    if os.path.exists(sub):
        rule("Where the methods differ (micro F1 on hard sentences)")
        with open(sub) as fh:
            srows = {r["subset"]: r for r in csv.DictReader(fh)}
        cols = list(next(iter(srows.values())).keys())
        tcol = next(c for c in cols if c.startswith("transformer"))
        ccol = next(c for c in cols if c.startswith("classical"))
        lcol = next(c for c in cols if c.startswith("llm"))
        print(f"  {'subset':40s} {'transformer':>11s} {'LLM':>6s} {'classical':>9s}")
        for name in ["all", "negation in sentence", "MedLine", "no other drugs"] + \
                    [k for k in srows if k.startswith("long sentence")]:
            if name in srows:
                s = srows[name]
                print(f"  {name:40s} {f3(s[tcol]):>11s} {f3(s[lcol]):>6s} {f3(s[ccol]):>9s}")

    rule("Key findings")
    for line in [
        "1. The fine-tuned biomedical transformer is the most accurate (0.78), then the fine-tuned LLM (0.74),",
        "   then classical ML (0.67). The cost ranking is the reverse: seconds on a CPU vs GPU hours.",
        "2. The transformer's 5 seeds range from 0.71 to 0.82, so one run is not enough to rank methods.",
        "3. Classical ML wins when labelled data is scarce (10-25% of the training set).",
        "4. The transformer's edge is biggest on negation, long sentences and MedLine abstracts.",
        "5. The small LLM fails when only prompted (F1 0.10-0.14); fine-tuning makes it competitive,",
        "   but it raises many false alarms when the same drugs are mentioned twice.",
        "6. All three methods confuse 'int' with 'effect' on the same pairs, which points at the",
        "   annotation scheme rather than the models.",
        "7. Swapping drug names barely changes predictions: the models read the sentence, not the names.",
    ]:
        print("  " + line)
    print("\n  Details: results/comparison/README.md and docs/report/.")


# --------------------------------------------------------------------------
# 4. Guided tour: the whole project in one run, no input needed
# --------------------------------------------------------------------------
TOUR_SENTENCES = [
    "[[Ketoconazole]] increases the plasma concentrations of [[midazolam]].",
    "[[Warfarin]] should not be combined with [[aspirin]].",
    "[[Alcohol]] may enhance the sedative effect of [[diazepam]].",
    "[[Ibuprofen]] and [[paracetamol]] were given to separate groups of patients.",
]


def bar(x, width=30, top=1.0):
    n = int(round(float(x) / top * width))
    return "█" * n + "·" * (width - n)


def pause_line(text):
    print(f"\n  ▸ {text}")


def tour_live():
    import preprocess
    models = load_classical()
    if not models:
        print("  (classical models not found locally: run methods/classical/preprocess.py and final_train.py)")
        return
    parser = nlp()
    print(f"  {'sentence (target drugs in [[ ]])':74s} {'LogReg':>9s} {'SVM':>9s} {'XGBoost':>9s}")
    for s in TOUR_SENTENCES:
        text, _, _ = to_placeholder(s)
        row = preprocess.doc_to_row(parser(text))
        preds = []
        for key, _ in CLASSICAL:
            X = models[key]["features"].transform([row])
            preds.append(LABELS[int(models[key]["model"].predict(X)[0])])
        print(f"  {s:74s} {preds[0]:>9s} {preds[1]:>9s} {preds[2]:>9s}")


def tour_cases():
    test = {}
    with open(path("data", "processed", "ddi_test_instances.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            test[r["instance_id"]] = r
    P = [read_preds(f) for _, f in SHOWCASE]
    if any(p is None for p in P):
        print("  (prediction files missing in preds/)")
        return
    c, t, l = P
    short = lambda ids: min(ids, key=lambda i: (len(test[i]["sentence"]), i))
    ok = lambda p, i: p[i] == test[i]["label"]
    cases = []
    pool = [i for i in test if test[i]["label"] != "negative" and all(ok(p, i) for p in P)]
    if pool:
        cases.append(("All three methods agree and are right", short(pool)))
    pool = [i for i in test if test[i]["label"] != "negative" and ok(t, i) and ok(l, i) and not ok(c, i)
            and re.search(r"\b(not|no)\b", test[i]["sentence"].lower())]
    if pool:
        cases.append(("Negation: the neural models get it, classical ML does not", short(pool)))
    pool = [i for i in test if test[i]["label"] == "int" and c[i] == t[i] == l[i] == "effect"]
    if pool:
        cases.append(("All three wrong in the same way: gold 'int' read as 'effect' (annotation ambiguity)", short(pool)))
    fa = path("results", "comparison", "errors", "examples", "llm_repeated_mention_false_alarms.csv")
    if os.path.exists(fa):
        with open(fa) as fh:
            ids = [r["instance_id"] for r in csv.DictReader(fh)
                   if r["pred_transformer"] == "negative" and r["pred_classical"] == "negative"]
        ids = [i for i in ids if i in test]
        if ids:
            cases.append(("LLM false alarm: the same drugs mentioned twice, only one mention interacts", short(ids)))
    for title, iid in cases:
        r = test[iid]
        print(f"\n  {title}")
        print(f"    \"{r['sentence']}\"")
        print(f"    pair: {r['e1']['text']} + {r['e2']['text']}    gold: {r['label'].upper()}")
        print("    " + "   ".join(f"{'✓' if p[iid] == r['label'] else '✗'} {name.split(':')[0]}: {p[iid]}"
                                  for (name, _), p in zip(SHOWCASE, P)))


def tour_results():
    with open(path("results", "master_results.csv")) as fh:
        master = {r["run_id"]: r for r in csv.DictReader(fh)}
    rows = [("Transformer  BioClinical ModernBERT (5 seeds)", "bioclinical-modernbert_markers_mean5"),
            ("Transformer  BERT-base (3 seeds)", "bert_markers_mean3"),
            ("LLM          Qwen2.5-1.5B fine-tuned (LoRA)", "ft-qwen1.5b_seed1"),
            ("Classical    XGBoost", "xgboost_weighted"),
            ("Classical    Linear SVM", "linsvm_weighted"),
            ("LLM          Qwen2.5-1.5B zero-shot", "zeroshot-qwen1.5b"),
            ("LLM          Qwen2.5-1.5B few-shot", "fewshot-qwen1.5b")]
    for name, rid in rows:
        if rid in master:
            f1 = master[rid]["micro_f1"]
            print(f"  {name:46s} {bar(f1)} {f3(f1)}")
    print(f"  {'':46s} 0{' ' * 13}0.5{' ' * 13}1.0")


def tour_learning_curve():
    cl = path("results", "classical", "learning_curve.csv")
    tr = path("results", "transformer_analysis", "learning_curve.csv")
    if not (os.path.exists(cl) and os.path.exists(tr)):
        return
    with open(cl) as fh:
        crows = [r for r in csv.DictReader(fh) if r["model"] == "xgboost"]
    with open(tr) as fh:
        trows = [r for r in csv.DictReader(fh) if r.get("level") == "mean" and r.get("protocol") == "matched steps"]
    xgb = {p: sum(float(r["test_f1"]) for r in crows if r["pct"] == p) /
              max(1, sum(r["pct"] == p for r in crows)) for p in ("10", "25", "50", "100")}
    trf = {r["pct"]: float(r["f1_mean"]) for r in trows}
    print(f"  {'training data':14s} {'XGBoost':>9s} {'Transformer':>12s}")
    for p in ("10", "25", "50", "100"):
        if p in trf:
            win = "classical wins" if xgb[p] > trf[p] else "transformer wins"
            print(f"  {p + '%':14s} {f3(xgb[p]):>9s} {f3(trf[p]):>12s}   ({win})")


def tour():
    print("=" * 78)
    print("  THREE LENSES ON DRUG-DRUG INTERACTION EXTRACTION: guided tour (no input needed)")
    print("  Classical ML (Pavani) · fine-tuned transformers (Charul) · LLMs (Tejas)")
    print("=" * 78)

    rule("1. The task")
    print("  Given a sentence and two drugs in it, say how the drugs interact:")
    for lab in LABELS:
        print(f"    {lab:10s} {MEANING[lab]}")
    with open(path("data", "processed", "class_counts.json")) as fh:
        counts = json.load(fh)
    tr, te = counts["train"], counts["test"]
    print(f"\n  Data: DDI Extraction 2013 (DrugBank drug labels + MedLine abstracts)")
    print(f"        train {tr['instances']:,} drug pairs ({tr['positive']:,} interactions), "
          f"test {te['instances']:,} pairs ({te['positive']:,} interactions); about 85% of pairs are negative.")

    rule("2. The pipeline")
    print("""  official XML ─► one instance per drug pair ─┬─► classical: TF-IDF + dependency path + triggers ─► LR / SVM / XGBoost
  (shared data,  original + DRUG1/DRUG2      ├─► transformer: entity markers ─► BERT / BioBERT / (BioClinical) ModernBERT
   Pavani)       placeholder sentence        └─► LLM: prompt with <DRUG1>/<DRUG2> ─► Qwen2.5-1.5B zero/few-shot, LoRA
                                                    │
                       one shared evaluation script (micro F1 over 4 interaction types, Tejas)
                                                    │
                     cross-method comparison: significance, errors, hard cases, data efficiency""")

    rule("3. Live: the classical models read new sentences")
    tour_live()

    rule("4. Real test sentences: where the three methods agree and differ")
    tour_cases()

    rule("5. Results on the official test set (micro F1)")
    tour_results()

    rule("6. How much labelled data does each method need?")
    tour_learning_curve()

    rule("7. Where the methods differ (micro F1 on hard sentences)")
    sub = path("results", "comparison", "subsets_by_method.csv")
    if os.path.exists(sub):
        with open(sub) as fh:
            srows = {r["subset"]: r for r in csv.DictReader(fh)}
        cols = list(next(iter(srows.values())).keys())
        tcol, lcol, ccol = (next(c for c in cols if c.startswith(m)) for m in ("transformer", "llm", "classical"))
        print(f"  {'subset':40s} {'transformer':>11s} {'LLM':>6s} {'classical':>9s}")
        for name in ["all", "negation in sentence", "MedLine"] + [k for k in srows if k.startswith("long sentence")]:
            if name in srows:
                s = srows[name]
                print(f"  {name:40s} {f3(s[tcol]):>11s} {f3(s[lcol]):>6s} {f3(s[ccol]):>9s}")

    rule("8. Key findings")
    for line in [
        "• Fine-tuned biomedical transformer is most accurate (0.78); fine-tuned LLM 0.74; classical 0.67.",
        "• Cost runs the other way: classical trains in seconds on a CPU, the others need GPU hours.",
        "• One run is not enough: the transformer's 5 seeds range from 0.71 to 0.82.",
        "• Classical ML wins with little labelled data; the transformer pulls ahead from 50% of the data.",
        "• The transformer's edge is biggest on negation, long sentences and MedLine abstracts.",
        "• A small LLM fails when only prompted; fine-tuning fixes most of it, but not repeated-mention false alarms.",
        "• All methods confuse 'int' with 'effect' on the same pairs: an annotation issue, not a model issue.",
    ]:
        print("  " + line)
    print("\n  Try it yourself:  python demo.py --interactive   (or --sentence \"[[A]] ... [[B]]\")")
    print("=" * 78)


# --------------------------------------------------------------------------
def menu():
    print("=" * 72)
    print("  Three Lenses on Drug-Drug Interaction Extraction: demo")
    print("  classical ML (Pavani) · fine-tuned transformers (Charul) · LLMs (Tejas)")
    print("=" * 72)
    while True:
        print("\n  1  Classify a sentence of your own (live)")
        print("  2  Show a random test pair (all three methods)")
        print("  3  Show a random test pair of one type (mechanism / effect / advise / int / negative)")
        print("  4  Project summary")
        print("  q  Quit")
        choice = input("\n  Choose: ").strip().lower()
        try:
            if choice == "1":
                print("  Mark the two target drugs with [[ ]] (other drugs optionally with {{ }}).")
                print("  e.g. [[Ketoconazole]] increases the plasma levels of [[midazolam]].")
                s = input("  Sentence: ").strip()
                if s:
                    classify(s)
            elif choice == "2":
                example("random")
            elif choice == "3":
                lab = input(f"  Type ({'/'.join(LABELS)}): ").strip().lower()
                example("random", label=lab)
            elif choice == "4":
                summary()
            elif choice in ("q", "quit", "exit"):
                return
        except (ValueError, SystemExit) as e:
            print(f"  {e}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Demo of the DDI Three Lenses project.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--sentence", help='your own sentence with the two target drugs in [[ ]]')
    ap.add_argument("--example", metavar="ID|random", help="show a test pair (an instance id, or 'random')")
    ap.add_argument("--label", choices=LABELS, help="with --example random: pick a pair with this gold label")
    ap.add_argument("--seed", type=int, help="with --example random: make the pick reproducible")
    ap.add_argument("--summary", action="store_true", help="headline results of the whole project")
    ap.add_argument("--interactive", action="store_true", help="interactive menu")
    args = ap.parse_args(argv)
    if args.summary:
        summary()
    elif args.sentence:
        try:
            classify(args.sentence)
        except ValueError as e:
            raise SystemExit(str(e))
    elif args.example:
        example(args.example, label=args.label, seed=args.seed)
    elif args.interactive:
        menu()
    else:
        tour()


if __name__ == "__main__":
    main()
