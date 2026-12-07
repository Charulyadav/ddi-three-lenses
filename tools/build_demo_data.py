#!/usr/bin/env python3
"""Rebuild the DEMO_DATA block inside demo.py from the repository's saved results.

    python tools/build_demo_data.py

For the team only. demo.py itself is standalone: it never reads project files. Run this after any
result changes so the demo shows the current numbers. It reads data/processed/, preds/ and
results/, picks the examples by fixed rules (no hand-picking) and rewrites the block between the
BEGIN/END DEMO DATA markers in demo.py.
"""
import json
import os

LABELS = ["mechanism", "effect", "advise", "int", "negative"]


def rebuild_data():
    """Collect the demo examples and numbers from data/, preds/ and results/ and rewrite the DEMO_DATA block in demo.py."""
    import csv
    import re
    from decimal import Decimal, ROUND_HALF_UP

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = lambda *a: os.path.join(repo, *a)
    r3 = lambda x: float(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))

    def read_csv(*a):
        """Read a CSV file in the repository (path given as parts) into a list of row dicts."""
        with open(p(*a)) as fh:
            return list(csv.DictReader(fh))

    def preds(name):
        """Return {instance_id: predicted label} from the predictions file preds/<name>."""
        return {r["instance_id"]: r["pred"] for r in read_csv("preds", name)}

    test = {}
    with open(p("data", "processed", "ddi_test_instances.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            test[r["instance_id"]] = r
    runs = [preds("classical_xgboost_weighted.csv"),
            preds("transformer_bioclinical-modernbert_markers_seed4.csv"),  # median seed
            preds("llm_ft-qwen1.5b_seed1.csv")]
    C, T, L = runs

    def pair(iid, title=None):
        """Build the demo record of test pair iid: sentence, drugs, gold label, the three predictions and an optional title."""
        r = test[iid]
        out = {"id": iid, "sentence": " ".join(r["sentence"].split()), "drug1": r["e1"]["text"],
               "drug2": r["e2"]["text"], "gold": r["label"], "preds": [x[iid] for x in runs]}
        if title:
            out["title"] = title
        return out

    full = lambda i: (len(test[i]["sentence"].split()) >= 6 and test[i]["sentence"].strip()[-1:] in ".!?"
                      and test[i]["sentence"].strip()[:1].isupper()
                      and test[i]["e1"]["text"].lower() != test[i]["e2"]["text"].lower())
    shortest = lambda ids: min(ids, key=lambda i: (len(test[i]["sentence"]), i))
    ok = lambda x, i: x[i] == test[i]["label"]

    per_type, used = [], set()
    for lab in LABELS:
        iid = shortest([i for i, r in test.items() if r["label"] == lab and full(i)])
        per_type.append(pair(iid)); used.add(iid)

    cases = []
    pool = [i for i in test if i not in used and test[i]["label"] != "negative" and ok(T, i) and ok(L, i)
            and not ok(C, i) and re.search(r"\b(not|no)\b", test[i]["sentence"].lower()) and full(i)]
    if pool:
        cases.append(pair(shortest(pool), "Negation: the neural models get it, classical ML does not"))
    pool = [i for i in test if i not in used and test[i]["label"] == "int"
            and C[i] == T[i] == L[i] == "effect" and full(i)]
    if pool:
        cases.append(pair(shortest(pool), "All three wrong the same way: gold 'int' read as 'effect'"))
    fa = read_csv("results", "comparison", "errors", "examples", "llm_repeated_mention_false_alarms.csv")
    pool = [r["instance_id"] for r in fa if r["pred_transformer"] == "negative" and r["pred_classical"] == "negative"]
    if pool:
        cases.append(pair(shortest(pool), "LLM false alarm: same drugs mentioned twice, only one mention interacts"))

    master = {r["run_id"]: r for r in read_csv("results", "master_results.csv")}
    rows = [("Transformer", "BioClinical ModernBERT (5 seeds)", "bioclinical-modernbert_markers_mean5"),
            ("Transformer", "BERT-base (3 seeds)", "bert_markers_mean3"),
            ("LLM", "Qwen2.5-1.5B fine-tuned (LoRA)", "ft-qwen1.5b_seed1"),
            ("Classical", "XGBoost", "xgboost_weighted"),
            ("Classical", "Linear SVM", "linsvm_weighted"),
            ("LLM", "Qwen2.5-1.5B zero-shot", "zeroshot-qwen1.5b"),
            ("LLM", "Qwen2.5-1.5B few-shot", "fewshot-qwen1.5b")]
    results = []
    for method, name, rid in rows:
        m = master[rid]
        t = float(m["train_time_min"] or 0)
        r0 = lambda x: int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        train = "none" if t == 0 else (f"{r0(t * 60)} s, CPU" if t < 1 else
                                       f"{r0(t)} min, {'CPU' if method == 'Classical' else 'GPU'}")
        results.append({"method": method, "model": name, "f1": r3(m["micro_f1"]), "train": train})

    sig = read_csv("results", "comparison", "significance.csv")
    sel = lambda a, b: [t for t in sig if t["a"].startswith(a) and t["b"].startswith(b)]
    better = lambda ts: sum(float(t["f1_diff"]) > 0 and float(t["p_value"]) < 0.05 for t in ts)
    worse = lambda ts: sum(float(t["f1_diff"]) < 0 and float(t["p_value"]) < 0.05 for t in ts)
    tc, tl, cl = sel("transformer", "classical"), sel("transformer", "llm"), sel("classical", "llm")
    seeds = [float(r["micro_f1"]) for k, r in master.items()
             if re.fullmatch(r"bioclinical-modernbert_markers_seed\d+", k)]
    significance = {"tr_vs_cl": [better(tc), len(tc)], "tr_vs_llm": [better(tl), worse(tl), len(tl)],
                    "llm_vs_cl": worse(cl) > 0, "n_seeds": len(seeds),
                    "seed_min": r3(min(seeds)), "seed_max": r3(max(seeds))}

    lc_c = [r for r in read_csv("results", "classical", "learning_curve.csv") if r["model"] == "xgboost"]
    lc_t = {r["pct"]: float(r["f1_mean"]) for r in read_csv("results", "transformer_analysis", "learning_curve.csv")
            if r.get("level") == "mean" and r.get("protocol") == "matched steps"}
    learning_curve = []
    for pct in ("10", "25", "50", "100"):
        xs = [float(r["test_f1"]) for r in lc_c if r["pct"] == pct]
        learning_curve.append({"pct": pct + "%", "classical": r3(sum(xs) / len(xs)), "transformer": r3(lc_t[pct])})

    sub = {r["subset"]: r for r in read_csv("results", "comparison", "subsets_by_method.csv")}
    cols = list(next(iter(sub.values())).keys())
    col = {m: next(c for c in cols if c.startswith(m)) for m in ("transformer", "llm", "classical")}
    names = [("all", "all test pairs"), ("negation in sentence", "negation in the sentence"),
             ("MedLine", "MedLine abstracts")]
    names += [(k, "long sentences (top 25%)") for k in sub if k.startswith("long sentence")]
    subsets = [{"name": label, **{m: r3(sub[k][col[m]]) for m in col}} for k, label in names if k in sub]

    with open(p("data", "processed", "class_counts.json")) as fh:
        cc = json.load(fh)
    neg = (cc["train"]["negative"] + cc["test"]["negative"]) / (cc["train"]["instances"] + cc["test"]["instances"])
    counts = {"train_pairs": cc["train"]["instances"], "train_pos": cc["train"]["positive"],
              "test_pairs": cc["test"]["instances"], "test_pos": cc["test"]["positive"], "neg_share": round(neg, 3)}

    data = {"counts": counts, "per_type": per_type, "cases": cases, "results": results,
            "significance": significance, "learning_curve": learning_curve, "subsets": subsets}

    me = os.path.join(repo, "demo.py")
    src = open(me, encoding="utf-8").read()
    begin = src.index("# ---- BEGIN DEMO DATA")
    end = src.index("# ---- END DEMO DATA ----")
    header = src[begin:src.index("\n", begin) + 1]
    block = header + "DEMO_DATA = " + json.dumps(data, indent=1, ensure_ascii=False) \
        .replace(": true", ": True").replace(": false", ": False").replace(": null", ": None") + "\n"
    with open(me, "w", encoding="utf-8") as fh:
        fh.write(src[:begin] + block + src[end:])
    print(f"DEMO_DATA rebuilt: {len(per_type)} type examples, {len(cases)} cases, {len(results)} result rows.")




if __name__ == "__main__":
    rebuild_data()
