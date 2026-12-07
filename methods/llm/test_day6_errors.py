"""Tests for day6_errors.py (owner: Tejas).

Run from the repository root:
  python3 -m unittest discover -s methods/llm -p "test_day6_errors.py" -v

The example has 3 sentences and 10 test pairs:
  s0  "Lithium clearance is reduced by thiazides, raising lithium levels."
      p0 Lithium(e0) - thiazides(e1)   mechanism
      p1 Lithium(e0) - lithium(e2)     negative  (same drug twice)
      p2 thiazides(e1) - lithium(e2)   negative  (repeats the drugs of p0: repeated mention)
  s1  4 drugs, 6 pairs: p0 effect, p1..p5 negative
  s2  "Aspirin and warfarin." p0 advise
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day6_errors as de  # noqa: E402

S0 = "Lithium clearance is reduced by thiazides, raising lithium levels."
S1 = "Drug A raises drug B levels; drug C and drug D were also given."
S2 = "Aspirin and warfarin."
PAIRS = [  # instance_id, sentence_id, sentence, (e1 id, text), (e2 id, text), gold, n_entities
    ("DDI-DrugBank.d1.s0.p0", "DDI-DrugBank.d1.s0", S0, ("e0", "Lithium"), ("e1", "thiazides"), "mechanism", 3),
    ("DDI-DrugBank.d1.s0.p1", "DDI-DrugBank.d1.s0", S0, ("e0", "Lithium"), ("e2", "lithium"), "negative", 3),
    ("DDI-DrugBank.d1.s0.p2", "DDI-DrugBank.d1.s0", S0, ("e1", "thiazides"), ("e2", "lithium"), "negative", 3),
    ("DDI-DrugBank.d1.s1.p0", "DDI-DrugBank.d1.s1", S1, ("a", "drug A"), ("b", "drug B"), "effect", 4),
    ("DDI-DrugBank.d1.s1.p1", "DDI-DrugBank.d1.s1", S1, ("a", "drug A"), ("c", "drug C"), "negative", 4),
    ("DDI-DrugBank.d1.s1.p2", "DDI-DrugBank.d1.s1", S1, ("a", "drug A"), ("d", "drug D"), "negative", 4),
    ("DDI-DrugBank.d1.s1.p3", "DDI-DrugBank.d1.s1", S1, ("b", "drug B"), ("c", "drug C"), "negative", 4),
    ("DDI-DrugBank.d1.s1.p4", "DDI-DrugBank.d1.s1", S1, ("b", "drug B"), ("d", "drug D"), "negative", 4),
    ("DDI-DrugBank.d1.s1.p5", "DDI-DrugBank.d1.s1", S1, ("c", "drug C"), ("d", "drug D"), "negative", 4),
    ("DDI-MedLine.d2.s0.p0", "DDI-MedLine.d2.s0", S2, ("x", "Aspirin"), ("y", "warfarin"), "advise", 2),
]
GOLD = [p[5] for p in PAIRS]
CLASSICAL = ["mechanism", "negative", "negative", "negative", "negative", "negative", "negative", "negative", "negative", "effect"]
TRANSFORMER = ["mechanism", "negative", "negative", "effect", "negative", "negative", "negative", "negative", "negative", "negative"]
LLM = ["mechanism", "negative", "mechanism", "effect", "effect", "negative", "negative", "negative", "negative", "advise"]


def write_preds(folder, method, run, preds):
    """Write a predictions file for the example pairs to folder/<method>_<run>.csv."""
    pd.DataFrame({"instance_id": [p[0] for p in PAIRS], "gold": GOLD, "pred": preds,
                  "method": method, "run_id": run}).to_csv(folder / f"{method}_{run}.csv", index=False)


def make_example(root: Path):
    """Write the example predictions files and test instance file under root; return their paths."""
    preds = root / "preds"
    preds.mkdir()
    write_preds(preds, "classical", "xgboost_weighted", CLASSICAL)
    write_preds(preds, "transformer", "bcmb_markers_seed1", GOLD)                 # F1 1.0
    write_preds(preds, "transformer", "bcmb_markers_seed2", TRANSFORMER)          # F1 0.8, the median seed
    write_preds(preds, "transformer", "bcmb_markers_seed3", ["negative"] * 10)    # F1 0
    write_preds(preds, "llm", "ft-qwen1.5b_seed1", LLM)
    write_preds(preds, "llm", "zeroshot-qwen1.5b", ["effect"] * 10)
    inst = root / "test.jsonl"
    with open(inst, "w") as f:
        for iid, sid, sent, (i1, t1), (i2, t2), gold, n in PAIRS:
            f.write(json.dumps({"instance_id": iid, "split": "test", "sentence_id": sid, "sentence": sent,
                                "source": "DrugBank" if "DrugBank" in iid else "MedLine",
                                "e1": {"id": f"{sid}.{i1}", "text": t1}, "e2": {"id": f"{sid}.{i2}", "text": t2},
                                "label": gold, "n_entities": n}) + "\n")
    return preds, inst


class TestHelpers(unittest.TestCase):
    """Tests for the small helpers in day6_errors.py: error kinds, buckets, swaps and run specs."""
    def test_kind_of(self):
        self.assertEqual(de.kind_of("effect", "effect"), "correct")
        self.assertEqual(de.kind_of("effect", "negative"), "missed")
        self.assertEqual(de.kind_of("negative", "int"), "false_alarm")
        self.assertEqual(de.kind_of("int", "effect"), "wrong_type")

    def test_buckets(self):
        self.assertEqual(de.bucket(24, de.LENGTH_BUCKETS), "<25 words")
        self.assertEqual(de.bucket(55, de.LENGTH_BUCKETS), "55+ words")
        self.assertEqual(de.bucket(2, de.DRUG_BUCKETS), "2 drugs")
        self.assertEqual(de.bucket(9, de.DRUG_BUCKETS), "8+ drugs")

    def test_wrong_type_ties_are_ordered(self):
        t = pd.DataFrame({"gold": ["mechanism", "effect", "int", "int"],
                          "m": ["int", "int", "effect", "effect"]})
        t["kind_m"] = "wrong_type"
        out = de.wrong_type_confusions(t, ["m"])
        self.assertEqual(list(zip(out["gold"], out["predicted"])),
                         [("int", "effect"), ("effect", "int"), ("mechanism", "int")])

    def test_bad_run_spec(self):
        with self.assertRaises(SystemExit):
            de.expand_run("no-colon", Path("."))


class TestEndToEnd(unittest.TestCase):
    """Runs day6_errors.main on the example once and checks the files it writes."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        preds, inst = make_example(root)
        cls.out = root / "out"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cls.code = de.main(["--preds", str(preds), "--instances", str(inst), "--out", str(cls.out),
                                "--runs", "classical:xgboost_weighted", "transformer:bcmb_markers",
                                "llm:ft-qwen1.5b_seed1"])
        cls.text = buf.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_median_seed_is_used(self):
        self.assertEqual(self.code, 0)
        runs = pd.read_csv(self.out / "runs.csv").set_index("method")["run_id"].to_dict()
        self.assertEqual(runs["transformer"], "bcmb_markers_seed2")

    def test_error_kinds(self):
        e = pd.read_csv(self.out / "error_types.csv").set_index("method")
        self.assertEqual(tuple(e.loc["classical", ["missed", "false_alarm", "wrong_type"]]), (1, 0, 1))
        self.assertEqual(tuple(e.loc["transformer", ["missed", "false_alarm", "wrong_type"]]), (1, 0, 0))
        self.assertEqual(tuple(e.loc["llm", ["missed", "false_alarm", "wrong_type"]]), (0, 2, 0))
        self.assertEqual(int(e.loc["llm", "only_this_method_wrong"]), 2)
        self.assertEqual(int(e.loc["classical", "only_this_method_wrong"]), 1)
        self.assertEqual(int(e.loc["transformer", "only_this_method_wrong"]), 0)

    def test_repeated_mentions(self):
        f = pd.read_csv(self.out / "false_alarms.csv").set_index("method")
        self.assertEqual(int(f.loc["llm", "repeated_mention_pairs"]), 1)   # only s0.p2
        self.assertEqual(int(f.loc["llm", "false_alarms_on_repeated_mentions"]), 1)
        self.assertAlmostEqual(f.loc["llm", "share_of_false_alarms_pct"], 50.0)
        # LLM: TP 3, FP 2 -> F1 0.75; without s0.p2: TP 3, FP 1 -> F1 6/7
        self.assertAlmostEqual(f.loc["llm", "micro_f1"], 0.75, places=4)
        self.assertAlmostEqual(f.loc["llm", "f1_without_repeated_mentions"], 6 / 7, places=4)

    def test_examples(self):
        ex = pd.read_csv(self.out / "examples" / "llm_repeated_mention_false_alarms.csv")
        self.assertEqual(ex["instance_id"].tolist(), ["DDI-DrugBank.d1.s0.p2"])
        self.assertIn("Lithium - thiazides: mechanism", ex.loc[0, "real_interactions_in_sentence"])
        only = pd.read_csv(self.out / "examples" / "llm_only_errors.csv")
        self.assertEqual(sorted(only["instance_id"]), ["DDI-DrugBank.d1.s0.p2", "DDI-DrugBank.d1.s1.p1"])

    def test_buckets_and_llm_runs(self):
        d = pd.read_csv(self.out / "errors_by_drugs.csv").set_index("bucket")
        self.assertEqual(int(d.loc["3-4 drugs", "pairs"]), 9)
        runs = pd.read_csv(self.out / "llm_runs_error_types.csv")
        self.assertEqual(runs["run_id"].tolist(), ["zeroshot-qwen1.5b", "ft-qwen1.5b_seed1"])
        self.assertEqual(int(runs.loc[0, "false_alarm"]), 7)

    def test_summary(self):
        text = (self.out / "README.md").read_text()
        self.assertIn("right drugs, wrong mention", text)
        self.assertIn("DDI-DrugBank.d1.s0.p2", text)
        self.assertIn("`advise` read as `effect`", text)


if __name__ == "__main__":
    unittest.main()
