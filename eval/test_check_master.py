"""Tests for eval/check_master.py (owner: Tejas).

Run from the repository root:
  python -m unittest discover -s eval -v
"""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_master as cmx  # noqa: E402

IDS = [f"DDI-DrugBank.d1.s{i}.p0" for i in range(6)]
GOLD = ["effect", "negative", "mechanism", "advise", "negative", "int"]
RUNS = {
    ("classical", "xgboost_weighted"): ["effect", "negative", "mechanism", "negative", "negative", "int"],
    ("transformer", "bcmb_markers_seed1"): GOLD,
    ("transformer", "bcmb_markers_seed2"): ["effect", "negative", "negative", "advise", "negative", "int"],
    ("llm", "ft-qwen1.5b_seed1"): ["effect", "effect", "mechanism", "advise", "negative", "int"],
    ("classical", "smoke_logreg"): ["negative"] * 6,   # skipped by name
}


def setup(root: Path, master_rows: list[dict]):
    """Write the example predictions files, instance file and master table under root; return their paths."""
    preds = root / "preds"
    preds.mkdir()
    for (method, run), p in RUNS.items():
        pd.DataFrame({"instance_id": IDS, "gold": GOLD, "pred": p, "method": method, "run_id": run}).to_csv(
            preds / f"{method}_{run}.csv", index=False)
    inst = root / "test_instances.csv"
    pd.DataFrame({"instance_id": IDS, "label": GOLD}).to_csv(inst, index=False)
    master = root / "master.csv"
    pd.DataFrame(master_rows).to_csv(master, index=False)
    return preds, inst, master


def run(root, master_rows):
    """Run check_master.main on the example files and return (exit code, check table, printed text)."""
    preds, inst, master = setup(root, master_rows)
    out = root / "check.csv"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        code = cmx.main(["--master", str(master), "--preds", str(preds), "--instances", str(inst),
                         "--no-ci", "--out", str(out)])
    return code, pd.read_csv(out, keep_default_na=False), buf.getvalue()


# micro F1: xgboost 0.8571 (TP 3, FN 1); seed1 1.0; seed2 0.8571; llm 0.8889 (TP 4, FP 1)
GOOD = [
    {"method": "classical", "run_id": "xgboost_weighted", "micro_p": 1.0, "micro_r": 0.75, "micro_f1": 0.8571,
     "f1_advise": 0.0, "notes": ""},
    {"method": "transformer", "run_id": "bcmb_markers_seed1", "micro_f1": 1.0, "notes": ""},
    {"method": "transformer", "run_id": "bcmb_markers_seed2", "micro_f1": 0.8571, "notes": ""},
    {"method": "transformer", "run_id": "bcmb_markers_mean2", "micro_f1": 0.9286,
     "notes": "mean of seeds 1-2; sample std: micro F1 0.1010"},
    {"method": "llm", "run_id": "ft-qwen1.5b_seed1", "micro_p": 0.8, "micro_r": 1.0, "micro_f1": 0.8889, "notes": ""},
]


class TestCheckMaster(unittest.TestCase):
    """End-to-end tests for check_master.py: matching rows, reported problems and seed counts."""
    def test_all_rows_match(self):
        with tempfile.TemporaryDirectory() as d:
            code, res, text = run(Path(d), GOOD)
        self.assertEqual(code, 0, text)
        self.assertEqual(set(res["status"]), {"ok"})
        self.assertEqual(len(res), 5)            # smoke run is ignored, no "missing row"
        self.assertIn("Every row matches", text)

    def test_problems_are_reported(self):
        rows = [dict(r) for r in GOOD]
        rows[0]["micro_f1"] = 0.80                          # wrong value
        rows[3]["notes"] = "sample std: micro F1 0.2000"    # wrong std
        rows = [r for r in rows if r["run_id"] != "ft-qwen1.5b_seed1"]    # missing row
        rows.append({"method": "llm", "run_id": "old-run", "micro_f1": 0.5, "notes": ""})
        with tempfile.TemporaryDirectory() as d:
            code, res, _ = run(Path(d), rows)
        self.assertEqual(code, 1)
        status = dict(zip(res["run_id"], res["status"]))
        self.assertEqual(status["xgboost_weighted"], "different")
        self.assertEqual(status["bcmb_markers_mean2"], "different")
        self.assertEqual(status["ft-qwen1.5b_seed1"], "missing row")
        self.assertEqual(status["old-run"], "no predictions file")
        details = dict(zip(res["run_id"], res["details"]))
        self.assertIn("micro_f1 0.8000 vs 0.8571", details["xgboost_weighted"])
        self.assertIn("std in notes 0.2000", details["bcmb_markers_mean2"])

    def test_wrong_seed_count(self):
        rows = [dict(r) for r in GOOD]
        rows[3]["run_id"] = "bcmb_markers_mean3"
        with tempfile.TemporaryDirectory() as d:
            _, res, _ = run(Path(d), rows)
        r = res[res["run_id"] == "bcmb_markers_mean3"].iloc[0]
        self.assertEqual(r["status"], "different")
        self.assertIn("3 seeds in the name, 2 predictions files", r["details"])


if __name__ == "__main__":
    unittest.main()
