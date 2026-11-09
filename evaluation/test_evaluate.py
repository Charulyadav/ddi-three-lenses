"""Tests for evaluation/evaluate.py.

Run from the repository root with either:
    python -m unittest discover -s evaluation -v
    python -m pytest evaluation
"""
import io
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402

HERE = Path(__file__).resolve().parent
GOLD = ["mechanism", "effect", "negative", "advise", "effect", "negative", "int", "negative", "mechanism", "negative"]
PRED = ["mechanism", "effect", "negative", "advise", "mechanism", "effect", "negative", "advise", "mechanism", "negative"]


def write_csv(folder: Path, name: str, rows: list[dict]) -> Path:
    path = folder / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def rows_for(gold, pred, method="m", run_id=1, prefix="id"):
    return [{"instance_id": f"{prefix}_{i}", "gold": g, "pred": p, "method": method, "run_id": run_id}
            for i, (g, p) in enumerate(zip(gold, pred))]


class TestMetrics(unittest.TestCase):
    def test_worked_example(self):
        m = ev.micro_scores(GOLD, PRED)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (4, 3, 2))
        self.assertAlmostEqual(m["precision"], 4 / 7)
        self.assertAlmostEqual(m["recall"], 4 / 6)
        self.assertAlmostEqual(m["f1"], 8 / 13)

    def test_perfect_predictions(self):
        m = ev.micro_scores(GOLD, GOLD)
        self.assertEqual(m["f1"], 1.0)
        self.assertEqual(m["fp"], 0)

    def test_all_negative_predictions(self):
        m = ev.micro_scores(GOLD, ["negative"] * len(GOLD))
        self.assertEqual((m["precision"], m["recall"], m["f1"]), (0.0, 0.0, 0.0))

    def test_wrong_type_counts_as_fp_and_fn(self):
        m = ev.micro_scores(["effect"], ["mechanism"])
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (0, 1, 1))

    def test_correct_negatives_are_ignored(self):
        a = ev.micro_scores(["mechanism", "negative"], ["mechanism", "negative"])
        b = ev.micro_scores(["mechanism"] + ["negative"] * 50, ["mechanism"] + ["negative"] * 50)
        self.assertEqual(a, b)

    def test_matches_sklearn_on_random_data(self):
        try:
            from sklearn.metrics import precision_recall_fscore_support
        except ImportError:
            self.skipTest("scikit-learn not installed")
        rng = random.Random(0)
        for _ in range(50):
            n = rng.randint(1, 300)
            g = [rng.choice(ev.LABELS) for _ in range(n)]
            p = [rng.choice(ev.LABELS) for _ in range(n)]
            ours = ev.micro_scores(g, p)
            sp, sr, sf, _ = precision_recall_fscore_support(g, p, labels=ev.POSITIVE, average="micro", zero_division=0)
            self.assertAlmostEqual(ours["precision"], sp)
            self.assertAlmostEqual(ours["recall"], sr)
            self.assertAlmostEqual(ours["f1"], sf)
            per = ev.per_label_scores(g, p)
            _, _, f_each, sup = precision_recall_fscore_support(g, p, labels=ev.POSITIVE, zero_division=0)
            for label, f, s in zip(ev.POSITIVE, f_each, sup):
                self.assertAlmostEqual(per.loc[label, "f1"], f)
                self.assertEqual(per.loc[label, "support"], s)

    def test_confusion_matrix(self):
        cm = ev.confusion(GOLD, PRED)
        self.assertEqual(cm.shape, (5, 5))
        self.assertEqual(int(cm.values.sum()), len(GOLD))
        self.assertEqual(cm.loc["gold_mechanism", "pred_mechanism"], 2)
        self.assertEqual(cm.loc["gold_effect", "pred_mechanism"], 1)
        self.assertEqual(cm.loc["gold_int", "pred_negative"], 1)
        self.assertEqual(cm.loc["gold_negative", "pred_negative"], 2)


class TestLoading(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_labels_are_normalised(self):
        rows = rows_for(["MECHANISM", " Advice ", "INT"], ["mechanism", "ADVISE", "int"])
        df = ev.load_predictions([write_csv(self.dir, "p.csv", rows)])
        self.assertEqual(df["gold"].tolist(), ["mechanism", "advise", "int"])
        self.assertEqual(ev.micro_f1(df["gold"], df["pred"]), 1.0)

    def test_unknown_label_is_an_error(self):
        rows = rows_for(["mechanism"], ["pharmacokinetic"])
        with self.assertRaises(ev.EvaluationError):
            ev.load_predictions([write_csv(self.dir, "p.csv", rows)])

    def test_empty_prediction_is_an_error(self):
        rows = rows_for(["mechanism"], [""])
        with self.assertRaises(ev.EvaluationError):
            ev.load_predictions([write_csv(self.dir, "p.csv", rows)])

    def test_missing_column_is_an_error(self):
        rows = [{"instance_id": "a", "gold": "effect", "pred": "effect", "method": "m"}]
        with self.assertRaises(ev.EvaluationError):
            ev.load_predictions([write_csv(self.dir, "p.csv", rows)])

    def test_duplicate_instance_in_one_run_is_an_error(self):
        rows = rows_for(["effect", "effect"], ["effect", "effect"])
        rows[1]["instance_id"] = rows[0]["instance_id"]
        with self.assertRaises(ev.EvaluationError):
            ev.load_predictions([write_csv(self.dir, "p.csv", rows)])

    def test_same_instance_in_different_runs_is_fine(self):
        rows = rows_for(GOLD, PRED, run_id=1) + rows_for(GOLD, GOLD, run_id=2)
        df = ev.load_predictions([write_csv(self.dir, "p.csv", rows)])
        by_run, _ = ev.score_runs(df)
        self.assertEqual(len(by_run), 2)
        summary = ev.summarise_methods(by_run)
        self.assertEqual(int(summary.loc[0, "n_runs"]), 2)
        self.assertAlmostEqual(summary.loc[0, "micro_f1_mean"], (8 / 13 + 1.0) / 2)

    def test_optional_columns_with_mixed_files(self):
        a = rows_for(GOLD, PRED, method="llm_zero_shot")
        for i, r in enumerate(a):
            r["valid"] = 0 if i == 0 else 1
            r["seconds"] = 2.0
        b = rows_for(GOLD, GOLD, method="classical_lr")
        df = ev.load_predictions([write_csv(self.dir, "a.csv", a), write_csv(self.dir, "b.csv", b)])
        by_run, _ = ev.score_runs(df)
        llm = by_run[by_run["method"] == "llm_zero_shot"].iloc[0]
        self.assertAlmostEqual(llm["validity_rate"], 0.9)
        self.assertAlmostEqual(llm["mean_seconds"], 2.0)
        lr = by_run[by_run["method"] == "classical_lr"].iloc[0]
        self.assertTrue(pd.isna(lr["validity_rate"]))

    def test_folder_input(self):
        write_csv(self.dir, "a.csv", rows_for(GOLD, PRED, method="a"))
        write_csv(self.dir, "b.csv", rows_for(GOLD, GOLD, method="b"))
        df = ev.load_predictions([str(self.dir)])
        self.assertEqual(sorted(df["method"].unique()), ["a", "b"])


class TestCoverage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.instances = self.dir / "test.jsonl"
        pd.DataFrame({"instance_id": [f"id_{i}" for i in range(len(GOLD))],
                      "label": [g.upper() for g in GOLD]}).to_json(self.instances, orient="records", lines=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_coverage_passes(self):
        df = ev.load_predictions([write_csv(self.dir, "p.csv", rows_for(GOLD, PRED))])
        self.assertEqual(ev.check_coverage(df, str(self.instances)), [])

    def test_missing_rows_and_wrong_gold_are_reported(self):
        rows = rows_for(GOLD, PRED)[:-1]
        rows[0]["gold"] = "effect"
        df = ev.load_predictions([write_csv(self.dir, "p.csv", rows)])
        problems = ev.check_coverage(df, str(self.instances))
        self.assertEqual(len(problems), 2)


class TestCommandLine(unittest.TestCase):
    def test_examples_run_and_save_outputs(self):
        with tempfile.TemporaryDirectory() as out:
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = ev.main([str(HERE / "examples"), "--out", out, "--plots"])
            self.assertEqual(code, 0)
            text = buf.getvalue()
            self.assertIn("P=0.571  R=0.667  F1=0.615", text)
            self.assertIn("valid outputs: 90.0%", text)
            res = pd.read_csv(Path(out) / "results_by_run.csv")
            self.assertIn("micro_f1", res.columns)
            self.assertTrue((Path(out) / "results_summary.csv").exists())
            self.assertTrue((Path(out) / "confusion_worked_example_run1.png").exists())

    def test_bad_file_gives_exit_code_1(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_csv(Path(d), "bad.csv", rows_for(["effect"], ["unknown"]))
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main([str(p)]), 1)

    def test_runs_as_a_script(self):
        r = subprocess.run([sys.executable, str(HERE / "evaluate.py"), str(HERE / "examples" / "worked_example.csv"),
                            "--no-matrix"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("F1=0.615", r.stdout)


if __name__ == "__main__":
    unittest.main()
