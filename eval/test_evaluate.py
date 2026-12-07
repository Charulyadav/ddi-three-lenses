"""Tests for eval/evaluate.py.

Run from the repository root with either:
    python -m unittest discover -s eval -v
    python -m pytest eval
"""
import io
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE / "examples"
IDS = ["DDI-DrugBank.d1.s0.p0", "DDI-DrugBank.d1.s0.p1", "DDI-DrugBank.d1.s1.p0", "DDI-DrugBank.d2.s0.p0",
       "DDI-DrugBank.d2.s0.p1", "DDI-DrugBank.d2.s0.p2", "DDI-MedLine.d5.s0.p0", "DDI-MedLine.d5.s1.p0",
       "DDI-MedLine.d5.s1.p1", "DDI-MedLine.d5.s2.p0"]
GOLD = ["mechanism", "effect", "negative", "advise", "effect", "negative", "int", "negative", "mechanism", "negative"]
PRED = ["mechanism", "effect", "negative", "advise", "mechanism", "effect", "negative", "advise", "mechanism", "negative"]


def pred_rows(pred, gold=GOLD, method="llm", run_id="test-run", ids=IDS):
    """Build predictions-file rows (dicts in the team format) from the given labels and IDs."""
    return [{"instance_id": i, "gold": g, "pred": p, "method": method, "run_id": run_id}
            for i, g, p in zip(ids, gold, pred)]


def write_preds(folder: Path, rows: list, name: str | None = None) -> Path:
    """Write rows to a predictions CSV in folder (default name <method>_<run_id>.csv) and return its path."""
    if name is None:
        name = f"{rows[0]['method']}_{rows[0]['run_id']}.csv"
    path = folder / name
    pd.DataFrame(rows, columns=ev.REQUIRED_COLUMNS).to_csv(path, index=False)
    return path


def quiet(fn, *args):
    """Call fn(*args) with stdout and stderr captured; return (result, stdout text, stderr text)."""
    with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
        code = fn(*args)
    return code, out.getvalue(), err.getvalue()


class TestMetrics(unittest.TestCase):
    """Tests for the metric functions: micro, per-label, macro and detection scores and the confusion matrix."""
    def test_worked_example(self):
        m = ev.micro_scores(GOLD, PRED)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (4, 3, 2))
        self.assertAlmostEqual(m["precision"], 4 / 7)
        self.assertAlmostEqual(m["recall"], 4 / 6)
        self.assertAlmostEqual(m["f1"], 8 / 13)

    def test_perfect_and_all_negative(self):
        self.assertEqual(ev.micro_f1(GOLD, GOLD), 1.0)
        self.assertEqual(ev.micro_f1(GOLD, ["negative"] * len(GOLD)), 0.0)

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

    def test_macro_f1_is_the_mean_of_the_four_types(self):
        # per-type F1: mechanism 0.8, effect 0.5, advise 2/3, int 0
        self.assertAlmostEqual(ev.macro_f1(GOLD, PRED), (0.8 + 0.5 + 2 / 3 + 0) / 4)
        self.assertEqual(ev.macro_f1(GOLD, GOLD), 1.0)

    def test_detection_ignores_the_type(self):
        d = ev.detection_scores(GOLD, PRED)
        self.assertEqual((d["tp"], d["fp"], d["fn"]), (5, 2, 1))
        self.assertAlmostEqual(d["f1"], 10 / 13)
        wrong_type = ev.detection_scores(["effect"], ["mechanism"])
        self.assertEqual((wrong_type["tp"], wrong_type["fp"], wrong_type["fn"]), (1, 0, 0))

    def test_confusion_matrix(self):
        cm = ev.confusion(GOLD, PRED)
        self.assertEqual(cm.shape, (5, 5))
        self.assertEqual(int(cm.values.sum()), len(GOLD))
        self.assertEqual(cm.loc["gold_effect", "pred_mechanism"], 1)
        self.assertEqual(cm.loc["gold_int", "pred_negative"], 1)


class TestFormatRules(unittest.TestCase):
    """Tests that load_predictions enforces the team predictions-file format."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def load(self, rows, name=None):
        """Write rows to a predictions file in the temp folder and load it with load_predictions."""
        return ev.load_predictions([write_preds(self.dir, rows, name)])

    def test_valid_file_loads_without_warnings(self):
        df, warnings = self.load(pred_rows(PRED))
        self.assertEqual(len(df), 10)
        self.assertEqual(warnings, [])

    def test_labels_must_be_exact_lowercase(self):
        with self.assertRaises(ev.EvaluationError) as cm:
            self.load(pred_rows(["MECHANISM"] + PRED[1:]))
        self.assertIn("'MECHANISM' should be 'mechanism'", str(cm.exception))

    def test_advice_spelling_is_rejected_with_hint(self):
        with self.assertRaises(ev.EvaluationError) as cm:
            self.load(pred_rows(PRED[:3] + ["advice"] + PRED[4:]))
        self.assertIn("should be 'advise'", str(cm.exception))

    def test_unknown_label_is_rejected(self):
        with self.assertRaises(ev.EvaluationError):
            self.load(pred_rows(["pharmacokinetic"] + PRED[1:]))

    def test_empty_prediction_is_rejected(self):
        with self.assertRaises(ev.EvaluationError):
            self.load(pred_rows([""] + PRED[1:]))

    def test_method_must_be_allowed(self):
        with self.assertRaises(ev.EvaluationError):
            self.load(pred_rows(PRED, method="gpt"))

    def test_run_id_must_be_lowercase_without_spaces(self):
        with self.assertRaises(ev.EvaluationError):
            self.load(pred_rows(PRED, run_id="Zero Shot"), name="llm_x.csv")

    def test_missing_column_is_rejected(self):
        path = self.dir / "llm_x.csv"
        pd.DataFrame(pred_rows(PRED)).drop(columns=["gold"]).to_csv(path, index=False)
        with self.assertRaises(ev.EvaluationError):
            ev.load_predictions([path])

    def test_duplicate_instance_is_rejected(self):
        rows = pred_rows(PRED)
        rows[1]["instance_id"] = rows[0]["instance_id"]
        with self.assertRaises(ev.EvaluationError):
            self.load(rows)

    def test_wrong_file_name_and_column_order_warn(self):
        path = self.dir / "my_predictions.csv"
        pd.DataFrame(pred_rows(PRED))[["gold", "instance_id", "pred", "method", "run_id"]].to_csv(path, index=False)
        _, warnings = ev.load_predictions([path])
        self.assertTrue(any("expected the file name llm_test-run.csv" in w for w in warnings))
        self.assertTrue(any("agreed order" in w for w in warnings))


class TestGoldFromInstanceFile(unittest.TestCase):
    """Tests for reading gold labels from the instance file and checking coverage."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.instances = self.dir / "test_instances.jsonl"
        pd.DataFrame({"instance_id": IDS, "label": GOLD}).to_json(self.instances, orient="records", lines=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_scores_use_instance_gold_not_file_gold(self):
        wrong_gold = ["negative"] * 10
        df, _ = ev.load_predictions([write_preds(self.dir, pred_rows(PRED, gold=wrong_gold))])
        gold_by_id, _ = ev.load_instances(self.instances)
        df, problems, warnings = ev.attach_gold(df, gold_by_id)
        self.assertEqual(problems, [])
        self.assertTrue(any("differs from the instance file" in w for w in warnings))
        self.assertAlmostEqual(ev.micro_f1(df["gold"], df["pred"]), 8 / 13)

    def test_missing_rows_stop_scoring(self):
        df, _ = ev.load_predictions([write_preds(self.dir, pred_rows(PRED[:-1], ids=IDS[:-1], gold=GOLD[:-1]))])
        gold_by_id, _ = ev.load_instances(self.instances)
        _, problems, _ = ev.attach_gold(df, gold_by_id)
        self.assertEqual(len(problems), 1)

    def test_allow_partial_turns_missing_rows_into_a_warning(self):
        df, _ = ev.load_predictions([write_preds(self.dir, pred_rows(PRED[:-1], ids=IDS[:-1], gold=GOLD[:-1]))])
        gold_by_id, _ = ev.load_instances(self.instances)
        _, problems, warnings = ev.attach_gold(df, gold_by_id, allow_partial=True)
        self.assertEqual(problems, [])
        self.assertTrue(any("have no prediction" in w for w in warnings))

    def test_unknown_ids_stop_scoring(self):
        ids = IDS[:-1] + ["DDI-MedLine.d99.s0.p0"]
        df, _ = ev.load_predictions([write_preds(self.dir, pred_rows(PRED, ids=ids))])
        gold_by_id, _ = ev.load_instances(self.instances)
        _, problems, _ = ev.attach_gold(df, gold_by_id, allow_partial=True)
        self.assertTrue(any("not in the instance file" in p for p in problems))

    def test_column_detection_and_split_filter(self):
        path = self.dir / "all_pairs.csv"
        pd.DataFrame({"id": IDS + ["DDI-DrugBank.d9.s0.p0"], "relation": [g.upper() for g in GOLD] + ["EFFECT"],
                      "split": ["test"] * 10 + ["train"]}).to_csv(path, index=False)
        gold_by_id, note = ev.load_instances(path)
        self.assertEqual(len(gold_by_id), 10)
        self.assertEqual(gold_by_id[IDS[0]], "mechanism")
        self.assertIn("split = test", note)

    def test_find_instance_file(self):
        folder = self.dir / "data" / "processed"
        folder.mkdir(parents=True)
        pd.DataFrame({"instance_id": IDS, "label": GOLD}).to_csv(folder / "test_original.csv", index=False)
        pd.DataFrame({"x": [1]}).to_csv(folder / "test_stats.csv", index=False)
        self.assertEqual(ev.find_instance_file(str(folder)).name, "test_original.csv")


class TestSeeds(unittest.TestCase):
    """Tests for scoring runs and averaging runs that differ only by seed."""
    def test_only_seed_runs_are_averaged(self):
        by_run = pd.DataFrame([
            {"method": "transformer", "run_id": "bioclinical-modernbert_seed1", "micro_f1": 0.80},
            {"method": "transformer", "run_id": "bioclinical-modernbert_seed2", "micro_f1": 0.82},
            {"method": "transformer", "run_id": "bioclinical-modernbert_seed3", "micro_f1": 0.84},
            {"method": "classical", "run_id": "logreg_weighted", "micro_f1": 0.60},
            {"method": "classical", "run_id": "svm_weighted", "micro_f1": 0.65},
        ])
        s = ev.summarise_seeds(by_run)
        self.assertEqual(len(s), 1)
        self.assertEqual(s.loc[0, "run_group"], "bioclinical-modernbert")
        self.assertAlmostEqual(s.loc[0, "micro_f1_mean"], 0.82)
        self.assertAlmostEqual(s.loc[0, "micro_f1_std"], 0.02)

    def test_macro_and_detection_columns_are_scored_and_averaged(self):
        rows = []
        for seed, pred in ((1, GOLD), (2, PRED)):
            rows += [{"instance_id": i, "gold": g, "pred": p, "method": "transformer", "run_id": f"m_seed{seed}"}
                     for i, g, p in zip(IDS, GOLD, pred)]
        by_run, _ = ev.score_runs(pd.DataFrame(rows))
        self.assertEqual(list(by_run.columns[-4:]), ["macro_f1", "detection_precision", "detection_recall", "detection_f1"])
        s = ev.summarise_seeds(by_run)
        self.assertAlmostEqual(s.loc[0, "detection_f1_mean"], (1 + 10 / 13) / 2)
        self.assertAlmostEqual(s.loc[0, "macro_f1_mean"], (1 + (0.8 + 0.5 + 2 / 3) / 4) / 2)


class TestCommandLine(unittest.TestCase):
    """Tests for the command-line interface: example files, exit codes and running as a script."""
    def test_examples_run_and_save_outputs(self):
        with tempfile.TemporaryDirectory() as out:
            code, text, err = quiet(ev.main, [str(EXAMPLES / "preds"), "--instances", str(EXAMPLES / "instances_example.csv"),
                                              "--out", out, "--plots"])
            self.assertEqual(code, 0, err)
            self.assertIn("llm / worked-example", text)
            self.assertIn("P=0.571  R=0.667  F1=0.615", text)
            self.assertIn("transformer / demo (3 seeds)", text)
            res = pd.read_csv(Path(out) / "results_by_run.csv")
            self.assertEqual(len(res), 6)
            self.assertTrue((Path(out) / "results_seeds.csv").exists())
            self.assertTrue((Path(out) / "confusion_llm_worked-example.png").exists())

    def test_coverage_failure_gives_exit_code_2(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_preds(Path(d), pred_rows(PRED[:5], ids=IDS[:5], gold=GOLD[:5]))
            code, _, err = quiet(ev.main, [str(p), "--instances", str(EXAMPLES / "instances_example.csv")])
            self.assertEqual(code, 2)
            self.assertIn("Coverage check failed", err)

    def test_format_error_gives_exit_code_1(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_preds(Path(d), pred_rows(["unknown"] + PRED[1:]))
            code, _, _ = quiet(ev.main, [str(p), "--gold-from-preds"])
            self.assertEqual(code, 1)

    def test_runs_as_a_script(self):
        r = subprocess.run([sys.executable, str(HERE / "evaluate.py"), str(EXAMPLES / "preds" / "llm_worked-example.csv"),
                            "--instances", str(EXAMPLES / "instances_example.csv"), "--no-matrix"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("F1=0.615", r.stdout)


if __name__ == "__main__":
    unittest.main()
