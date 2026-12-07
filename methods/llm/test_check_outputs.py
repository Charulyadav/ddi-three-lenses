"""Tests for check_outputs.py: python -m unittest discover -s methods/llm -v"""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_outputs import check_run  # noqa: E402

GOLD = {"p1": "effect", "p2": "negative", "p3": "advise"}
PREDS = [
    {"instance_id": "p1", "gold": "effect", "pred": "effect", "method": "llm", "run_id": "fewshot-x"},
    {"instance_id": "p2", "gold": "negative", "pred": "mechanism", "method": "llm", "run_id": "fewshot-x"},
    {"instance_id": "p3", "gold": "advise", "pred": "negative", "method": "llm", "run_id": "fewshot-x"},
]
LOG = [
    {"instance_id": "p1", "raw": '{"label": "effect"}', "valid": True, "pred": "effect", "skipped": False},
    {"instance_id": "p2", "raw": '```json\n{"label": "mechanism"}\n```', "valid": True, "pred": "mechanism", "skipped": False},
    {"instance_id": "p3", "raw": '{"label": "advice"}', "valid": False, "pred": "negative", "skipped": False},
]
TRAIN = {"test_inference_time_sec": 0.3, "gpu": "NVIDIA L4", "train_time_min": 0.0}


def run(preds=PREDS, log=LOG):
    """Run check_run on copies of the example predictions and log."""
    return check_run("fewshot-x", GOLD, copy.deepcopy(preds), copy.deepcopy(log), TRAIN)


class TestCheckRun(unittest.TestCase):
    """Tests for check_run(): a clean run passes and each kind of problem is reported."""
    def test_clean_run_passes(self):
        rep = run()
        self.assertTrue(rep["ok"], rep["problems"])
        self.assertEqual((rep["valid_answers"], rep["invalid_answers"]), (2, 1))
        self.assertAlmostEqual(rep["validity"], 0.6667)
        self.assertEqual(rep["invalid_reasons"], {"label not allowed: 'advice'": 1})
        self.assertAlmostEqual(rep["seconds_per_pair"], 0.1)

    def test_missing_and_duplicate_rows_fail(self):
        rep = run(preds=[PREDS[0], PREDS[0], PREDS[1]])
        self.assertFalse(rep["ok"])
        text = " ".join(rep["problems"])
        self.assertIn("duplicate IDs", text)
        self.assertIn("missing test pairs", text)

    def test_label_not_allowed_fails(self):
        preds = copy.deepcopy(PREDS)
        preds[0]["pred"] = "advice"
        self.assertIn("labels not allowed", " ".join(run(preds=preds)["problems"]))

    def test_invalid_answer_must_be_negative_in_the_file(self):
        preds = copy.deepcopy(PREDS)
        preds[2]["pred"] = "advise"          # the answer 'advice' is invalid, so the file must say negative
        self.assertIn("prediction-file labels", " ".join(run(preds=preds)["problems"]))

    def test_wrong_valid_flag_in_log_fails(self):
        log = copy.deepcopy(LOG)
        log[2]["valid"] = True
        self.assertIn("'valid' flag", " ".join(run(log=log)["problems"]))

    def test_gold_must_match_instance_file(self):
        preds = copy.deepcopy(PREDS)
        preds[1]["gold"] = "effect"
        self.assertIn("gold labels", " ".join(run(preds=preds)["problems"]))


if __name__ == "__main__":
    unittest.main()
