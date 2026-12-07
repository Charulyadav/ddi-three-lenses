"""Tests for the pure helpers in analyze_llm.py: python -m unittest discover -s methods/llm -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_llm import kappa, lenient_label, who_is_right  # noqa: E402


class TestKappa(unittest.TestCase):
    """Tests for kappa(): raw agreement and Cohen's kappa."""
    def test_identical_predictions(self):
        a = ["effect", "negative", "advise", "negative"]
        self.assertEqual(kappa(a, a), (1.0, 1.0))

    def test_agreement_no_better_than_chance(self):
        a = ["effect", "effect", "negative", "negative"]
        b = ["effect", "negative", "effect", "negative"]
        po, k = kappa(a, b)
        self.assertAlmostEqual(po, 0.5)
        self.assertAlmostEqual(k, 0.0)

    def test_single_label_everywhere(self):
        self.assertEqual(kappa(["negative"] * 3, ["negative"] * 3), (1.0, 1.0))


class TestWhoIsRight(unittest.TestCase):
    """Tests for who_is_right(): counts of pairs each run gets right."""
    def test_counts(self):
        gold = ["effect", "negative", "int", "advise"]
        a = ["effect", "negative", "negative", "effect"]   # right on 0, 1
        b = ["effect", "effect", "int", "effect"]          # right on 0, 2
        c = who_is_right(gold, a, b)
        self.assertEqual((c["both_right_all"], c["only_a_all"], c["only_b_all"], c["neither_all"]), (1, 1, 1, 1))
        self.assertEqual((c["both_right_interactions"], c["only_a_interactions"],
                          c["only_b_interactions"], c["neither_interactions"]), (1, 0, 1, 1))


class TestLenientLabel(unittest.TestCase):
    """Tests for lenient_label(): mapping near-miss labels in invalid answers."""
    def test_near_miss_is_mapped(self):
        self.assertEqual(lenient_label('{"label": "advice"}', "negative", False), "advise")
        self.assertEqual(lenient_label('```json\n{"label": " Advice "}\n```', "negative", False), "advise")

    def test_valid_answers_are_untouched(self):
        self.assertEqual(lenient_label('{"label": "advice"}', "effect", True), "effect")

    def test_unknown_or_missing_labels_stay_negative(self):
        self.assertEqual(lenient_label('{"label": "pharmacokinetic"}', "negative", False), "negative")
        self.assertEqual(lenient_label("no json here", "negative", False), "negative")
        self.assertEqual(lenient_label(None, "negative", False), "negative")


if __name__ == "__main__":
    unittest.main()
