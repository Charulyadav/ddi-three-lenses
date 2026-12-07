"""Tests for data.py. Run: python -m unittest discover -s methods/transformer -v"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import (LABELS, apply_lc_subset, build_text, class_weights, insert_markers,  # noqa: E402
                  length_grouped_batches, sample_documents, span, split_train_val)

SENT = ("Pharmacokinetic properties of abacavir were not altered by the addition of either "
        "lamivudine or zidovudine or the combination of lamivudine and zidovudine. ")


def ent(text, start, end):
    """Test entity with the given text and one continuous character span."""
    return {"text": text, "offsets": [[start, end]]}


def inst(iid, doc, source, label="negative"):
    """Test instance built on the shared example sentence (abacavir / lamivudine as targets)."""
    return {"instance_id": iid, "document_id": doc, "source": source, "label": label,
            "sentence": SENT, "sentence_placeholder": "DRUG1 x DRUG2",
            "e1": ent("abacavir", 30, 38), "e2": ent("lamivudine", 82, 92)}


class TestMarkers(unittest.TestCase):
    """Tests for entity marker insertion, spans and the placeholder input."""
    def test_offsets_match_text(self):
        self.assertEqual(SENT[30:38], "abacavir")
        self.assertEqual(SENT[82:92], "lamivudine")

    def test_shared_example(self):
        out = insert_markers(SENT, ent("abacavir", 30, 38), ent("lamivudine", 82, 92))
        self.assertIn("[E1] abacavir [/E1]", out)
        self.assertIn("[E2] lamivudine [/E2]", out)
        self.assertEqual(out.count("[E1]"), 1)
        self.assertEqual(out.count("[E2]"), 1)
        self.assertTrue(out.index("[E1]") < out.index("[E2]"))

    def test_second_mention_not_marked(self):
        out = insert_markers(SENT, ent("abacavir", 30, 38), ent("zidovudine", 96, 106))
        self.assertIn("[E2] zidovudine [/E2] or the combination", out)
        self.assertIn("and zidovudine.", out)

    def test_e2_before_e1(self):
        out = insert_markers("A then B.", ent("B", 7, 8), ent("A", 0, 1))
        self.assertEqual(out, "[E2] A [/E2] then [E1] B [/E1] .")

    def test_adjacent_entities(self):
        out = insert_markers("AB", ent("A", 0, 1), ent("B", 1, 2))
        self.assertEqual(out, "[E1] A [/E1] [E2] B [/E2]")

    def test_discontinuous_span(self):
        self.assertEqual(span({"offsets": [[5, 9], [15, 20]]}), (5, 20))

    def test_placeholder_passthrough(self):
        self.assertEqual(build_text(inst("i", "d", "DrugBank"), "placeholder"), "DRUG1 x DRUG2")


class TestSplits(unittest.TestCase):
    """Tests for the document-level train/validation split and learning-curve subsets."""
    def setUp(self):
        self.data = [inst(f"d{d}.p{p}", f"d{d}", "DrugBank" if d < 40 else "MedLine")
                     for d in range(50) for p in range(3)]

    def test_fallback_split_is_document_level_and_disjoint(self):
        train, val, _ = split_train_val(self.data)
        tr_docs = {x["document_id"] for x in train}
        va_docs = {x["document_id"] for x in val}
        self.assertFalse(tr_docs & va_docs)
        self.assertEqual(len(train) + len(val), len(self.data))
        self.assertEqual({x["source"] for x in val}, {"DrugBank", "MedLine"})

    def test_document_sampling_is_fixed(self):
        self.assertEqual(sample_documents(self.data, 0.25), sample_documents(self.data, 0.25))

    def test_saved_val_file_matches_fallback(self):
        import tempfile
        _, val_fb, _ = split_train_val(self.data)
        docs = sorted({x["document_id"] for x in val_fb})
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "val_docs.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(docs) + "\n")
            train, val, note = split_train_val(self.data, path)
        self.assertEqual([x["instance_id"] for x in val], [x["instance_id"] for x in val_fb])
        self.assertEqual(len(train) + len(val), len(self.data))
        self.assertIn("shared split", note)

    def test_lc_subset_drops_validation_pairs(self):
        train, val, _ = split_train_val(self.data)
        lc_ids = {x["instance_id"] for x in self.data[::2]}  # drawn from the FULL training set
        kept, dropped = apply_lc_subset(train, lc_ids)
        val_ids = {x["instance_id"] for x in val}
        self.assertFalse({x["instance_id"] for x in kept} & val_ids)
        self.assertEqual(dropped, len(lc_ids & val_ids))
        self.assertEqual(len(kept) + dropped, len(lc_ids))


class TestLengthGrouping(unittest.TestCase):
    """Tests for length-grouped batching."""
    def setUp(self):
        self.lengths = [(i * 37) % 101 + 5 for i in range(1000)]

    def test_every_index_once(self):
        batches = length_grouped_batches(self.lengths, 16, seed=1)
        flat = [i for b in batches for i in b]
        self.assertEqual(sorted(flat), list(range(1000)))
        self.assertTrue(all(len(b) <= 16 for b in batches))

    def test_less_padding_than_random(self):
        def padded(batches):
            """Total padded token count of the batches (batch size times longest item, summed)."""
            return sum(len(b) * max(self.lengths[i] for i in b) for b in batches)
        grouped = length_grouped_batches(self.lengths, 16, seed=1)
        import random
        idx = list(range(1000))
        random.Random(1).shuffle(idx)
        plain = [idx[i:i + 16] for i in range(0, 1000, 16)]
        self.assertLess(padded(grouped), 0.8 * padded(plain))

    def test_seed_controls_order(self):
        self.assertEqual(length_grouped_batches(self.lengths, 16, 1), length_grouped_batches(self.lengths, 16, 1))
        self.assertNotEqual(length_grouped_batches(self.lengths, 16, 1), length_grouped_batches(self.lengths, 16, 2))


class TestClassWeights(unittest.TestCase):
    """Tests for the class weight schemes."""
    def test_schemes(self):
        labels = [0] * 80 + [1] * 10 + [2] * 5 + [3] * 4 + [4] * 1
        bal = class_weights(labels, "balanced")
        sq = class_weights(labels, "sqrt")
        self.assertAlmostEqual(bal[0], 100 / (5 * 80))
        self.assertAlmostEqual(bal[4], 100 / (5 * 1))
        for b, s in zip(bal, sq):
            self.assertAlmostEqual(s, b ** 0.5)
        self.assertEqual(class_weights(labels, "none"), [1.0] * len(LABELS))
        with self.assertRaises(ValueError):
            class_weights(labels, "bogus")


if __name__ == "__main__":
    unittest.main()
