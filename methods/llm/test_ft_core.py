"""Tests for ft_core.py (no torch needed). Run from the repo root:
    python -m unittest discover -s methods/llm -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ft_core as fc  # noqa: E402
from prompting import SHORT_SYSTEM_PROMPT, SYSTEM_PROMPT  # noqa: E402

REPO = HERE.parents[1]


def pair(i, label, doc="DDI-DrugBank.d1", marked=True):
    """Build a minimal pair dict for the tests."""
    return {"instance_id": f"{doc}.s0.p{i}", "label": label, "document_id": doc,
            "marked": "<DRUG1>a</DRUG1> b <DRUG2>c</DRUG2>" if marked else None, "e1_text": "a", "e2_text": "c"}


class FakeTokenizer:
    """Mimics apply_chat_template: '<role>content' blocks, then an assistant opener."""
    def __init__(self, system_ok=True):
        self.system_ok = system_ok

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        """Join the messages into '<role>content' text; raise if the system role is not supported."""
        if not self.system_ok and any(m["role"] == "system" for m in messages):
            raise ValueError("System role not supported")
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


class TestSplits(unittest.TestCase):
    """Tests for the document-level train/validation split and ID-file subsets."""
    def test_document_level_split(self):
        pairs = [pair(0, "effect", "DDI-DrugBank.d1"), pair(1, "negative", "DDI-DrugBank.d2"),
                 pair(2, "negative", "DDI-DrugBank.d1")]
        train, val = fc.split_train_val(pairs, {"DDI-DrugBank.d1"})
        self.assertEqual({p["document_id"] for p in val}, {"DDI-DrugBank.d1"})
        self.assertEqual(len(val), 2)
        self.assertEqual(len(train), 1)

    def test_empty_validation_is_an_error(self):
        with self.assertRaises(ValueError):
            fc.split_train_val([pair(0, "effect")], {"DDI-MedLine.d999"})

    def test_restrict_and_id_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ids.txt"
            path.write_text("DDI-DrugBank.d1.s0.p0\n\nDDI-DrugBank.d1.s0.p2\n")
            ids = fc.read_id_file(path)
        pairs = [pair(i, "negative") for i in range(4)]
        self.assertEqual([p["instance_id"] for p in fc.restrict(pairs, ids)],
                         ["DDI-DrugBank.d1.s0.p0", "DDI-DrugBank.d1.s0.p2"])
        self.assertEqual(len(fc.restrict(pairs, None)), 4)

    def test_real_shared_validation_split(self):
        train_file = REPO / "data" / "processed" / "ddi_train_instances.jsonl"
        val_file = REPO / "data" / "splits" / "val_docs.txt"
        if not (train_file.exists() and val_file.exists()):
            self.skipTest("shared data files not present")
        from data import load_pairs
        pairs, problems = load_pairs(train_file, "train")
        train, val = fc.split_train_val(pairs, fc.read_id_file(val_file))
        self.assertEqual(problems, [])
        self.assertEqual(len(val), 2314)                                  # numbers from data/splits/README.md
        self.assertEqual(sum(p["label"] != "negative" for p in val), 409)
        self.assertEqual(len(train) + len(val), 27792)


class TestEpochSample(unittest.TestCase):
    """Tests for epoch_sample(): interactions kept, negative ratio and seeding."""
    def setUp(self):
        self.pairs = ([pair(i, "effect") for i in range(10)] + [pair(100 + i, "negative") for i in range(100)]
                      + [pair(999, "negative", marked=False)])

    def test_keeps_all_interactions_and_ratio(self):
        s = fc.epoch_sample(self.pairs, neg_ratio=2.0, seed=1)
        self.assertEqual(sum(p["label"] == "effect" for p in s), 10)
        self.assertEqual(sum(p["label"] == "negative" for p in s), 20)

    def test_fixed_seed_and_fresh_negatives(self):
        a = fc.epoch_sample(self.pairs, 2.0, seed=1)
        b = fc.epoch_sample(self.pairs, 2.0, seed=1)
        c = fc.epoch_sample(self.pairs, 2.0, seed=2)
        self.assertEqual([p["instance_id"] for p in a], [p["instance_id"] for p in b])
        neg = lambda s: {p["instance_id"] for p in s if p["label"] == "negative"}  # noqa: E731
        self.assertNotEqual(neg(a), neg(c))

    def test_ratio_zero_keeps_everything_marked(self):
        s = fc.epoch_sample(self.pairs, 0, seed=1)
        self.assertEqual(len(s), 110)          # the unmarkable pair is never used
        self.assertNotIn("DDI-DrugBank.d1.s0.p999", {p["instance_id"] for p in s})


class TestPrompts(unittest.TestCase):
    """Tests for the system prompts, chat text and answer text used in fine-tuning."""
    def test_full_and_short_system_prompt(self):
        p = pair(0, "effect")
        self.assertEqual(fc.messages_for(p, "full")[0]["content"], SYSTEM_PROMPT)
        self.assertEqual(fc.messages_for(p, "short")[0]["content"], SHORT_SYSTEM_PROMPT)
        self.assertIn("DRUG1: a", fc.messages_for(p, "short")[-1]["content"])
        with self.assertRaises(ValueError):
            fc.messages_for(p, "long")

    def test_chat_text_with_and_without_system_role(self):
        msgs = fc.messages_for(pair(0, "effect"), "short")
        with_sys = fc.chat_text(FakeTokenizer(system_ok=True), msgs)
        self.assertTrue(with_sys.startswith("<system>"))
        self.assertTrue(with_sys.endswith("<assistant>"))
        no_sys = fc.chat_text(FakeTokenizer(system_ok=False), msgs)
        self.assertTrue(no_sys.startswith("<user>" + SHORT_SYSTEM_PROMPT))

    def test_answer_text_is_valid_json(self):
        from parsing import parse_answer
        for label in ["mechanism", "effect", "advise", "int", "negative"]:
            self.assertEqual(parse_answer(fc.answer_text(label)), (label, None))


class TestEncoding(unittest.TestCase):
    """Tests for encoding training examples, length-sorted batches and padding."""
    def test_loss_only_on_answer(self):
        ids, labels = fc.encode_example([1, 2, 3], [7, 8, 0], max_len=10)
        self.assertEqual(ids, [1, 2, 3, 7, 8, 0])
        self.assertEqual(labels, [fc.IGNORE_INDEX] * 3 + [7, 8, 0])

    def test_too_long_is_skipped(self):
        self.assertIsNone(fc.encode_example(list(range(9)), [1, 2], max_len=10))

    def test_batches_and_padding(self):
        batches = fc.length_sorted_batches([5, 1, 3, 2, 4], batch_size=2)
        self.assertEqual(sorted(i for b in batches for i in b), [0, 1, 2, 3, 4])
        self.assertEqual(batches[0], [1, 3])
        self.assertEqual(fc.pad_right([[1], [1, 2, 3]], 0), [[1, 0, 0], [1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
