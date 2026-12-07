"""Tests for memorization.py. Run: python -m unittest discover -s methods/transformer -v"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import insert_markers, make_run_id, matched_step_epochs  # noqa: E402
from memorization import (coverage, coverage_buckets, interaction_pairs, make_swap_set, name_vocab,  # noqa: E402
                          swap_instance, target_names, train_pair_labels)


def ent(sentence, text, start=None, typ="drug"):
    """Test entity for text found in the sentence (or at the given start offset)."""
    start = sentence.index(text) if start is None else start
    return {"text": text, "type": typ, "offsets": [[start, start + len(text)]]}


def inst(iid, sentence, a, b, label="effect", a_start=None, b_start=None, types=("drug", "drug")):
    """Test instance with targets a and b in the sentence."""
    return {"instance_id": iid, "document_id": "d", "source": "DrugBank", "label": label,
            "sentence": sentence, "sentence_placeholder": "DRUG1 x DRUG2",
            "e1": ent(sentence, a, a_start, types[0]), "e2": ent(sentence, b, b_start, types[1])}


TRAIN = [inst("t1", "Warfarin and aspirin.", "Warfarin", "aspirin"),
         inst("t2", "Digoxin with quinidine.", "Digoxin", "quinidine", label="negative"),
         inst("t3", "Ketoconazole and NSAIDs.", "Ketoconazole", "NSAIDs", types=("drug", "group")),
         inst("t4", "Rifampin and antacids.", "Rifampin", "antacids", types=("drug", "group"))]
VOCAB = name_vocab(TRAIN)


class TestSwap(unittest.TestCase):
    """Tests for building the name-swapped test set."""
    def test_offsets_point_at_new_names(self):
        s = "Lithium levels rise when lithium is given with thiazides."
        x = inst("x", s, "Lithium", "thiazides", types=("drug", "group"))
        new = swap_instance(x, VOCAB, random.Random(0))
        for k in ("e1", "e2"):
            (a, b), = new[k]["offsets"]
            self.assertEqual(new["sentence"][a:b], new[k]["text"])
        self.assertNotIn("lithium", new["sentence"].lower())   # second mention renamed too
        self.assertNotIn("thiazides", new["sentence"].lower())
        self.assertEqual(new["swap"]["n_mentions_renamed"], 3)
        self.assertIn(new["e2"]["text"].lower(), {"nsaids", "antacids"})  # same entity type
        self.assertEqual(new["label"], "effect")
        marked = insert_markers(new["sentence"], new["e1"], new["e2"])
        self.assertIn(f"[E1] {new['e1']['text']} [/E1]", marked)

    def test_same_drug_gets_same_new_name(self):
        s = "Aspirin with aspirin."
        x = inst("x", s, "Aspirin", "aspirin", b_start=s.rindex("aspirin"))
        new = swap_instance(x, name_vocab(TRAIN[1:]), random.Random(0))
        self.assertEqual(new["e1"]["text"], new["e2"]["text"])

    def test_new_name_not_already_in_sentence(self):
        s = "Lithium and digoxin with warfarin and quinidine."
        x = inst("x", s, "Lithium", "digoxin")
        for seed in range(20):
            new = swap_instance(x, VOCAB, random.Random(seed))
            for k in ("e1", "e2"):
                self.assertNotIn(new[k]["text"].lower(), {"warfarin", "quinidine", "lithium", "digoxin"})

    def test_new_name_never_contains_an_original_name(self):
        train = TRAIN + [inst("t5", "S- warfarin and lithium carbonate.", "S- warfarin", "lithium carbonate")]
        x = inst("x", "Warfarin and lithium.", "Warfarin", "lithium")
        for seed in range(30):
            new = swap_instance(x, name_vocab(train), random.Random(seed))
            for k in ("e1", "e2"):
                self.assertNotIn("warfarin", new[k]["text"].lower())
                self.assertNotIn("lithium", new[k]["text"].lower())

    def test_whole_word_only(self):
        s = "Aspirinate is not aspirin; aspirin and warfarin."
        x = inst("x", s, "aspirin", "warfarin", a_start=s.index("aspirin;"))
        new = swap_instance(x, name_vocab(TRAIN[1:]), random.Random(1))
        self.assertTrue(new["sentence"].startswith("Aspirinate"))

    def test_unswappable_kept_unchanged(self):
        s = "Lithium and thiazides."
        x = inst("x", s, "Lithium", "thiazides")
        x["e1"]["offsets"] = [[0, 3], [4, 7]]  # discontinuous
        self.assertIsNone(swap_instance(x, VOCAB, random.Random(0)))
        out = make_swap_set([x], TRAIN)
        self.assertFalse(out[0]["swapped"])
        self.assertEqual(out[0]["sentence"], s)

    def test_deterministic(self):
        x = inst("x", "Lithium and thiazides.", "Lithium", "thiazides", types=("drug", "group"))
        self.assertEqual(make_swap_set([x], TRAIN), make_swap_set([x], TRAIN))


class TestCoverage(unittest.TestCase):
    """Tests for drug coverage, coverage buckets and training pair labels."""
    def test_buckets(self):
        test = [inst("a", "Warfarin and aspirin.", "Warfarin", "aspirin"),
                inst("b", "Warfarin and lithium.", "Warfarin", "lithium"),
                inst("c", "Lithium and caffeine.", "Lithium", "caffeine"),
                inst("d", "Digoxin and quinidine.", "Digoxin", "quinidine")]
        cov = coverage(test, target_names(TRAIN), interaction_pairs(TRAIN))
        self.assertEqual([cov[i]["n_seen"] for i in "abcd"], [2, 1, 0, 2])
        self.assertEqual([cov[i]["pair_seen"] for i in "abcd"], [True, False, False, False])  # d was negative

    def test_bucket_ids(self):
        test = [inst("a", "Warfarin and aspirin.", "Warfarin", "aspirin"),
                inst("b", "Warfarin and lithium.", "Warfarin", "lithium"),
                inst("c", "Lithium and caffeine.", "Lithium", "caffeine"),
                inst("d", "Digoxin and quinidine.", "Digoxin", "quinidine")]
        cov = coverage(test, target_names(TRAIN), interaction_pairs(TRAIN))
        b = coverage_buckets(list("abcd"), cov)
        self.assertEqual(b["all"], list("abcd"))
        self.assertEqual(b["both drugs seen"], ["a", "d"])
        self.assertEqual(b["one drug seen"], ["b"])
        self.assertEqual(b["neither drug seen"], ["c"])
        self.assertEqual(b["exact pair is a train interaction"], ["a"])
        self.assertEqual(b["both seen, pair not a train interaction"], ["d"])

    def test_train_pair_labels(self):
        train = TRAIN + [inst("t5", "Aspirin then warfarin.", "Aspirin", "warfarin", label="mechanism"),
                         inst("t6", "Warfarin, aspirin.", "Warfarin", "aspirin", label="mechanism")]
        labels = train_pair_labels(train)
        self.assertEqual(labels[frozenset(("warfarin", "aspirin"))], "mechanism")  # 2 mechanism vs 1 effect, order-free
        self.assertNotIn(frozenset(("digoxin", "quinidine")), labels)  # negatives only
        tie = train_pair_labels(TRAIN[:1] + [inst("t7", "Warfarin and aspirin.", "Warfarin", "aspirin", label="advise")])
        self.assertEqual(tie[frozenset(("warfarin", "aspirin"))], "advise")  # tie: alphabetical


class TestRunId(unittest.TestCase):
    """Tests for the run ID format (make_run_id)."""
    def test_formats(self):
        self.assertEqual(make_run_id("bert", "markers", 1), "bert_markers_seed1")
        self.assertEqual(make_run_id("bioclinical-modernbert", "markers", 2, lc_pct=25, lc_seed=2),
                         "bioclinical-modernbert_markers_lc25s2_seed2")
        self.assertEqual(make_run_id("m", "placeholder", 3, class_weight="sqrt", tag="tune"),
                         "tune_m_placeholder_cw-sqrt_seed3")
        self.assertEqual(make_run_id("bioclinical-modernbert", "markers", 1, lc_pct=10, lc_seed=1, tag="steps"),
                         "steps_bioclinical-modernbert_markers_lc10s1_seed1")


class TestMatchedStepEpochs(unittest.TestCase):
    """Tests for the matched-step epoch budget of learning-curve runs."""
    def test_same_steps_as_full_run(self):
        self.assertEqual([matched_step_epochs(p) for p in (10, 25, 50, 100)], [50, 20, 10, 5])
        self.assertEqual(matched_step_epochs(50, full_epochs=4), 8)


if __name__ == "__main__":
    unittest.main()
