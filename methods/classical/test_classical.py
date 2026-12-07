"""Unit tests for Pavani's part: shared data (data/build_instances.py,
data/make_lc_splits.py) and the classical method (methods/classical/).

Run from the repository root with either:
    .venv/bin/python -m unittest discover -s methods/classical -v
    .venv/bin/python -m pytest methods/classical

Groups:
  TestOffsetsAndPlaceholders  character offsets and DRUG1/DRUG2/DRUG0 replacement
  TestInstanceFiles           the committed shared instance files (counts, labels, IDs)
  TestLearningCurveSplits     shared 10/25/50% subsets: nested, stratified, reproducible
  TestFeatures                feature groups, names and no test-vocabulary leakage
  TestDependencyPath          shortest-path extraction with scispaCy (skipped if not installed)
  TestResampling              class weighting and negative downsampling
  TestStats                   bootstrap CIs and paired tests agree with eval/evaluate.py
  TestComparison              Day 6 helpers: seed groups, median seed, kappa, subsets
"""
import csv
import json
import os
import sys
import tempfile
import unittest
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(REPO, "data"), REPO]

import build_instances as bi  # noqa: E402
import common  # noqa: E402
import features as F  # noqa: E402
import make_lc_splits as lc  # noqa: E402
import stats  # noqa: E402
import subsets  # noqa: E402  (module, not the function, so pytest does not collect it)
from eval.evaluate import micro_f1  # noqa: E402

PROCESSED = os.path.join(REPO, "data", "processed")
LABELS = ["mechanism", "effect", "advise", "int", "negative"]


def load_jsonl(path):
    """Read a JSONL file into a list of dicts."""
    with open(path) as f:
        return [json.loads(line) for line in f]


def ent(eid, offsets, text="x"):
    """Build a minimal entity dict with the given id and offsets."""
    return {"id": eid, "text": text, "type": "drug", "offsets": offsets}


def row(tokens, i1, i2, dep_path=(), lemmas=None):
    """A parsed-instance row in the format of methods/classical/cache/*_parsed.jsonl."""
    lemmas = lemmas or tokens
    lo, hi = sorted((i1, i2))
    return {"tokens": tokens, "lemmas": lemmas, "i1": i1, "i2": i2,
            "between": lemmas[lo + 1:hi], "dep_path": list(dep_path), "label": "negative"}


# --------------------------------------------------------------------------
class TestOffsetsAndPlaceholders(unittest.TestCase):
    """Checks character offsets and DRUG1/DRUG2/DRUG0 placeholder replacement in build_instances.py."""
    def test_offsets_become_end_exclusive(self):
        self.assertEqual(bi.parse_offsets("45-52"), [[45, 53]])

    def test_discontinuous_offsets_keep_every_span(self):
        self.assertEqual(bi.parse_offsets("98-107;124-144"), [[98, 108], [124, 145]])

    def test_targets_and_other_drugs_are_replaced(self):
        text = "Aspirin increases warfarin and ibuprofen levels."
        ents = [ent("e1", [[0, 7]]), ent("e2", [[18, 26]]), ent("e3", [[31, 40]])]
        self.assertEqual(bi.make_placeholder(text, ents, "e1", "e2"),
                         "DRUG1 increases DRUG2 and DRUG0 levels.")

    def test_target_order_follows_the_pair_not_the_sentence(self):
        text = "Aspirin increases warfarin levels."
        ents = [ent("e1", [[0, 7]]), ent("e2", [[18, 26]])]
        self.assertEqual(bi.make_placeholder(text, ents, "e2", "e1"),
                         "DRUG2 increases DRUG1 levels.")

    def test_overlapping_discontinuous_targets_fall_back_to_next_span(self):
        # real corpus case DDI-MedLine.d66.s0.p0: both targets start at character 42
        text = ("Changes in urinary homocysteine following synthetic steroidal estrogen "
                "and progestogen administration to rats.")
        ents = [ent("e0", [[42, 70]]), ent("e1", [[42, 61], [75, 86]])]
        self.assertEqual(bi.make_placeholder(text, ents, "e0", "e1"),
                         "Changes in urinary homocysteine following DRUG1 and DRUG2 "
                         "administration to rats.")

    def test_other_drug_overlapping_a_target_is_dropped(self):
        text = "Calcium channel blockers interact with digoxin."
        ents = [ent("e1", [[0, 24]]), ent("e2", [[39, 46]]), ent("e3", [[0, 7]])]
        out = bi.make_placeholder(text, ents, "e1", "e2")
        self.assertEqual(out, "DRUG1 interact with DRUG2 .")  # placeholders are space-padded
        self.assertNotIn("DRUG0", out)


# --------------------------------------------------------------------------
class TestInstanceFiles(unittest.TestCase):
    """Checks the committed shared instance files: sizes, class counts, labels, IDs and offsets."""
    @classmethod
    def setUpClass(cls):
        cls.rows = {s: load_jsonl(os.path.join(PROCESSED, f"ddi_{s}_instances.jsonl"))
                    for s in ("train", "test")}
        with open(os.path.join(PROCESSED, "class_counts.json")) as f:
            cls.counts = json.load(f)

    def test_official_sizes(self):
        self.assertEqual(len(self.rows["train"]), 27792)
        self.assertEqual(len(self.rows["test"]), 5716)

    def test_class_counts_file_matches_instances(self):
        for split, rows in self.rows.items():
            c = Counter(r["label"] for r in rows)
            for label in LABELS:
                self.assertEqual(c[label], self.counts[split][label], (split, label))

    def test_positive_counts_match_bigbio(self):
        self.assertEqual(sum(r["label"] != "negative" for r in self.rows["train"]), 4021)
        self.assertEqual(sum(r["label"] != "negative" for r in self.rows["test"]), 979)

    def test_label_set_is_exact(self):
        for rows in self.rows.values():
            self.assertEqual({r["label"] for r in rows}, set(LABELS))

    def test_instance_ids_are_unique_and_official(self):
        for rows in self.rows.values():
            ids = [r["instance_id"] for r in rows]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(all(i.startswith(("DDI-DrugBank.d", "DDI-MedLine.d")) and ".p" in i for i in ids))

    def test_no_document_in_both_splits(self):
        train_docs = {r["document_id"] for r in self.rows["train"]}
        test_docs = {r["document_id"] for r in self.rows["test"]}
        self.assertFalse(train_docs & test_docs)

    def test_every_placeholder_has_one_drug1_and_one_drug2(self):
        for rows in self.rows.values():
            for r in rows:
                toks = r["sentence_placeholder"].split()
                self.assertEqual((toks.count("DRUG1"), toks.count("DRUG2")), (1, 1), r["instance_id"])

    def test_offsets_point_at_the_drug_text(self):
        for rows in self.rows.values():
            for r in rows:
                for e in (r["e1"], r["e2"]):
                    if len(e["offsets"]) == 1:
                        s, t = e["offsets"][0]
                        self.assertEqual(r["sentence"][s:t], e["text"], r["instance_id"])


# --------------------------------------------------------------------------
class TestLearningCurveSplits(unittest.TestCase):
    """Checks that the shared 10/25/50% subsets are nested, stratified and reproducible."""
    @classmethod
    def setUpClass(cls):
        cls.train = {r["instance_id"]: r["label"]
                     for r in load_jsonl(os.path.join(PROCESSED, "ddi_train_instances.jsonl"))}
        cls.splits_dir = os.path.join(REPO, "data", "splits")

    def ids(self, pct, seed, folder=None):
        """Return the instance IDs in the learning-curve subset file for pct and seed."""
        with open(os.path.join(folder or self.splits_dir, f"lc_{pct}_seed{seed}.txt")) as f:
            return set(f.read().split())

    def test_nested_within_each_seed(self):
        for seed in (1, 2, 3):
            self.assertTrue(self.ids(10, seed) <= self.ids(25, seed) <= self.ids(50, seed))

    def test_only_training_ids(self):
        for seed in (1, 2, 3):
            self.assertTrue(self.ids(50, seed) <= set(self.train))

    def test_stratified_by_label(self):
        full = Counter(self.train.values())
        for pct in (10, 25, 50):
            sub = Counter(self.train[i] for i in self.ids(pct, 1))
            for label, n in full.items():
                self.assertLessEqual(abs(sub[label] - n * pct / 100), 1, (pct, label))

    def test_rebuild_reproduces_committed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = lc.OUT
            lc.OUT = tmp
            try:
                import contextlib
                import io
                with contextlib.redirect_stdout(io.StringIO()):
                    lc.main()
            finally:
                lc.OUT = old
            for pct in (10, 25, 50):
                for seed in (1, 2, 3):
                    self.assertEqual(self.ids(pct, seed, tmp), self.ids(pct, seed), (pct, seed))


# --------------------------------------------------------------------------
class TestFeatures(unittest.TestCase):
    """Checks the feature groups, their column names and that vocabularies come from training data only."""
    def test_trigger_and_negation_counts(self):
        r = row(["drug1", "increase", "level", "of", "drug2", "not"], 0, 4,
                dep_path=["drug1", "<nsubj", "increase", ">dobj", "drug2"])
        feats = dict(zip(F.TRIGGER_NEG_NAMES, F._trigger_neg_row(r)))
        self.assertEqual(feats["mechanism_sent_count"], 2)      # increase, level
        self.assertEqual(feats["mechanism_between_count"], 2)
        self.assertEqual(feats["mechanism_on_path"], 1.0)
        self.assertEqual(feats["neg_sent_count"], 1)
        self.assertEqual(feats["neg_between"], 0.0)
        self.assertEqual(feats["neg_in_sentence"], 1.0)

    def test_distance_and_drug_count(self):
        r = row(["drug1", "and", "drug0", "with", "drug2"], 0, 4)
        feats = dict(zip(F.DIST_COUNT_NAMES, F._dist_count_row(r)))
        self.assertAlmostEqual(feats["log_distance"], np.log1p(4))
        self.assertAlmostEqual(feats["log_n_other_drugs"], np.log1p(1))
        self.assertEqual(feats["no_other_drugs"], 0.0)
        self.assertEqual(feats["drug1_first"], 1.0)
        self.assertEqual(feats["no_dep_path"], 1.0)
        buckets = [k for k in F.DIST_COUNT_NAMES if k.startswith("tokens_between_")]
        self.assertEqual([feats[k] for k in buckets], [0, 1, 0, 0, 0, 0])  # 3 tokens between

    def corpus(self):
        """Return four small parsed rows used as a toy training corpus."""
        return [row(["drug1", "increases", "drug2", "levels"], 0, 2, ["drug1", "<nsubj", "increase", ">dobj", "drug2"]),
                row(["drug1", "increases", "the", "drug2"], 0, 3, ["drug1", "<nsubj", "increase", ">dobj", "drug2"]),
                row(["avoid", "drug1", "with", "drug2"], 1, 3, ["drug1", ">nmod", "drug2"]),
                row(["avoid", "drug1", "and", "drug2"], 1, 3, ["drug1", ">conj", "drug2"])]

    def test_names_match_columns_and_carry_group_prefix(self):
        fb = F.FeatureBuilder(min_df=1)
        X = fb.fit_transform(self.corpus())
        names = fb.feature_names()
        self.assertEqual(X.shape, (4, len(names)))
        self.assertTrue(all(n.split("::")[0] in F.ALL_GROUPS for n in names))
        self.assertEqual(sum(fb.group_sizes().values()), len(names))

    def test_removing_a_group_removes_its_columns(self):
        full = F.FeatureBuilder(min_df=1).fit(self.corpus())
        ablated = F.FeatureBuilder(groups=[g for g in F.ALL_GROUPS if g != "dep_path"], min_df=1).fit(self.corpus())
        self.assertFalse(any(n.startswith("dep_path::") for n in ablated.feature_names()))
        self.assertEqual(len(full.feature_names()) - len(ablated.feature_names()), full.group_sizes()["dep_path"])

    def test_unknown_group_is_rejected(self):
        with self.assertRaises(AssertionError):
            F.FeatureBuilder(groups=["sent_tfidf", "bag_of_magic"])

    def test_vocabulary_comes_from_training_data_only(self):
        fb = F.FeatureBuilder(groups=["sent_tfidf"], min_df=1).fit(self.corpus())
        unseen = row(["drug1", "potentiates", "drug2"], 0, 2)
        self.assertNotIn("sent_tfidf::potentiates", fb.feature_names())
        X = fb.transform([unseen])
        self.assertEqual(X.shape[1], len(fb.feature_names()))  # same columns as training

    def test_empty_between_and_path_get_markers(self):
        r = row(["drug1", "drug2"], 0, 1)
        self.assertEqual(F._between_tokens(r), ["<adjacent>"])
        self.assertEqual(F._path_tokens(r), ["<nopath>"])


# --------------------------------------------------------------------------
class TestDependencyPath(unittest.TestCase):
    """Checks shortest dependency path extraction with scispaCy (skipped if the model is missing)."""
    @classmethod
    def setUpClass(cls):
        try:
            import preprocess
            cls.pp = preprocess
            cls.nlp = preprocess.load_nlp()
        except Exception as e:  # spacy / en_core_sci_sm not installed
            raise unittest.SkipTest(f"scispaCy model not available: {e}")

    def test_placeholders_stay_single_tokens(self):
        # build_instances pads every placeholder with spaces, so this is the real form
        doc = self.nlp("DRUG1 -induced effects of DRUG2 and DRUG0 .")
        texts = [t.text for t in doc]
        for ph in ("DRUG1", "DRUG2", "DRUG0"):
            self.assertIn(ph, texts)

    def test_path_runs_from_drug1_to_drug2(self):
        doc = self.nlp("DRUG1 decreases the elimination of DRUG2 .")
        toks = [t.text for t in doc]
        path = self.pp.dep_path(doc, toks.index("DRUG1"), toks.index("DRUG2"))
        self.assertEqual(path[0], "drug1")
        self.assertEqual(path[-1], "drug2")
        self.assertIn("decrease", path)
        self.assertTrue(all(p[0] in "<>" for p in path[1::2]))  # every second item is a relation


# --------------------------------------------------------------------------
class TestResampling(unittest.TestCase):
    """Checks class weighting, negative downsampling and the CV tuning metric."""
    def setUp(self):
        self.y = np.array([0] * 10 + [1] * 10 + [4] * 80)   # 20 positives, 80 negatives
        self.X = np.arange(len(self.y)).reshape(-1, 1)

    def test_none_keeps_everything(self):
        X, y, w = common.resample(self.X, self.y, "none")
        self.assertEqual(len(y), 100)
        self.assertIsNone(w)

    def test_weighted_balances_class_totals(self):
        _, y, w = common.resample(self.X, self.y, "weighted")
        totals = {c: w[y == c].sum() for c in np.unique(y)}
        self.assertTrue(np.allclose(list(totals.values()), list(totals.values())[0]))

    def test_downsampling_keeps_all_positives(self):
        for ratio in (1, 2):
            X, y, w = common.resample(self.X, self.y, f"down{ratio}")
            self.assertEqual((y != 4).sum(), 20)
            self.assertEqual((y == 4).sum(), 20 * ratio)
            self.assertIsNone(w)

    def test_downsampling_is_reproducible(self):
        a = common.resample(self.X, self.y, "down1")[0]
        b = common.resample(self.X, self.y, "down1")[0]
        self.assertTrue(np.array_equal(a, b))

    def test_tuning_metric_matches_shared_eval(self):
        rng = np.random.RandomState(0)
        g, p = rng.randint(0, 5, 300), rng.randint(0, 5, 300)
        self.assertAlmostEqual(common.tuning_f1(g, p),
                               micro_f1([LABELS[i] for i in g], [LABELS[i] for i in p]))


# --------------------------------------------------------------------------
class TestStats(unittest.TestCase):
    """Checks that bootstrap CIs and paired tests agree with the shared metric in eval/evaluate.py."""
    def setUp(self):
        rng = np.random.RandomState(1)
        self.gold = list(rng.choice(LABELS, 400, p=[.1, .1, .1, .05, .65]))
        self.pred = [g if rng.rand() < .7 else rng.choice(LABELS) for g in self.gold]

    def test_point_estimate_equals_shared_metric(self):
        W = stats.resample_weights(400, n_boot=50)
        f1, lo, hi = stats.bootstrap_ci(self.gold, self.pred, W)
        self.assertAlmostEqual(f1, micro_f1(self.gold, self.pred))
        self.assertLessEqual(lo, f1)
        self.assertLessEqual(f1, hi)

    def test_each_resample_equals_metric_on_resampled_data(self):
        W = stats.resample_weights(400, n_boot=5, seed=3)
        counts = stats._counts_per_item(self.gold, self.pred)
        for b in range(5):
            idx = np.repeat(np.arange(400), W[b])
            expect = micro_f1([self.gold[i] for i in idx], [self.pred[i] for i in idx])
            self.assertAlmostEqual(float(stats._f1_from_weights(counts, W[b:b + 1])[0]), expect)

    def test_resamples_have_original_size(self):
        W = stats.resample_weights(400, n_boot=20)
        self.assertTrue((W.sum(axis=1) == 400).all())

    def test_document_resampling_keeps_documents_whole(self):
        groups = [i // 10 for i in range(400)]        # 40 documents of 10 pairs
        W = stats.resample_weights(400, groups=groups, n_boot=20)
        for b in range(20):
            for d in range(40):
                self.assertEqual(len(set(W[b, d * 10:(d + 1) * 10])), 1)

    def test_identical_systems_are_not_different(self):
        W = stats.resample_weights(400, n_boot=100)
        d, lo, hi, p = stats.paired_test(self.gold, self.pred, self.pred, W)
        self.assertEqual((d, lo, hi, p), (0.0, 0.0, 0.0, 1.0))

    def test_clearly_better_system_is_significant(self):
        W = stats.resample_weights(400, n_boot=500)
        d, lo, hi, p = stats.paired_test(self.gold, self.gold, self.pred, W)
        self.assertGreater(d, 0)
        self.assertGreater(lo, 0)
        self.assertLess(p, 0.01)

    def test_same_seed_gives_same_resamples(self):
        self.assertTrue(np.array_equal(stats.resample_weights(50, n_boot=10, seed=7),
                                       stats.resample_weights(50, n_boot=10, seed=7)))


# --------------------------------------------------------------------------
class TestComparison(unittest.TestCase):
    """Checks the Day 6 helpers: seed groups, median seed, kappa and test subsets."""
    @classmethod
    def setUpClass(cls):
        import day6_compare
        cls.d6 = day6_compare

    def write_pred(self, folder, method, run_id):
        """Write a header-only predictions file for method and run_id into folder."""
        with open(os.path.join(folder, f"{method}_{run_id}.csv"), "w", newline="") as f:
            csv.writer(f).writerow(["instance_id", "gold", "pred", "method", "run_id"])

    def test_seed_group_expands_in_numeric_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            for s in (1, 2, 10):
                self.write_pred(tmp, "transformer", f"bert_seed{s}")
            self.write_pred(tmp, "classical", "xgboost_weighted")
            runs = self.d6.expand_runs(["transformer:bert", "classical:xgboost_weighted"], tmp)
            self.assertEqual([r[1] for r in runs], ["bert_seed1", "bert_seed2", "bert_seed10", "xgboost_weighted"])

    def test_missing_run_stops_with_clear_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as cm:
                self.d6.expand_runs(["llm:not-there"], tmp)
            self.assertIn("No predictions for llm:not-there", str(cm.exception))

    def test_median_seed_represents_a_group(self):
        ids = ["a", "b", "c", "d"]
        gold = ["effect", "effect", "mechanism", "negative"]
        preds = {
            "transformer:m_seed1": dict(zip(ids, ["effect", "effect", "mechanism", "negative"])),   # F1 1.0
            "transformer:m_seed2": dict(zip(ids, ["negative"] * 4)),                                 # F1 0.0
            "transformer:m_seed3": dict(zip(ids, ["effect", "negative", "negative", "negative"])),  # F1 0.5
            "classical:x": dict(zip(ids, ["effect"] * 4)),
        }
        chosen = self.d6.pick_one_per_method(preds, ids, gold)
        self.assertEqual(chosen["transformer"], "transformer:m_seed3")
        self.assertEqual(chosen["classical"], "classical:x")

    def test_kappa(self):
        a = ["effect", "negative", "advise", "negative"]
        self.assertEqual(self.d6.kappa(a, a), (1.0, 1.0))
        po, k = self.d6.kappa(a, ["negative", "effect", "negative", "advise"])
        self.assertEqual(po, 0.0)
        self.assertLess(k, 0)

    def test_subsets_select_the_right_pairs(self):
        test = {"p1": {"source": "DrugBank"}, "p2": {"source": "MedLine"}}
        parsed = {
            "p1": {"tokens": ["drug1", "not", "drug2"], "lemmas": ["drug1", "not", "drug2"], "between": ["not"]},
            "p2": {"tokens": ["drug1", "and", "drug0", "drug0", "drug2"], "lemmas": ["drug1", "and", "drug0", "drug0", "drug2"],
                   "between": ["and", "drug0", "drug0"]},
        }
        subs, _ = subsets.test_subsets(test, parsed)
        pick = lambda name: [i for i in test if subs[name](i)]
        self.assertEqual(pick("negation in sentence"), ["p1"])
        self.assertEqual(pick(">= 2 other drugs in sentence"), ["p2"])
        self.assertEqual(pick("no other drugs"), ["p1"])
        self.assertEqual(pick("MedLine"), ["p2"])
        self.assertEqual(pick("all"), ["p1", "p2"])


if __name__ == "__main__":
    unittest.main()
