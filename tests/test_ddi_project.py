"""All unit tests for the DDI three-lenses project in one file.

What it covers (173 tests):
  1. Data and splits + Classical   shared instance files, learning-curve splits, placeholder
                                   building, classical features, resampling, bootstrap stats and
                                   the Day 6 comparison helpers                  (owner: Pavani)
  2. Evaluation                    eval/evaluate.py metrics, file-format rules, gold handling,
                                   command line, and eval/check_master.py        (owner: Tejas)
  3. Transformer                   entity markers, document-level splits, length grouping, class
                                   weights, name-swap/memorization, run queue, config selection
                                                                                 (owner: Charul)
  4. LLM                           prompts, answer parsing, data layouts, backends, end-to-end
                                   dummy run, output checks, analysis helpers, Day 6 error
                                   analysis and fine-tuning core helpers         (owner: Tejas)

This file mirrors the per-folder test files, which stay the source of truth for each component:
  eval/test_evaluate.py, eval/test_check_master.py, methods/classical/test_classical.py,
  methods/llm/test_{analyze_llm,check_outputs,day6_errors,ft_core,llm}.py,
  methods/transformer/test_{data,memorization,run_queue,select_config}.py
Every test method and assertion is copied from those files; only names were prefixed so the
four parts can live in one module (classes are TestClassical*, TestEval*, TestTransformer*,
TestLLM*).

Run from the repository root with any of:
    python -m unittest tests/test_ddi_project.py -v
    python -m unittest discover -s tests -v
    python -m pytest tests/test_ddi_project.py

Tests that need optional extras keep their original skips (scispaCy for the dependency-path
tests, scikit-learn for the sklearn cross-check, the shared data files for the real
validation split). Tests only write to temporary directories.
"""
import contextlib
import copy
import csv
import importlib
import importlib.util
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


# ==========================================================================
# Shared setup and loaders
# ==========================================================================
REPO = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO / "eval"
DATA_DIR = REPO / "data"
CLASSICAL_DIR = REPO / "methods" / "classical"
LLM_DIR = REPO / "methods" / "llm"
TRANSFORMER_DIR = REPO / "methods" / "transformer"

# Module names that exist in more than one folder. methods/llm/data.py and
# methods/transformer/data.py are both imported by their siblings as plain `data`.
CLASHING_NAMES = ("data",)


def _module_dir(module):
    """Return the folder a module was loaded from, or None if it has no file."""
    f = getattr(module, "__file__", None)
    return Path(f).resolve().parent if f else None


def _load_isolated(folder, names, extra_paths=()):
    """Import `names` from `folder` with that folder first on sys.path.

    Any cached module with a clashing (or requested) name that does not come from `folder`
    is set aside first, so the modules' own bare imports (`from data import ...`) resolve to
    their own folder's sibling. Afterwards sys.path is restored, this folder's copies of the
    clashing names are dropped from sys.modules (so the next folder gets its own), and
    whatever was cached before is put back. Returns {name: module}.
    """
    folder = Path(folder).resolve()
    saved_path = list(sys.path)
    set_aside = {}
    for name in set(names) | set(CLASHING_NAMES):
        cached = sys.modules.get(name)
        if cached is not None and _module_dir(cached) != folder:
            set_aside[name] = sys.modules.pop(name)
    sys.path[:0] = [str(folder)] + [str(p) for p in extra_paths]
    try:
        loaded = {name: importlib.import_module(name) for name in names}
    finally:
        sys.path[:] = saved_path
        for name in CLASHING_NAMES:
            cached = sys.modules.get(name)
            if cached is not None and _module_dir(cached) == folder:
                del sys.modules[name]
        sys.modules.update(set_aside)
    for name, module in loaded.items():
        assert _module_dir(module) == folder, f"{name} loaded from {module.__file__}, expected {folder}"
    return loaded


# The classical code (and the original test) also needs data/ and the repo root on the path.
_CLASSICAL_PATHS = (DATA_DIR, REPO)


@contextlib.contextmanager
def _quiet_spacy():
    """spaCy 3.7 raises a DeprecationWarning (about Click) and a FutureWarning when it is
    imported/loaded. They come from inside the library, not our code, so hide only those."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"spacy(\.|$)")
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"spacy(\.|$)")
        yield


def _import_classical(name):
    """Import a classical module lazily (used where the original test imported inside setUpClass)."""
    with _quiet_spacy():
        return _load_isolated(CLASSICAL_DIR, [name], _CLASSICAL_PATHS)[name]


# Data and classical (data/build_instances.py and data/make_lc_splits.py live in data/)
_m = _load_isolated(DATA_DIR, ["build_instances", "make_lc_splits"], (REPO,))
bi, lc = _m["build_instances"], _m["make_lc_splits"]
_m = _load_isolated(CLASSICAL_DIR, ["common", "features", "stats", "subsets"], _CLASSICAL_PATHS)
common, F, stats, subsets = _m["common"], _m["features"], _m["stats"], _m["subsets"]
_saved_path = list(sys.path)
sys.path.insert(0, str(REPO))
try:
    from eval.evaluate import micro_f1  # the shared metric, imported as the classical test does
finally:
    sys.path[:] = _saved_path

# Evaluation
_m = _load_isolated(EVAL_DIR, ["evaluate", "check_master"])
ev, cmx = _m["evaluate"], _m["check_master"]

# Transformer (its own data.py)
_m = _load_isolated(TRANSFORMER_DIR, ["data", "memorization", "run_queue", "select_config"])
tr_data, tr_memorization = _m["data"], _m["memorization"]
run_queue, select_config = _m["run_queue"], _m["select_config"]

# LLM (its own data.py)
_m = _load_isolated(LLM_DIR, ["prompting", "parsing", "data", "backends", "run_llm", "check_outputs",
                              "analyze_llm", "day6_errors", "ft_core"])
llm_prompting, llm_parsing, llm_data = _m["prompting"], _m["parsing"], _m["data"]
backends, run_llm, check_outputs = _m["backends"], _m["run_llm"], _m["check_outputs"]
analyze_llm, de, fc = _m["analyze_llm"], _m["day6_errors"], _m["ft_core"]
assert run_llm.load_pairs is llm_data.load_pairs and fc.build_messages is llm_prompting.build_messages
del _m


# ==========================================================================
# 1. Data and splits + Classical (owner: Pavani)
# ==========================================================================
# ----------------------------------------------------------------------
# From methods/classical/test_classical.py
#   Unit tests for Pavani's part: shared data (data/build_instances.py,
#   data/make_lc_splits.py) and the classical method (methods/classical/).
#
#   Run from the repository root with either:
#       .venv/bin/python -m unittest discover -s methods/classical -v
#       .venv/bin/python -m pytest methods/classical
#
#   Groups:
#     TestClassicalOffsetsAndPlaceholders   character offsets and DRUG1/DRUG2/DRUG0 replacement
#     TestClassicalInstanceFiles            the committed shared instance files (counts, labels, IDs)
#     TestClassicalLearningCurveSplits      shared 10/25/50% subsets: nested, stratified, reproducible
#     TestClassicalFeatures                 feature groups, names and no test-vocabulary leakage
#     TestClassicalDependencyPath           shortest-path extraction with scispaCy (skipped if not installed)
#     TestClassicalResampling               class weighting and negative downsampling
#     TestClassicalStats                    bootstrap CIs and paired tests agree with eval/evaluate.py
#     TestClassicalComparison               Day 6 helpers: seed groups, median seed, kappa, subsets
# ----------------------------------------------------------------------

CL_PROCESSED = os.path.join(REPO, "data", "processed")
CL_LABELS = ["mechanism", "effect", "advise", "int", "negative"]


def cl_load_jsonl(path):
    """Read a JSONL file into a list of dicts."""
    with open(path) as f:
        return [json.loads(line) for line in f]


def cl_ent(eid, offsets, text="x"):
    """Build a minimal entity dict with the given id and offsets."""
    return {"id": eid, "text": text, "type": "drug", "offsets": offsets}


def cl_row(tokens, i1, i2, dep_path=(), lemmas=None):
    """A parsed-instance row in the format of methods/classical/cache/*_parsed.jsonl."""
    lemmas = lemmas or tokens
    lo, hi = sorted((i1, i2))
    return {"tokens": tokens, "lemmas": lemmas, "i1": i1, "i2": i2,
            "between": lemmas[lo + 1:hi], "dep_path": list(dep_path), "label": "negative"}


# --------------------------------------------------------------------------
class TestClassicalOffsetsAndPlaceholders(unittest.TestCase):
    """Checks character offsets and DRUG1/DRUG2/DRUG0 placeholder replacement in build_instances.py."""
    def test_offsets_become_end_exclusive(self):
        self.assertEqual(bi.parse_offsets("45-52"), [[45, 53]])

    def test_discontinuous_offsets_keep_every_span(self):
        self.assertEqual(bi.parse_offsets("98-107;124-144"), [[98, 108], [124, 145]])

    def test_targets_and_other_drugs_are_replaced(self):
        text = "Aspirin increases warfarin and ibuprofen levels."
        ents = [cl_ent("e1", [[0, 7]]), cl_ent("e2", [[18, 26]]), cl_ent("e3", [[31, 40]])]
        self.assertEqual(bi.make_placeholder(text, ents, "e1", "e2"),
                         "DRUG1 increases DRUG2 and DRUG0 levels.")

    def test_target_order_follows_the_pair_not_the_sentence(self):
        text = "Aspirin increases warfarin levels."
        ents = [cl_ent("e1", [[0, 7]]), cl_ent("e2", [[18, 26]])]
        self.assertEqual(bi.make_placeholder(text, ents, "e2", "e1"),
                         "DRUG2 increases DRUG1 levels.")

    def test_overlapping_discontinuous_targets_fall_back_to_next_span(self):
        # real corpus case DDI-MedLine.d66.s0.p0: both targets start at character 42
        text = ("Changes in urinary homocysteine following synthetic steroidal estrogen "
                "and progestogen administration to rats.")
        ents = [cl_ent("e0", [[42, 70]]), cl_ent("e1", [[42, 61], [75, 86]])]
        self.assertEqual(bi.make_placeholder(text, ents, "e0", "e1"),
                         "Changes in urinary homocysteine following DRUG1 and DRUG2 "
                         "administration to rats.")

    def test_other_drug_overlapping_a_target_is_dropped(self):
        text = "Calcium channel blockers interact with digoxin."
        ents = [cl_ent("e1", [[0, 24]]), cl_ent("e2", [[39, 46]]), cl_ent("e3", [[0, 7]])]
        out = bi.make_placeholder(text, ents, "e1", "e2")
        self.assertEqual(out, "DRUG1 interact with DRUG2 .")  # placeholders are space-padded
        self.assertNotIn("DRUG0", out)


# --------------------------------------------------------------------------
class TestClassicalInstanceFiles(unittest.TestCase):
    """Checks the committed shared instance files: sizes, class counts, labels, IDs and offsets."""
    @classmethod
    def setUpClass(cls):
        cls.rows = {s: cl_load_jsonl(os.path.join(CL_PROCESSED, f"ddi_{s}_instances.jsonl"))
                    for s in ("train", "test")}
        with open(os.path.join(CL_PROCESSED, "class_counts.json")) as f:
            cls.counts = json.load(f)

    def test_official_sizes(self):
        self.assertEqual(len(self.rows["train"]), 27792)
        self.assertEqual(len(self.rows["test"]), 5716)

    def test_class_counts_file_matches_instances(self):
        for split, rows in self.rows.items():
            c = Counter(r["label"] for r in rows)
            for label in CL_LABELS:
                self.assertEqual(c[label], self.counts[split][label], (split, label))

    def test_positive_counts_match_bigbio(self):
        self.assertEqual(sum(r["label"] != "negative" for r in self.rows["train"]), 4021)
        self.assertEqual(sum(r["label"] != "negative" for r in self.rows["test"]), 979)

    def test_label_set_is_exact(self):
        for rows in self.rows.values():
            self.assertEqual({r["label"] for r in rows}, set(CL_LABELS))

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
class TestClassicalLearningCurveSplits(unittest.TestCase):
    """Checks that the shared 10/25/50% subsets are nested, stratified and reproducible."""
    @classmethod
    def setUpClass(cls):
        cls.train = {r["instance_id"]: r["label"]
                     for r in cl_load_jsonl(os.path.join(CL_PROCESSED, "ddi_train_instances.jsonl"))}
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
class TestClassicalFeatures(unittest.TestCase):
    """Checks the feature groups, their column names and that vocabularies come from training data only."""
    def test_trigger_and_negation_counts(self):
        r = cl_row(["drug1", "increase", "level", "of", "drug2", "not"], 0, 4,
                dep_path=["drug1", "<nsubj", "increase", ">dobj", "drug2"])
        feats = dict(zip(F.TRIGGER_NEG_NAMES, F._trigger_neg_row(r)))
        self.assertEqual(feats["mechanism_sent_count"], 2)      # increase, level
        self.assertEqual(feats["mechanism_between_count"], 2)
        self.assertEqual(feats["mechanism_on_path"], 1.0)
        self.assertEqual(feats["neg_sent_count"], 1)
        self.assertEqual(feats["neg_between"], 0.0)
        self.assertEqual(feats["neg_in_sentence"], 1.0)

    def test_distance_and_drug_count(self):
        r = cl_row(["drug1", "and", "drug0", "with", "drug2"], 0, 4)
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
        return [cl_row(["drug1", "increases", "drug2", "levels"], 0, 2, ["drug1", "<nsubj", "increase", ">dobj", "drug2"]),
                cl_row(["drug1", "increases", "the", "drug2"], 0, 3, ["drug1", "<nsubj", "increase", ">dobj", "drug2"]),
                cl_row(["avoid", "drug1", "with", "drug2"], 1, 3, ["drug1", ">nmod", "drug2"]),
                cl_row(["avoid", "drug1", "and", "drug2"], 1, 3, ["drug1", ">conj", "drug2"])]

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
        unseen = cl_row(["drug1", "potentiates", "drug2"], 0, 2)
        self.assertNotIn("sent_tfidf::potentiates", fb.feature_names())
        X = fb.transform([unseen])
        self.assertEqual(X.shape[1], len(fb.feature_names()))  # same columns as training

    def test_empty_between_and_path_get_markers(self):
        r = cl_row(["drug1", "drug2"], 0, 1)
        self.assertEqual(F._between_tokens(r), ["<adjacent>"])
        self.assertEqual(F._path_tokens(r), ["<nopath>"])


# --------------------------------------------------------------------------
class TestClassicalDependencyPath(unittest.TestCase):
    """Checks shortest dependency path extraction with scispaCy (skipped if the model is missing)."""
    @classmethod
    def setUpClass(cls):
        try:
            with _quiet_spacy():
                preprocess = _import_classical("preprocess")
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
class TestClassicalResampling(unittest.TestCase):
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
                               micro_f1([CL_LABELS[i] for i in g], [CL_LABELS[i] for i in p]))


# --------------------------------------------------------------------------
class TestClassicalStats(unittest.TestCase):
    """Checks that bootstrap CIs and paired tests agree with the shared metric in eval/evaluate.py."""
    def setUp(self):
        rng = np.random.RandomState(1)
        self.gold = list(rng.choice(CL_LABELS, 400, p=[.1, .1, .1, .05, .65]))
        self.pred = [g if rng.rand() < .7 else rng.choice(CL_LABELS) for g in self.gold]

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
class TestClassicalComparison(unittest.TestCase):
    """Checks the Day 6 helpers: seed groups, median seed, kappa and test subsets."""
    @classmethod
    def setUpClass(cls):
        day6_compare = _import_classical("day6_compare")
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


# ==========================================================================
# 2. Evaluation (owner: Tejas)
# ==========================================================================
# ----------------------------------------------------------------------
# From eval/test_evaluate.py
#   Tests for eval/evaluate.py.
#
#   Run from the repository root with either:
#       python -m unittest discover -s eval -v
#       python -m pytest eval
# ----------------------------------------------------------------------

EV_EXAMPLES = EVAL_DIR / "examples"
EV_IDS = ["DDI-DrugBank.d1.s0.p0", "DDI-DrugBank.d1.s0.p1", "DDI-DrugBank.d1.s1.p0", "DDI-DrugBank.d2.s0.p0",
       "DDI-DrugBank.d2.s0.p1", "DDI-DrugBank.d2.s0.p2", "DDI-MedLine.d5.s0.p0", "DDI-MedLine.d5.s1.p0",
       "DDI-MedLine.d5.s1.p1", "DDI-MedLine.d5.s2.p0"]
EV_GOLD = ["mechanism", "effect", "negative", "advise", "effect", "negative", "int", "negative", "mechanism", "negative"]
EV_PRED = ["mechanism", "effect", "negative", "advise", "mechanism", "effect", "negative", "advise", "mechanism", "negative"]


def ev_pred_rows(pred, gold=EV_GOLD, method="llm", run_id="test-run", ids=EV_IDS):
    """Build prediction rows in the shared format (defaults: the worked example)."""
    return [{"instance_id": i, "gold": g, "pred": p, "method": method, "run_id": run_id}
            for i, g, p in zip(ids, gold, pred)]


def ev_write_preds(folder: Path, rows: list, name: str | None = None) -> Path:
    """Write prediction rows to a CSV in folder (default name <method>_<run_id>.csv) and return its path."""
    if name is None:
        name = f"{rows[0]['method']}_{rows[0]['run_id']}.csv"
    path = folder / name
    pd.DataFrame(rows, columns=ev.REQUIRED_COLUMNS).to_csv(path, index=False)
    return path


def ev_quiet(fn, *args):
    """Call fn(*args) with stdout and stderr captured; return (exit code, stdout, stderr)."""
    with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
        code = fn(*args)
    return code, out.getvalue(), err.getvalue()


class TestEvalMetrics(unittest.TestCase):
    """Checks the micro, macro and detection scores and the confusion matrix of evaluate.py."""
    def test_worked_example(self):
        m = ev.micro_scores(EV_GOLD, EV_PRED)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (4, 3, 2))
        self.assertAlmostEqual(m["precision"], 4 / 7)
        self.assertAlmostEqual(m["recall"], 4 / 6)
        self.assertAlmostEqual(m["f1"], 8 / 13)

    def test_perfect_and_all_negative(self):
        self.assertEqual(ev.micro_f1(EV_GOLD, EV_GOLD), 1.0)
        self.assertEqual(ev.micro_f1(EV_GOLD, ["negative"] * len(EV_GOLD)), 0.0)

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
        self.assertAlmostEqual(ev.macro_f1(EV_GOLD, EV_PRED), (0.8 + 0.5 + 2 / 3 + 0) / 4)
        self.assertEqual(ev.macro_f1(EV_GOLD, EV_GOLD), 1.0)

    def test_detection_ignores_the_type(self):
        d = ev.detection_scores(EV_GOLD, EV_PRED)
        self.assertEqual((d["tp"], d["fp"], d["fn"]), (5, 2, 1))
        self.assertAlmostEqual(d["f1"], 10 / 13)
        wrong_type = ev.detection_scores(["effect"], ["mechanism"])
        self.assertEqual((wrong_type["tp"], wrong_type["fp"], wrong_type["fn"]), (1, 0, 0))

    def test_confusion_matrix(self):
        cm = ev.confusion(EV_GOLD, EV_PRED)
        self.assertEqual(cm.shape, (5, 5))
        self.assertEqual(int(cm.values.sum()), len(EV_GOLD))
        self.assertEqual(cm.loc["gold_effect", "pred_mechanism"], 1)
        self.assertEqual(cm.loc["gold_int", "pred_negative"], 1)


class TestEvalFormatRules(unittest.TestCase):
    """Checks the prediction-file format rules: labels, method, run_id, columns, duplicates, file name."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def load(self, rows, name=None):
        """Write rows to a predictions file in the temp folder and load it with load_predictions."""
        return ev.load_predictions([ev_write_preds(self.dir, rows, name)])

    def test_valid_file_loads_without_warnings(self):
        df, warnings = self.load(ev_pred_rows(EV_PRED))
        self.assertEqual(len(df), 10)
        self.assertEqual(warnings, [])

    def test_labels_must_be_exact_lowercase(self):
        with self.assertRaises(ev.EvaluationError) as cm:
            self.load(ev_pred_rows(["MECHANISM"] + EV_PRED[1:]))
        self.assertIn("'MECHANISM' should be 'mechanism'", str(cm.exception))

    def test_advice_spelling_is_rejected_with_hint(self):
        with self.assertRaises(ev.EvaluationError) as cm:
            self.load(ev_pred_rows(EV_PRED[:3] + ["advice"] + EV_PRED[4:]))
        self.assertIn("should be 'advise'", str(cm.exception))

    def test_unknown_label_is_rejected(self):
        with self.assertRaises(ev.EvaluationError):
            self.load(ev_pred_rows(["pharmacokinetic"] + EV_PRED[1:]))

    def test_empty_prediction_is_rejected(self):
        with self.assertRaises(ev.EvaluationError):
            self.load(ev_pred_rows([""] + EV_PRED[1:]))

    def test_method_must_be_allowed(self):
        with self.assertRaises(ev.EvaluationError):
            self.load(ev_pred_rows(EV_PRED, method="gpt"))

    def test_run_id_must_be_lowercase_without_spaces(self):
        with self.assertRaises(ev.EvaluationError):
            self.load(ev_pred_rows(EV_PRED, run_id="Zero Shot"), name="llm_x.csv")

    def test_missing_column_is_rejected(self):
        path = self.dir / "llm_x.csv"
        pd.DataFrame(ev_pred_rows(EV_PRED)).drop(columns=["gold"]).to_csv(path, index=False)
        with self.assertRaises(ev.EvaluationError):
            ev.load_predictions([path])

    def test_duplicate_instance_is_rejected(self):
        rows = ev_pred_rows(EV_PRED)
        rows[1]["instance_id"] = rows[0]["instance_id"]
        with self.assertRaises(ev.EvaluationError):
            self.load(rows)

    def test_wrong_file_name_and_column_order_warn(self):
        path = self.dir / "my_predictions.csv"
        pd.DataFrame(ev_pred_rows(EV_PRED))[["gold", "instance_id", "pred", "method", "run_id"]].to_csv(path, index=False)
        _, warnings = ev.load_predictions([path])
        self.assertTrue(any("expected the file name llm_test-run.csv" in w for w in warnings))
        self.assertTrue(any("agreed order" in w for w in warnings))


class TestEvalGoldFromInstanceFile(unittest.TestCase):
    """Checks that scoring uses gold labels from the instance file and stops on missing or unknown pairs."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.instances = self.dir / "test_instances.jsonl"
        pd.DataFrame({"instance_id": EV_IDS, "label": EV_GOLD}).to_json(self.instances, orient="records", lines=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_scores_use_instance_gold_not_file_gold(self):
        wrong_gold = ["negative"] * 10
        df, _ = ev.load_predictions([ev_write_preds(self.dir, ev_pred_rows(EV_PRED, gold=wrong_gold))])
        gold_by_id, _ = ev.load_instances(self.instances)
        df, problems, warnings = ev.attach_gold(df, gold_by_id)
        self.assertEqual(problems, [])
        self.assertTrue(any("differs from the instance file" in w for w in warnings))
        self.assertAlmostEqual(ev.micro_f1(df["gold"], df["pred"]), 8 / 13)

    def test_missing_rows_stop_scoring(self):
        df, _ = ev.load_predictions([ev_write_preds(self.dir, ev_pred_rows(EV_PRED[:-1], ids=EV_IDS[:-1], gold=EV_GOLD[:-1]))])
        gold_by_id, _ = ev.load_instances(self.instances)
        _, problems, _ = ev.attach_gold(df, gold_by_id)
        self.assertEqual(len(problems), 1)

    def test_allow_partial_turns_missing_rows_into_a_warning(self):
        df, _ = ev.load_predictions([ev_write_preds(self.dir, ev_pred_rows(EV_PRED[:-1], ids=EV_IDS[:-1], gold=EV_GOLD[:-1]))])
        gold_by_id, _ = ev.load_instances(self.instances)
        _, problems, warnings = ev.attach_gold(df, gold_by_id, allow_partial=True)
        self.assertEqual(problems, [])
        self.assertTrue(any("have no prediction" in w for w in warnings))

    def test_unknown_ids_stop_scoring(self):
        ids = EV_IDS[:-1] + ["DDI-MedLine.d99.s0.p0"]
        df, _ = ev.load_predictions([ev_write_preds(self.dir, ev_pred_rows(EV_PRED, ids=ids))])
        gold_by_id, _ = ev.load_instances(self.instances)
        _, problems, _ = ev.attach_gold(df, gold_by_id, allow_partial=True)
        self.assertTrue(any("not in the instance file" in p for p in problems))

    def test_column_detection_and_split_filter(self):
        path = self.dir / "all_pairs.csv"
        pd.DataFrame({"id": EV_IDS + ["DDI-DrugBank.d9.s0.p0"], "relation": [g.upper() for g in EV_GOLD] + ["EFFECT"],
                      "split": ["test"] * 10 + ["train"]}).to_csv(path, index=False)
        gold_by_id, note = ev.load_instances(path)
        self.assertEqual(len(gold_by_id), 10)
        self.assertEqual(gold_by_id[EV_IDS[0]], "mechanism")
        self.assertIn("split = test", note)

    def test_find_instance_file(self):
        folder = self.dir / "data" / "processed"
        folder.mkdir(parents=True)
        pd.DataFrame({"instance_id": EV_IDS, "label": EV_GOLD}).to_csv(folder / "test_original.csv", index=False)
        pd.DataFrame({"x": [1]}).to_csv(folder / "test_stats.csv", index=False)
        self.assertEqual(ev.find_instance_file(str(folder)).name, "test_original.csv")


class TestEvalSeeds(unittest.TestCase):
    """Checks that seed runs are grouped and averaged (mean and std) by summarise_seeds."""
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
        for seed, pred in ((1, EV_GOLD), (2, EV_PRED)):
            rows += [{"instance_id": i, "gold": g, "pred": p, "method": "transformer", "run_id": f"m_seed{seed}"}
                     for i, g, p in zip(EV_IDS, EV_GOLD, pred)]
        by_run, _ = ev.score_runs(pd.DataFrame(rows))
        self.assertEqual(list(by_run.columns[-4:]), ["macro_f1", "detection_precision", "detection_recall", "detection_f1"])
        s = ev.summarise_seeds(by_run)
        self.assertAlmostEqual(s.loc[0, "detection_f1_mean"], (1 + 10 / 13) / 2)
        self.assertAlmostEqual(s.loc[0, "macro_f1_mean"], (1 + (0.8 + 0.5 + 2 / 3) / 4) / 2)


class TestEvalCommandLine(unittest.TestCase):
    """Checks the evaluate.py command line: outputs on the examples and its exit codes."""
    def test_examples_run_and_save_outputs(self):
        with tempfile.TemporaryDirectory() as out:
            code, text, err = ev_quiet(ev.main, [str(EV_EXAMPLES / "preds"), "--instances", str(EV_EXAMPLES / "instances_example.csv"),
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
            p = ev_write_preds(Path(d), ev_pred_rows(EV_PRED[:5], ids=EV_IDS[:5], gold=EV_GOLD[:5]))
            code, _, err = ev_quiet(ev.main, [str(p), "--instances", str(EV_EXAMPLES / "instances_example.csv")])
            self.assertEqual(code, 2)
            self.assertIn("Coverage check failed", err)

    def test_format_error_gives_exit_code_1(self):
        with tempfile.TemporaryDirectory() as d:
            p = ev_write_preds(Path(d), ev_pred_rows(["unknown"] + EV_PRED[1:]))
            code, _, _ = ev_quiet(ev.main, [str(p), "--gold-from-preds"])
            self.assertEqual(code, 1)

    def test_runs_as_a_script(self):
        r = subprocess.run([sys.executable, str(EVAL_DIR / "evaluate.py"), str(EV_EXAMPLES / "preds" / "llm_worked-example.csv"),
                            "--instances", str(EV_EXAMPLES / "instances_example.csv"), "--no-matrix"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("F1=0.615", r.stdout)


# ----------------------------------------------------------------------
# From eval/test_check_master.py
#   Tests for eval/check_master.py (owner: Tejas).
#
#   Run from the repository root:
#     python -m unittest discover -s eval -v
# ----------------------------------------------------------------------

CM_IDS = [f"DDI-DrugBank.d1.s{i}.p0" for i in range(6)]
CM_GOLD = ["effect", "negative", "mechanism", "advise", "negative", "int"]
CM_RUNS = {
    ("classical", "xgboost_weighted"): ["effect", "negative", "mechanism", "negative", "negative", "int"],
    ("transformer", "bcmb_markers_seed1"): CM_GOLD,
    ("transformer", "bcmb_markers_seed2"): ["effect", "negative", "negative", "advise", "negative", "int"],
    ("llm", "ft-qwen1.5b_seed1"): ["effect", "effect", "mechanism", "advise", "negative", "int"],
    ("classical", "smoke_logreg"): ["negative"] * 6,   # skipped by name
}


def cm_setup(root: Path, master_rows: list[dict]):
    """Write example predictions, an instance file and a master table under root; return their paths."""
    preds = root / "preds"
    preds.mkdir()
    for (method, cm_run), p in CM_RUNS.items():
        pd.DataFrame({"instance_id": CM_IDS, "gold": CM_GOLD, "pred": p, "method": method, "run_id": cm_run}).to_csv(
            preds / f"{method}_{cm_run}.csv", index=False)
    inst = root / "test_instances.csv"
    pd.DataFrame({"instance_id": CM_IDS, "label": CM_GOLD}).to_csv(inst, index=False)
    master = root / "master.csv"
    pd.DataFrame(master_rows).to_csv(master, index=False)
    return preds, inst, master


def cm_run(root, master_rows):
    """Run check_master on the example files; return (exit code, check table, printed output)."""
    preds, inst, master = cm_setup(root, master_rows)
    out = root / "check.csv"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        code = cmx.main(["--master", str(master), "--preds", str(preds), "--instances", str(inst),
                         "--no-ci", "--out", str(out)])
    return code, pd.read_csv(out, keep_default_na=False), buf.getvalue()


# micro F1: xgboost 0.8571 (TP 3, FN 1); seed1 1.0; seed2 0.8571; llm 0.8889 (TP 4, FP 1)
CM_GOOD = [
    {"method": "classical", "run_id": "xgboost_weighted", "micro_p": 1.0, "micro_r": 0.75, "micro_f1": 0.8571,
     "f1_advise": 0.0, "notes": ""},
    {"method": "transformer", "run_id": "bcmb_markers_seed1", "micro_f1": 1.0, "notes": ""},
    {"method": "transformer", "run_id": "bcmb_markers_seed2", "micro_f1": 0.8571, "notes": ""},
    {"method": "transformer", "run_id": "bcmb_markers_mean2", "micro_f1": 0.9286,
     "notes": "mean of seeds 1-2; sample std: micro F1 0.1010"},
    {"method": "llm", "run_id": "ft-qwen1.5b_seed1", "micro_p": 0.8, "micro_r": 1.0, "micro_f1": 0.8889, "notes": ""},
]


class TestEvalCheckMaster(unittest.TestCase):
    """Checks that check_master.py finds wrong values, wrong stds, missing rows and wrong seed counts."""
    def test_all_rows_match(self):
        with tempfile.TemporaryDirectory() as d:
            code, res, text = cm_run(Path(d), CM_GOOD)
        self.assertEqual(code, 0, text)
        self.assertEqual(set(res["status"]), {"ok"})
        self.assertEqual(len(res), 5)            # smoke run is ignored, no "missing row"
        self.assertIn("Every row matches", text)

    def test_problems_are_reported(self):
        rows = [dict(r) for r in CM_GOOD]
        rows[0]["micro_f1"] = 0.80                          # wrong value
        rows[3]["notes"] = "sample std: micro F1 0.2000"    # wrong std
        rows = [r for r in rows if r["run_id"] != "ft-qwen1.5b_seed1"]    # missing row
        rows.append({"method": "llm", "run_id": "old-run", "micro_f1": 0.5, "notes": ""})
        with tempfile.TemporaryDirectory() as d:
            code, res, _ = cm_run(Path(d), rows)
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
        rows = [dict(r) for r in CM_GOOD]
        rows[3]["run_id"] = "bcmb_markers_mean3"
        with tempfile.TemporaryDirectory() as d:
            _, res, _ = cm_run(Path(d), rows)
        r = res[res["run_id"] == "bcmb_markers_mean3"].iloc[0]
        self.assertEqual(r["status"], "different")
        self.assertIn("3 seeds in the name, 2 predictions files", r["details"])


# ==========================================================================
# 3. Transformer (owner: Charul)
# ==========================================================================
# ----------------------------------------------------------------------
# From methods/transformer/test_data.py
#   Tests for data.py. Run: python -m unittest discover -s methods/transformer -v
# ----------------------------------------------------------------------

TRD_SENT = ("Pharmacokinetic properties of abacavir were not altered by the addition of either "
        "lamivudine or zidovudine or the combination of lamivudine and zidovudine. ")


def trd_ent(text, start, end):
    """Build an entity dict with one character span."""
    return {"text": text, "offsets": [[start, end]]}


def trd_inst(iid, doc, source, label="negative"):
    """Build an instance on TRD_SENT with abacavir and lamivudine as the pair."""
    return {"instance_id": iid, "document_id": doc, "source": source, "label": label,
            "sentence": TRD_SENT, "sentence_placeholder": "DRUG1 x DRUG2",
            "e1": trd_ent("abacavir", 30, 38), "e2": trd_ent("lamivudine", 82, 92)}


class TestTransformerMarkers(unittest.TestCase):
    """Checks that transformer data.py puts the entity markers around the right drug mentions."""
    def test_offsets_match_text(self):
        self.assertEqual(TRD_SENT[30:38], "abacavir")
        self.assertEqual(TRD_SENT[82:92], "lamivudine")

    def test_shared_example(self):
        out = tr_data.insert_markers(TRD_SENT, trd_ent("abacavir", 30, 38), trd_ent("lamivudine", 82, 92))
        self.assertIn("[E1] abacavir [/E1]", out)
        self.assertIn("[E2] lamivudine [/E2]", out)
        self.assertEqual(out.count("[E1]"), 1)
        self.assertEqual(out.count("[E2]"), 1)
        self.assertTrue(out.index("[E1]") < out.index("[E2]"))

    def test_second_mention_not_marked(self):
        out = tr_data.insert_markers(TRD_SENT, trd_ent("abacavir", 30, 38), trd_ent("zidovudine", 96, 106))
        self.assertIn("[E2] zidovudine [/E2] or the combination", out)
        self.assertIn("and zidovudine.", out)

    def test_e2_before_e1(self):
        out = tr_data.insert_markers("A then B.", trd_ent("B", 7, 8), trd_ent("A", 0, 1))
        self.assertEqual(out, "[E2] A [/E2] then [E1] B [/E1] .")

    def test_adjacent_entities(self):
        out = tr_data.insert_markers("AB", trd_ent("A", 0, 1), trd_ent("B", 1, 2))
        self.assertEqual(out, "[E1] A [/E1] [E2] B [/E2]")

    def test_discontinuous_span(self):
        self.assertEqual(tr_data.span({"offsets": [[5, 9], [15, 20]]}), (5, 20))

    def test_placeholder_passthrough(self):
        self.assertEqual(tr_data.build_text(trd_inst("i", "d", "DrugBank"), "placeholder"), "DRUG1 x DRUG2")


class TestTransformerSplits(unittest.TestCase):
    """Checks the document-level train/validation split, document sampling and learning-curve subsets."""
    def setUp(self):
        self.data = [trd_inst(f"d{d}.p{p}", f"d{d}", "DrugBank" if d < 40 else "MedLine")
                     for d in range(50) for p in range(3)]

    def test_fallback_split_is_document_level_and_disjoint(self):
        train, val, _ = tr_data.split_train_val(self.data)
        tr_docs = {x["document_id"] for x in train}
        va_docs = {x["document_id"] for x in val}
        self.assertFalse(tr_docs & va_docs)
        self.assertEqual(len(train) + len(val), len(self.data))
        self.assertEqual({x["source"] for x in val}, {"DrugBank", "MedLine"})

    def test_document_sampling_is_fixed(self):
        self.assertEqual(tr_data.sample_documents(self.data, 0.25), tr_data.sample_documents(self.data, 0.25))

    def test_saved_val_file_matches_fallback(self):
        import tempfile
        _, val_fb, _ = tr_data.split_train_val(self.data)
        docs = sorted({x["document_id"] for x in val_fb})
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "val_docs.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(docs) + "\n")
            train, val, note = tr_data.split_train_val(self.data, path)
        self.assertEqual([x["instance_id"] for x in val], [x["instance_id"] for x in val_fb])
        self.assertEqual(len(train) + len(val), len(self.data))
        self.assertIn("shared split", note)

    def test_lc_subset_drops_validation_pairs(self):
        train, val, _ = tr_data.split_train_val(self.data)
        lc_ids = {x["instance_id"] for x in self.data[::2]}  # drawn from the FULL training set
        kept, dropped = tr_data.apply_lc_subset(train, lc_ids)
        val_ids = {x["instance_id"] for x in val}
        self.assertFalse({x["instance_id"] for x in kept} & val_ids)
        self.assertEqual(dropped, len(lc_ids & val_ids))
        self.assertEqual(len(kept) + dropped, len(lc_ids))


class TestTransformerLengthGrouping(unittest.TestCase):
    """Checks length-grouped batching: every index once, less padding than random, seed-controlled."""
    def setUp(self):
        self.lengths = [(i * 37) % 101 + 5 for i in range(1000)]

    def test_every_index_once(self):
        batches = tr_data.length_grouped_batches(self.lengths, 16, seed=1)
        flat = [i for b in batches for i in b]
        self.assertEqual(sorted(flat), list(range(1000)))
        self.assertTrue(all(len(b) <= 16 for b in batches))

    def test_less_padding_than_random(self):
        def padded(batches):
            """Return the total padded size of the batches (batch size times its longest item)."""
            return sum(len(b) * max(self.lengths[i] for i in b) for b in batches)
        grouped = tr_data.length_grouped_batches(self.lengths, 16, seed=1)
        import random
        idx = list(range(1000))
        random.Random(1).shuffle(idx)
        plain = [idx[i:i + 16] for i in range(0, 1000, 16)]
        self.assertLess(padded(grouped), 0.8 * padded(plain))

    def test_seed_controls_order(self):
        self.assertEqual(tr_data.length_grouped_batches(self.lengths, 16, 1), tr_data.length_grouped_batches(self.lengths, 16, 1))
        self.assertNotEqual(tr_data.length_grouped_batches(self.lengths, 16, 1), tr_data.length_grouped_batches(self.lengths, 16, 2))


class TestTransformerClassWeights(unittest.TestCase):
    """Checks the balanced, sqrt and none class-weight schemes."""
    def test_schemes(self):
        labels = [0] * 80 + [1] * 10 + [2] * 5 + [3] * 4 + [4] * 1
        bal = tr_data.class_weights(labels, "balanced")
        sq = tr_data.class_weights(labels, "sqrt")
        self.assertAlmostEqual(bal[0], 100 / (5 * 80))
        self.assertAlmostEqual(bal[4], 100 / (5 * 1))
        for b, s in zip(bal, sq):
            self.assertAlmostEqual(s, b ** 0.5)
        self.assertEqual(tr_data.class_weights(labels, "none"), [1.0] * len(tr_data.LABELS))
        with self.assertRaises(ValueError):
            tr_data.class_weights(labels, "bogus")


# ----------------------------------------------------------------------
# From methods/transformer/test_memorization.py
#   Tests for memorization.py. Run: python -m unittest discover -s methods/transformer -v
# ----------------------------------------------------------------------

def mem_ent(sentence, text, start=None, typ="drug"):
    """Build an entity dict for text in sentence (its first occurrence unless start is given)."""
    start = sentence.index(text) if start is None else start
    return {"text": text, "type": typ, "offsets": [[start, start + len(text)]]}


def mem_inst(iid, sentence, a, b, label="effect", a_start=None, b_start=None, types=("drug", "drug")):
    """Build an instance in the shared format for drugs a and b in sentence."""
    return {"instance_id": iid, "document_id": "d", "source": "DrugBank", "label": label,
            "sentence": sentence, "sentence_placeholder": "DRUG1 x DRUG2",
            "e1": mem_ent(sentence, a, a_start, types[0]), "e2": mem_ent(sentence, b, b_start, types[1])}


MEM_TRAIN = [mem_inst("t1", "Warfarin and aspirin.", "Warfarin", "aspirin"),
         mem_inst("t2", "Digoxin with quinidine.", "Digoxin", "quinidine", label="negative"),
         mem_inst("t3", "Ketoconazole and NSAIDs.", "Ketoconazole", "NSAIDs", types=("drug", "group")),
         mem_inst("t4", "Rifampin and antacids.", "Rifampin", "antacids", types=("drug", "group"))]
MEM_VOCAB = tr_memorization.name_vocab(MEM_TRAIN)


class TestTransformerSwap(unittest.TestCase):
    """Checks drug-name swapping in memorization.py: offsets, consistency, whole words, determinism."""
    def test_offsets_point_at_new_names(self):
        s = "Lithium levels rise when lithium is given with thiazides."
        x = mem_inst("x", s, "Lithium", "thiazides", types=("drug", "group"))
        new = tr_memorization.swap_instance(x, MEM_VOCAB, random.Random(0))
        for k in ("e1", "e2"):
            (a, b), = new[k]["offsets"]
            self.assertEqual(new["sentence"][a:b], new[k]["text"])
        self.assertNotIn("lithium", new["sentence"].lower())   # second mention renamed too
        self.assertNotIn("thiazides", new["sentence"].lower())
        self.assertEqual(new["swap"]["n_mentions_renamed"], 3)
        self.assertIn(new["e2"]["text"].lower(), {"nsaids", "antacids"})  # same entity type
        self.assertEqual(new["label"], "effect")
        marked = tr_data.insert_markers(new["sentence"], new["e1"], new["e2"])
        self.assertIn(f"[E1] {new['e1']['text']} [/E1]", marked)

    def test_same_drug_gets_same_new_name(self):
        s = "Aspirin with aspirin."
        x = mem_inst("x", s, "Aspirin", "aspirin", b_start=s.rindex("aspirin"))
        new = tr_memorization.swap_instance(x, tr_memorization.name_vocab(MEM_TRAIN[1:]), random.Random(0))
        self.assertEqual(new["e1"]["text"], new["e2"]["text"])

    def test_new_name_not_already_in_sentence(self):
        s = "Lithium and digoxin with warfarin and quinidine."
        x = mem_inst("x", s, "Lithium", "digoxin")
        for seed in range(20):
            new = tr_memorization.swap_instance(x, MEM_VOCAB, random.Random(seed))
            for k in ("e1", "e2"):
                self.assertNotIn(new[k]["text"].lower(), {"warfarin", "quinidine", "lithium", "digoxin"})

    def test_new_name_never_contains_an_original_name(self):
        train = MEM_TRAIN + [mem_inst("t5", "S- warfarin and lithium carbonate.", "S- warfarin", "lithium carbonate")]
        x = mem_inst("x", "Warfarin and lithium.", "Warfarin", "lithium")
        for seed in range(30):
            new = tr_memorization.swap_instance(x, tr_memorization.name_vocab(train), random.Random(seed))
            for k in ("e1", "e2"):
                self.assertNotIn("warfarin", new[k]["text"].lower())
                self.assertNotIn("lithium", new[k]["text"].lower())

    def test_whole_word_only(self):
        s = "Aspirinate is not aspirin; aspirin and warfarin."
        x = mem_inst("x", s, "aspirin", "warfarin", a_start=s.index("aspirin;"))
        new = tr_memorization.swap_instance(x, tr_memorization.name_vocab(MEM_TRAIN[1:]), random.Random(1))
        self.assertTrue(new["sentence"].startswith("Aspirinate"))

    def test_unswappable_kept_unchanged(self):
        s = "Lithium and thiazides."
        x = mem_inst("x", s, "Lithium", "thiazides")
        x["e1"]["offsets"] = [[0, 3], [4, 7]]  # discontinuous
        self.assertIsNone(tr_memorization.swap_instance(x, MEM_VOCAB, random.Random(0)))
        out = tr_memorization.make_swap_set([x], MEM_TRAIN)
        self.assertFalse(out[0]["swapped"])
        self.assertEqual(out[0]["sentence"], s)

    def test_deterministic(self):
        x = mem_inst("x", "Lithium and thiazides.", "Lithium", "thiazides", types=("drug", "group"))
        self.assertEqual(tr_memorization.make_swap_set([x], MEM_TRAIN), tr_memorization.make_swap_set([x], MEM_TRAIN))


class TestTransformerCoverage(unittest.TestCase):
    """Checks how memorization.py measures which test drugs and pairs were seen in training."""
    def test_buckets(self):
        test = [mem_inst("a", "Warfarin and aspirin.", "Warfarin", "aspirin"),
                mem_inst("b", "Warfarin and lithium.", "Warfarin", "lithium"),
                mem_inst("c", "Lithium and caffeine.", "Lithium", "caffeine"),
                mem_inst("d", "Digoxin and quinidine.", "Digoxin", "quinidine")]
        cov = tr_memorization.coverage(test, tr_memorization.target_names(MEM_TRAIN), tr_memorization.interaction_pairs(MEM_TRAIN))
        self.assertEqual([cov[i]["n_seen"] for i in "abcd"], [2, 1, 0, 2])
        self.assertEqual([cov[i]["pair_seen"] for i in "abcd"], [True, False, False, False])  # d was negative

    def test_bucket_ids(self):
        test = [mem_inst("a", "Warfarin and aspirin.", "Warfarin", "aspirin"),
                mem_inst("b", "Warfarin and lithium.", "Warfarin", "lithium"),
                mem_inst("c", "Lithium and caffeine.", "Lithium", "caffeine"),
                mem_inst("d", "Digoxin and quinidine.", "Digoxin", "quinidine")]
        cov = tr_memorization.coverage(test, tr_memorization.target_names(MEM_TRAIN), tr_memorization.interaction_pairs(MEM_TRAIN))
        b = tr_memorization.coverage_buckets(list("abcd"), cov)
        self.assertEqual(b["all"], list("abcd"))
        self.assertEqual(b["both drugs seen"], ["a", "d"])
        self.assertEqual(b["one drug seen"], ["b"])
        self.assertEqual(b["neither drug seen"], ["c"])
        self.assertEqual(b["exact pair is a train interaction"], ["a"])
        self.assertEqual(b["both seen, pair not a train interaction"], ["d"])

    def test_train_pair_labels(self):
        train = MEM_TRAIN + [mem_inst("t5", "Aspirin then warfarin.", "Aspirin", "warfarin", label="mechanism"),
                         mem_inst("t6", "Warfarin, aspirin.", "Warfarin", "aspirin", label="mechanism")]
        labels = tr_memorization.train_pair_labels(train)
        self.assertEqual(labels[frozenset(("warfarin", "aspirin"))], "mechanism")  # 2 mechanism vs 1 effect, order-free
        self.assertNotIn(frozenset(("digoxin", "quinidine")), labels)  # negatives only
        tie = tr_memorization.train_pair_labels(MEM_TRAIN[:1] + [mem_inst("t7", "Warfarin and aspirin.", "Warfarin", "aspirin", label="advise")])
        self.assertEqual(tie[frozenset(("warfarin", "aspirin"))], "advise")  # tie: alphabetical


class TestTransformerRunId(unittest.TestCase):
    """Checks the run IDs built by make_run_id."""
    def test_formats(self):
        self.assertEqual(tr_data.make_run_id("bert", "markers", 1), "bert_markers_seed1")
        self.assertEqual(tr_data.make_run_id("bioclinical-modernbert", "markers", 2, lc_pct=25, lc_seed=2),
                         "bioclinical-modernbert_markers_lc25s2_seed2")
        self.assertEqual(tr_data.make_run_id("m", "placeholder", 3, class_weight="sqrt", tag="tune"),
                         "tune_m_placeholder_cw-sqrt_seed3")
        self.assertEqual(tr_data.make_run_id("bioclinical-modernbert", "markers", 1, lc_pct=10, lc_seed=1, tag="steps"),
                         "steps_bioclinical-modernbert_markers_lc10s1_seed1")


class TestTransformerMatchedStepEpochs(unittest.TestCase):
    """Checks that learning-curve runs get the same number of training steps as the full run."""
    def test_same_steps_as_full_run(self):
        self.assertEqual([tr_data.matched_step_epochs(p) for p in (10, 25, 50, 100)], [50, 20, 10, 5])
        self.assertEqual(tr_data.matched_step_epochs(50, full_epochs=4), 8)


# ----------------------------------------------------------------------
# From methods/transformer/test_run_queue.py
#   Tests for run_queue.py. Run: python -m unittest discover -s methods/transformer -v
# ----------------------------------------------------------------------

RQ_PY = sys.executable


def rq_job(name, code):
    """Return a queue job (name, command) that runs the given Python code."""
    return (name, [RQ_PY, "-c", code])


class TestTransformerRunQueue(unittest.TestCase):
    """Checks run_queue.py: return codes, logs, parallel GPUs and the deadline."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_return_codes_and_logs(self):
        res = run_queue.run_parallel([rq_job("ok", "print('hello')"), rq_job("bad", "raise SystemExit(3)")],
                           [None], self.tmp.name, poll=0.05, show=False)
        self.assertEqual(res, {"ok": 0, "bad": 3})
        with open(os.path.join(self.tmp.name, "ok.txt"), encoding="utf-8") as f:
            self.assertIn("hello", f.read())

    def test_two_gpus_run_in_parallel_with_own_device(self):
        code = "import os, time; time.sleep(1); print('dev=' + os.environ['CUDA_VISIBLE_DEVICES'])"
        t0 = time.time()
        res = run_queue.run_parallel([rq_job("a", code), rq_job("b", code)], [0, 1], self.tmp.name, poll=0.05, show=False)
        self.assertLess(time.time() - t0, 1.8)
        self.assertEqual(res, {"a": 0, "b": 0})
        devs = set()
        for name in ("a", "b"):
            with open(os.path.join(self.tmp.name, f"{name}.txt"), encoding="utf-8") as f:
                devs.add(f.read().strip())
        self.assertEqual(devs, {"dev=0", "dev=1"})

    def test_jobs_after_deadline_are_skipped(self):
        res = run_queue.run_parallel([rq_job("a", "pass"), rq_job("b", "pass")], [None], self.tmp.name,
                           deadline=time.time() - 1, poll=0.05, show=False)
        self.assertEqual(res, {"a": None, "b": None})


# ----------------------------------------------------------------------
# From methods/transformer/test_select_config.py
#   Tests for select_config.py. Run: python -m unittest discover -s methods/transformer -v
# ----------------------------------------------------------------------

def sc_write_log(folder, tag, lr, f1s, bs=16, cw="balanced"):
    """Write a fake tuning-run log with the given validation F1 per epoch; return its run_id."""
    run_id = f"{tag}_bioclinical-modernbert_markers_seed1"
    history = [{"epoch": i + 1, "train_loss": 0.1, "val_p": f - 0.05, "val_r": f + 0.05, "val_f1": f}
               for i, f in enumerate(f1s)]
    best = max(range(len(f1s)), key=lambda i: f1s[i])
    log = {"run_id": run_id, "best_epoch": best + 1, "best_val_f1": f1s[best], "history": history,
           "train_time_min": 30.0,
           "args": {"model": "bioclinical-modernbert", "input": "markers", "tag": tag, "lr": lr,
                    "batch_size": bs, "epochs": 5, "patience": 2, "max_len": 512, "class_weight": cw}}
    with open(os.path.join(folder, f"{run_id}.json"), "w", encoding="utf-8") as f:
        json.dump(log, f)
    return run_id


class TestTransformerSelect(unittest.TestCase):
    """Checks that select_config.py picks the best tuning run, breaks ties and names the final run."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.logs = os.path.join(self.tmp.name, "logs")
        os.makedirs(self.logs)

    def tearDown(self):
        self.tmp.cleanup()

    def test_picks_highest_validation_f1(self):
        sc_write_log(self.logs, "tune-lr2e-5-bs16", 2e-5, [0.60, 0.70, 0.72])
        sc_write_log(self.logs, "tune-lr3e-5-bs16", 3e-5, [0.65, 0.78, 0.76])
        sc_write_log(self.logs, "tune-lr5e-5-bs16", 5e-5, [0.66, 0.74])
        best = select_config.best_run(select_config.load_runs(self.logs))
        self.assertEqual(best["lr"], 3e-5)
        self.assertEqual(best["best_epoch"], 2)
        self.assertAlmostEqual(best["val_p"], 0.73)

    def test_tie_prefers_fewer_epochs(self):
        sc_write_log(self.logs, "tune-a", 2e-5, [0.5, 0.6, 0.8])
        sc_write_log(self.logs, "tune-b", 3e-5, [0.5, 0.8])
        self.assertEqual(select_config.best_run(select_config.load_runs(self.logs))["tag"], "tune-b")

    def test_final_run_id_drops_tag(self):
        sc_write_log(self.logs, "tune-lr3e-5-bs16", 3e-5, [0.7])
        run = select_config.load_runs(self.logs)[0]
        self.assertEqual(select_config.final_run_id(run), "bioclinical-modernbert_markers_seed1")
        self.assertIn("--seed 2", select_config.seed_command(run, 2))
        self.assertIn("--lr 3e-05", select_config.seed_command(run, 2))

    def test_promote_renames_run(self):
        run_id = sc_write_log(self.logs, "tune-lr3e-5-bs16", 3e-5, [0.7])
        tuning_preds = os.path.join(self.tmp.name, "preds_tuning")
        os.makedirs(tuning_preds)
        with open(os.path.join(tuning_preds, f"transformer_{run_id}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["instance_id", "gold", "pred", "method", "run_id"])
            w.writerow(["DDI-DrugBank.d1.s0.p0", "effect", "effect", "transformer", run_id])
        preds = os.path.join(self.tmp.name, "preds")
        final_logs = os.path.join(self.tmp.name, "final_logs")
        dst = select_config.promote(select_config.load_runs(self.logs)[0], tuning_preds, preds, self.logs, final_logs)
        self.assertTrue(dst.endswith("transformer_bioclinical-modernbert_markers_seed1.csv"))
        with open(dst, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[0]["run_id"], "bioclinical-modernbert_markers_seed1")
        with open(os.path.join(final_logs, "bioclinical-modernbert_markers_seed1.json"), encoding="utf-8") as f:
            log = json.load(f)
        self.assertEqual(log["promoted_from"], run_id)


# ==========================================================================
# 4. LLM (owner: Tejas)
# ==========================================================================
# ----------------------------------------------------------------------
# From methods/llm/test_analyze_llm.py
#   Tests for the pure helpers in analyze_llm.py: python -m unittest discover -s methods/llm -v
# ----------------------------------------------------------------------

class TestLLMKappa(unittest.TestCase):
    """Checks raw agreement and Cohen's kappa in analyze_llm.py."""
    def test_identical_predictions(self):
        a = ["effect", "negative", "advise", "negative"]
        self.assertEqual(analyze_llm.kappa(a, a), (1.0, 1.0))

    def test_agreement_no_better_than_chance(self):
        a = ["effect", "effect", "negative", "negative"]
        b = ["effect", "negative", "effect", "negative"]
        po, k = analyze_llm.kappa(a, b)
        self.assertAlmostEqual(po, 0.5)
        self.assertAlmostEqual(k, 0.0)

    def test_single_label_everywhere(self):
        self.assertEqual(analyze_llm.kappa(["negative"] * 3, ["negative"] * 3), (1.0, 1.0))


class TestLLMWhoIsRight(unittest.TestCase):
    """Checks the counts of which of two runs gets each pair right in analyze_llm.py."""
    def test_counts(self):
        gold = ["effect", "negative", "int", "advise"]
        a = ["effect", "negative", "negative", "effect"]   # right on 0, 1
        b = ["effect", "effect", "int", "effect"]          # right on 0, 2
        c = analyze_llm.who_is_right(gold, a, b)
        self.assertEqual((c["both_right_all"], c["only_a_all"], c["only_b_all"], c["neither_all"]), (1, 1, 1, 1))
        self.assertEqual((c["both_right_interactions"], c["only_a_interactions"],
                          c["only_b_interactions"], c["neither_interactions"]), (1, 0, 1, 1))


class TestLLMLenientLabel(unittest.TestCase):
    """Checks the lenient reading of invalid LLM answers (near misses such as 'advice')."""
    def test_near_miss_is_mapped(self):
        self.assertEqual(analyze_llm.lenient_label('{"label": "advice"}', "negative", False), "advise")
        self.assertEqual(analyze_llm.lenient_label('```json\n{"label": " Advice "}\n```', "negative", False), "advise")

    def test_valid_answers_are_untouched(self):
        self.assertEqual(analyze_llm.lenient_label('{"label": "advice"}', "effect", True), "effect")

    def test_unknown_or_missing_labels_stay_negative(self):
        self.assertEqual(analyze_llm.lenient_label('{"label": "pharmacokinetic"}', "negative", False), "negative")
        self.assertEqual(analyze_llm.lenient_label("no json here", "negative", False), "negative")
        self.assertEqual(analyze_llm.lenient_label(None, "negative", False), "negative")


# ----------------------------------------------------------------------
# From methods/llm/test_check_outputs.py
#   Tests for check_outputs.py: python -m unittest discover -s methods/llm -v
# ----------------------------------------------------------------------

CO_GOLD = {"p1": "effect", "p2": "negative", "p3": "advise"}
CO_PREDS = [
    {"instance_id": "p1", "gold": "effect", "pred": "effect", "method": "llm", "run_id": "fewshot-x"},
    {"instance_id": "p2", "gold": "negative", "pred": "mechanism", "method": "llm", "run_id": "fewshot-x"},
    {"instance_id": "p3", "gold": "advise", "pred": "negative", "method": "llm", "run_id": "fewshot-x"},
]
CO_LOG = [
    {"instance_id": "p1", "raw": '{"label": "effect"}', "valid": True, "pred": "effect", "skipped": False},
    {"instance_id": "p2", "raw": '```json\n{"label": "mechanism"}\n```', "valid": True, "pred": "mechanism", "skipped": False},
    {"instance_id": "p3", "raw": '{"label": "advice"}', "valid": False, "pred": "negative", "skipped": False},
]
CO_TRAIN = {"test_inference_time_sec": 0.3, "gpu": "NVIDIA L4", "train_time_min": 0.0}


def co_run(preds=CO_PREDS, log=CO_LOG):
    """Run check_run on copies of the example predictions and log."""
    return check_outputs.check_run("fewshot-x", CO_GOLD, copy.deepcopy(preds), copy.deepcopy(log), CO_TRAIN)


class TestLLMCheckRun(unittest.TestCase):
    """Checks that check_outputs.py validates an LLM run's predictions, log and gold labels."""
    def test_clean_run_passes(self):
        rep = co_run()
        self.assertTrue(rep["ok"], rep["problems"])
        self.assertEqual((rep["valid_answers"], rep["invalid_answers"]), (2, 1))
        self.assertAlmostEqual(rep["validity"], 0.6667)
        self.assertEqual(rep["invalid_reasons"], {"label not allowed: 'advice'": 1})
        self.assertAlmostEqual(rep["seconds_per_pair"], 0.1)

    def test_missing_and_duplicate_rows_fail(self):
        rep = co_run(preds=[CO_PREDS[0], CO_PREDS[0], CO_PREDS[1]])
        self.assertFalse(rep["ok"])
        text = " ".join(rep["problems"])
        self.assertIn("duplicate IDs", text)
        self.assertIn("missing test pairs", text)

    def test_label_not_allowed_fails(self):
        preds = copy.deepcopy(CO_PREDS)
        preds[0]["pred"] = "advice"
        self.assertIn("labels not allowed", " ".join(co_run(preds=preds)["problems"]))

    def test_invalid_answer_must_be_negative_in_the_file(self):
        preds = copy.deepcopy(CO_PREDS)
        preds[2]["pred"] = "advise"          # the answer 'advice' is invalid, so the file must say negative
        self.assertIn("prediction-file labels", " ".join(co_run(preds=preds)["problems"]))

    def test_wrong_valid_flag_in_log_fails(self):
        log = copy.deepcopy(CO_LOG)
        log[2]["valid"] = True
        self.assertIn("'valid' flag", " ".join(co_run(log=log)["problems"]))

    def test_gold_must_match_instance_file(self):
        preds = copy.deepcopy(CO_PREDS)
        preds[1]["gold"] = "effect"
        self.assertIn("gold labels", " ".join(co_run(preds=preds)["problems"]))


# ----------------------------------------------------------------------
# From methods/llm/test_day6_errors.py
#   Tests for day6_errors.py (owner: Tejas).
#
#   Run from the repository root:
#     python3 -m unittest discover -s methods/llm -p "test_day6_errors.py" -v
#
#   The example has 3 sentences and 10 test pairs:
#     s0  "Lithium clearance is reduced by thiazides, raising lithium levels."
#         p0 Lithium(e0) - thiazides(e1)   mechanism
#         p1 Lithium(e0) - lithium(e2)     negative  (same drug twice)
#         p2 thiazides(e1) - lithium(e2)   negative  (repeats the drugs of p0: repeated mention)
#     s1  4 drugs, 6 pairs: p0 effect, p1..p5 negative
#     s2  "Aspirin and warfarin." p0 advise
# ----------------------------------------------------------------------

D6_S0 = "Lithium clearance is reduced by thiazides, raising lithium levels."
D6_S1 = "Drug A raises drug B levels; drug C and drug D were also given."
D6_S2 = "Aspirin and warfarin."
D6_PAIRS = [  # instance_id, sentence_id, sentence, (e1 id, text), (e2 id, text), gold, n_entities
    ("DDI-DrugBank.d1.s0.p0", "DDI-DrugBank.d1.s0", D6_S0, ("e0", "Lithium"), ("e1", "thiazides"), "mechanism", 3),
    ("DDI-DrugBank.d1.s0.p1", "DDI-DrugBank.d1.s0", D6_S0, ("e0", "Lithium"), ("e2", "lithium"), "negative", 3),
    ("DDI-DrugBank.d1.s0.p2", "DDI-DrugBank.d1.s0", D6_S0, ("e1", "thiazides"), ("e2", "lithium"), "negative", 3),
    ("DDI-DrugBank.d1.s1.p0", "DDI-DrugBank.d1.s1", D6_S1, ("a", "drug A"), ("b", "drug B"), "effect", 4),
    ("DDI-DrugBank.d1.s1.p1", "DDI-DrugBank.d1.s1", D6_S1, ("a", "drug A"), ("c", "drug C"), "negative", 4),
    ("DDI-DrugBank.d1.s1.p2", "DDI-DrugBank.d1.s1", D6_S1, ("a", "drug A"), ("d", "drug D"), "negative", 4),
    ("DDI-DrugBank.d1.s1.p3", "DDI-DrugBank.d1.s1", D6_S1, ("b", "drug B"), ("c", "drug C"), "negative", 4),
    ("DDI-DrugBank.d1.s1.p4", "DDI-DrugBank.d1.s1", D6_S1, ("b", "drug B"), ("d", "drug D"), "negative", 4),
    ("DDI-DrugBank.d1.s1.p5", "DDI-DrugBank.d1.s1", D6_S1, ("c", "drug C"), ("d", "drug D"), "negative", 4),
    ("DDI-MedLine.d2.s0.p0", "DDI-MedLine.d2.s0", D6_S2, ("x", "Aspirin"), ("y", "warfarin"), "advise", 2),
]
D6_GOLD = [p[5] for p in D6_PAIRS]
D6_CLASSICAL = ["mechanism", "negative", "negative", "negative", "negative", "negative", "negative", "negative", "negative", "effect"]
D6_TRANSFORMER = ["mechanism", "negative", "negative", "effect", "negative", "negative", "negative", "negative", "negative", "negative"]
D6_LLM = ["mechanism", "negative", "mechanism", "effect", "effect", "negative", "negative", "negative", "negative", "advise"]


def d6_write_preds(folder, method, run, preds):
    """Write an example predictions file for method and run into folder."""
    pd.DataFrame({"instance_id": [p[0] for p in D6_PAIRS], "gold": D6_GOLD, "pred": preds,
                  "method": method, "run_id": run}).to_csv(folder / f"{method}_{run}.csv", index=False)


def d6_make_example(root: Path):
    """Write the example predictions and instance file under root; return their paths."""
    preds = root / "preds"
    preds.mkdir()
    d6_write_preds(preds, "classical", "xgboost_weighted", D6_CLASSICAL)
    d6_write_preds(preds, "transformer", "bcmb_markers_seed1", D6_GOLD)                 # F1 1.0
    d6_write_preds(preds, "transformer", "bcmb_markers_seed2", D6_TRANSFORMER)          # F1 0.8, the median seed
    d6_write_preds(preds, "transformer", "bcmb_markers_seed3", ["negative"] * 10)    # F1 0
    d6_write_preds(preds, "llm", "ft-qwen1.5b_seed1", D6_LLM)
    d6_write_preds(preds, "llm", "zeroshot-qwen1.5b", ["effect"] * 10)
    inst = root / "test.jsonl"
    with open(inst, "w") as f:
        for iid, sid, sent, (i1, t1), (i2, t2), gold, n in D6_PAIRS:
            f.write(json.dumps({"instance_id": iid, "split": "test", "sentence_id": sid, "sentence": sent,
                                "source": "DrugBank" if "DrugBank" in iid else "MedLine",
                                "e1": {"id": f"{sid}.{i1}", "text": t1}, "e2": {"id": f"{sid}.{i2}", "text": t2},
                                "label": gold, "n_entities": n}) + "\n")
    return preds, inst


class TestLLMDay6Helpers(unittest.TestCase):
    """Checks the day6_errors.py helpers: error kinds, buckets, confusion order and run specs."""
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


class TestLLMDay6EndToEnd(unittest.TestCase):
    """Runs day6_errors.py on the small example and checks its output tables."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        preds, inst = d6_make_example(root)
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


# ----------------------------------------------------------------------
# From methods/llm/test_ft_core.py
#   Tests for ft_core.py (no torch needed). Run from the repo root:
#       python -m unittest discover -s methods/llm -v
# ----------------------------------------------------------------------

def ft_pair(i, label, doc="DDI-DrugBank.d1", marked=True):
    """Build an example pair for the ft_core tests (with a marked sentence unless marked=False)."""
    return {"instance_id": f"{doc}.s0.p{i}", "label": label, "document_id": doc,
            "marked": "<DRUG1>a</DRUG1> b <DRUG2>c</DRUG2>" if marked else None, "e1_text": "a", "e2_text": "c"}


class FtFakeTokenizer:
    """Mimics apply_chat_template: '<role>content' blocks, then an assistant opener."""
    def __init__(self, system_ok=True):
        self.system_ok = system_ok

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        """Join messages as '<role>content' blocks; raise if a system role is not supported."""
        if not self.system_ok and any(m["role"] == "system" for m in messages):
            raise ValueError("System role not supported")
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


class TestLLMFtSplits(unittest.TestCase):
    """Checks the document-level train/validation split and ID-file filtering in ft_core.py."""
    def test_document_level_split(self):
        pairs = [ft_pair(0, "effect", "DDI-DrugBank.d1"), ft_pair(1, "negative", "DDI-DrugBank.d2"),
                 ft_pair(2, "negative", "DDI-DrugBank.d1")]
        train, val = fc.split_train_val(pairs, {"DDI-DrugBank.d1"})
        self.assertEqual({p["document_id"] for p in val}, {"DDI-DrugBank.d1"})
        self.assertEqual(len(val), 2)
        self.assertEqual(len(train), 1)

    def test_empty_validation_is_an_error(self):
        with self.assertRaises(ValueError):
            fc.split_train_val([ft_pair(0, "effect")], {"DDI-MedLine.d999"})

    def test_restrict_and_id_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ids.txt"
            path.write_text("DDI-DrugBank.d1.s0.p0\n\nDDI-DrugBank.d1.s0.p2\n")
            ids = fc.read_id_file(path)
        pairs = [ft_pair(i, "negative") for i in range(4)]
        self.assertEqual([p["instance_id"] for p in fc.restrict(pairs, ids)],
                         ["DDI-DrugBank.d1.s0.p0", "DDI-DrugBank.d1.s0.p2"])
        self.assertEqual(len(fc.restrict(pairs, None)), 4)

    def test_real_shared_validation_split(self):
        train_file = REPO / "data" / "processed" / "ddi_train_instances.jsonl"
        val_file = REPO / "data" / "splits" / "val_docs.txt"
        if not (train_file.exists() and val_file.exists()):
            self.skipTest("shared data files not present")
        pairs, problems = llm_data.load_pairs(train_file, "train")
        train, val = fc.split_train_val(pairs, fc.read_id_file(val_file))
        self.assertEqual(problems, [])
        self.assertEqual(len(val), 2314)                                  # numbers from data/splits/README.md
        self.assertEqual(sum(p["label"] != "negative" for p in val), 409)
        self.assertEqual(len(train) + len(val), 27792)


class TestLLMFtEpochSample(unittest.TestCase):
    """Checks the per-epoch sampling of negative pairs in ft_core.py."""
    def setUp(self):
        self.pairs = ([ft_pair(i, "effect") for i in range(10)] + [ft_pair(100 + i, "negative") for i in range(100)]
                      + [ft_pair(999, "negative", marked=False)])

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


class TestLLMFtPrompts(unittest.TestCase):
    """Checks the fine-tuning prompts, chat text and answer format in ft_core.py."""
    def test_full_and_short_system_prompt(self):
        p = ft_pair(0, "effect")
        self.assertEqual(fc.messages_for(p, "full")[0]["content"], llm_prompting.SYSTEM_PROMPT)
        self.assertEqual(fc.messages_for(p, "short")[0]["content"], llm_prompting.SHORT_SYSTEM_PROMPT)
        self.assertIn("DRUG1: a", fc.messages_for(p, "short")[-1]["content"])
        with self.assertRaises(ValueError):
            fc.messages_for(p, "long")

    def test_chat_text_with_and_without_system_role(self):
        msgs = fc.messages_for(ft_pair(0, "effect"), "short")
        with_sys = fc.chat_text(FtFakeTokenizer(system_ok=True), msgs)
        self.assertTrue(with_sys.startswith("<system>"))
        self.assertTrue(with_sys.endswith("<assistant>"))
        no_sys = fc.chat_text(FtFakeTokenizer(system_ok=False), msgs)
        self.assertTrue(no_sys.startswith("<user>" + llm_prompting.SHORT_SYSTEM_PROMPT))

    def test_answer_text_is_valid_json(self):
        for label in ["mechanism", "effect", "advise", "int", "negative"]:
            self.assertEqual(llm_parsing.parse_answer(fc.answer_text(label)), (label, None))


class TestLLMFtEncoding(unittest.TestCase):
    """Checks token encoding, the length limit, batching and padding in ft_core.py."""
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


# ----------------------------------------------------------------------
# From methods/llm/test_llm.py
#   Tests for the LLM pipeline. Run from the repo root:
#       python -m unittest discover -s methods/llm -v
# ----------------------------------------------------------------------

LLM_S = "Ketoconazole increases the blood levels of midazolam."


def llm_quiet(fn, *a):
    """Call fn(*a) with stdout and stderr captured; return (exit code, stdout, stderr)."""
    with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
        code = fn(*a)
    return code, out.getvalue(), err.getvalue()


class TestLLMMarking(unittest.TestCase):
    """Checks marking the DRUG1/DRUG2 spans in a sentence with mark_pair."""
    def test_basic(self):
        self.assertEqual(llm_prompting.mark_pair(LLM_S, (0, 12), (43, 52)),
                         "<DRUG1>Ketoconazole</DRUG1> increases the blood levels of <DRUG2>midazolam</DRUG2>.")

    def test_drug2_before_drug1(self):
        self.assertEqual(llm_prompting.mark_pair(LLM_S, (43, 52), (0, 12)),
                         "<DRUG2>Ketoconazole</DRUG2> increases the blood levels of <DRUG1>midazolam</DRUG1>.")

    def test_adjacent_spans(self):
        self.assertEqual(llm_prompting.mark_pair("AB", (0, 1), (1, 2)), "<DRUG1>A</DRUG1><DRUG2>B</DRUG2>")

    def test_overlap_and_out_of_range_fail(self):
        with self.assertRaises(ValueError):
            llm_prompting.mark_pair(LLM_S, (0, 12), (5, 20))
        with self.assertRaises(ValueError):
            llm_prompting.mark_pair(LLM_S, (0, 12), (50, 99))


class TestLLMParsing(unittest.TestCase):
    """Checks parsing of valid and invalid LLM answers."""
    def test_valid_answers(self):
        for raw in ['{"label": "mechanism"}', '```json\n{"label": "mechanism"}\n```',
                    'Answer: {"label": "mechanism"} done', '{"label": " Mechanism "}',
                    '{"label": "mechanism", "reason": "levels"}']:
            self.assertEqual(llm_parsing.parse_answer(raw), ("mechanism", None), raw)

    def test_invalid_answers(self):
        cases = {
            '{"label": "pharmacokinetic"}': "label not allowed",
            '{"label": "advice"}': "label not allowed",
            '{"answer": "effect"}': "label not allowed",
            "I think it's mechanism": "no JSON object",
            "": "empty",
            None: "empty",
        }
        for raw, reason in cases.items():
            label, err = llm_parsing.parse_answer(raw)
            self.assertIsNone(label, raw)
            self.assertIn(reason, err)


class TestLLMPrompts(unittest.TestCase):
    """Checks zero-shot and few-shot prompt messages and the fixed few-shot selection."""
    def test_zero_shot_messages(self):
        m = llm_prompting.build_messages({"marked": "<DRUG1>a</DRUG1> b <DRUG2>c</DRUG2>", "e1_text": "a", "e2_text": "c"})
        self.assertEqual([x["role"] for x in m], ["system", "user"])
        self.assertIn("<DRUG1>a</DRUG1>", m[-1]["content"])
        self.assertIn("DRUG1: a\nDRUG2: c", m[-1]["content"])

    def test_few_shot_messages(self):
        ex = [{"marked": "x", "label": "effect"}, {"marked": "y", "label": "int"}]
        m = llm_prompting.build_messages({"marked": "z"}, ex)
        self.assertEqual([x["role"] for x in m], ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual(m[2]["content"], '{"label": "effect"}')

    def test_few_shot_selection_is_fixed_and_balanced(self):
        train = [{"instance_id": f"id{i}", "label": llm_prompting.LABELS[i % 5], "sentence": "s" * (50 + i)} for i in range(100)]
        a = llm_prompting.select_few_shot(train, per_label=2, seed=13)
        b = llm_prompting.select_few_shot(train, per_label=2, seed=13)
        self.assertEqual([x["instance_id"] for x in a], [x["instance_id"] for x in b])
        self.assertEqual(sorted(x["label"] for x in a), sorted(llm_prompting.LABELS * 2))

    def test_few_shot_needs_every_label(self):
        with self.assertRaises(ValueError):
            llm_prompting.select_few_shot([{"instance_id": "a", "label": "effect", "sentence": "s"}])


class TestLLMDataLayouts(unittest.TestCase):
    """Checks reading instance records with different field layouts into marked pairs."""
    def check(self, rec, e1="Ketoconazole", e2="midazolam"):
        """Convert rec with to_pair, assert both drugs are named and marked, and return the pair."""
        p = llm_data.to_pair(rec)
        self.assertEqual((p["e1_text"], p["e2_text"]), (e1, e2))
        self.assertIn(f"<DRUG1>{e1}</DRUG1>", p["marked"])
        self.assertIn(f"<DRUG2>{e2}</DRUG2>", p["marked"])
        return p

    def test_flat_end_exclusive(self):
        self.check({"instance_id": "x", "label": "MECHANISM", "sentence": LLM_S,
                    "e1_start": 0, "e1_end": 12, "e2_start": 43, "e2_end": 52})

    def test_flat_end_inclusive_is_fixed_with_text(self):
        self.check({"instance_id": "x", "label": "mechanism", "text": LLM_S, "e1_text": "Ketoconazole",
                    "e1_start": 0, "e1_end": 11, "e2_text": "midazolam", "e2_start": 43, "e2_end": 51})

    def test_nested_dicts_with_offsets(self):
        self.check({"id": "x", "label": "mechanism", "sentence": LLM_S,
                    "e1": {"text": "Ketoconazole", "offsets": [0, 12]},
                    "e2": {"text": "midazolam", "char_offset": "43-51", "offsets": "43-51"}})

    def test_names_only_are_searched(self):
        self.check({"instance_id": "x", "label": "mechanism", "sentence": LLM_S,
                    "drug1": "Ketoconazole", "drug2": "midazolam"})

    def test_marker_text_field(self):
        self.check({"instance_id": "x", "label": "mechanism",
                    "marked_text": "[E1]Ketoconazole[/E1] increases the blood levels of [E2]midazolam[/E2]."})

    def test_real_record_drug_in_two_pieces(self):
        # DDI-DrugBank.d675.s2.p3, as stored in data/processed/ddi_test_instances.jsonl
        rec = {"instance_id": "DDI-DrugBank.d675.s2.p3", "split": "test", "label": "negative",
               "sentence": "Examples of some of the more potent CYP 3A4 inhibitors include macrolide antibiotics "
                           "(e.g., erythromycin, troleandomycin, clarithromycin), HIV protease or reverse "
                           "transcriptase inhibitors (e.g., ritonavir, indinavir, nelfinavir, delavirdine) or azole "
                           "antifungals (e.g., ketoconazole, itraconazole, voriconazole). ",
               "e1": {"text": "macrolide antibiotics", "type": "group", "offsets": [[63, 84]]},
               "e2": {"text": "HIV protease inhibitors", "type": "group", "offsets": [[139, 151], [177, 187]]}}
        p = llm_data.to_pair(rec)
        self.assertIn("<DRUG1>macrolide antibiotics</DRUG1>", p["marked"])
        self.assertIn("<DRUG2>HIV protease or reverse transcriptase inhibitors</DRUG2>", p["marked"])
        self.assertEqual(p["e2_text"], "HIV protease inhibitors")

    def test_real_record_drugs_sharing_words(self):
        # DDI-DrugBank.d736.s8.p0: both groups end in "adrenergic blocking drugs"
        rec = {"instance_id": "DDI-DrugBank.d736.s8.p0", "label": "negative",
               "sentence": "Potentiation occurs with ganglionic or peripheral adrenergic blocking drugs.",
               "e1": {"text": "ganglionic adrenergic blocking drugs", "offsets": [[25, 35], [50, 75]]},
               "e2": {"text": "peripheral adrenergic blocking drugs", "offsets": [[39, 75]]}}
        p = llm_data.to_pair(rec)
        self.assertEqual(p["marked"], "Potentiation occurs with <DRUG1>ganglionic</DRUG1> or "
                                      "<DRUG2>peripheral adrenergic blocking drugs</DRUG2>.")
        self.assertEqual(p["e1_text"], "ganglionic adrenergic blocking drugs")

    def test_unknown_layout_lists_fields(self):
        with self.assertRaises(llm_data.DataFormatError) as cm:
            llm_data.to_pair({"instance_id": "x", "label": "effect", "foo": 1})
        self.assertIn("Fields found", str(cm.exception))

    def test_unmarkable_records_are_kept(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.jsonl"
            recs = [{"instance_id": "a", "label": "effect", "sentence": LLM_S, "e1_start": 0, "e1_end": 12,
                     "e2_start": 43, "e2_end": 52},
                    {"instance_id": "b", "label": "negative", "sentence": LLM_S, "e1_start": 0, "e1_end": 12,
                     "e2_start": 5, "e2_end": 20}]
            path.write_text("\n".join(json.dumps(r) for r in recs))
            pairs, problems = llm_data.load_pairs(path)
            self.assertEqual(len(pairs), 2)
            self.assertIsNone(pairs[1]["marked"])
            self.assertEqual(len(problems), 1)


class TestLLMBackends(unittest.TestCase):
    """Checks the API backends: unknown names, missing keys and request formats (with a fake HTTP post)."""
    def test_unknown_backend(self):
        with self.assertRaises(backends.BackendError):
            backends.make_backend("nope")

    def test_gemini_needs_key_and_model(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(backends.BackendError):
                backends.make_backend("gemini", "some-model")
            with self.assertRaises(backends.BackendError):
                backends.make_backend("gemini", None)

    def test_gemini_request_format(self):
        sent = {}

        def fake_post(url, payload, headers, **_):
            """Record the request and return a fake Gemini response."""
            sent.update(url=url, payload=payload, headers=headers)
            return {"candidates": [{"content": {"parts": [{"text": '{"label": "effect"}'}]}}]}

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), mock.patch.object(backends, "_post_json", fake_post):
            b = backends.make_backend("gemini", "my-model")
            out = b.generate(llm_prompting.build_messages({"marked": "z"}, [{"marked": "x", "label": "int"}]))
        self.assertEqual(out, '{"label": "effect"}')
        self.assertIn("models/my-model:generateContent", sent["url"])
        self.assertEqual(sent["headers"]["x-goog-api-key"], "k")
        self.assertIn("systemInstruction", sent["payload"])
        self.assertEqual([c["role"] for c in sent["payload"]["contents"]], ["user", "model", "user"])
        self.assertEqual(sent["payload"]["generationConfig"]["temperature"], 0.0)

    def test_openai_request_format(self):
        sent = {}

        def fake_post(url, payload, headers, **_):
            """Record the request and return a fake OpenAI response."""
            sent.update(url=url, payload=payload, headers=headers)
            return {"choices": [{"message": {"content": '{"label": "int"}'}}]}

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "k"}), mock.patch.object(backends, "_post_json", fake_post):
            out = backends.make_backend("openai", "m").generate(llm_prompting.build_messages({"marked": "z"}))
        self.assertEqual(out, '{"label": "int"}')
        self.assertTrue(sent["url"].endswith("/chat/completions"))
        self.assertEqual(sent["payload"]["messages"][0]["role"], "system")

    def test_blocked_gemini_answer_is_just_invalid(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), \
                mock.patch.object(backends, "_post_json", lambda *a, **k: {"promptFeedback": {}}):
            out = backends.make_backend("gemini", "m").generate(llm_prompting.build_messages({"marked": "z"}))
        self.assertEqual(llm_parsing.parse_answer(out)[0], None)


class TestLLMEndToEnd(unittest.TestCase):
    """Checks a dummy-backend run of run_llm.py: team-format output, resuming and bad run IDs."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        recs = []
        for i, (lab, s, a, b) in enumerate([
            ("mechanism", LLM_S, "Ketoconazole", "midazolam"),
            ("advise", "Aspirin should be used with caution with warfarin.", "Aspirin", "warfarin"),
            ("negative", "Patients received ibuprofen or naproxen.", "ibuprofen", "naproxen"),
            ("int", "Interactions between phenytoin and digoxin occur.", "phenytoin", "digoxin"),
            ("effect", "Alcohol may enhance the effect of diazepam.", "Alcohol", "diazepam"),
        ] * 4):
            i1 = s.index(a)
            i2 = s.index(b)
            recs.append({"instance_id": f"DDI-DrugBank.d{i}.s0.p0", "label": lab, "sentence": s,
                         "e1_start": i1, "e1_end": i1 + len(a), "e2_start": i2, "e2_end": i2 + len(b)})
        self.inst = self.root / "test_instances.jsonl"
        self.inst.write_text("\n".join(json.dumps(r) for r in recs))
        self.n = len(recs)

    def tearDown(self):
        self.tmp.cleanup()

    def test_dummy_run_writes_team_format_and_resumes(self):
        argv = ["--backend", "dummy", "--run-id", "e2e-dummy", "--test-file", str(self.inst),
                "--train-file", str(self.inst), "--few-shot", "1"]
        with mock.patch.object(run_llm, "REPO", self.root):
            code, out, err = llm_quiet(run_llm.main, argv)
            self.assertEqual(code, 0, err)
            pred_file = self.root / "results" / "llm_dryrun" / "llm_e2e-dummy.csv"
            self.assertTrue(pred_file.exists())
            log = (self.root / "results" / "llm_logs" / "e2e-dummy.jsonl").read_text().splitlines()
            self.assertEqual(len(log), self.n)
            code, out, _ = llm_quiet(run_llm.main, argv)
            self.assertIn("0 to go", out)

        eval_path = REPO / "eval" / "evaluate.py"
        if not eval_path.exists():
            self.skipTest("eval/evaluate.py not found")
        spec = importlib.util.spec_from_file_location("team_eval", eval_path)
        ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ev)
        df, warnings = ev.load_predictions([str(pred_file)])
        gold, _ = ev.load_instances(self.inst)
        _, problems, _ = ev.attach_gold(df, gold)
        self.assertEqual(problems, [])
        self.assertEqual(warnings, [])

    def test_bad_run_id_is_rejected(self):
        code, _, err = llm_quiet(run_llm.main, ["--run-id", "Zero Shot", "--test-file", str(self.inst)])
        self.assertEqual(code, 1)
        self.assertIn("--run-id", err)


if __name__ == "__main__":
    unittest.main()
