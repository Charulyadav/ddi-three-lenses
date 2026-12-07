"""Day 2 feature extraction for the classical ML method.

Feature groups (names are used for the Day 4 ablation):
  sent_tfidf     TF-IDF unigrams + bigrams over the whole (lowercased, placeholder) sentence
  between_tfidf  TF-IDF unigrams + bigrams over the lemmas between DRUG1 and DRUG2
  dep_path       shortest dependency path (scispaCy): path unigrams/bigrams/trigrams,
                 path length, and a no-path flag
  trigger_neg    counts of interaction-trigger words (per category) and negation cues,
                 in the whole sentence and between the drugs
  dist_count     token distance between the drugs, sentence length, number of other
                 drugs (DRUG0) overall / between, and drug-order flags

Everything is fit on the training data only (inside each CV fold during tuning).

Usage:
    from preprocess import load_parsed
    from features import FeatureBuilder
    fb = FeatureBuilder()                      # or FeatureBuilder(groups=[...])
    X_train = fb.fit_transform(load_parsed("train"))
    X_test  = fb.transform(load_parsed("test"))
    fb.feature_names()                         # 'group::feature' names, for interpretability
"""
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

ALL_GROUPS = ["sent_tfidf", "between_tfidf", "dep_path", "trigger_neg", "dist_count"]

# Trigger lexicons (lemmas), one per DDI type. Based on the DDI 2013 annotation
# guidelines and common cues in the training sentences.
TRIGGERS = {
    "mechanism": {
        "increase", "decrease", "reduce", "elevate", "raise", "lower", "inhibit",
        "induce", "inhibitor", "inducer", "concentration", "level", "plasma", "serum",
        "auc", "cmax", "clearance", "absorption", "metabolism", "metabolize",
        "elimination", "excretion", "bioavailability", "half-life", "exposure",
        "pharmacokinetic", "pharmacokinetics", "cyp3a4", "cyp2d6", "cyp1a2",
        "cyp2c9", "cyp2c19", "p-glycoprotein", "bind", "binding", "displace",
    },
    "effect": {
        "effect", "risk", "toxicity", "toxic", "potentiate", "enhance", "augment",
        "antagonize", "attenuate", "synergistic", "additive", "syndrome", "bleeding",
        "hypotension", "hypertension", "hypoglycemia", "hyperkalemia", "sedation",
        "depression", "seizure", "arrhythmia", "response", "activity", "action",
        "adverse", "severe", "fatal", "potentiation", "blunt",
    },
    "advise": {
        "should", "must", "recommend", "recommended", "avoid", "caution",
        "cautiously", "careful", "carefully", "monitor", "monitoring", "contraindicate",
        "contraindicated", "adjust", "adjustment", "consider", "advise", "warrant",
        "necessary", "require", "observe", "discontinue", "reduction", "titrate",
    },
    "int": {"interact", "interaction", "interfere", "coadministration", "concomitant",
            "concurrent", "combination", "combine"},
}
NEGATION = {"no", "not", "n't", "without", "neither", "nor", "none", "never",
            "absence", "absent", "lack", "fail", "unlikely", "unaffected"}


def _identity(x):
    """Return the input unchanged (lets TfidfVectorizer take already tokenized lists)."""
    return x


def _tfidf(ngram_range, min_df=2, max_features=None):
    """Return a TF-IDF vectorizer for already tokenized lists with the given n-gram range."""
    # inputs are already tokenized lists -> identity analyzer pieces
    return TfidfVectorizer(tokenizer=_identity, preprocessor=_identity, lowercase=False,
                           token_pattern=None, ngram_range=ngram_range, min_df=min_df,
                           max_features=max_features, sublinear_tf=True)


def _sent_tokens(r):
    """Return the tokens of the whole placeholder sentence."""
    return r["tokens"]


def _between_tokens(r):
    """Return the lemmas between the two drugs, or ['<adjacent>'] if there are none."""
    return r["between"] or ["<adjacent>"]


def _path_tokens(r):
    """Return the dependency-path tokens, or ['<nopath>'] if no path was found."""
    return r["dep_path"] or ["<nopath>"]


def _trigger_neg_row(r):
    """Trigger-word counts per DDI type (sentence, between, on path) and negation-cue features for one row."""
    lem, btw = r["lemmas"], set(r["between"])
    lem_set = set(lem)
    feats = []
    for cat, words in TRIGGERS.items():
        feats.append(sum(1 for w in lem if w in words))     # count in sentence
        feats.append(sum(1 for w in r["between"] if w in words))  # count between
        feats.append(float(any(w in words for w in r["dep_path"])))  # on dep path
    feats.append(sum(1 for w in lem if w in NEGATION))
    feats.append(float(bool(btw & NEGATION)))
    feats.append(float(bool(lem_set & NEGATION)))
    feats.append(float(any(w in NEGATION for w in r["dep_path"])))
    return feats


TRIGGER_NEG_NAMES = (
    [f"{cat}_{where}" for cat in TRIGGERS for where in ("sent_count", "between_count", "on_path")]
    + ["neg_sent_count", "neg_between", "neg_in_sentence", "neg_on_path"]
)


def _dist_count_row(r):
    """Distance, sentence length, other-drug counts, drug order, path length and distance buckets for one row."""
    lo, hi = sorted((r["i1"], r["i2"]))
    dist = hi - lo
    n_other = r["tokens"].count("drug0")
    n_other_btw = r["between"].count("drug0")
    feats = [
        np.log1p(dist),
        np.log1p(len(r["tokens"])),
        np.log1p(n_other),
        np.log1p(n_other_btw),
        float(n_other == 0),
        float(r["i1"] < r["i2"]),
        np.log1p(len(r["dep_path"]) // 2) if r["dep_path"] else 0.0,
        float(not r["dep_path"]),
    ]
    # buckets of #tokens between the drugs (one-hot) so linear models can learn non-monotone effects
    for a, b in [(0, 1), (2, 3), (4, 6), (7, 10), (11, 20), (21, 10**6)]:
        feats.append(float(a <= dist - 1 <= b))
    return feats


DIST_COUNT_NAMES = [
    "log_distance", "log_sent_len", "log_n_other_drugs", "log_n_other_drugs_between",
    "no_other_drugs", "drug1_first", "log_path_len", "no_dep_path",
    "tokens_between_0-1", "tokens_between_2-3", "tokens_between_4-6",
    "tokens_between_7-10", "tokens_between_11-20", "tokens_between_21+",
]


class FeatureBuilder:
    """Builds the sparse feature matrix from the chosen feature groups; vocabularies are fit on training rows only."""
    def __init__(self, groups=None, min_df=2):
        self.groups = list(groups or ALL_GROUPS)
        unknown = set(self.groups) - set(ALL_GROUPS)
        assert not unknown, f"unknown feature groups: {unknown}"
        self.min_df = min_df
        self.vecs = {}

    def _text_groups(self):
        """Map each TF-IDF feature group to its token function and n-gram range."""
        return {
            "sent_tfidf": (_sent_tokens, (1, 2)),
            "between_tfidf": (_between_tokens, (1, 2)),
            "dep_path": (_path_tokens, (1, 3)),
        }

    def fit(self, rows):
        """Fit the TF-IDF vocabularies of the chosen text groups on rows; return self."""
        for g, (fn, ngr) in self._text_groups().items():
            if g in self.groups:
                self.vecs[g] = _tfidf(ngr, self.min_df).fit([fn(r) for r in rows])
        return self

    def transform(self, rows):
        """Turn rows into a sparse matrix with one column block per chosen feature group."""
        blocks = []
        for g in self.groups:
            if g in self.vecs:
                fn = self._text_groups()[g][0]
                blocks.append(self.vecs[g].transform([fn(r) for r in rows]))
            elif g == "trigger_neg":
                m = np.array([_trigger_neg_row(r) for r in rows], dtype=np.float64)
                blocks.append(sp.csr_matrix(np.log1p(m)))
            elif g == "dist_count":
                blocks.append(sp.csr_matrix(np.array([_dist_count_row(r) for r in rows])))
        return sp.hstack(blocks, format="csr")

    def fit_transform(self, rows):
        """Fit on rows, then transform them."""
        return self.fit(rows).transform(rows)

    def feature_names(self):
        """Return the 'group::feature' name of every column, in matrix order."""
        names = []
        for g in self.groups:
            if g in self.vecs:
                names += [f"{g}::{f}" for f in self.vecs[g].get_feature_names_out()]
            elif g == "trigger_neg":
                names += [f"{g}::{f}" for f in TRIGGER_NEG_NAMES]
            elif g == "dist_count":
                names += [f"{g}::{f}" for f in DIST_COUNT_NAMES]
        return names

    def group_sizes(self):
        """Return the number of columns of each chosen feature group."""
        return {g: sum(1 for n in self.feature_names() if n.startswith(g + "::"))
                for g in self.groups}
