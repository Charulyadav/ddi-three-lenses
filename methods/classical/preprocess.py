"""Day 2 preprocessing: lowercase + tokenize the placeholder sentences and parse them
with scispaCy (en_core_sci_sm). Everything the feature extractors need is cached to
methods/classical/cache/{split}_parsed.jsonl (git-ignored) so parsing only runs once.

Per instance we store:
  tokens        lowercased tokens of the placeholder sentence
  lemmas        lowercased lemmas (placeholders kept as drug0/drug1/drug2)
  i1, i2        token index of DRUG1 / DRUG2
  between       lemmas strictly between the two target drugs
  dep_path      shortest dependency path DRUG1 -> ... -> DRUG2 as a token list,
                e.g. ['drug1', '<nsubj', 'decrease', '>dobj', 'elimination', '>nmod', 'drug2']
                ('<rel' = go up to the head, '>rel' = go down to a dependent)

Run (from the repo root):  python methods/classical/preprocess.py
"""
import json
import os
import sys
import time

import spacy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repo root
DATA = os.path.join(ROOT, "data", "processed")
CACHE = os.path.join(HERE, "cache")
PLACEHOLDERS = {"DRUG0", "DRUG1", "DRUG2"}


def load_instances(split):
    """Load data/processed/ddi_{split}_instances.jsonl as a list of dicts."""
    with open(os.path.join(DATA, f"ddi_{split}_instances.jsonl")) as f:
        return [json.loads(l) for l in f]


def load_nlp():
    """Load scispaCy en_core_sci_sm (without NER), keeping DRUG0/DRUG1/DRUG2 as single tokens."""
    nlp = spacy.load("en_core_sci_sm", disable=["ner"])
    # keep DRUG0/1/2 as single, unsplittable tokens
    for ph in PLACEHOLDERS:
        nlp.tokenizer.add_special_case(ph, [{"ORTH": ph}])
    return nlp


def dep_path(doc, i1, i2):
    """Shortest path between tokens i1 and i2 in the dependency tree."""
    def chain(i):  # i, head(i), head(head(i)), ... root
        """Return token i followed by its heads up to the root."""
        out = [doc[i]]
        while out[-1].head.i != out[-1].i:
            out.append(out[-1].head)
        return out

    up1, up2 = chain(i1), chain(i2)
    idx2 = {t.i: k for k, t in enumerate(up2)}
    lca_k1 = next((k for k, t in enumerate(up1) if t.i in idx2), None)
    if lca_k1 is None:  # different sentences after parser re-segmentation
        return []
    lca_k2 = idx2[up1[lca_k1].i]

    def word(t):
        """Return the path word for a token: the placeholder name, otherwise its lowercased lemma."""
        return t.text.lower() if t.text in PLACEHOLDERS else t.lemma_.lower()

    path = [word(up1[0])]
    for k in range(1, lca_k1 + 1):  # climb from DRUG1 to the LCA
        path += [f"<{up1[k - 1].dep_}", word(up1[k])]
    down = up2[:lca_k2][::-1]  # descend from the LCA to DRUG2
    for t in down:
        path += [f">{t.dep_}", word(t)]
    return path


def doc_to_row(doc):
    """Parsed placeholder sentence -> the fields the feature extractors use."""
    toks = [t.text for t in doc]
    i1, i2 = toks.index("DRUG1"), toks.index("DRUG2")
    lo, hi = sorted((i1, i2))
    lemmas = [t.text.lower() if t.text in PLACEHOLDERS else t.lemma_.lower() for t in doc]
    return {
        "tokens": [t.lower() for t in toks],
        "lemmas": lemmas,
        "i1": i1,
        "i2": i2,
        "between": lemmas[lo + 1:hi],
        "dep_path": dep_path(doc, i1, i2),
    }


def process(split, nlp):
    """Parse one split with scispaCy and write the rows to cache/{split}_parsed.jsonl."""
    rows = load_instances(split)
    texts = [r["sentence_placeholder"] for r in rows]
    out = []
    t0 = time.time()
    for r, doc in zip(rows, nlp.pipe(texts, batch_size=256)):
        out.append({
            "instance_id": r["instance_id"],
            "label": r["label"],
            "document_id": r["document_id"],
            "source": r["source"],
            **doc_to_row(doc),
        })
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, f"{split}_parsed.jsonl"), "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    empty = sum(1 for o in out if not o["dep_path"])
    print(f"{split}: {len(out)} instances parsed in {time.time() - t0:.0f}s "
          f"({empty} with no dependency path)")


def load_parsed(split):
    """Load the cached parsed rows of a split (written by this script)."""
    with open(os.path.join(CACHE, f"{split}_parsed.jsonl")) as f:
        return [json.loads(l) for l in f]


if __name__ == "__main__":
    nlp = load_nlp()
    for split in sys.argv[1:] or ["train", "test"]:
        process(split, nlp)
