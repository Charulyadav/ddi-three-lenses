"""Build the shared DDI 2013 instance files (one instance per candidate drug pair).

Source: the official DDI Extraction 2013 XML (data/raw/DDICorpus/), which is the same
corpus BigBio's `ddi_corpus` is derived from. We read the XML directly because it
is sentence-segmented and lists every candidate pair (positives AND negatives)
with stable official pair IDs; the BigBio source view only keeps the positive
relations at document level. Counts are cross-checked against the BigBio JSONL.

Splits (official):
  train = data/raw/DDICorpus/Train/{DrugBank,MedLine}
  test  = data/raw/DDICorpus/Test/Test for DDI Extraction task/{DrugBank,MedLine}

Outputs (data/processed/):
  ddi_train_instances.jsonl, ddi_test_instances.jsonl, class_counts.json

Each line:
  instance_id          official pair id, e.g. DDI-DrugBank.d519.s3.p0 (stable)
  split, source        train|test, DrugBank|MedLine
  document_id, sentence_id
  sentence             original sentence text (real drug names)
  e1, e2               {id, text, type, offsets: [[start, end_exclusive], ...]}
  label                mechanism | effect | advise | int | negative
  sentence_placeholder target drugs -> DRUG1 / DRUG2, every other drug mention -> DRUG0
  n_entities           number of drug mentions in the sentence

Label set (frozen interface): mechanism, effect, advise, int, negative
(same spelling as the XML, BigBio and the DDI 2013 literature).
"""
import glob
import json
import os
import xml.etree.ElementTree as ET
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "data", "raw", "DDICorpus")
OUT = os.path.join(ROOT, "data", "processed")

SPLIT_DIRS = {
    "train": os.path.join(CORPUS, "Train"),
    "test": os.path.join(CORPUS, "Test", "Test for DDI Extraction task"),
}
LABELS = ["mechanism", "effect", "advise", "int", "negative"]
LABEL_MAP = {"mechanism": "mechanism", "effect": "effect", "advise": "advise", "int": "int"}


def parse_offsets(s):
    """'45-52' or '98-107;124-144' (inclusive ends) -> [[45, 53]] exclusive ends."""
    spans = []
    for part in s.split(";"):
        a, b = part.split("-")
        spans.append([int(a), int(b) + 1])
    return spans


def make_placeholder(text, entities, e1_id, e2_id):
    """Replace target drugs with DRUG1/DRUG2 and all other drug mentions with DRUG0.

    Discontinuous entities are replaced at their first span only (the shared tail
    span, e.g. '... and calcium channel blockers', belongs to several entities).
    Overlaps are resolved giving priority to the two target entities.
    """
    cands = []
    for e in entities:
        if e["id"] == e1_id:
            tag, prio = "DRUG1", 0
        elif e["id"] == e2_id:
            tag, prio = "DRUG2", 0
        else:
            tag, prio = "DRUG0", 1
        # targets with fewer span alternatives are placed first
        n_alt = len(e["offsets"]) if prio == 0 else 0
        cands.append((prio, n_alt, e["offsets"][0][0], e["offsets"], tag))
    chosen = []
    for prio, _, _, spans, tag in sorted(cands, key=lambda c: c[:3]):
        # targets may fall back to a later span if their first span is taken
        # (e.g. 'synthetic steroidal estrogen and progestogen')
        for start, end in (spans if prio == 0 else spans[:1]):
            if all(end <= s or start >= e for s, e, _ in chosen):
                chosen.append((start, end, tag))
                break
    out, pos = [], 0
    for start, end, tag in sorted(chosen):
        out.append(text[pos:start])
        # pad with spaces so tags never glue to neighbouring characters
        out.append(f" {tag} ")
        pos = end
    out.append(text[pos:])
    return " ".join("".join(out).split())


def build_split(split):
    """Read every DrugBank and MedLine XML file of a split and return one instance dict per drug pair."""
    rows = []
    for source in ["DrugBank", "MedLine"]:
        for path in sorted(glob.glob(os.path.join(SPLIT_DIRS[split], source, "*.xml"))):
            doc = ET.parse(path).getroot()
            for sent in doc.iter("sentence"):
                text = sent.get("text")
                ents = []
                for e in sent.findall("entity"):
                    ents.append({
                        "id": e.get("id"),
                        "text": e.get("text"),
                        "type": e.get("type"),
                        "offsets": parse_offsets(e.get("charOffset")),
                    })
                by_id = {e["id"]: e for e in ents}
                for p in sent.findall("pair"):
                    e1, e2 = by_id[p.get("e1")], by_id[p.get("e2")]
                    if p.get("ddi") == "true":
                        # a handful of positive pairs in the corpus lack a type -> 'int'
                        label = LABEL_MAP.get(p.get("type"), "int")
                    else:
                        label = "negative"
                    rows.append({
                        "instance_id": p.get("id"),
                        "split": split,
                        "source": source,
                        "document_id": doc.get("id"),
                        "sentence_id": sent.get("id"),
                        "sentence": text,
                        "e1": e1,
                        "e2": e2,
                        "label": label,
                        "sentence_placeholder": make_placeholder(text, ents, e1["id"], e2["id"]),
                        "n_entities": len(ents),
                    })
    return rows


def main():
    """Write the train and test instance files and class_counts.json, and cross-check positives against BigBio."""
    counts = {}
    for split in ["train", "test"]:
        rows = build_split(split)
        ids = [r["instance_id"] for r in rows]
        assert len(ids) == len(set(ids)), "instance ids must be unique"
        with open(os.path.join(OUT, f"ddi_{split}_instances.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        c = Counter(r["label"] for r in rows)
        counts[split] = {
            "documents": len({r["document_id"] for r in rows}),
            "instances": len(rows),
            **{lab: c.get(lab, 0) for lab in LABELS},
            "positive": sum(c[l] for l in LABELS if l != "negative"),
            "by_source": {s: sum(1 for r in rows if r["source"] == s) for s in ["DrugBank", "MedLine"]},
        }
        print(split, json.dumps(counts[split]))

    # cross-check positives against the BigBio JSONL already in the project
    for split, fname in [("train", "ddi_train.jsonl"), ("test", "ddi_test_official.jsonl")]:
        p = os.path.join(ROOT, "data", "raw", fname)
        if os.path.exists(p):
            n = sum(len(json.loads(l)["relations"]) for l in open(p))
            counts[split]["bigbio_relations"] = n
            print(f"{split}: XML positives={counts[split]['positive']}  BigBio relations={n}")

    with open(os.path.join(OUT, "class_counts.json"), "w") as f:
        json.dump(counts, f, indent=2)


if __name__ == "__main__":
    main()
