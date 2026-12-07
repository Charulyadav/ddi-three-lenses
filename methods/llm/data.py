"""Read the shared instance files and turn each record into a pair for prompting.

A pair is a dict with: instance_id, label, sentence, e1 (start, end), e2 (start, end),
e1_text, e2_text and marked (the sentence with <DRUG1>/<DRUG2> tags).

The record layout is detected from common field names. If a file uses a layout
this module doesn't know, load_pairs() stops with a message that lists the
record's fields, so the adapter can be extended in one place (_spans()).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from prompting import LABELS, mark_pair

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data" / "processed"

ID_KEYS = ["instance_id", "id", "pair_id"]
LABEL_KEYS = ["label", "gold", "relation", "ddi_type", "type"]
TEXT_KEYS = ["sentence", "text", "sentence_text", "original_text", "text_original", "sent"]
PAIR_KEYS = [("e1", "e2"), ("drug1", "drug2"), ("entity1", "entity2"), ("arg1", "arg2"), ("head", "tail")]
ALIASES = {"advice": "advise", "none": "negative", "false": "negative", "no_relation": "negative"}


class DataFormatError(ValueError):
    """Raised when an instance file has a layout or label this module does not understand."""
    pass


def _first(rec: dict, keys) -> Optional[str]:
    """Return the first key in keys that rec has with a non-empty value, or None."""
    for k in keys:
        if k in rec and rec[k] not in (None, ""):
            return k
    return None


def _parse_frags(value: Any) -> Optional[list[tuple[int, int]]]:
    """Accept [s, e], [[s, e], ...], "s-e" or "s-e;s2-e2". Returns a list of (start, end) pieces."""
    if value is None:
        return None
    if isinstance(value, str):
        pieces = [tuple(int(n) for n in re.findall(r"\d+", part)) for part in value.split(";")]
        frags = [p[:2] for p in pieces if len(p) >= 2]
        return frags or None
    if isinstance(value, (list, tuple)) and value:
        if isinstance(value[0], (list, tuple)):
            return [(int(v[0]), int(v[1])) for v in value if len(v) >= 2] or None
        if len(value) >= 2:
            return [(int(value[0]), int(value[1]))]
    return None


def _entity_from_dict(d: dict) -> tuple[Optional[str], Optional[list[tuple[int, int]]]]:
    """Get (text, offset pieces) of a drug stored as a nested dict; either may be None."""
    text = next((d[k] for k in ("text", "name", "mention", "surface") if isinstance(d.get(k), str)), None)
    frags = None
    for s_key, e_key in (("start", "end"), ("char_start", "char_end"), ("begin", "end")):
        if s_key in d and e_key in d:
            frags = [(int(d[s_key]), int(d[e_key]))]
            break
    if frags is None:
        for k in ("offsets", "span", "char_offsets", "charOffset", "offset"):
            if k in d:
                frags = _parse_frags(d[k])
                break
    return text, frags


def _entity_flat(rec: dict, prefix: str) -> tuple[Optional[str], Optional[list[tuple[int, int]]]]:
    """Get (text, offset pieces) of a drug stored as flat fields with the given prefix (e.g. e1_start)."""
    text = next((rec[f"{prefix}{s}"] for s in ("_text", "_name", "_mention", "")
                 if isinstance(rec.get(f"{prefix}{s}"), str)), None)
    frags = None
    for s_suf, e_suf in (("_start", "_end"), ("_char_start", "_char_end"), ("_begin", "_end")):
        if f"{prefix}{s_suf}" in rec and f"{prefix}{e_suf}" in rec:
            frags = [(int(rec[f"{prefix}{s_suf}"]), int(rec[f"{prefix}{e_suf}"]))]
            break
    if frags is None:
        for suf in ("_offsets", "_span", "_char_offsets"):
            if f"{prefix}{suf}" in rec:
                frags = _parse_frags(rec[f"{prefix}{suf}"])
                break
    return text, frags


def _resolve(sentence: str, text: Optional[str], frags: Optional[list[tuple[int, int]]],
             search_from: int = 0) -> Optional[list[tuple[int, int]]]:
    """Return the entity's pieces as end-exclusive (start, end) spans inside the sentence.

    Offsets win when they fit the sentence. When the entity text is known, it is
    used to detect inclusive ends (DDI XML style). A drug written in two pieces
    ("HIV protease or reverse transcriptase inhibitors" -> "HIV protease" +
    "inhibitors") keeps both pieces. Without usable offsets, the text is searched.
    """
    n = len(sentence)
    if frags:
        def joined(fs):
            """Return the sentence text covered by the pieces fs, joined with spaces."""
            return " ".join(sentence[s:e] for s, e in fs)
        exclusive = [(s, e) for s, e in frags]
        inclusive = [(s, e + 1) for s, e in frags]
        fits = lambda fs: all(0 <= s < e <= n for s, e in fs)
        if text is not None:
            for fs in (exclusive, inclusive):
                if fits(fs) and joined(fs) == text:
                    return fs
        if fits(exclusive) and (text is None or not sentence.count(text)):
            return exclusive          # trust the offsets
    if text:
        i = sentence.find(text, search_from)
        if i < 0:
            i = sentence.find(text)
        if i >= 0:
            return [(i, i + len(text))]
    return None


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """True if the half-open spans a and b overlap."""
    return a[0] < b[1] and b[0] < a[1]


def _choose_spans(f1: list[tuple[int, int]], f2: list[tuple[int, int]]) -> Optional[tuple[tuple[int, int], tuple[int, int]]]:
    """Pick one span per drug to tag, so that the two tags don't overlap.

    First choice: each drug from its first to its last piece. If those overlap
    (two drugs that share words, e.g. "ganglionic or peripheral adrenergic
    blocking drugs"), try the first or last piece of a drug instead.
    """
    def options(fs):
        """Candidate spans for one drug: its full cover, then its first and last pieces."""
        cover = (min(s for s, _ in fs), max(e for _, e in fs))
        out = [cover]
        for piece in (fs[0], fs[-1]):
            if piece not in out:
                out.append(piece)
        return out
    o1, o2 = options(f1), options(f2)
    for total in range(len(o1) + len(o2) - 1):
        for i in range(len(o1)):
            j = total - i
            if 0 <= j < len(o2) and not _overlap(o1[i], o2[j]):
                return o1[i], o2[j]
    return None


def _from_markers(rec: dict) -> Optional[tuple[str, tuple[int, int], tuple[int, int], str, str]]:
    """Fallback: a text field that already holds [E1]..[/E1] [E2]..[/E2] or <e1>..</e1> markers."""
    for value in rec.values():
        if not isinstance(value, str):
            continue
        for o1, c1, o2, c2 in (("[E1]", "[/E1]", "[E2]", "[/E2]"), ("<e1>", "</e1>", "<e2>", "</e2>")):
            if all(t in value for t in (o1, c1, o2, c2)):
                clean, spans, pos = "", {}, {}
                tokens = re.split("(" + "|".join(re.escape(t) for t in (o1, c1, o2, c2)) + ")", value)
                for tok in tokens:
                    if tok in (o1, o2):
                        pos[tok] = len(clean)
                    elif tok == c1:
                        spans["e1"] = (pos[o1], len(clean))
                    elif tok == c2:
                        spans["e2"] = (pos[o2], len(clean))
                    else:
                        clean += tok
                e1, e2 = spans["e1"], spans["e2"]
                return clean, e1, e2, clean[e1[0]:e1[1]], clean[e2[0]:e2[1]]
    return None


def _spans(rec: dict) -> tuple[str, tuple[int, int], tuple[int, int], str, str]:
    """Find (sentence, e1 span, e2 span, e1 name, e2 name) in one record.

    Raises DataFormatError when the layout is unknown, and ValueError when the
    layout is known but this pair's drugs can't be tagged.
    """
    text_key = _first(rec, TEXT_KEYS)
    if text_key is not None:
        sentence = rec[text_key]
        for k1, k2 in PAIR_KEYS:
            if isinstance(rec.get(k1), dict) and isinstance(rec.get(k2), dict):
                (t1, f1), (t2, f2) = _entity_from_dict(rec[k1]), _entity_from_dict(rec[k2])
            else:
                (t1, f1), (t2, f2) = _entity_flat(rec, k1), _entity_flat(rec, k2)
            if (t1 or f1) and (t2 or f2):
                r1 = _resolve(sentence, t1, f1)
                r2 = _resolve(sentence, t2, f2, search_from=r1[-1][1] if r1 else 0)
                if not (r1 and r2):
                    raise ValueError(f"drug position not found in the sentence ({t1!r} / {t2!r})")
                chosen = _choose_spans(r1, r2)
                if chosen is None:
                    raise ValueError(f"the two drugs cover the same words ({t1!r} / {t2!r})")
                s1, s2 = chosen
                name1 = t1 or sentence[s1[0]:s1[1]]
                name2 = t2 or sentence[s2[0]:s2[1]]
                return sentence, s1, s2, name1, name2
    found = _from_markers(rec)
    if found:
        return found
    raise DataFormatError(
        "Could not find the sentence and the two drug positions in this record.\n"
        f"Fields found: {sorted(rec.keys())}\n"
        f"First record: {json.dumps(rec, ensure_ascii=False)[:800]}"
    )


def _label(rec: dict) -> str:
    """Return the record's label in lowercase with aliases mapped; raise DataFormatError if missing or unknown."""
    key = _first(rec, LABEL_KEYS)
    if key is None:
        raise DataFormatError(f"No label field. Fields found: {sorted(rec.keys())}")
    label = str(rec[key]).strip().lower()
    label = ALIASES.get(label, label)
    if label not in LABELS:
        raise DataFormatError(f"Unexpected label {rec[key]!r}")
    return label


def to_pair(rec: dict) -> dict:
    """Turn one instance record into a pair dict with the sentence, drug spans, names and marked text."""
    id_key = _first(rec, ID_KEYS)
    if id_key is None:
        raise DataFormatError(f"No instance ID field. Fields found: {sorted(rec.keys())}")
    sentence, e1, e2, t1, t2 = _spans(rec)
    return {
        "instance_id": str(rec[id_key]).strip(),
        "label": _label(rec),
        "document_id": rec.get("document_id"),
        "source": rec.get("source"),
        "sentence": sentence,
        "e1": e1, "e2": e2, "e1_text": t1, "e2_text": t2,
        "marked": mark_pair(sentence, e1, e2),
    }


def read_records(path: Path) -> list[dict]:
    """Read all records from a .jsonl, .json, .csv or .tsv file as a list of dicts."""
    path = Path(path)
    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else data.get("instances", data.get("data", []))
    if path.suffix in (".csv", ".tsv"):
        import pandas as pd
        return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", dtype=str).to_dict("records")
    raise DataFormatError(f"Unsupported file type: {path}")


def load_pairs(path: Path, split: Optional[str] = None) -> tuple[list[dict], list[str]]:
    """Return (pairs, problems).

    A record whose drugs can't be marked is kept, with marked=None and an error,
    so the predictions file still covers every instance.
    """
    records = read_records(path)
    if split and records and "split" in records[0]:
        records = [r for r in records if str(r.get("split")) == split] or records
    if not records:
        raise DataFormatError(f"{path} has no records")
    try:
        _spans(records[0])   # fail early, with the field list, if the layout is unknown
    except DataFormatError:
        raise
    except ValueError:
        pass                 # known layout; this one pair just can't be tagged
    pairs, problems = [], []
    for rec in records:
        try:
            pairs.append(to_pair(rec))
        except (DataFormatError, ValueError) as e:
            id_key = _first(rec, ID_KEYS)
            if id_key is None:
                raise
            msg = str(e).splitlines()[0]
            pairs.append({"instance_id": str(rec[id_key]).strip(), "label": _label(rec),
                          "document_id": rec.get("document_id"), "source": rec.get("source"), "sentence": "",
                          "e1": None, "e2": None, "e1_text": None, "e2_text": None,
                          "marked": None, "error": msg})
            problems.append(f"{rec[id_key]}: {msg}")
    return pairs, problems


def find_instance_file(split: str) -> Path:
    """Find data/processed/*<split>*.jsonl (or .json/.csv), preferring names with 'instances'."""
    if not DATA_DIR.is_dir():
        raise DataFormatError(f"{DATA_DIR} not found. Run from inside the repo or pass the file path.")
    found = sorted(p for p in DATA_DIR.rglob("*") if p.suffix in (".jsonl", ".json", ".csv")
                   and split in p.name.lower() and "placeholder" not in p.name.lower())
    if not found:
        raise DataFormatError(f"No {split} instance file in {DATA_DIR}. Pass it with --{split}-file.")
    found.sort(key=lambda p: ("instances" not in p.name, len(p.name)))
    return found[0]
