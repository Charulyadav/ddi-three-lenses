"""Data loading and input building for the fine-tuned transformer arm.

Reads the shared instance files (one JSON object per drug pair) and builds
the two input versions used in the experiments:
  - markers:     original sentence with [E1] drug [/E1] ... [E2] drug [/E2]
  - placeholder: the shared sentence_placeholder field (DRUG1 / DRUG2 / DRUG0)

This file has no torch dependency so it can be tested anywhere.
"""
import glob
import json
import random
from collections import defaultdict

LABELS = ["negative", "mechanism", "effect", "advise", "int"]
POSITIVE = ["mechanism", "effect", "advise", "int"]
L2I = {label: i for i, label in enumerate(LABELS)}

MARKERS = ["[E1]", "[/E1]", "[E2]", "[/E2]"]
PLACEHOLDERS = ["DRUG1", "DRUG2", "DRUG0"]


def read_jsonl(path):
    """Read a JSON Lines file into a list of dicts, skipping blank lines."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_file(pattern):
    """Return the single file matching a glob pattern, or stop with a clear message."""
    matches = sorted(glob.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(
            f"Expected exactly one file for '{pattern}', found {matches}. "
            "Pass the path explicitly with --train / --test."
        )
    return matches[0]


def span(entity):
    """Overall character span of an entity. Discontinuous mentions use first start to last end."""
    offsets = entity["offsets"]
    return min(s for s, _ in offsets), max(e for _, e in offsets)


def insert_markers(sentence, e1, e2):
    """Wrap the two target drugs in entity markers using sentence-level character offsets."""
    (s1, t1), (s2, t2) = span(e1), span(e2)
    opens, closes = defaultdict(list), defaultdict(list)
    opens[s1].append("[E1]")
    closes[t1].append("[/E1]")
    opens[s2].append("[E2]")
    closes[t2].append("[/E2]")
    out = []
    for i in range(len(sentence) + 1):
        for m in closes.get(i, []):
            out.append(f" {m} ")
        for m in opens.get(i, []):
            out.append(f" {m} ")
        if i < len(sentence):
            out.append(sentence[i])
    return " ".join("".join(out).split())


def build_text(inst, mode):
    """Model input text of an instance: the sentence with entity markers, or the placeholder sentence."""
    if mode == "markers":
        return insert_markers(inst["sentence"], inst["e1"], inst["e2"])
    if mode == "placeholder":
        return inst["sentence_placeholder"]
    raise ValueError(f"Unknown input mode: {mode}")


def load_id_file(path):
    """Read a set of IDs (document or instance IDs) from .txt, .json or .jsonl."""
    if path.endswith(".txt"):
        with open(path, encoding="utf-8") as f:
            return {line.strip() for line in f if line.strip()}
    if path.endswith(".jsonl"):
        ids = set()
        for row in read_jsonl(path):
            ids.add(row.get("document_id") or row.get("instance_id"))
        return ids
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        for key in ("val", "validation", "document_ids", "ids"):
            if key in obj:
                return set(obj[key])
        raise SystemExit(f"Could not find a list of IDs in {path} (keys: {list(obj)})")
    return set(obj)


def select(insts, ids):
    """Instances whose document_id or instance_id is in ids."""
    return [x for x in insts if x["document_id"] in ids or x["instance_id"] in ids]


def sample_documents(insts, frac, seed=13):
    """Sample a fraction of documents per source (DrugBank / MedLine). Fixed seed so
    every training seed and every model sees the same documents."""
    docs_by_source = defaultdict(set)
    for x in insts:
        docs_by_source[x["source"]].add(x["document_id"])
    rng = random.Random(seed)
    chosen = set()
    for source in sorted(docs_by_source):
        docs = sorted(docs_by_source[source])
        k = max(1, round(len(docs) * frac))
        chosen.update(rng.sample(docs, k))
    return chosen


def split_train_val(train, val_file=None, val_frac=0.1):
    """Use the shared validation split if given, otherwise a document-level fallback."""
    if val_file:
        val_ids = load_id_file(val_file)
        note = f"shared split from {val_file}"
    else:
        val_ids = sample_documents(train, val_frac, seed=13)
        note = "FALLBACK split (10% of documents per source, seed 13); use the shared split for real runs"
    val = select(train, val_ids)
    val_set = {x["instance_id"] for x in val}
    train_part = [x for x in train if x["instance_id"] not in val_set]
    if not val:
        raise SystemExit("Validation split is empty: check the ID file format.")
    return train_part, val, note


def lc_file(pct, seed, split_dir="data/splits"):
    """Path of Pavani's shared learning-curve subset (instance IDs, stratified by label)."""
    return f"{split_dir}/lc_{pct}_seed{seed}.txt"


def apply_lc_subset(train_part, lc_ids):
    """Keep the training pairs listed in a learning-curve file.

    The shared files are drawn from the full training set, so some of their pairs
    belong to validation documents. Those are not in train_part and are dropped.
    Returns (kept instances, number of listed IDs dropped).
    """
    kept = [x for x in train_part if x["instance_id"] in lc_ids]
    return kept, len(lc_ids) - len(kept)


def length_grouped_batches(lengths, batch_size, seed, mega=50):
    """Batches of indices with similar lengths, so less padding is computed.

    Shuffle all indices, cut them into chunks of mega * batch_size, sort each chunk
    by length and split it into batches, then shuffle the batch order. Batches stay
    random across epochs (pass a different seed each epoch) but each one is short-padded.
    """
    rng = random.Random(seed)
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    size = mega * batch_size
    batches = []
    for start in range(0, len(idx), size):
        chunk = sorted(idx[start:start + size], key=lambda i: lengths[i], reverse=True)
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


class LengthGroupedSampler:
    """Batch sampler for DataLoader(batch_sampler=...). New grouping every epoch."""

    def __init__(self, lengths, batch_size, seed):
        self.lengths, self.batch_size, self.seed, self.epoch = lengths, batch_size, seed, 0

    def __len__(self):
        return -(-len(self.lengths) // self.batch_size)

    def __iter__(self):
        batches = length_grouped_batches(self.lengths, self.batch_size, self.seed * 1000 + self.epoch)
        self.epoch += 1
        return iter(batches)


def class_weights(labels, scheme="balanced"):
    """Per-class loss weights in LABELS order.

    balanced: n / (k * count), as in scikit-learn
    sqrt:     square root of the balanced weights (milder up-weighting of rare classes)
    none:     all ones
    """
    counts = [max(1, sum(1 for y in labels if y == i)) for i in range(len(LABELS))]
    if scheme == "none":
        return [1.0] * len(LABELS)
    balanced = [len(labels) / (len(LABELS) * c) for c in counts]
    if scheme == "balanced":
        return balanced
    if scheme == "sqrt":
        return [w ** 0.5 for w in balanced]
    raise ValueError(f"Unknown class weight scheme: {scheme}")


def make_run_id(short, mode, seed, lc_pct=100, lc_seed=1, class_weight="balanced", tag=None):
    """Run ID used for prediction and log file names:
    [tag_]<model>_<input>[_lc<pct>s<lcseed>][_cw-<scheme>]_seed<N>"""
    parts = ([tag] if tag else []) + [short, mode]
    if lc_pct < 100:
        parts.append(f"lc{lc_pct}s{lc_seed}")
    if class_weight != "balanced":
        parts.append(f"cw-{class_weight}")
    return "_".join(parts) + f"_seed{seed}"


def matched_step_epochs(lc_pct, full_epochs=5):
    """Epoch budget that gives a learning-curve subset the same number of optimizer steps as
    a full-data run with full_epochs epochs (10% -> 50, 25% -> 20, 50% -> 10, 100% -> 5).
    Early stopping on validation F1 still applies."""
    return max(full_epochs, round(full_epochs * 100 / lc_pct))
