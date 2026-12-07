"""Memorization analysis helpers (no torch dependency).

1. Drug coverage buckets: for each test pair, how many of its two target drugs appear
   (by lowercased name) in the training data the model actually saw, and whether the
   exact pair is a training interaction.
2. Name-swap test set: the two target drugs are renamed to other training drugs of the
   same entity type. Every mention of a target name in the sentence is renamed (not only
   the marked span), so the original name cannot leak through a second mention. Labels
   stay the same, so a model that reads the context, not the names, should keep its
   prediction.
"""
import random
import re
from collections import Counter, defaultdict

TARGETS = ("e1", "e2")


def is_simple(entity):
    """True if the entity is one continuous span (a single offset pair)."""
    return len(entity["offsets"]) == 1


def target_names(insts):
    """Lowercased names of all target drugs in the instances."""
    return {x[k]["text"].lower() for x in insts for k in TARGETS}


def interaction_pairs(insts):
    """Unordered lowercased name pairs of the positive (interaction) instances."""
    return {frozenset((x["e1"]["text"].lower(), x["e2"]["text"].lower()))
            for x in insts if x["label"] != "negative"}


def train_pair_labels(insts):
    """{unordered lowercased name pair: most frequent positive label in the instances}
    (ties broken alphabetically, so the result does not depend on file order)."""
    counts = defaultdict(Counter)
    for x in insts:
        if x["label"] != "negative":
            counts[frozenset((x["e1"]["text"].lower(), x["e2"]["text"].lower()))][x["label"]] += 1
    return {k: min(c, key=lambda lab: (-c[lab], lab)) for k, c in counts.items()}


def coverage(test, seen_names, seen_pairs):
    """{instance_id: {"n_seen": 0|1|2, "pair_seen": bool}}."""
    out = {}
    for x in test:
        a, b = x["e1"]["text"].lower(), x["e2"]["text"].lower()
        out[x["instance_id"]] = {"n_seen": int(a in seen_names) + int(b in seen_names),
                                 "pair_seen": frozenset((a, b)) in seen_pairs}
    return out


BUCKETS = [  # (name, test on a coverage record); the order is the reporting order
    ("all", lambda c: True),
    ("both drugs seen", lambda c: c["n_seen"] == 2),
    ("one drug seen", lambda c: c["n_seen"] == 1),
    ("neither drug seen", lambda c: c["n_seen"] == 0),
    ("exact pair is a train interaction", lambda c: c["pair_seen"]),
    ("both seen, pair not a train interaction", lambda c: c["n_seen"] == 2 and not c["pair_seen"]),
]


def coverage_buckets(ids, cov):
    """{bucket name: [instance ids in it]}, ids kept in the given order. The three
    "seen" buckets partition the test set; the last two split "both drugs seen"."""
    return {name: [i for i in ids if test(cov[i])] for name, test in BUCKETS}


def name_vocab(insts):
    """{entity type: {lowercased name: most frequent surface form}} over the target drugs."""
    forms = defaultdict(Counter)
    for x in insts:
        for k in TARGETS:
            e = x[k]
            if is_simple(e):
                forms[e["type"]][" ".join(e["text"].split())] += 1
    vocab = {}
    for typ, counter in forms.items():
        by_lower = {}
        for text, _ in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])):
            by_lower.setdefault(text.lower(), text)
        vocab[typ] = by_lower
    return vocab


def _pick(vocab, typ, banned, originals, rng):
    """Random name of the given type that is not banned and does not contain an original
    target name (e.g. warfarin must not become "S- warfarin")."""
    def ok(n):
        """True if the name is not banned and contains none of the original target names."""
        return n not in banned and not any(o in n for o in originals)
    pool = sorted(n for n in vocab.get(typ, {}) if ok(n))
    if not pool:  # rare type with no usable names: fall back to any type
        pool = sorted(n for v in vocab.values() for n in v if ok(n))
    name = rng.choice(pool)
    for v in (vocab.get(typ, {}), *vocab.values()):
        if name in v:
            return v[name]
    return name


def swap_instance(inst, vocab, rng):
    """Copy of inst with both target drugs renamed, or None if it cannot be swapped cleanly
    (discontinuous or overlapping targets, or a target that is not a whole-word match)."""
    e1, e2 = inst["e1"], inst["e2"]
    if not (is_simple(e1) and is_simple(e2)):
        return None
    (s1, t1), (s2, t2) = e1["offsets"][0], e2["offsets"][0]
    if s1 < t2 and s2 < t1:
        return None
    sent = inst["sentence"]
    low = sent.lower()
    old1, old2 = e1["text"].lower(), e2["text"].lower()
    banned = {old1, old2} | {n for v in vocab.values() for n in v if n in low}
    originals = (old1, old2)
    new1 = _pick(vocab, e1["type"], banned, originals, rng)
    new2 = new1 if old2 == old1 else _pick(vocab, e2["type"], banned | {new1.lower()}, originals, rng)
    repl = {old1: new1, old2: new2}

    names = sorted(repl, key=len, reverse=True)
    pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(n) for n in names) + r")(?!\w)", re.IGNORECASE)
    out, pos, new_start = [], 0, {}
    for m in pattern.finditer(sent):
        out.append(sent[pos:m.start()])
        new_start[(m.start(), m.end())] = sum(len(p) for p in out)
        out.append(repl[m.group(0).lower()])
        pos = m.end()
    out.append(sent[pos:])
    if (s1, t1) not in new_start or (s2, t2) not in new_start:
        return None
    new_sent = "".join(out)

    new = dict(inst)
    new["sentence"] = new_sent
    for k, (s, t), name in (("e1", (s1, t1), new1), ("e2", (s2, t2), new2)):
        ns = new_start[(s, t)]
        new[k] = {**inst[k], "text": name, "offsets": [[ns, ns + len(name)]]}
    new["swap"] = {"e1": [e1["text"], new1], "e2": [e2["text"], new2], "n_mentions_renamed": len(new_start)}
    new["swapped"] = True
    return new


def make_swap_set(test, train, seed=13):
    """Name-swapped copy of the test set. Pairs that cannot be swapped are kept unchanged
    with swapped=False, so the file has every test instance (and the eval script accepts it)."""
    vocab = name_vocab(train)
    out = []
    for x in test:
        rng = random.Random(f"{seed}:{x['instance_id']}")
        new = swap_instance(x, vocab, rng)
        out.append(new if new is not None else {**x, "swapped": False})
    return out
