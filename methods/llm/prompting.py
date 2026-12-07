"""Prompts for the LLM method: label definitions, drug marking and few-shot examples."""
from __future__ import annotations

import random
from typing import Sequence

LABELS = ["mechanism", "effect", "advise", "int", "negative"]
POSITIVE = LABELS[:4]

# Change this whenever the prompt text changes, so logs show which prompt produced a run.
PROMPT_VERSION = "v2"

SYSTEM_PROMPT = """You are an expert in pharmacology who annotates drug-drug interactions (DDIs) in biomedical text, following the DDI Extraction 2013 guidelines.

You will get one sentence in which two drug mentions are marked as <DRUG1>...</DRUG1> and <DRUG2>...</DRUG2>, followed by the full names of the two drugs. A mention can be a drug, a brand name or a drug group (for example "anticoagulants"), and a group can be written in pieces (for example "HIV protease or reverse transcriptase inhibitors" contains "HIV protease inhibitors"). Other drugs in the sentence are not marked; use them only as context.

Decide which relation the sentence states between DRUG1 and DRUG2. Choose exactly one label:

mechanism: a pharmacokinetic interaction. One drug changes the absorption, distribution, metabolism, excretion or blood levels of the other (for example "DRUG1 increases the plasma concentration of DRUG2").
effect: the effect or clinical consequence of the interaction, such as a stronger or weaker pharmacological effect, a risk or a toxicity (for example "DRUG1 may enhance the sedative effect of DRUG2").
advise: a recommendation or advice about using the two drugs together (for example "DRUG1 should not be given with DRUG2", "use caution", "adjust the dose").
int: the sentence says the two drugs interact but gives no further information (for example "interactions between DRUG1 and DRUG2 have been reported").
negative: the sentence does not state an interaction between DRUG1 and DRUG2. This includes drugs that are only mentioned together, interactions that are negated ("DRUG1 does not affect DRUG2"), and interactions that involve only other drugs.

Answer with a JSON object and nothing else, in exactly this form:
{"label": "<one of: mechanism, effect, advise, int, negative>"}"""

# A compact instruction for fine-tuning, where the model learns the labels from the
# training data. About a quarter of the full prompt's length, so training is faster.
SHORT_SYSTEM_PROMPT = ("Classify the drug-drug interaction that the sentence states between the drugs marked "
                       "<DRUG1> and <DRUG2>. Labels: mechanism, effect, advise, int, negative. "
                       'Answer with JSON only: {"label": "<label>"}')

USER_TEMPLATE = ("Sentence: {sentence}\nDRUG1: {drug1}\nDRUG2: {drug2}\n"
                 "Which relation does the sentence state between DRUG1 and DRUG2?")


def mark_pair(sentence: str, e1: tuple[int, int], e2: tuple[int, int]) -> str:
    """Wrap the two drug spans (start, end-exclusive) in <DRUG1>/<DRUG2> tags."""
    (s1, t1), (s2, t2) = e1, e2
    n = len(sentence)
    for s, t in (e1, e2):
        if not (0 <= s < t <= n):
            raise ValueError(f"span {s}-{t} is outside the sentence (length {n})")
    if s1 < t2 and s2 < t1:
        raise ValueError(f"the two drug spans overlap: {s1}-{t1} and {s2}-{t2}")
    inserts = sorted([(s1, "<DRUG1>"), (t1, "</DRUG1>"), (s2, "<DRUG2>"), (t2, "</DRUG2>")],
                     key=lambda x: (x[0], x[1].startswith("<DRUG")), reverse=True)
    out = sentence
    for pos, tag in inserts:
        out = out[:pos] + tag + out[pos:]
    return out


def answer_json(label: str) -> str:
    """Return the expected answer for label as a JSON string, e.g. {"label": "effect"}."""
    return '{"label": "%s"}' % label


def user_message(pair: dict) -> str:
    """The question for one pair: the marked sentence and the two drug names."""
    return USER_TEMPLATE.format(sentence=pair["marked"], drug1=pair.get("e1_text") or "(see tags)",
                                drug2=pair.get("e2_text") or "(see tags)")


def build_messages(pair: dict, examples: Sequence[dict] = ()) -> list[dict]:
    """Chat messages: system instructions, optional few-shot turns, then the pair to label.

    `pair` and each example are dicts with 'marked', 'e1_text' and 'e2_text';
    examples also have 'label'.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": answer_json(ex["label"])})
    messages.append({"role": "user", "content": user_message(pair)})
    return messages


def select_few_shot(train_pairs: Sequence[dict], per_label: int = 1, seed: int = 13,
                    max_chars: int = 220) -> list[dict]:
    """Pick a fixed set of training examples: `per_label` for each of the five labels.

    Short sentences are preferred to keep prompts cheap. The same seed always gives
    the same examples, and the final order is shuffled so labels don't appear in a
    predictable sequence.
    """
    rng = random.Random(seed)
    chosen = []
    for label in LABELS:
        pool = sorted((p for p in train_pairs if p["label"] == label and len(p["sentence"]) <= max_chars),
                      key=lambda p: p["instance_id"])
        if len(pool) < per_label:
            pool = sorted((p for p in train_pairs if p["label"] == label), key=lambda p: p["instance_id"])
        if len(pool) < per_label:
            raise ValueError(f"only {len(pool)} training examples with label '{label}'")
        chosen.extend(rng.sample(pool, per_label))
    rng.shuffle(chosen)
    return chosen
