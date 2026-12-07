"""Torch-free helpers for LoRA fine-tuning (owner: Tejas).

Everything here works without torch or transformers, so it is unit-tested on
any machine. finetune.py uses these pieces together with the GPU code.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, Optional, Sequence

from prompting import SHORT_SYSTEM_PROMPT, SYSTEM_PROMPT, answer_json, build_messages

IGNORE_INDEX = -100   # label value the loss ignores (the prompt part of each example)


def read_id_file(path: str | Path) -> set[str]:
    """One ID per line (document IDs like DDI-DrugBank.d107, or instance IDs)."""
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def split_train_val(pairs: Sequence[dict], val_doc_ids: set[str]) -> tuple[list[dict], list[dict]]:
    """Document-level split: a pair goes to validation when its document is listed."""
    val = [p for p in pairs if p.get("document_id") in val_doc_ids]
    train = [p for p in pairs if p.get("document_id") not in val_doc_ids]
    if not val:
        raise ValueError("The validation split is empty: are these document IDs from the training file?")
    return train, val


def restrict(pairs: Sequence[dict], instance_ids: Optional[set[str]]) -> list[dict]:
    """Keep only the listed instances (learning-curve subsets). None keeps everything."""
    if instance_ids is None:
        return list(pairs)
    return [p for p in pairs if p["instance_id"] in instance_ids]


def epoch_sample(pairs: Sequence[dict], neg_ratio: float, seed: int) -> list[dict]:
    """All interaction pairs plus `neg_ratio` negatives per interaction, freshly drawn and shuffled.

    neg_ratio <= 0 keeps every negative. Drawing new negatives each epoch (different
    seed) lets the model see more of them over training without the 6:1 imbalance.
    """
    usable = [p for p in pairs if p.get("marked")]
    pos = [p for p in usable if p["label"] != "negative"]
    neg = [p for p in usable if p["label"] == "negative"]
    rng = random.Random(seed)
    if neg_ratio > 0:
        k = min(len(neg), int(round(neg_ratio * len(pos))))
        neg = rng.sample(neg, k)
    out = pos + neg
    rng.shuffle(out)
    return out


def system_prompt(style: str) -> str:
    """Return the full or short system prompt; raise ValueError for any other style."""
    if style == "full":
        return SYSTEM_PROMPT
    if style == "short":
        return SHORT_SYSTEM_PROMPT
    raise ValueError(f"unknown prompt style {style!r} (use 'full' or 'short')")


def messages_for(pair: dict, style: str = "full", examples: Sequence[dict] = ()) -> list[dict]:
    """Chat messages for one pair, using the chosen system prompt."""
    msgs = build_messages(pair, examples)
    msgs[0] = {"role": "system", "content": system_prompt(style)}
    return msgs


def chat_text(tokenizer, messages: list[dict]) -> str:
    """The model-specific prompt text, ending where the assistant's answer starts.

    Some chat templates have no system role; then the instructions are put at the
    start of the first user turn instead.
    """
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        rest = [dict(m) for m in messages if m["role"] != "system"]
        if system and rest:
            rest[0]["content"] = system + "\n\n" + rest[0]["content"]
        return tokenizer.apply_chat_template(rest, tokenize=False, add_generation_prompt=True)


def encode_example(prompt_ids: Sequence[int], answer_ids: Sequence[int], max_len: int
                   ) -> Optional[tuple[list[int], list[int]]]:
    """Input IDs and labels for one training example; the loss only covers the answer.

    Returns None when prompt + answer don't fit in max_len (the example is skipped
    rather than cut, because cutting could remove a drug or the answer).
    """
    if len(prompt_ids) + len(answer_ids) > max_len:
        return None
    input_ids = list(prompt_ids) + list(answer_ids)
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(answer_ids)
    return input_ids, labels


def answer_text(label: str) -> str:
    """The target answer for training: the JSON string for label."""
    return answer_json(label)


def length_sorted_batches(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Index batches with similar lengths together (less padding when generating)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def pad_right(seqs: Iterable[Sequence[int]], pad_value: int) -> list[list[int]]:
    """Pad every sequence on the right with pad_value to the length of the longest one."""
    seqs = [list(s) for s in seqs]
    n = max(len(s) for s in seqs)
    return [s + [pad_value] * (n - len(s)) for s in seqs]
