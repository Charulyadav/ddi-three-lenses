"""Check the LLM's raw answer with Pydantic and turn it into a label."""
from __future__ import annotations

import json
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, ValidationError


class DDIAnswer(BaseModel):
    """The only answer we accept: a JSON object with one allowed label."""
    model_config = ConfigDict(extra="ignore")
    label: Literal["mechanism", "effect", "advise", "int", "negative"]


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _first_json_object(text: str) -> Optional[dict]:
    """Return the first JSON object found in the text, or None."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def parse_answer(raw: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Return (label, None) for a valid answer, or (None, reason) for an invalid one.

    Accepted: a JSON object with a "label" key holding one of the five labels.
    Code fences and text around the object are tolerated, and the label is
    compared without regard to case or surrounding spaces. Anything else
    (no JSON, a missing label, an unknown label such as "pharmacokinetic")
    is invalid.
    """
    if raw is None or not str(raw).strip():
        return None, "empty answer"
    text = _FENCE.sub("", str(raw).strip())
    obj = _first_json_object(text)
    if obj is None:
        return None, "no JSON object found"
    if isinstance(obj.get("label"), str):
        obj = {**obj, "label": obj["label"].strip().lower()}
    try:
        return DDIAnswer.model_validate(obj).label, None
    except ValidationError:
        return None, f"label not allowed: {obj.get('label')!r}"
