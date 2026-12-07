"""Ways to ask a language model for an answer.

Every backend has generate(messages) -> raw text. Messages use the chat format
[{"role": "system" | "user" | "assistant", "content": "..."}].

  dummy   offline keyword rules, for testing the pipeline only (never a result)
  gemini  Google Gemini API, key in GEMINI_API_KEY (or GOOGLE_API_KEY)
  openai  OpenAI API, or any OpenAI-compatible server via --api-base; key in OPENAI_API_KEY
  hf      a local Hugging Face instruct model (needs transformers and torch; a GPU helps)

API calls use temperature 0 and retry on rate limits and server errors.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
import zlib

RETRY_CODES = {429, 500, 502, 503, 504}


class BackendError(RuntimeError):
    """Raised when the model can't be reached after retries, or the request is wrong."""


def _post_json(url: str, payload: dict, headers: dict, retries: int = 6, timeout: int = 120) -> dict:
    """POST payload as JSON to url and return the parsed JSON response.

    Retries rate-limit, server and network errors with exponential backoff; raises BackendError otherwise.
    """
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            if e.code in RETRY_CODES and attempt < retries:
                wait = min(60, 2 ** attempt)
                print(f"  HTTP {e.code}, retrying in {wait}s ...", flush=True)
                time.sleep(wait)
                continue
            raise BackendError(f"HTTP {e.code}: {body}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries:
                wait = min(60, 2 ** attempt)
                print(f"  network problem ({e}), retrying in {wait}s ...", flush=True)
                time.sleep(wait)
                continue
            raise BackendError(f"network problem: {e}") from None
    raise BackendError("gave up after retries")


class DummyBackend:
    """Keyword rules. Only for checking that the pipeline and file formats work."""
    name = "dummy"

    def __init__(self, model: str | None = None, **_):
        self.model = model or "keyword-rules"

    def generate(self, messages: list[dict]) -> str:
        """Return a JSON label chosen by keyword rules on the last message (sometimes a deliberately invalid answer)."""
        text = messages[-1]["content"]
        if zlib.crc32(text.encode()) % 40 == 0:
            return "I think this is a mechanism interaction."   # sometimes invalid, to test that path
        low = text.lower()
        if re.search(r"\b(not|no)\b", low):
            label = "negative"
        elif re.search(r"should|avoid|caution|recommend|contraindicated|monitor", low):
            label = "advise"
        elif re.search(r"level|concentration|clearance|metabolism|absorption|plasma|half-life|auc", low):
            label = "mechanism"
        elif re.search(r"effect|risk|toxicity|enhance|potentiate|increase|decrease", low):
            label = "effect"
        elif re.search(r"interact", low):
            label = "int"
        else:
            label = "negative"
        return json.dumps({"label": label})


class GeminiBackend:
    """Google Gemini API backend; the key comes from GEMINI_API_KEY or GOOGLE_API_KEY."""
    name = "gemini"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str, max_output_tokens: int = 512, temperature: float = 0.0, **_):
        if not model:
            raise BackendError("--model is required for gemini (use a model name from Google AI Studio)")
        self.key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.key:
            raise BackendError("Set your key first: export GEMINI_API_KEY=...")
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature

    def generate(self, messages: list[dict]) -> str:
        """Send the chat to Gemini and return the text of the first candidate ('' if none)."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages if m["role"] != "system"]
        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
                "responseMimeType": "application/json",
            },
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        resp = _post_json(self.URL.format(model=self.model), payload, {"x-goog-api-key": self.key})
        candidates = resp.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts)


class OpenAIBackend:
    """OpenAI chat-completions backend (or any OpenAI-compatible server); key from OPENAI_API_KEY."""
    name = "openai"

    def __init__(self, model: str, api_base: str | None = None, temperature: float = 0.0, **_):
        if not model:
            raise BackendError("--model is required for openai")
        self.key = os.environ.get("OPENAI_API_KEY", "")
        self.base = (api_base or os.environ.get("OPENAI_API_BASE") or "https://api.openai.com/v1").rstrip("/")
        if not self.key and "api.openai.com" in self.base:
            raise BackendError("Set your key first: export OPENAI_API_KEY=...")
        self.model = model
        self.temperature = temperature

    def generate(self, messages: list[dict]) -> str:
        """Send the chat to the chat-completions endpoint and return the first choice's content ('' if none)."""
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "response_format": {"type": "json_object"}}
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        resp = _post_json(f"{self.base}/chat/completions", payload, headers)
        choices = resp.get("choices") or []
        if not choices:
            return ""
        return (choices[0].get("message") or {}).get("content") or ""


class HFBackend:
    """A local instruct model with greedy decoding."""
    name = "hf"

    def __init__(self, model: str, max_new_tokens: int = 32, **_):
        if not model:
            raise BackendError("--model is required for hf (a Hugging Face model id)")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise BackendError("The hf backend needs: pip install transformers torch") from e
        self.torch = torch
        self.model = model
        self.max_new_tokens = max_new_tokens
        if torch.cuda.is_available():
            self.device, dtype = "cuda", torch.bfloat16
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.device, dtype = "mps", torch.float16
        else:
            self.device, dtype = "cpu", torch.float32
        self.tok = AutoTokenizer.from_pretrained(model)
        try:
            self.lm = AutoModelForCausalLM.from_pretrained(model, dtype=dtype)
        except TypeError:
            self.lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype)
        self.lm.to(self.device).eval()

    def _ids(self, messages):
        """Apply the tokenizer's chat template to messages and return the input ID tensor."""
        out = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        if hasattr(out, "keys"):
            out = out["input_ids"]
        return out

    def generate(self, messages: list[dict]) -> str:
        """Generate an answer greedily with the local model and return only the new text."""
        try:
            ids = self._ids(messages)
        except Exception:
            # Some chat templates have no system role: put the instructions in the first user turn.
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            rest = [dict(m) for m in messages if m["role"] != "system"]
            rest[0]["content"] = system + "\n\n" + rest[0]["content"]
            ids = self._ids(rest)
        ids = ids.to(self.device)
        with self.torch.no_grad():
            out = self.lm.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                   pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


BACKENDS = {"dummy": DummyBackend, "gemini": GeminiBackend, "openai": OpenAIBackend, "hf": HFBackend}


def make_backend(name: str, model: str | None = None, **kwargs):
    """Create the backend called name with the given model and options; raise BackendError if unknown."""
    if name not in BACKENDS:
        raise BackendError(f"unknown backend '{name}', choose from {sorted(BACKENDS)}")
    return BACKENDS[name](model=model, **kwargs)
