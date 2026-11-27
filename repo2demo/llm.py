"""Thin, dependency-light LLM clients: Anthropic Claude and Ollama (local, open source).

Both are called over plain HTTP with ``requests`` so the tool works without
vendor SDKs. Responses are cached on disk keyed by a hash of the request so
re-running on the same repo is cheap and deterministic.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import requests

log = logging.getLogger(__name__)

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b"


class LLMError(RuntimeError):
    pass


@dataclass
class LLM:
    provider: str  # "anthropic" | "ollama"
    model: str
    cache_dir: Path | None = None
    max_tokens: int = 8000
    temperature: float = 0.3
    timeout: int = 300
    api_key: str | None = None

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    # ------------------------------------------------------------------
    def complete(self, system: str, prompt: str, max_tokens: int | None = None) -> str:
        max_tokens = max_tokens or self.max_tokens
        key = hashlib.sha256(json.dumps([self.label, system, prompt, max_tokens]).encode()).hexdigest()
        cache_file = self.cache_dir / f"{key}.txt" if self.cache_dir else None
        if cache_file and cache_file.exists():
            return cache_file.read_text(encoding="utf-8")
        if self.provider == "anthropic":
            text = self._anthropic(system, prompt, max_tokens)
        elif self.provider == "ollama":
            text = self._ollama(system, prompt, max_tokens)
        else:
            raise LLMError(f"unknown provider {self.provider}")
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(text, encoding="utf-8")
        return text

    def complete_json(self, system: str, prompt: str, max_tokens: int | None = None) -> dict:
        sys = system + "\n\nRespond with a single valid JSON object only. No prose, no markdown fences."
        text = self.complete(sys, prompt, max_tokens)
        try:
            return extract_json(text)
        except ValueError:
            log.warning("LLM returned invalid JSON, retrying once with a repair prompt")
            repair = self.complete(sys, prompt + "\n\nYour previous answer was not valid JSON. "
                                   "Return ONLY the JSON object.", max_tokens)
            return extract_json(repair)

    # ------------------------------------------------------------------
    def _post(self, url: str, headers: dict, body: dict) -> dict:
        last = None
        for attempt in range(5):
            try:
                r = requests.post(url, headers=headers, json=body, timeout=self.timeout)
            except requests.RequestException as e:
                last = str(e)
                time.sleep(2 ** attempt)
                continue
            if r.status_code in (429, 500, 502, 503, 504, 529):
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                wait = float(r.headers.get("retry-after", 2 ** attempt))
                time.sleep(min(wait, 60))
                continue
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code} from {url}: {r.text[:500]}")
            return r.json()
        raise LLMError(f"LLM request failed after retries: {last}")

    def _anthropic(self, system: str, prompt: str, max_tokens: int) -> str:
        key = self.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        data = self._post(
            f"{base}/v1/messages",
            {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            {"model": self.model, "max_tokens": max_tokens, "temperature": self.temperature,
             "system": system, "messages": [{"role": "user", "content": prompt}]},
        )
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")

    def _ollama(self, system: str, prompt: str, max_tokens: int) -> str:
        base = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        body = {"model": self.model, "stream": False,
                "options": {"temperature": self.temperature, "num_predict": max_tokens, "num_ctx": 32768},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if "JSON" in system:
            body["format"] = "json"
        data = self._post(f"{base}/api/chat", {"content-type": "application/json"}, body)
        return data.get("message", {}).get("content", "")


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM response."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    # tolerate trailing commas
                    return json.loads(re.sub(r",\s*([}\]])", r"\1", candidate))
    raise ValueError("unterminated JSON object")


def _ollama_up() -> bool:
    base = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        return requests.get(f"{base}/api/tags", timeout=1.5).ok
    except requests.RequestException:
        return False


def make_llm(provider: str = "auto", model: str | None = None, cache_dir: Path | None = None,
             api_key: str | None = None) -> LLM | None:
    """Pick an LLM. ``auto`` prefers Claude when a key is set, then a local Ollama, else None."""
    provider = (provider or "auto").lower()
    if provider in {"none", "off", "heuristic"}:
        return None
    if provider == "auto":
        if api_key or os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif _ollama_up():
            provider = "ollama"
        else:
            return None
    if provider == "anthropic":
        return LLM("anthropic", model or os.environ.get("REPO2DEMO_MODEL", DEFAULT_ANTHROPIC_MODEL), cache_dir,
                   api_key=api_key)
    if provider == "ollama":
        return LLM("ollama", model or os.environ.get("REPO2DEMO_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL), cache_dir,
                   max_tokens=4000)
    raise LLMError(f"unknown provider '{provider}' (use auto, anthropic, ollama or none)")
