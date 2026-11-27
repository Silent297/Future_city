"""Minimal OpenAI-compatible client.

Configuration is read from environment variables only (spec §8); no key is
ever written to disk.  This module performs no network call at import time.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    model: str = ""

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "latency_ms": self.latency_ms,
            "model": self.model,
        }


class LLMError(RuntimeError):
    pass


class OpenAICompatibleClient:
    """POST /chat/completions against any OpenAI-compatible endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout: int = 60,
        thinking: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        if thinking not in {None, "enabled", "disabled"}:
            raise ValueError("thinking must be enabled, disabled or unset")
        self.thinking = thinking

    @classmethod
    def from_env(cls) -> "OpenAICompatibleClient":
        base = os.environ.get("C06_API_BASE", "").strip()
        key = os.environ.get("C06_API_KEY", "").strip()
        model = os.environ.get("C06_MODEL", "").strip()
        missing = [n for n, v in (("C06_API_BASE", base), ("C06_API_KEY", key), ("C06_MODEL", model)) if not v]
        if missing:
            raise LLMError(f"missing environment variables: {', '.join(missing)}")
        return cls(
            base_url=base,
            api_key=key,
            model=model,
            temperature=float(os.environ.get("C06_TEMPERATURE", "0")),
            max_tokens=int(os.environ.get("C06_MAX_TOKENS", "800")),
            timeout=int(os.environ.get("C06_TIMEOUT", "180")),
            thinking=os.environ.get("C06_THINKING", "").strip() or None,
        )

    def chat(self, messages: list[dict], json_mode: bool = True) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.thinking is not None:
            payload["thinking"] = {"type": self.thinking}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        started = time.time()
        retries = max(1, int(os.environ.get("C06_RETRIES", "3")))
        last_exc: Exception | None = None
        data = None
        for attempt in range(retries):
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code in {429, 500, 502, 503, 504} and attempt < retries - 1:
                    time.sleep(2**attempt)
                    continue
                raise LLMError(f"LLM request failed: HTTP {exc.code}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < retries - 1:
                    time.sleep(2**attempt)
                    continue
                raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc
        if data is None:
            raise LLMError(f"LLM request failed after {retries} attempts: {type(last_exc).__name__}")
        latency = int((time.time() - started) * 1000)
        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content", "")
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
            latency_ms=latency,
            model=str(data.get("model", self.model)),
        )


def client_or_none() -> OpenAICompatibleClient | None:
    """Return a configured client, or None when API env vars are absent."""
    try:
        return OpenAICompatibleClient.from_env()
    except LLMError:
        return None
