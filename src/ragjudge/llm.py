"""Thin client for OpenAI-compatible chat APIs (Meta Llama API, vLLM, Ollama, Groq, ...).

Deliberately small: retries with backoff for transient errors, fails fast with a readable
message for account problems (bad key, billing, model access) so the app can fall back to
its local mode instead of hanging.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from dataclasses import dataclass

import httpx

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Something went wrong talking to the model."""


class LLMUnavailable(LLMError):
    """The account can't be used right now (auth, billing, permissions). Retrying won't help."""


_ACCOUNT_ERRORS = {
    401: "the API key was rejected",
    402: "the API account has a billing issue",
    403: "this key has no access to the requested model",
}


@dataclass
class ChatClient:
    base_url: str
    api_key: str
    model: str
    timeout_s: float = 60.0
    max_retries: int = 3
    transport: httpx.BaseTransport | None = None  # injectable for tests

    def __post_init__(self) -> None:
        self._http = httpx.Client(
            base_url=self.base_url.rstrip("/"),
            timeout=self.timeout_s,
            headers={"Authorization": f"Bearer {self.api_key}"},
            transport=self.transport,
        )

    # ------------------------------------------------------------------ core call
    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 800,
        model: str | None = None,
    ) -> str:
        payload = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._http.post("/chat/completions", json=payload)
            except httpx.TransportError as e:
                last_err = e
            else:
                if resp.status_code == 200:
                    return _extract_text(resp.json())
                if resp.status_code in _ACCOUNT_ERRORS or _is_permission_error(resp):
                    reason = _ACCOUNT_ERRORS.get(resp.status_code, "access was denied")
                    log.warning("LLM account error %s: %s", resp.status_code, _short(resp))
                    raise LLMUnavailable(f"{reason} (HTTP {resp.status_code})")
                if resp.status_code not in (408, 409, 425, 429) and resp.status_code < 500:
                    raise LLMError(f"LLM request failed: HTTP {resp.status_code} ({_short(resp)})")
                last_err = LLMError(f"HTTP {resp.status_code}")
            if attempt < self.max_retries:
                delay = min(8.0, 0.5 * 2**attempt) + random.uniform(0, 0.25)
                log.warning("LLM call failed (%s), retrying in %.1fs", last_err, delay)
                time.sleep(delay)
        raise LLMError(f"LLM request failed after {self.max_retries + 1} attempts: {last_err}")

    def complete_json(self, messages: list[dict], **kw) -> dict:
        """Ask for JSON and parse it, tolerating code fences or chatter around the object."""
        return parse_json_object(self.complete(messages, **kw))

    def health(self) -> tuple[bool, str]:
        try:
            self.complete([{"role": "user", "content": "Reply with: ok"}], max_tokens=3)
            return True, f"connected to {self.model}"
        except LLMError as e:
            return False, str(e)


# ---------------------------------------------------------------------- helpers
def _extract_text(data: dict) -> str:
    # OpenAI-compatible shape
    if "choices" in data:
        msg = data["choices"][0].get("message", {})
        content = msg.get("content", "")
        if isinstance(content, list):  # some servers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content or ""
    # Native Llama API shape
    if "completion_message" in data:
        content = data["completion_message"].get("content", {})
        return content.get("text", "") if isinstance(content, dict) else str(content)
    raise LLMError(f"Unrecognised response shape: {list(data)[:5]}")


def _is_permission_error(resp: httpx.Response) -> bool:
    try:
        err = resp.json().get("error", {})
        return isinstance(err, dict) and err.get("code") == "permission_denied"
    except (ValueError, AttributeError):
        return False


def _short(resp: httpx.Response) -> str:
    text = resp.text.strip().replace("\n", " ")
    return text[:160]


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json_object(text: str) -> dict:
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    start = text.find("{")
    if start == -1:
        raise LLMError("Model did not return JSON")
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
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError as e:
                    raise LLMError(f"Model returned malformed JSON: {e}") from e
    raise LLMError("Model returned unterminated JSON")


def make_client(settings, *, model: str | None = None) -> ChatClient | None:
    if not settings.llm_api_key:
        return None
    return ChatClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=model or settings.llm_model,
        timeout_s=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )
