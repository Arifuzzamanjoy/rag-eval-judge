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
from dataclasses import dataclass, field

import httpx

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Something went wrong talking to the model."""


class LLMUnavailable(LLMError):
    """The account can't be used right now (auth, billing, permissions). Retrying won't help."""


class RateLimited(LLMError):
    """Still rate-limited (HTTP 429) after backing off. The caller may switch model."""


class BudgetExceeded(LLMError):
    """The spend limit for this run was reached; no further paid calls are made."""


_ACCOUNT_ERRORS = {
    401: "the API key was rejected",
    402: "the API account has a billing issue",
    403: "this key has no access to the requested model",
}


@dataclass
class Usage:
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0  # what the provider reported, or tokens x the model's list price


@dataclass
class ChatClient:
    base_url: str
    api_key: str
    model: str
    timeout_s: float = 60.0
    max_retries: int = 3
    transport: httpx.BaseTransport | None = None  # injectable for tests
    # per-token USD prices by model id, used when the provider doesn't report a cost
    prices: dict[str, tuple[float, float]] = field(default_factory=dict)
    budget: object | None = None  # a backends.Budget; charged after every call
    extra_body: dict = field(default_factory=dict)  # e.g. OpenRouter's {"usage": {...}}
    extra_headers: dict = field(default_factory=dict)
    max_rate_limit_wait_s: float = 30.0

    def __post_init__(self) -> None:
        self._http = httpx.Client(
            base_url=self.base_url.rstrip("/"),
            timeout=self.timeout_s,
            headers={"Authorization": f"Bearer {self.api_key}", **self.extra_headers},
            transport=self.transport,
        )
        self.usage: list[Usage] = []

    @property
    def spent_usd(self) -> float:
        return round(sum(u.cost_usd for u in self.usage), 6)

    # ------------------------------------------------------------------ core call
    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 800,
        model: str | None = None,
        response_format: dict | None = None,
    ) -> str:
        model = model or self.model
        if self.budget is not None:
            self.budget.check()  # raises BudgetExceeded before spending anything more
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **self.extra_body,
        }
        if response_format:
            payload["response_format"] = response_format
        last_err: Exception | None = None
        rate_limited = False
        for attempt in range(self.max_retries + 1):
            delay = min(8.0, 0.5 * 2**attempt) + random.uniform(0, 0.25)
            try:
                resp = self._http.post("/chat/completions", json=payload)
            except httpx.TransportError as e:
                last_err = e
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data.get("error"), dict):  # some gateways wrap errors in a 200
                        err = data["error"]
                        last_err = LLMError(
                            f"provider error {err.get('code')}: {err.get('message')}"
                        )
                        rate_limited = err.get("code") == 429
                    else:
                        self._record_usage(model, data)
                        return _extract_text(data)
                elif resp.status_code in _ACCOUNT_ERRORS or _is_permission_error(resp):
                    reason = _ACCOUNT_ERRORS.get(resp.status_code, "access was denied")
                    detail = _provider_message(resp)
                    log.warning("LLM account error %s: %s", resp.status_code, detail)
                    raise LLMUnavailable(
                        f"{reason} (HTTP {resp.status_code}{': ' + detail if detail else ''})"
                    )
                elif resp.status_code not in (408, 409, 425, 429) and resp.status_code < 500:
                    raise LLMError(f"LLM request failed: HTTP {resp.status_code} ({_short(resp)})")
                else:
                    last_err = LLMError(f"HTTP {resp.status_code}")
                    rate_limited = resp.status_code == 429
                    if rate_limited:  # free tiers: wait as long as the server asks, within reason
                        delay = max(delay, _retry_after(resp) or 0.0)
                        delay = min(delay, self.max_rate_limit_wait_s)
            if attempt < self.max_retries:
                log.warning("LLM call failed (%s), retrying in %.1fs", last_err, delay)
                time.sleep(delay)
        if rate_limited:
            raise RateLimited(
                f"{model} is rate-limited (HTTP 429) after {self.max_retries + 1} tries"
            )
        raise LLMError(f"LLM request failed after {self.max_retries + 1} attempts: {last_err}")

    def _record_usage(self, model: str, data: dict) -> None:
        u = data.get("usage") or {}
        pt = int(u.get("prompt_tokens") or 0)
        ct = int(u.get("completion_tokens") or 0)
        cost = u.get("cost")
        if cost is None:
            pp, cp = self.prices.get(model, (0.0, 0.0))
            cost = pt * pp + ct * cp
        rec = Usage(data.get("model") or model, pt, ct, float(cost))
        self.usage.append(rec)
        if self.budget is not None:
            self.budget.charge(rec.cost_usd)

    def complete_json(self, messages: list[dict], **kw) -> dict:
        """Ask for JSON and parse it, tolerating code fences or chatter around the object."""
        return parse_json_object(self.complete(messages, **kw))

    def health(self) -> tuple[bool, str]:
        try:
            self.complete([{"role": "user", "content": "Reply with: ok"}], max_tokens=3)
            return True, f"connected to {self.model}"
        except LLMError as e:
            return False, str(e)


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return float(resp.headers.get("retry-after", ""))
    except ValueError:
        return None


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


def _provider_message(resp: httpx.Response) -> str:
    """The provider's own error message, without URLs (they can carry account ids)."""
    try:
        err = resp.json().get("error")
        msg = err.get("message", "") if isinstance(err, dict) else str(err or "")
        msg = msg or resp.json().get("title", "") or resp.json().get("detail", "")
    except (ValueError, AttributeError):
        msg = resp.text
    msg = re.sub(r"\s*(?:To resolve this issue, )?go here:?\s*https?://\S+", "", str(msg))
    return re.sub(r"https?://\S+", "<url>", msg).strip()[:140]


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
