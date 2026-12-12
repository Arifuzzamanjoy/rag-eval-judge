"""Which model backend runs, chosen in a fixed priority order, never silently.

Order (configurable with RAGJUDGE_BACKEND_ORDER):

1. **selfhosted** - your own OpenAI-compatible VLM server (vLLM + Qwen2.5-VL on a rented GPU).
   Skipped with "not configured" until RAGJUDGE_LOCAL_VLM_URL and _MODEL are set.
2. **llama** - Meta Llama API. Llama 4 takes images, so it also does vision extraction.
3. **openrouter** - last resort. The model is picked at run time from OpenRouter's model list:
   only models that take the needed input and return JSON, under a hard price cap, cheapest
   first. A free model wins if it passes a one-call health check that must return valid JSON.
4. **offline** - always available: OCR + rules for extraction, local NLI for Q&A.

Every backend is health-checked with one tiny request. The result records which backend and
model ran, the per-token prices, and why each higher-priority backend was skipped, so the UI,
API and reports can say so.
"""

from __future__ import annotations

import base64
import io
import logging
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import httpx

from .llm import BudgetExceeded, ChatClient, LLMError, RateLimited, parse_json_object

log = logging.getLogger(__name__)

PER_M = 1_000_000
NAMES = {
    "selfhosted": "self-hosted VLM",
    "llama": "Llama API",
    "openrouter": "OpenRouter",
    "offline": "offline",
}


# ---------------------------------------------------------------------- budget
@dataclass
class Budget:
    """Spend limit for one run. Calls stop cleanly (BudgetExceeded) once it is used up."""

    limit_usd: float
    spent_usd: float = 0.0
    note: str = ""

    def charge(self, usd: float) -> None:
        self.spent_usd += max(0.0, usd)

    def check(self, estimate_usd: float = 0.0) -> None:
        if self.spent_usd + estimate_usd >= self.limit_usd:
            raise BudgetExceeded(
                f"run budget reached: spent ${self.spent_usd:.4f} of ${self.limit_usd:.2f}"
            )

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.limit_usd - self.spent_usd)

    def to_dict(self) -> dict:
        return {
            "limit_usd": round(self.limit_usd, 4),
            "spent_usd": round(self.spent_usd, 6),
            "note": self.note,
        }


# --------------------------------------------------------------------- status
@dataclass
class BackendStatus:
    key: str  # selfhosted | llama | openrouter | offline
    ok: bool
    reason: str  # "ok: ..." or why it was skipped
    model: str | None = None
    judge_model: str | None = None
    prices: dict[str, dict] = field(default_factory=dict)  # model -> USD per 1M tokens
    tried: list[str] = field(default_factory=list)  # OpenRouter models rejected, with reasons
    checked_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    )

    @property
    def name(self) -> str:
        return NAMES.get(self.key, self.key)

    def to_dict(self) -> dict:
        return {"name": self.name, **asdict(self)}


@dataclass
class Selection:
    """The outcome of walking the priority list for one purpose ("text" or "vision")."""

    purpose: str
    active: BackendStatus
    skipped: list[BackendStatus]
    client: ChatClient | None = None
    judge_client: ChatClient | None = None
    budget: Budget | None = None

    @property
    def backend(self) -> str:
        return self.active.key

    @property
    def model(self) -> str | None:
        return self.active.model

    def skipped_reasons(self) -> list[str]:
        return [f"{s.name}: {s.reason}" for s in self.skipped]

    def summary(self) -> str:
        head = self.active.name + (f" · {self.active.model}" if self.active.model else "")
        if self.skipped:
            head += " (skipped " + "; ".join(self.skipped_reasons()) + ")"
        return head

    def spent_usd(self) -> float:
        """Total spend; the budget also counts health checks of rejected candidates."""
        if self.budget is not None:
            return round(self.budget.spent_usd, 6)
        clients = {id(c): c for c in (self.client, self.judge_client) if c is not None}
        return round(sum(c.spent_usd for c in clients.values()), 6)

    def usage_by_model(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        clients = {id(c): c for c in (self.client, self.judge_client) if c is not None}
        for c in clients.values():
            for u in c.usage:
                row = out.setdefault(
                    u.model,
                    {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0},
                )
                row["calls"] += 1
                row["prompt_tokens"] += u.prompt_tokens
                row["completion_tokens"] += u.completion_tokens
                row["cost_usd"] = round(row["cost_usd"] + u.cost_usd, 6)
        return out

    def to_dict(self) -> dict:
        return {
            "purpose": self.purpose,
            "backend": self.active.key,
            "name": self.active.name,
            "model": self.active.model,
            "judge_model": self.active.judge_model,
            "prices_per_1m": self.active.prices,
            "reason": self.active.reason,
            "checked_at": self.active.checked_at,
            "skipped": [
                {"backend": s.key, "name": s.name, "reason": s.reason, "tried": s.tried}
                for s in self.skipped
            ],
            "tried": self.active.tried,
            "budget": self.budget.to_dict() if self.budget else None,
            "spent_usd": self.spent_usd(),
            "usage_by_model": self.usage_by_model(),
        }


# --------------------------------------------------------------- health probes
def _probe_image_png() -> bytes:
    """A tiny image with a number on it: a vision model must read it to pass."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (220, 80), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=44)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    d.text((14, 14), "4821", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def image_part(png: bytes) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()},
    }


def probe(client: ChatClient, purpose: str, model: str | None = None) -> tuple[bool, str]:
    """One tiny request that must come back as valid JSON (and, for vision, read an image)."""
    try:
        if purpose == "vision":
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Read the number in the image. "
                                'Reply with JSON only: {"number": "..."}'
                            ),
                        },
                        image_part(_probe_image_png()),
                    ],
                }
            ]
            data = parse_json_object(
                client.complete(
                    msgs, max_tokens=400, model=model, response_format={"type": "json_object"}
                )
            )
            if "4821" not in str(data.get("number", "")):
                return False, f"failed the image check (read {str(data.get('number'))[:20]!r})"
            return True, "passed image + JSON check"
        msgs = [
            {"role": "user", "content": 'What is 2+3? Reply with JSON only: {"answer": <number>}'}
        ]
        data = parse_json_object(
            client.complete(
                msgs, max_tokens=400, model=model, response_format={"type": "json_object"}
            )
        )
        if str(data.get("answer")).strip() not in ("5", "5.0"):
            return False, "returned JSON with a wrong answer"
        return True, "passed JSON check"
    except LLMError as e:
        return False, _clean_reason(str(e))
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return False, f"bad response ({e.__class__.__name__})"


_URL = re.compile(r"https?://\S+")


def _clean_reason(text: str) -> str:
    """Error text for reports: no URLs (they can carry account ids), short."""
    return _URL.sub("<url>", text).strip()[:200]


# ------------------------------------------------------------ OpenRouter picker
@dataclass
class Candidate:
    id: str
    prompt: float  # USD per token
    completion: float
    structured: bool
    context: int

    @property
    def free(self) -> bool:
        return self.prompt == 0 and self.completion == 0

    @property
    def total(self) -> float:
        return self.prompt + self.completion

    def per_m(self) -> dict:
        return {
            "prompt_per_1m": round(self.prompt * PER_M, 4),
            "completion_per_1m": round(self.completion * PER_M, 4),
            "free": self.free,
        }


def _price(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def rank_openrouter_models(
    models: list[dict],
    purpose: str,
    *,
    max_prompt_per_m: float = 0.50,
    max_completion_per_m: float = 1.50,
) -> list[Candidate]:
    """Suitable models, cheapest first. Never returns a model above the price cap.

    Suitable = takes the needed input (image for "vision"), outputs text only, supports JSON
    output (response_format or structured_outputs), has plain per-token pricing. Routers
    ("openrouter/..."), moving aliases ("~...") and batch-only variants are excluded because
    the model actually used would not be known or not be real-time.
    """
    need = "image" if purpose == "vision" else "text"
    now = datetime.now(timezone.utc).date().isoformat()
    out: list[Candidate] = []
    for m in models:
        mid = str(m.get("id", ""))
        if not mid or mid.startswith(("openrouter/", "~")) or ":batch" in mid:
            continue
        arch = m.get("architecture") or {}
        if need not in (arch.get("input_modalities") or []):
            continue
        if (arch.get("output_modalities") or ["text"]) != ["text"]:
            continue
        params = m.get("supported_parameters") or []
        if not ({"response_format", "structured_outputs"} & set(params)):
            continue
        exp = m.get("expiration_date")
        if exp and str(exp)[:10] < now:
            continue
        pr = m.get("pricing") or {}
        p, c = _price(pr.get("prompt")), _price(pr.get("completion"))
        if p is None or c is None or p < 0 or c < 0:
            continue
        if (_price(pr.get("request")) or 0) > 0 or (
            purpose == "vision" and (_price(pr.get("image")) or 0) > 0
        ):
            continue  # flat per-request/per-image fees break the per-token comparison
        if p * PER_M > max_prompt_per_m or c * PER_M > max_completion_per_m:
            continue
        out.append(
            Candidate(mid, p, c, "structured_outputs" in params, int(m.get("context_length") or 0))
        )
    # cheapest first; ties: real JSON-schema support, then bigger context, then id for stability
    out.sort(key=lambda x: (x.total, not x.structured, -x.context, x.id))
    return out


class OpenRouterClient(ChatClient):
    """ChatClient that moves to the next cheapest healthy model when one stays rate-limited."""

    def __init__(self, *args, candidates: list[Candidate] | None = None, purpose="text", **kw):
        super().__init__(*args, **kw)
        self.candidates = list(candidates or [])
        self.purpose = purpose
        self.switches: list[str] = []

    def complete(self, messages, **kw):
        while True:
            try:
                return super().complete(messages, **kw)
            except RateLimited as e:
                nxt = self._next_model()
                if nxt is None:
                    raise
                self.switches.append(f"{self.model} -> {nxt.id} ({e})")
                log.warning("OpenRouter: %s rate-limited, switching to %s", self.model, nxt.id)
                self.model = nxt.id
                kw.pop("model", None)

    def _next_model(self) -> Candidate | None:
        while self.candidates:
            c = self.candidates.pop(0)
            self.prices[c.id] = (c.prompt, c.completion)
            ok, _ = probe(self, self.purpose, model=c.id)
            if ok:
                return c
        return None


# --------------------------------------------------------------------- resolve
class Backends:
    def __init__(self, settings, *, transport: httpx.BaseTransport | None = None):
        self.s = settings
        self.transport = transport  # injectable for tests

    def resolve(
        self, purpose: str = "text", *, budget: Budget | None = None, allow_remote: bool = True
    ) -> Selection:
        skipped: list[BackendStatus] = []
        order = self.s.backend_priority
        if "offline" not in order:
            order = [*order, "offline"]  # the app must always be able to run
        for key in order:
            if key != "offline" and not allow_remote:
                skipped.append(BackendStatus(key, False, "disabled for this run (--offline)"))
                continue
            fn = getattr(self, f"_try_{key}", None)
            if fn is None:
                skipped.append(BackendStatus(key, False, "unknown backend name"))
                continue
            sel = fn(purpose, budget)
            if sel.active.ok:
                sel.skipped = skipped
                log.info("%s backend: %s", purpose, sel.summary())
                return sel
            skipped.append(sel.active)
        raise RuntimeError("no backend available")  # unreachable: offline always works

    # -- 1. self-hosted VLM ---------------------------------------------------
    def _try_selfhosted(self, purpose, budget):
        s = self.s
        if not s.local_vlm_url or not s.local_vlm_model:
            return Selection(purpose, BackendStatus("selfhosted", False, "not configured"), [])
        client = ChatClient(
            s.local_vlm_url,
            s.local_vlm_api_key or "none",
            s.local_vlm_model,
            timeout_s=max(s.llm_timeout_s, 120.0),
            max_retries=1,
            transport=self.transport,
        )
        ok, msg = probe(client, purpose)
        st = BackendStatus(
            "selfhosted",
            ok,
            f"ok: {msg}" if ok else msg,
            model=s.local_vlm_model,
            judge_model=s.local_vlm_model,
            prices={s.local_vlm_model: {"prompt_per_1m": 0, "completion_per_1m": 0, "free": True}},
        )
        return Selection(purpose, st, [], client if ok else None, client if ok else None, budget)

    # -- 2. Meta Llama API ----------------------------------------------------
    def _try_llama(self, purpose, budget):
        s = self.s
        if not s.llm_api_key:
            return Selection(
                purpose, BackendStatus("llama", False, "not configured (LLAMA_API_KEY not set)"), []
            )
        model = s.llama_vision_model if purpose == "vision" else s.llm_model

        def mk(m):
            return ChatClient(
                s.llm_base_url,
                s.llm_api_key,
                m,
                timeout_s=s.llm_timeout_s,
                max_retries=s.llm_max_retries,
                transport=self.transport,
            )

        client = mk(model)
        ok, msg = probe(client, purpose)
        judge = None
        if ok:
            judge = client
            jm = s.effective_judge_model
            if purpose == "text" and jm != model:
                jc = mk(jm)
                if probe(jc, "text")[0]:
                    judge = jc
        free = {"prompt_per_1m": 0, "completion_per_1m": 0, "free": True}
        st = BackendStatus(
            "llama",
            ok,
            f"ok: {msg}" if ok else msg,
            model=model,
            judge_model=judge.model if judge else None,
            prices={model: free},
        )
        return Selection(purpose, st, [], client if ok else None, judge, budget)

    # -- 3. OpenRouter, cheapest suitable model --------------------------------
    def _try_openrouter(self, purpose, budget):
        s = self.s
        if not s.openrouter_api_key:
            return Selection(
                purpose,
                BackendStatus("openrouter", False, "not configured (OPEN_ROUTER_KEY not set)"),
                [],
            )
        http = httpx.Client(timeout=30, transport=self.transport)
        try:
            r = http.get(f"{s.openrouter_base_url.rstrip('/')}/models")
            r.raise_for_status()
            models = r.json().get("data", [])
        except (httpx.HTTPError, ValueError) as e:
            return Selection(
                purpose, BackendStatus("openrouter", False, f"model list unavailable ({e})"), []
            )
        ranked = rank_openrouter_models(
            models,
            purpose,
            max_prompt_per_m=s.openrouter_max_prompt_per_m,
            max_completion_per_m=s.openrouter_max_completion_per_m,
        )
        if not ranked:
            return Selection(
                purpose,
                BackendStatus("openrouter", False, "no model under the price cap supports this"),
                [],
            )
        budget = budget or Budget(s.run_budget_usd)
        key_left = self._openrouter_key_remaining(http)
        if key_left is not None and key_left < budget.limit_usd:
            budget.limit_usd = key_left
            budget.note = f"capped at the API key's remaining credit (${key_left:.4f})"

        def mk(c: Candidate, rest: list[Candidate]) -> OpenRouterClient:
            return OpenRouterClient(
                s.openrouter_base_url,
                s.openrouter_api_key,
                c.id,
                timeout_s=max(s.llm_timeout_s, 90.0),
                max_retries=4,
                transport=self.transport,
                prices={x.id: (x.prompt, x.completion) for x in ranked},
                budget=budget,
                extra_body={"usage": {"include": True}},
                extra_headers={"X-Title": "ragjudge"},
                candidates=rest,
                purpose=purpose,
            )

        tried: list[str] = []
        chosen: OpenRouterClient | None = None
        idx = -1
        for i, c in enumerate(ranked[:12]):
            client = mk(c, [])
            ok, msg = probe(client, purpose)
            if ok:
                chosen, idx = client, i
                break
            tried.append(f"{c.id}: {msg}")
            if isinstance(budget, Budget) and budget.spent_usd >= budget.limit_usd:
                break
        if chosen is None:
            st = BackendStatus(
                "openrouter", False, "no candidate model passed the health check", tried=tried
            )
            return Selection(purpose, st, [])
        chosen.candidates = ranked[idx + 1 : 12]
        prices = {chosen.model: ranked[idx].per_m()}

        # Judge: a different model reduces self-preference bias. Same rules: the next cheapest
        # candidate that works, preferably from another provider.
        judge = chosen
        if purpose == "text":
            prov = chosen.model.split("/")[0]
            pool = [c for c in ranked[idx + 1 : 12] if c.id.split("/")[0] != prov]
            pool += [c for c in ranked[idx + 1 : 12] if c.id.split("/")[0] == prov]
            for c in pool[:4]:
                jc = mk(c, [])
                jc.budget = budget
                ok, msg = probe(jc, "text")
                if ok:
                    judge = jc
                    prices[c.id] = c.per_m()
                    break
                tried.append(f"{c.id} (judge): {msg}")
        st = BackendStatus(
            "openrouter",
            True,
            "ok: cheapest suitable model that passed the JSON health check",
            model=chosen.model,
            judge_model=judge.model,
            prices=prices,
            tried=tried,
        )
        return Selection(purpose, st, [], chosen, judge, budget)

    def _openrouter_key_remaining(self, http: httpx.Client) -> float | None:
        try:
            r = http.get(
                f"{self.s.openrouter_base_url.rstrip('/')}/key",
                headers={"Authorization": f"Bearer {self.s.openrouter_api_key}"},
            )
            if r.status_code != 200:
                return None
            v = (r.json().get("data") or {}).get("limit_remaining")
            return None if v is None else float(v)
        except (httpx.HTTPError, ValueError, TypeError):
            return None

    # -- 4. offline -------------------------------------------------------------
    def _try_offline(self, purpose, budget):
        what = "OCR + rules" if purpose == "vision" else "local NLI + extractive answers"
        return Selection(purpose, BackendStatus("offline", True, f"ok: {what}"), [], None, None)


def offline_selection(purpose: str, reason: str) -> Selection:
    """Selection used when remote backends are disabled for a run (e.g. --offline, CI)."""
    what = "OCR + rules" if purpose == "vision" else "local NLI + extractive answers"
    skipped = [BackendStatus(k, False, reason) for k in ("selfhosted", "llama", "openrouter")]
    return Selection(purpose, BackendStatus("offline", True, f"ok: {what}"), skipped)
