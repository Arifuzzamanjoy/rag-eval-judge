"""The answer checker ("judge").

How it decides whether an answer can be trusted:

1. **Split the answer into claims.** "You get a hire car for 21 days and travel costs of £50
   a day" is two separate facts; either can be wrong on its own. (An LLM does the split when
   available, otherwise sentences are used.)
2. **Check every claim against the source passages, two independent ways.**
   * An NLI model (a small classifier trained only to answer "does text A prove statement B?")
     scores each claim against each passage. It runs locally and never sees the question,
     so it can't be talked into agreeing.
   * The LLM judge, when available, gives a verdict per claim *and must quote the sentence that
     proves it*. If the quote isn't actually in the passage, the verdict is not trusted.
3. **Combine.** A claim counts as supported when the evidence holds up. The answer's
   faithfulness score is the share of supported claims.

This is the claim-level design used by current RAG evaluators (RAGChecker, RAGAS
faithfulness, FActScore), with two additions that make it harder to fool: verbatim evidence
anchoring for the LLM verdicts, and an independent NLI vote.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher

from .documents import split_sentences
from .llm import ChatClient, LLMError, LLMUnavailable

log = logging.getLogger(__name__)

_CITATION = re.compile(r"\s*\[\d+\]")


@dataclass
class ClaimCheck:
    claim: str
    supported: bool
    score: float  # combined support score in [0, 1]
    nli: float | None = None  # P(entailment) from the NLI model, best passage
    llm_verdict: str | None = None  # supported | contradicted | not_found
    anchored: bool | None = None  # LLM quote found verbatim in the passage?
    evidence: str | None = None  # best supporting text
    source: int | None = None  # 1-based passage index


@dataclass
class Verdict:
    label: str  # grounded | partly grounded | not grounded | declined
    faithfulness: float | None
    claims: list[ClaimCheck]
    summary: str  # one plain-English sentence for the UI
    judges: list[str] = field(default_factory=list)  # which checkers actually ran
    correctness: float | None = None  # agreement with a reference answer, if one was given

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------------ prompts
CLAIMS_PROMPT = """Break the answer below into short, self-contained factual claims.
Each claim must make sense on its own (replace "it"/"this" with what they refer to) and contain \
one fact. Keep numbers exactly as written. Skip citations like [1] and filler like "Sure".

Question: {question}
Answer: {answer}

Return JSON only: {{"claims": ["...", "..."]}}"""

VERIFY_PROMPT = """You are a strict fact-checker. For each claim decide, using ONLY the passages:
- "supported": a passage states it (paraphrase is fine, but every detail incl. numbers must match)
- "contradicted": a passage states something incompatible with it
- "not_found": the passages don't settle it

For "supported" and "contradicted" you MUST copy the exact sentence from the passage that \
shows it into "quote", and give the passage number. Do not paraphrase the quote.

Passages:
{passages}

Claims:
{claims}

Return JSON only:
{{"results": [{{"id": 1, "verdict": "supported", "passage": 2, "quote": "..."}}]}}"""


# ------------------------------------------------------------------------ helpers
def heuristic_claims(answer: str) -> list[str]:
    text = _CITATION.sub("", answer)
    claims = []
    for s in split_sentences(text):
        s = s.strip(" •-")
        if len(s.split()) >= 3:
            claims.append(s)
    return claims


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", re.sub(r"[•\[\]]", " ", s)).strip()


def quote_is_anchored(quote: str, passage: str, min_ratio: float = 0.85) -> bool:
    """True if `quote` appears in `passage` (allowing small whitespace/punctuation drift)."""
    q, p = _norm(quote), _norm(passage)
    if len(q) < 8:
        return False
    if q in p:
        return True
    m = SequenceMatcher(None, p, q, autojunk=False).find_longest_match(0, len(p), 0, len(q))
    return m.size / len(q) >= min_ratio


def combine(nli_p: float | None, llm_verdict: str | None, anchored: bool | None) -> float:
    """Merge the two checkers into one support score in [0, 1].

    * LLM verdict is the primary signal when available, but only full-strength when its quote
      is verified. An unverified "supported" counts as 0.5 and then needs the NLI model to
      agree to cross the 0.5 line.
    * Without an LLM, the NLI probability is the score.
    """
    if llm_verdict is None:
        return float(nli_p or 0.0)
    if llm_verdict == "supported":
        llm_p = 1.0 if anchored else 0.5
    else:
        llm_p = 0.0
    if nli_p is None:
        return llm_p
    return 0.6 * llm_p + 0.4 * nli_p


def summarise(label: str, claims: list[ClaimCheck]) -> str:
    n, ok = len(claims), sum(c.supported for c in claims)
    if label == "declined":
        return "The assistant said the document doesn't cover this rather than guessing."
    if label == "grounded":
        if n == 1:
            return "The statement in this answer is backed by the document."
        return f"All {n} statements in this answer are backed by the document."
    if label == "partly grounded":
        return f"{ok} of {n} statements are backed by the document. Check the flagged ones."
    return "This answer is not backed by the document. Don't rely on it."


# ------------------------------------------------------------------------- judge
class Judge:
    def __init__(
        self,
        nli_model: str | None,
        llm: ChatClient | None = None,
        threshold: float = 0.5,
        nli_backend=None,  # injectable for tests: object with .entailment(pairs)
    ):
        self.nli_model = nli_model
        self.llm = llm
        self.threshold = threshold
        self._nli = nli_backend
        self.llm_disabled_reason: str | None = None
        self.windows_per_claim = 4

    # -- components ---------------------------------------------------------
    @property
    def nli(self):
        if self._nli is None and self.nli_model:
            from . import models

            self._nli = models.nli(self.nli_model)
        return self._nli

    def _llm_ok(self) -> bool:
        return self.llm is not None and self.llm_disabled_reason is None

    def _llm_call(self, prompt: str) -> dict | None:
        if not self._llm_ok():
            return None
        try:
            return self.llm.complete_json(
                [{"role": "user", "content": prompt}], temperature=0.0, max_tokens=1200
            )
        except LLMUnavailable as e:
            self.llm_disabled_reason = str(e)
            log.warning("%s - judge continues with NLI only", e)
        except LLMError as e:
            log.warning("LLM judge call failed: %s", e)
        return None

    def extract_claims(self, question: str, answer: str) -> list[str]:
        data = self._llm_call(CLAIMS_PROMPT.format(question=question, answer=answer))
        if data and isinstance(data.get("claims"), list):
            claims = [str(c).strip() for c in data["claims"] if str(c).strip()]
            if claims:
                return claims
        return heuristic_claims(answer)

    def nli_support(self, claims: list[str], passages: list[str]) -> list[tuple[float, int]]:
        """Best P(entailment) for each claim across passages and the passage index (0-based)."""
        if self.nli is None or not passages:
            return [(0.0, -1)] * len(claims)
        # NLI is the expensive step on CPU, so each claim is only scored against the few
        # evidence windows that share the most words with it: overlapping 4-sentence windows
        # (tight enough for the model to focus) plus the whole passage when it is short.
        windows: list[tuple[int, str]] = []
        for pi, p in enumerate(passages):
            units = _evidence_units(p)
            if len(units) <= 3:
                windows.append((pi, " ".join(units)))
            else:
                windows.extend((pi, " ".join(units[i : i + 3])) for i in range(len(units) - 2))
        pairs, owners = [], []
        for ci, c in enumerate(claims):
            for pi, w in _top_windows(c, windows, k=self.windows_per_claim):
                pairs.append((w, c))
                owners.append((ci, pi))
        probs = self.nli.entailment(pairs)
        best: list[tuple[float, int]] = [(0.0, -1)] * len(claims)
        for (ci, pi), p in zip(owners, probs):
            if p > best[ci][0]:
                best[ci] = (float(p), pi)
        return best

    def llm_verify(self, claims: list[str], passages: list[str]) -> list[dict] | None:
        listing = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
        numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
        data = self._llm_call(VERIFY_PROMPT.format(passages=numbered, claims=listing))
        if not data or not isinstance(data.get("results"), list):
            return None
        by_id = {}
        for r in data["results"]:
            try:
                by_id[int(r.get("id"))] = r
            except (TypeError, ValueError):
                continue
        return [by_id.get(i, {"verdict": "not_found"}) for i in range(1, len(claims) + 1)]

    # -- main entry ----------------------------------------------------------
    def evaluate(
        self,
        question: str,
        answer: str,
        passages: list[str],
        *,
        abstained: bool = False,
        reference: str | None = None,
        claims: list[str] | None = None,
    ) -> Verdict:
        if abstained:
            return Verdict("declined", None, [], summarise("declined", []), [])

        claims = claims or self.extract_claims(question, answer)
        if not claims:
            return Verdict("not grounded", 0.0, [], summarise("not grounded", []), [])

        judges: list[str] = []
        nli_res = self.nli_support(claims, passages) if self.nli is not None else None
        if nli_res is not None:
            judges.append("nli")
        llm_res = self.llm_verify(claims, passages) if self._llm_ok() else None
        if llm_res is not None:
            judges.append("llm")

        checks: list[ClaimCheck] = []
        for i, claim in enumerate(claims):
            nli_p, nli_src = nli_res[i] if nli_res else (None, -1)
            verdict = anchored = quote = None
            src = nli_src + 1 if nli_src >= 0 else None
            if llm_res is not None:
                r = llm_res[i]
                verdict = str(r.get("verdict", "not_found")).lower().replace(" ", "_")
                if verdict not in ("supported", "contradicted", "not_found"):
                    verdict = "not_found"
                quote = r.get("quote") or None
                try:
                    pidx = int(r.get("passage"))
                except (TypeError, ValueError):
                    pidx = None
                if quote and pidx and 1 <= pidx <= len(passages):
                    anchored = quote_is_anchored(quote, passages[pidx - 1])
                    if verdict == "supported" and anchored:
                        src = pidx
                elif verdict in ("supported", "contradicted"):
                    anchored = False
            score = combine(nli_p, verdict, anchored)
            evidence = quote if anchored else None
            if evidence is None and src is not None:
                evidence = _best_sentence(claim, passages[src - 1])
            checks.append(
                ClaimCheck(
                    claim=claim,
                    supported=score >= self.threshold,
                    score=round(score, 4),
                    nli=None if nli_p is None else round(nli_p, 4),
                    llm_verdict=verdict,
                    anchored=anchored,
                    evidence=evidence,
                    source=src,
                )
            )

        faith = sum(c.supported for c in checks) / len(checks)
        label = (
            "grounded" if faith == 1.0 else "partly grounded" if faith >= 0.5 else "not grounded"
        )
        correctness = self.correctness(answer, reference) if reference else None
        return Verdict(
            label, round(faith, 4), checks, summarise(label, checks), judges, correctness
        )

    def correctness(self, answer: str, reference: str) -> float | None:
        """How well the answer covers the reference answer: P(answer entails reference)."""
        if self.nli is None:
            return None
        return round(float(self.nli.entailment([(_CITATION.sub("", answer), reference)])[0]), 4)


_WORD = re.compile(r"[a-z0-9£%]+")
_FILLER = set(
    "the a an and or of to in on for is are be you your we our it this that with as "
    "if by at from will can".split()
)


def _content(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _FILLER}


def _evidence_units(passage: str) -> list[str]:
    """Sentences, except that a line ending in ':' stays glued to the bullets under it, so
    "you'll pay the first: £250 ...; £115 ...; £25 ..." is never split mid-list."""
    units: list[str] = []
    for line in passage.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("• ") and units and units[-1].rstrip().endswith((":", ";")):
            units[-1] = f"{units[-1]} {line[2:].rstrip('.')};"
            continue
        units.extend(split_sentences(line.lstrip("•✘✔ ")))
    return units


def _top_windows(claim: str, windows: list[tuple[int, str]], k: int) -> list[tuple[int, str]]:
    cw = _content(claim)
    scored = sorted(windows, key=lambda w: -len(cw & _content(w[1])) / (1 + len(cw)))
    return scored[:k]


def _best_sentence(claim: str, passage: str) -> str:
    sents = split_sentences(passage) or [passage]
    cw = set(re.findall(r"\w+", claim.lower()))
    return max(sents, key=lambda s: len(cw & set(re.findall(r"\w+", s.lower()))))
