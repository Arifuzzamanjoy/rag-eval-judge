"""Writing the answer.

Two modes, chosen automatically:

* **llm** - Llama writes a short answer from the retrieved passages and must cite them as [1],
  [2]... If the passages don't contain the answer it is told to say so instead of guessing.
* **extractive** - no API needed. The re-ranker scores every sentence in the top passages and
  the best ones are quoted directly. It can't paraphrase, but it can't invent anything either.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from . import models
from .documents import split_sentences
from .llm import ChatClient, LLMError, LLMUnavailable
from .retrieval import Hit

log = logging.getLogger(__name__)

ABSTAIN_TEXT = "I couldn't find this in the document, so I won't guess."

SYSTEM_PROMPT = f"""You answer questions about a document using ONLY the numbered passages provided.

Rules:
- Use only facts stated in the passages. Never use outside knowledge, never guess.
- Cite every sentence with the passage number(s) it relies on, like [1] or [2][3].
- Be brief and plain: 1-4 sentences a non-expert can follow. Keep exact figures (amounts, \
days, phone numbers) exactly as written.
- If the passages do not contain the answer, reply with exactly: {ABSTAIN_TEXT}
- If the answer depends on something the passages say is shown elsewhere (for example the \
customer's own policy schedule), say that clearly."""


@dataclass
class Answer:
    question: str
    text: str
    mode: str  # "llm" | "extractive"
    abstained: bool
    sources: list[Hit]
    cited: list[int] = field(default_factory=list)  # 1-based indices into sources
    note: str | None = None  # e.g. why we fell back to extractive mode


def format_passages(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] (page {h.chunk.page}, {h.chunk.section or 'document'})\n{h.chunk.text}"
        for i, h in enumerate(hits, 1)
    )


_CITE = re.compile(r"\[(\d+)\]")


def cited_indices(text: str, n_sources: int) -> list[int]:
    seen: list[int] = []
    for m in _CITE.finditer(text):
        i = int(m.group(1))
        if 1 <= i <= n_sources and i not in seen:
            seen.append(i)
    return seen


def is_abstention(text: str) -> bool:
    t = text.lower()
    return (
        ABSTAIN_TEXT.lower()[:30] in t
        or "couldn't find" in t
        or "could not find" in t
        or "not contain" in t
        and "passage" in t
        or "doesn't say" in t
        or "does not say" in t
    )


class Answerer:
    def __init__(
        self,
        rerank_model: str,
        llm: ChatClient | None = None,
        abstain_below: float = 0.1,
    ):
        self.rerank_model = rerank_model
        self.llm = llm
        self.abstain_below = abstain_below
        self.llm_disabled_reason: str | None = None

    def answer(self, question: str, hits: list[Hit], *, on_topic: bool = False) -> Answer:
        best = max((h.rerank or 0.0 for h in hits), default=0.0)
        # refuse when nothing relevant was found, unless a rare word in the question matched
        if not hits or (best < self.abstain_below and not on_topic):
            return Answer(question, ABSTAIN_TEXT, "extractive", True, hits)

        note = None
        if self.llm and not self.llm_disabled_reason:
            try:
                return self._llm_answer(question, hits)
            except LLMUnavailable as e:
                # account-level problem: stop trying for the life of the process
                self.llm_disabled_reason = str(e)
                note = str(e)
                log.warning("%s - switching to extractive answers", e)
            except LLMError as e:
                note = f"LLM call failed ({e}); answered extractively instead."
                log.warning(note)
        elif self.llm_disabled_reason:
            note = self.llm_disabled_reason
        ans = self._extractive_answer(question, hits)
        ans.note = note
        return ans

    # ----------------------------------------------------------------- LLM mode
    def _llm_answer(self, question: str, hits: list[Hit]) -> Answer:
        assert self.llm is not None
        text = self.llm.complete(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Passages:\n\n{format_passages(hits)}\n\nQuestion: {question}",
                },
            ],
            temperature=0.0,
            max_tokens=400,
        ).strip()
        abstained = is_abstention(text)
        return Answer(
            question,
            text,
            "llm",
            abstained,
            hits,
            cited=[] if abstained else cited_indices(text, len(hits)),
        )

    # ---------------------------------------------------------- extractive mode
    def _extractive_answer(self, question: str, hits: list[Hit], max_sentences: int = 2) -> Answer:
        candidates = extract_candidates(hits[:3])
        if not candidates:
            return Answer(question, ABSTAIN_TEXT, "extractive", True, hits)

        # the re-ranker sees the sentence with its section heading, like the search did
        scored_text = [f"{hits[src - 1].chunk.section}: {s}" for src, s in candidates]
        scores = models.rerank_scores(self.rerank_model, question, scored_text)
        order = sorted(range(len(candidates)), key=lambda j: -scores[j])
        top = float(scores[order[0]])
        picked: list[int] = []
        for j in order:
            if len(picked) == max_sentences:
                break
            # keep further sentences only if they are nearly as relevant as the best one
            if not picked or scores[j] >= max(0.7 * top, 0.1):
                if all(candidates[j][1] not in candidates[k][1] for k in picked):
                    picked.append(j)
        picked.sort(key=lambda j: (candidates[j][0], j))  # keep document order
        parts, cited = [], []
        for j in picked:
            src, sent = candidates[j]
            parts.append(f"{sent} [{src}]")
            if src not in cited:
                cited.append(src)
        return Answer(question, " ".join(parts), "extractive", False, hits, cited=cited)


def extract_candidates(hits: list[Hit]) -> list[tuple[int, str]]:
    """Sentences from the passages; a sentence ending in ':' keeps the bullet list after it."""
    out: list[tuple[int, str]] = []
    for i, h in enumerate(hits, 1):
        lines = h.chunk.text.split("\n")
        for li, line in enumerate(lines):
            if line.startswith("• ") and li > 0 and lines[li - 1].rstrip().endswith(":"):
                continue  # already attached to its lead-in sentence below
            sents = split_sentences(line)
            skip = False
            for k, s in enumerate(sents):
                if skip:
                    skip = False
                    continue
                s = s.lstrip("•✘✔ ").strip()
                # contact blocks read "Need to claim? 0345 878 6261": keep the pair together
                if s.endswith("?") and k + 1 < len(sents) and len(sents[k + 1]) < 40:
                    s, skip = f"{s} {sents[k + 1]}", True
                if s.endswith(":"):
                    bullets = []
                    for nxt in lines[li + 1 :]:
                        if not nxt.startswith("• "):
                            break
                        bullets.append(nxt[2:].strip().rstrip(".;"))
                    if bullets:
                        s = f"{s} {'; '.join(bullets[:6])}."
                if len(s) >= 25 and not s.endswith("?"):  # skip FAQ headings
                    out.append((i, s))
    return out
