"""One object that wires documents -> search -> answer -> judge together."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .answer import Answer, Answerer
from .config import Settings, get_settings
from .documents import chunk_pages, file_fingerprint, load_any
from .judge import Judge, Verdict
from .llm import make_client
from .retrieval import Hit, Index

log = logging.getLogger(__name__)

SUPPORTED = (".pdf", ".txt", ".md")


@dataclass
class Result:
    answer: Answer
    verdict: Verdict
    timings_ms: dict[str, int]

    def to_dict(self) -> dict:
        a = self.answer
        return {
            "question": a.question,
            "answer": a.text,
            "mode": a.mode,
            "declined": a.abstained,
            "note": a.note,
            "cited": a.cited,
            "sources": [
                {
                    "n": i,
                    "doc": h.chunk.doc_id,
                    "page": h.chunk.page,
                    "section": h.chunk.section,
                    "text": h.chunk.text,
                    "relevance": None if h.rerank is None else round(h.rerank, 4),
                    "cited": i in a.cited,
                }
                for i, h in enumerate(a.sources, 1)
            ],
            "check": self.verdict.to_dict(),
            "timings_ms": self.timings_ms,
        }


class Pipeline:
    def __init__(self, settings: Settings | None = None, *, use_llm: bool = True):
        self.s = settings or get_settings()
        llm = make_client(self.s) if use_llm else None
        judge_llm = make_client(self.s, model=self.s.effective_judge_model) if use_llm else None
        self.answerer = Answerer(self.s.rerank_model, llm, self.s.abstain_below)
        self.judge = Judge(self.s.nli_model, judge_llm, self.s.support_threshold)
        self.index: Index | None = None
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- corpus
    def corpus_files(self) -> list[Path]:
        d = self.s.corpus_dir
        return sorted(p for p in d.glob("*") if p.suffix.lower() in SUPPORTED) if d.exists() else []

    def load_index(self, *, force: bool = False) -> Index:
        with self._lock:
            files = self.corpus_files()
            if not files:
                raise FileNotFoundError(
                    f"No documents in {self.s.corpus_dir}. Run `ragjudge fetch-demo` or add a PDF."
                )
            fp = file_fingerprint(files)
            idx = None if force else Index.load(self.s.index_dir, fp, self.s.embed_model)
            if idx is None:
                t = time.perf_counter()
                pages = [pg for f in files for pg in load_any(f)]
                chunks = chunk_pages(pages, self.s.chunk_chars, self.s.chunk_overlap_chars)
                idx = Index.build(chunks, self.s.embed_model)
                idx.save(self.s.index_dir, fp)
                log.info("indexed %d chunks in %.1fs", len(chunks), time.perf_counter() - t)
            self.index = idx
            return idx

    # ------------------------------------------------------------------ query
    def retrieve(self, question: str, *, mode: str = "hybrid", rerank: bool = True) -> list[Hit]:
        idx = self.index or self.load_index()
        return idx.search(
            question,
            k=self.s.context_chunks,
            mode=mode,
            candidates=self.s.candidates,
            rerank_model=self.s.rerank_model if rerank else None,
        )

    def ask(self, question: str, *, check: bool = True, reference: str | None = None) -> Result:
        question = question.strip()
        if not question:
            raise ValueError("question is empty")
        t0 = time.perf_counter()
        hits = self.retrieve(question)
        t1 = time.perf_counter()
        on_topic = self.index.rare_term_match(question, hits)
        ans = self.answerer.answer(question, hits, on_topic=on_topic)
        t2 = time.perf_counter()
        if check:
            verdict = self.judge.evaluate(
                question,
                ans.text,
                [h.chunk.text for h in hits],
                abstained=ans.abstained,
                reference=reference,
            )
        else:
            verdict = Verdict("unchecked", None, [], "", [])
        t3 = time.perf_counter()
        ms = lambda a, b: int((b - a) * 1000)  # noqa: E731
        return Result(
            ans,
            verdict,
            {"search": ms(t0, t1), "answer": ms(t1, t2), "check": ms(t2, t3), "total": ms(t0, t3)},
        )

    # ----------------------------------------------------------------- status
    def status(self) -> dict:
        reason = self.answerer.llm_disabled_reason or self.judge.llm_disabled_reason
        configured = self.answerer.llm is not None
        return {
            "documents": [p.name for p in self.corpus_files()],
            "chunks": len(self.index.chunks) if self.index else 0,
            "llm": {
                "configured": configured,
                "active": configured and reason is None,
                "model": self.s.llm_model if configured else None,
                "reason": reason,
            },
            "models": {
                "embedding": self.s.embed_model,
                "reranker": self.s.rerank_model,
                "nli": self.s.nli_model,
            },
        }

    def probe_llm(self) -> None:
        """Check the LLM once at start-up so the UI can say up front which mode we're in."""
        client = self.answerer.llm
        if client is None:
            return
        ok, msg = client.health()
        if not ok:
            self.answerer.llm_disabled_reason = msg
            self.judge.llm_disabled_reason = msg
            log.warning("LLM disabled: %s", msg)
        else:
            log.info("LLM %s", msg)
