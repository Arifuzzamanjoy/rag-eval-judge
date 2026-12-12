"""Hybrid search: keyword (BM25) + meaning (embeddings), fused, then re-ranked.

Why both? Keyword search nails exact terms ("Nürburgring", "£250", "ADAS"); embedding
search catches paraphrases ("someone keyed my car" -> vandalism). Reciprocal Rank Fusion
combines the two lists without having to calibrate their scores against each other, and a
cross-encoder re-ranker reads each (question, passage) pair together for the final order.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from . import models
from .documents import Chunk

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9£%]+(?:[.,][0-9]+)*")
_STOP = set(
    "a an and are as at be by can do does for from has have how i if in is it its my of on or "
    "our so that the their them there these this to under up was we what when where which who "
    "will with would you your i'm i've".split()
)


def tokenize(text: str) -> list[str]:
    toks = _TOKEN.findall(text.lower().replace("'", ""))
    return [_stem(t) for t in toks if t not in _STOP]


def _stem(t: str) -> str:
    # tiny suffix stripper; good enough to match "claims"/"claim", "covered"/"cover"
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion over several ranked lists of item ids."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return scores


@dataclass
class Hit:
    chunk: Chunk
    score: float  # final score used for ordering (re-ranker probability if re-ranked)
    rerank: float | None = None
    ranks: dict[str, int] = field(default_factory=dict)


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embed_model: str):
        self.chunks = chunks
        self.vectors = vectors
        self.embed_model = embed_model
        docs = [tokenize(c.indexed_text) for c in chunks]
        self.bm25 = BM25Okapi(docs)
        self.df: dict[str, int] = {}
        for d in docs:
            for t in set(d):
                self.df[t] = self.df.get(t, 0) + 1

    # ------------------------------------------------------------ build / persist
    @classmethod
    def build(cls, chunks: list[Chunk], embed_model: str) -> Index:
        log.info("embedding %d chunks", len(chunks))
        vecs = models.embed(embed_model, [c.indexed_text for c in chunks])
        return cls(chunks, vecs, embed_model)

    def save(self, directory: Path, fingerprint: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        meta = {
            "fingerprint": fingerprint,
            "embed_model": self.embed_model,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        (directory / "chunks.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, fingerprint: str, embed_model: str) -> Index | None:
        meta_path = directory / "chunks.json"
        if not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != fingerprint or meta.get("embed_model") != embed_model:
            return None
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(chunks, np.load(directory / "vectors.npy"), embed_model)

    def rare_term_match(self, query: str, hits: list[Hit], max_df: int = 3) -> bool:
        """Does a rare, specific word from the question (a name, a title, a code) appear in
        the retrieved text? If so the passage is on topic even when the re-ranker, which was
        trained on web search queries, isn't confident."""
        rare = {t for t in tokenize(query) if len(t) >= 4 and 0 < self.df.get(t, 0) <= max_df}
        if not rare:
            return False
        return any(rare & set(tokenize(h.chunk.indexed_text)) for h in hits)

    # ------------------------------------------------------------------- search
    def bm25_ranking(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:n]
        return [int(i) for i in order if scores[i] > 0]

    def dense_ranking(self, query: str, n: int) -> list[int]:
        q = models.embed(self.embed_model, [query], query=True)[0]
        sims = self.vectors @ q
        return [int(i) for i in np.argsort(-sims)[:n]]

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        mode: str = "hybrid",
        candidates: int = 30,
        rerank_model: str | None = None,
    ) -> list[Hit]:
        rankings: dict[str, list[int]] = {}
        if mode in ("bm25", "hybrid"):
            rankings["bm25"] = self.bm25_ranking(query, candidates)
        if mode in ("dense", "hybrid"):
            rankings["dense"] = self.dense_ranking(query, candidates)
        if not rankings:
            raise ValueError(f"unknown search mode: {mode}")

        fused = rrf(list(rankings.values()))
        order = sorted(fused, key=fused.get, reverse=True)[:candidates]
        hits = [
            Hit(
                chunk=self.chunks[i],
                score=fused[i],
                ranks={name: r.index(i) + 1 for name, r in rankings.items() if i in r},
            )
            for i in order
        ]
        if rerank_model and hits:
            probs = models.rerank_scores(rerank_model, query, [h.chunk.indexed_text for h in hits])
            for h, p in zip(hits, probs):
                h.rerank = float(p)
                h.score = float(p)
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]
