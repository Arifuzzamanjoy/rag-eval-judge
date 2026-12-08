"""Lazy, shared loaders for the three small local models. Each loads once per process."""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
log = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=2)
def embedder(name: str):
    from sentence_transformers import SentenceTransformer

    log.info("loading embedding model %s", name)
    return SentenceTransformer(name, device="cpu")


@lru_cache(maxsize=2)
def reranker(name: str):
    from sentence_transformers import CrossEncoder

    log.info("loading re-ranker %s", name)
    return CrossEncoder(name, device="cpu")


def embed(name: str, texts: list[str], *, query: bool = False) -> np.ndarray:
    if query and "bge" in name.lower():
        texts = [BGE_QUERY_PREFIX + t for t in texts]
    vecs = embedder(name).encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
    )
    return np.asarray(vecs, dtype=np.float32)


def rerank_scores(name: str, query: str, passages: list[str]) -> np.ndarray:
    """Relevance probability in [0, 1] for each passage."""
    if not passages:
        return np.zeros(0, dtype=np.float32)
    logits = reranker(name).predict(
        [(query, p) for p in passages],
        batch_size=32,
        show_progress_bar=False,
        activation_fn=None,
    )
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float32)))


class NLI:
    """Natural-language-inference model: does a premise entail a hypothesis?"""

    def __init__(self, name: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        log.info("loading NLI model %s", name)
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.entail_idx = next(i for lab, i in labels.items() if lab.startswith("entail"))

    def entailment(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> np.ndarray:
        """P(entailment) for each (premise, hypothesis) pair."""
        out: list[float] = []
        torch = self._torch
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            enc = self.tok(
                [p for p, _ in batch],
                [h for _, h in batch],
                truncation="only_first",
                max_length=512,
                padding=True,
                return_tensors="pt",
            )
            with torch.inference_mode():
                probs = torch.softmax(self.model(**enc).logits, dim=-1)
            out.extend(probs[:, self.entail_idx].tolist())
        return np.asarray(out, dtype=np.float32)


@lru_cache(maxsize=1)
def nli(name: str) -> NLI:
    return NLI(name)
