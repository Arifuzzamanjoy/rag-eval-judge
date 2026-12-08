"""All tunable settings live here. Values come from environment variables or a `.env` file."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_prefix="RAGJUDGE_", extra="ignore"
    )

    # --- Language model (Meta Llama API by default; any OpenAI-compatible server works) ---
    llm_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("LLAMA_API_KEY", "RAGJUDGE_LLM_API_KEY")
    )
    llm_base_url: str = "https://api.llama.com/compat/v1"
    llm_model: str = "Llama-4-Maverick-17B-128E-Instruct-FP8"
    judge_model: str | None = None  # defaults to llm_model
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 3

    # --- Local models (downloaded once from Hugging Face, run on CPU) ---
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c"

    # --- Retrieval ---
    chunk_chars: int = 900
    chunk_overlap_chars: int = 150
    candidates: int = 30  # how many chunks hybrid search hands to the re-ranker
    context_chunks: int = 5  # how many chunks the answer is written from
    # re-ranker confidence under which we say "not in the document" (tuned on a dev set of
    # 20 questions kept separate from the benchmark, see README)
    abstain_below: float = 0.1

    # --- Judge ---
    support_threshold: float = 0.5

    # --- Paths ---
    corpus_dir: Path = ROOT / "data" / "corpus"
    index_dir: Path = ROOT / "data" / "index"
    benchmark_dir: Path = ROOT / "data" / "benchmark"
    reports_dir: Path = ROOT / "reports"

    @field_validator("llm_api_key")
    @classmethod
    def _normalise_meta_key(cls, v: str | None) -> str | None:
        # Meta keys look like "LLM|<app id>|<secret>". People often paste them with
        # underscores instead of pipes, so accept that form too.
        if not v:
            return None
        v = v.strip()
        m = re.fullmatch(r"LLM_(\d+)_([A-Za-z0-9\-]+)", v)
        return f"LLM|{m.group(1)}|{m.group(2)}" if m else v

    @property
    def effective_judge_model(self) -> str:
        return self.judge_model or self.llm_model


@lru_cache
def get_settings() -> Settings:
    return Settings()
