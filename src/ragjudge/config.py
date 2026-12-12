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
    # Llama 4 models take images, so the same API does the vision extraction
    llama_vision_model: str = "Llama-4-Maverick-17B-128E-Instruct-FP8"
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 3

    # --- Backend priority: the first one that passes its health check is used ---
    # selfhosted = your own OpenAI-compatible VLM server (e.g. vLLM + Qwen2.5-VL on a GPU)
    # llama      = Meta Llama API (settings above)
    # openrouter = last resort, always the cheapest suitable model under the price cap
    # offline    = OCR + rules for extraction, local NLI/extractive mode for Q&A
    backend_order: str = "selfhosted,llama,openrouter,offline"
    local_vlm_url: str | None = None
    local_vlm_model: str | None = None
    local_vlm_api_key: str | None = None
    openrouter_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "OPEN_ROUTER_KEY", "OPENROUTER_API_KEY", "RAGJUDGE_OPENROUTER_API_KEY"
        ),
    )
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # hard price cap, USD per 1M tokens; no model above it is ever selected
    openrouter_max_prompt_per_m: float = 0.50
    openrouter_max_completion_per_m: float = 1.50
    run_budget_usd: float = 2.0  # one benchmark run stops cleanly when it has spent this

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
    extract_dir: Path = ROOT / "data" / "extract"  # synthetic documents + ground truth
    cache_dir: Path = ROOT / "data" / "cache"  # OCR results, page renders
    fonts_dir: Path = ROOT / "data" / "fonts"
    db_path: Path = ROOT / "data" / "agent.db"  # approval queue + audit log
    sink_path: Path = ROOT / "data" / "downstream.db"  # the mock EMR/ERP

    # --- Document agent ---
    render_dpi: int = 200
    ocr_det_arch: str = "db_resnet50"
    ocr_reco_arch: str = "crnn_vgg16_bn"
    # a page with fewer real words than this in its text layer is treated as a scan
    min_text_layer_words: int = 15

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

    @property
    def backend_priority(self) -> list[str]:
        return [b.strip().lower() for b in self.backend_order.split(",") if b.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
