"""Runtime configuration, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

API_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEED_PATH = API_ROOT / "data" / "seed_corpus.json"
DEFAULT_LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_LLM_MODEL = "gemini-4-hydrogen"
CATEGORIES = ("rust", "python", "distributed-systems", "databases", "ai-ml")


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    engine_url: str = "http://127.0.0.1:8081"
    seed_corpus_path: Path = DEFAULT_SEED_PATH
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_threads: int | None = None  # ONNX Runtime intra-op threads; None = runtime default
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_api_key: str = ""
    llm_model: str = DEFAULT_LLM_MODEL
    llm_timeout_s: float = 20.0
    rag_rate_limit: int = 5
    ingest_rate_limit: int = 10
    rate_window_s: float = 60.0
    max_user_docs: int = 100
    cors_origins: list[str] = field(default_factory=lambda: ["*"])

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        origins = [o.strip() for o in env("CORS_ORIGINS", "*").split(",") if o.strip()]
        return cls(
            engine_url=env("ENGINE_URL", cls.engine_url).rstrip("/"),
            seed_corpus_path=Path(env("SEED_CORPUS_PATH", str(DEFAULT_SEED_PATH))),
            embed_model=env("EMBED_MODEL", cls.embed_model),
            embed_threads=_int_env("EMBED_THREADS", 0) or None,
            llm_base_url=env("LLM_BASE_URL", DEFAULT_LLM_BASE_URL) or DEFAULT_LLM_BASE_URL,
            llm_api_key=env("LLM_API_KEY", "").strip(),
            llm_model=env("LLM_MODEL", DEFAULT_LLM_MODEL) or DEFAULT_LLM_MODEL,
            rag_rate_limit=_int_env("RAG_RATE_LIMIT", cls.rag_rate_limit),
            ingest_rate_limit=_int_env("INGEST_RATE_LIMIT", cls.ingest_rate_limit),
            max_user_docs=_int_env("MAX_USER_DOCS", cls.max_user_docs),
            cors_origins=origins or ["*"],
        )
