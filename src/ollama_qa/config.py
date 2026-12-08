"""Environment-backed application configuration loaded from `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, accurate, and concise question-answering assistant. "
    "Answer clearly based on what you know, and say when you are unsure."
)
DEFAULT_REQUEST_TIMEOUT = 3.0
DEFAULT_RAG_CHUNK_SIZE = 800
DEFAULT_RAG_CHUNK_OVERLAP = 120
DEFAULT_RAG_TOP_K = 4
DEFAULT_RAG_DB_PATH = "./rag_store.sqlite3"
DEFAULT_RAG_CHROMA_DIR = "./chroma_db"
DEFAULT_CHAT_DB_PATH = "./chat_store.sqlite3"


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_float(
    raw: str | None,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = float(raw.strip())
        except ValueError:
            value = default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _parse_int(
    raw: str | None,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = int(raw.strip())
        except ValueError:
            value = default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def normalize_base_url(base_url: str | None) -> str:
    """Return a clean Ollama base URL without trailing slashes."""
    cleaned = (base_url or "").strip().rstrip("/")
    return cleaned or DEFAULT_OLLAMA_BASE_URL


@dataclass(frozen=True)
class AppSettings:
    """Typed runtime settings and secrets loaded from environment variables."""

    ollama_base_url: str
    ollama_api_key: str | None
    request_timeout: float
    default_model: str
    embedding_model: str
    temperature: float
    stream_enabled: bool
    system_prompt: str
    rag_chunk_size: int
    rag_chunk_overlap: int
    rag_top_k: int
    rag_db_path: str
    rag_chroma_dir: str
    chat_db_path: str
    langsmith_tracing: bool
    langsmith_configured: bool

    @property
    def has_ollama_api_key(self) -> bool:
        """Return True when an optional Ollama API key is set without exposing it."""
        return bool(self.ollama_api_key)

    def auth_headers(self) -> dict[str, str]:
        """Return HTTP Authorization headers when an API key is configured."""
        if not self.ollama_api_key:
            return {}
        return {"Authorization": f"Bearer {self.ollama_api_key}"}


def load_settings(env_path: str | Path | None = None) -> AppSettings:
    """Load `.env` (if present) and construct validated ``AppSettings``."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    api_key = (os.getenv("OLLAMA_API_KEY") or "").strip() or None
    langsmith_key = (os.getenv("LANGSMITH_API_KEY") or "").strip()
    system_prompt = (os.getenv("OLLAMA_SYSTEM_PROMPT") or "").strip() or DEFAULT_SYSTEM_PROMPT

    chunk_size = _parse_int(
        os.getenv("RAG_CHUNK_SIZE"), DEFAULT_RAG_CHUNK_SIZE, minimum=100, maximum=4000
    )
    chunk_overlap = _parse_int(
        os.getenv("RAG_CHUNK_OVERLAP"),
        DEFAULT_RAG_CHUNK_OVERLAP,
        minimum=0,
        maximum=max(0, chunk_size - 1),
    )
    rag_db_path = (os.getenv("RAG_DB_PATH") or "").strip() or DEFAULT_RAG_DB_PATH
    rag_chroma_dir = (os.getenv("RAG_CHROMA_DIR") or "").strip() or DEFAULT_RAG_CHROMA_DIR
    chat_db_path = (os.getenv("CHAT_DB_PATH") or "").strip() or DEFAULT_CHAT_DB_PATH

    return AppSettings(
        ollama_base_url=normalize_base_url(os.getenv("OLLAMA_BASE_URL")),
        ollama_api_key=api_key,
        request_timeout=_parse_float(
            os.getenv("OLLAMA_REQUEST_TIMEOUT"),
            DEFAULT_REQUEST_TIMEOUT,
            minimum=0.5,
            maximum=60.0,
        ),
        default_model=(os.getenv("OLLAMA_DEFAULT_MODEL") or "").strip(),
        embedding_model=(os.getenv("OLLAMA_EMBEDDING_MODEL") or "").strip(),
        temperature=_parse_float(
            os.getenv("OLLAMA_TEMPERATURE"),
            DEFAULT_TEMPERATURE,
            minimum=0.0,
            maximum=2.0,
        ),
        stream_enabled=_parse_bool(os.getenv("OLLAMA_STREAM_ENABLED"), True),
        system_prompt=system_prompt,
        rag_chunk_size=chunk_size,
        rag_chunk_overlap=chunk_overlap,
        rag_top_k=_parse_int(os.getenv("RAG_TOP_K"), DEFAULT_RAG_TOP_K, minimum=1, maximum=12),
        rag_db_path=rag_db_path,
        rag_chroma_dir=rag_chroma_dir,
        chat_db_path=chat_db_path,
        langsmith_tracing=_parse_bool(os.getenv("LANGSMITH_TRACING"), False),
        langsmith_configured=bool(langsmith_key),
    )
