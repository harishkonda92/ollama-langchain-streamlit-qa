"""Unit tests for ollama_qa.config and `.env` loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from ollama_qa import config


def test_load_settings_defaults_without_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for var in (
        "OLLAMA_BASE_URL",
        "OLLAMA_API_KEY",
        "OLLAMA_REQUEST_TIMEOUT",
        "OLLAMA_DEFAULT_MODEL",
        "OLLAMA_EMBEDDING_MODEL",
        "OLLAMA_TEMPERATURE",
        "OLLAMA_STREAM_ENABLED",
        "OLLAMA_SYSTEM_PROMPT",
        "RAG_CHUNK_SIZE",
        "RAG_CHUNK_OVERLAP",
        "RAG_TOP_K",
        "RAG_DB_PATH",
        "RAG_CHROMA_DIR",
        "CHAT_DB_PATH",
        "LANGSMITH_TRACING",
        "LANGSMITH_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    settings = config.load_settings(env_path=empty_env)
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_api_key is None
    assert settings.has_ollama_api_key is False
    assert settings.auth_headers() == {}
    assert settings.temperature == pytest.approx(0.7)
    assert settings.stream_enabled is True
    assert settings.rag_chunk_size == 800
    assert settings.rag_chunk_overlap == 120
    assert settings.rag_top_k == 4
    assert settings.rag_db_path == "./rag_store.sqlite3"
    assert settings.rag_chroma_dir == "./chroma_db"
    assert settings.chat_db_path == "./chat_store.sqlite3"
    assert settings.langsmith_configured is False


def test_load_settings_from_dotenv_with_clamping_and_secrets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for var in (
        "OLLAMA_BASE_URL",
        "OLLAMA_API_KEY",
        "OLLAMA_TEMPERATURE",
        "OLLAMA_STREAM_ENABLED",
        "OLLAMA_DEFAULT_MODEL",
        "RAG_CHUNK_SIZE",
        "RAG_CHUNK_OVERLAP",
        "LANGSMITH_API_KEY",
        "LANGSMITH_TRACING",
    ):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "OLLAMA_BASE_URL=https://ollama.internal:11434/",
                "OLLAMA_API_KEY=super-secret-token",
                "OLLAMA_TEMPERATURE=9.5",
                "OLLAMA_STREAM_ENABLED=false",
                "OLLAMA_DEFAULT_MODEL=llama3.2:latest",
                "RAG_CHUNK_SIZE=500",
                "RAG_CHUNK_OVERLAP=900",
                "LANGSMITH_TRACING=true",
                "LANGSMITH_API_KEY=ls-secret-123",
            ]
        ),
        encoding="utf-8",
    )

    settings = config.load_settings(env_path=env_file)
    assert settings.ollama_base_url == "https://ollama.internal:11434"
    assert settings.has_ollama_api_key is True
    assert settings.auth_headers() == {"Authorization": "Bearer super-secret-token"}
    assert settings.temperature == pytest.approx(2.0)
    assert settings.stream_enabled is False
    assert settings.default_model == "llama3.2:latest"
    assert settings.rag_chunk_size == 500
    assert settings.rag_chunk_overlap == 499
    assert settings.langsmith_tracing is True
    assert settings.langsmith_configured is True
