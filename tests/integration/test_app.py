"""Integration tests for the Streamlit UI entrypoint (`app.py`)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from ollama_qa import config
from ollama_qa.services import ollama_service, rag_service

APP_PATH = str(Path(__file__).resolve().parents[2] / "app.py")


def _default_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> config.AppSettings:
    settings = config.AppSettings(
        ollama_base_url="http://localhost:11434",
        ollama_api_key=None,
        request_timeout=3.0,
        default_model="qwen2.5:7b",
        embedding_model="",
        temperature=0.7,
        stream_enabled=True,
        system_prompt=config.DEFAULT_SYSTEM_PROMPT,
        rag_chunk_size=800,
        rag_chunk_overlap=120,
        rag_top_k=4,
        rag_db_path=str(tmp_path / "rag_store.sqlite3"),
        rag_chroma_dir=str(tmp_path / "chroma_db"),
        langsmith_tracing=False,
        langsmith_configured=False,
    )
    monkeypatch.setattr(config, "load_settings", lambda env_path=None: settings)
    return settings


def test_app_renders_models_streams_qa_and_toggles_non_streaming(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _default_settings(monkeypatch, tmp_path)
    stream_calls: list[dict[str, Any]] = []
    invoke_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(
        ollama_service,
        "fetch_installed_models",
        lambda base_url, timeout=3.0, auth_headers=None: (
            ["qwen2.5:7b", "llama3.2:latest"],
            None,
        ),
    )

    def fake_stream_answer(
        question: str,
        *,
        model: str,
        temperature: float,
        base_url: str,
        history: list[dict[str, Any]],
        system_prompt: str,
        context: str = "",
        auth_headers: dict[str, str] | None = None,
        llm: Any = None,
    ) -> Iterator[str]:
        stream_calls.append(
            {
                "question": question,
                "model": model,
                "temperature": temperature,
                "base_url": base_url,
                "history": list(history),
                "system_prompt": system_prompt,
                "context": context,
                "llm": llm,
            }
        )
        yield "Streamlit "
        yield "streams "
        yield "answers!"

    def fake_invoke_answer(
        question: str,
        *,
        model: str,
        temperature: float,
        base_url: str,
        history: list[dict[str, Any]],
        system_prompt: str,
        context: str = "",
        auth_headers: dict[str, str] | None = None,
        llm: Any = None,
    ) -> str:
        invoke_calls.append(
            {
                "question": question,
                "model": model,
                "temperature": temperature,
                "history": list(history),
                "context": context,
            }
        )
        return "Non-streamed response."

    monkeypatch.setattr(ollama_service, "stream_answer", fake_stream_answer)
    monkeypatch.setattr(ollama_service, "invoke_answer", fake_invoke_answer)

    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception
    assert at.title[0].value == "Local Ollama Q&A Assistant"
    assert at.sidebar.selectbox[0].options == ["qwen2.5:7b", "llama3.2:latest"]
    assert at.sidebar.slider[0].value == pytest.approx(0.7)

    # Change model and temperature, then ask a streamed question
    at.sidebar.selectbox[0].set_value("llama3.2:latest")
    at.sidebar.slider[0].set_value(0.25)
    at.chat_input[0].set_value("How does streaming work?").run()

    assert not at.exception
    assert len(stream_calls) == 1
    assert stream_calls[0]["model"] == "llama3.2:latest"
    assert stream_calls[0]["temperature"] == pytest.approx(0.25)
    assert stream_calls[0]["question"] == "How does streaming work?"
    assert stream_calls[0]["history"] == []
    assert stream_calls[0]["llm"] is not None

    messages = at.session_state["messages"]
    assert len(messages) == 2
    assert messages[0] == {"role": "user", "content": "How does streaming work?"}
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == "Streamlit streams answers!"
    assert messages[1]["stats"]["mode"] == "streamed"
    assert messages[1]["stats"]["chunks"] == 3
    assert messages[1]["stats"]["words"] == 3

    # Toggle streaming OFF and ask a follow-up question
    stream_toggle = [t for t in at.sidebar.toggle if t.label == "Stream responses"][0]
    stream_toggle.set_value(False)
    at.chat_input[0].set_value("Now respond without streaming.").run()

    assert not at.exception
    assert len(invoke_calls) == 1
    assert len(invoke_calls[0]["history"]) == 2
    assert at.session_state["messages"][-1]["content"] == "Non-streamed response."
    assert at.session_state["messages"][-1]["stats"]["mode"] == "standard"

    # Clear conversation resets chat history
    clear_button = [b for b in at.sidebar.button if b.label == "Clear conversation"][0]
    clear_button.click().run()
    assert not at.exception
    assert at.session_state["messages"] == []


def test_app_reloads_persisted_rag_across_fresh_session_and_clears_kb(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _default_settings(monkeypatch, tmp_path)
    captured_context: list[str] = []

    monkeypatch.setattr(
        ollama_service,
        "fetch_installed_models",
        lambda base_url, timeout=3.0, auth_headers=None: (["qwen2.5:7b"], None),
    )

    def fake_stream_answer(question: str, **kwargs: Any) -> Iterator[str]:
        captured_context.append(kwargs.get("context", ""))
        yield "Based on [1], Ollama runs locally."

    monkeypatch.setattr(ollama_service, "stream_answer", fake_stream_answer)

    # Persist a document to disk beforehand (simulating an earlier session before browser refresh)
    rag_service.ingest_and_persist_files(
        [("notes.md", b"Ollama runs LLMs locally on port 11434.")],
        db_path=settings.rag_db_path,
        persist_directory=settings.rag_chroma_dir,
        base_url="http://localhost:11434",
    )

    # Brand-new AppTest session (like pressing F5 in browser) automatically loads from SQLite
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception
    assert at.session_state["rag_corpus"] is not None
    assert at.session_state["rag_corpus"].file_names == ("notes.md",)

    at.chat_input[0].set_value("Which port does Ollama use?").run()
    assert not at.exception
    assert len(captured_context) == 1
    assert "11434" in captured_context[0]
    assistant_msg = at.session_state["messages"][-1]
    assert len(assistant_msg["sources"]) == 1
    assert assistant_msg["sources"][0]["label"] == "notes.md"

    # Clicking "Clear Knowledge Base" removes persisted documents from disk and session
    clear_kb_btn = [b for b in at.sidebar.button if b.label == "Clear Knowledge Base"][0]
    clear_kb_btn.click().run()
    assert not at.exception
    assert at.session_state["rag_corpus"] is None
    assert (
        rag_service.load_persisted_corpus(
            db_path=settings.rag_db_path,
            persist_directory=settings.rag_chroma_dir,
            base_url="http://localhost:11434",
        )
        is None
    )


def test_app_shows_error_and_manual_input_when_ollama_unreachable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _default_settings(monkeypatch, tmp_path)
    monkeypatch.setattr(
        ollama_service,
        "fetch_installed_models",
        lambda base_url, timeout=3.0, auth_headers=None: (
            [],
            f"Could not connect to Ollama at {base_url}",
        ),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception
    assert len(at.sidebar.error) == 1
    assert "Could not connect to Ollama" in at.sidebar.error[0].value
    assert [t.label for t in at.sidebar.text_input] == [
        "Ollama Base URL",
        "Model name",
    ]


def test_app_handles_streaming_exception_gracefully(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _default_settings(monkeypatch, tmp_path)
    monkeypatch.setattr(
        ollama_service,
        "fetch_installed_models",
        lambda base_url, timeout=3.0, auth_headers=None: (["qwen2.5:7b"], None),
    )

    def failing_stream(*args: Any, **kwargs: Any) -> Iterator[str]:
        raise RuntimeError("model 'qwen2.5:7b' not found")
        yield ""  # pragma: no cover

    monkeypatch.setattr(ollama_service, "stream_answer", failing_stream)

    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    at.chat_input[0].set_value("Hello?").run()

    assert not at.exception
    assert any("Unable to get a response" in err.value for err in at.error)
    assert at.session_state["messages"] == [{"role": "user", "content": "Hello?"}]
