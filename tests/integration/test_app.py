"""Integration tests for the Streamlit UI entrypoint (`app.py`)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from ollama_qa import config
from ollama_qa.services import ollama_service, rag_service
from ollama_qa.services.chat_store import SQLiteChatStore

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
        chat_db_path=str(tmp_path / "chat_store.sqlite3"),
        langsmith_tracing=False,
        langsmith_configured=False,
    )
    monkeypatch.setattr(config, "load_settings", lambda env_path=None: settings)
    return settings


def test_app_renders_models_streams_qa_and_toggles_non_streaming(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _default_settings(monkeypatch, tmp_path)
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
    assert at.sidebar.selectbox[1].options == ["qwen2.5:7b", "llama3.2:latest"]
    assert at.sidebar.slider[0].value == pytest.approx(0.7)

    # Change model and temperature, then ask a streamed question
    at.sidebar.selectbox[1].set_value("llama3.2:latest")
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

    # Fresh session (browser refresh) reloads the persisted chat from SQLite
    reloaded = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not reloaded.exception
    assert len(reloaded.session_state["messages"]) == 2
    assert reloaded.session_state["messages"][1]["content"] == "Streamlit streams answers!"

    # Toggle streaming OFF and ask a follow-up question
    stream_toggle = [t for t in reloaded.sidebar.toggle if t.label == "Stream responses"][0]
    stream_toggle.set_value(False)
    reloaded.chat_input[0].set_value("Now respond without streaming.").run()

    assert not reloaded.exception
    assert len(invoke_calls) == 1
    assert len(invoke_calls[0]["history"]) == 2
    assert reloaded.session_state["messages"][-1]["content"] == "Non-streamed response."
    assert reloaded.session_state["messages"][-1]["stats"]["mode"] == "standard"

    # Clear conversation resets chat history in both UI and SQLite
    clear_button = [b for b in reloaded.sidebar.button if b.label == "Clear conversation"][0]
    clear_button.click().run()
    assert not reloaded.exception
    assert reloaded.session_state["messages"] == []
    active_id = reloaded.session_state["active_chat_id"]
    assert SQLiteChatStore(settings.chat_db_path).load_messages(active_id) == []


def test_app_archives_chat_with_rag_docs_views_restores_and_deletes(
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

    # Create a chat and persist a RAG doc attached to that chat
    chat_store = SQLiteChatStore(settings.chat_db_path)
    chat = chat_store.create_chat(title="Port Check")
    rag_service.ingest_and_persist_files(
        [("notes.md", b"Ollama runs LLMs locally on port 11434.")],
        db_path=settings.rag_db_path,
        persist_directory=settings.rag_chroma_dir,
        base_url="http://localhost:11434",
        chat_id=chat.id,
    )

    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception
    assert at.session_state["active_chat_id"] == chat.id
    assert at.session_state["rag_corpus"] is not None
    assert at.session_state["rag_corpus"].file_names == ("notes.md",)

    at.chat_input[0].set_value("Which port does Ollama use?").run()
    assert not at.exception
    assert "11434" in captured_context[0]

    # Archive the chat -> both chat and its RAG docs must be archived, opening a new clean chat
    archive_btn = [b for b in at.sidebar.button if b.label == "Archive Chat"][0]
    archive_btn.click().run()
    assert not at.exception

    new_active_id = at.session_state["active_chat_id"]
    assert new_active_id != chat.id
    assert at.session_state["messages"] == []
    assert at.session_state["rag_corpus"] is None

    archived_chats = chat_store.list_chats(archived=True)
    assert len(archived_chats) == 1
    assert archived_chats[0].id == chat.id
    archived_docs = rag_service.list_chat_documents(
        db_path=settings.rag_db_path, chat_id=chat.id, include_archived=True
    )
    assert len(archived_docs) == 1
    assert archived_docs[0].is_archived is True
    assert (
        rag_service.load_persisted_corpus(
            db_path=settings.rag_db_path,
            persist_directory=settings.rag_chroma_dir,
            base_url="http://localhost:11434",
            chat_id=chat.id,
        )
        is None
    )

    # View archived chat in read-only mode
    view_btn = [b for b in at.sidebar.button if b.label == "View"][0]
    view_btn.click().run()
    assert not at.exception
    assert at.session_state["viewing_archived_chat_id"] == chat.id
    assert any("Viewing archived chat" in info.value for info in at.info)

    # Restore archived chat -> restores both the chat and its archived RAG documents
    restore_btn = [b for b in at.sidebar.button if b.label == "Restore"][0]
    restore_btn.click().run()
    assert not at.exception
    assert at.session_state["active_chat_id"] == chat.id
    assert at.session_state["viewing_archived_chat_id"] is None
    assert len(at.session_state["messages"]) == 2
    assert at.session_state["rag_corpus"] is not None
    assert at.session_state["rag_corpus"].file_names == ("notes.md",)

    # Archive again, then permanently delete
    archive_btn = [b for b in at.sidebar.button if b.label == "Archive Chat"][0]
    archive_btn.click().run()
    delete_btn = [b for b in at.sidebar.button if b.label == "Delete"][0]
    delete_btn.click().run()
    assert not at.exception
    assert chat_store.get_chat(chat.id) is None
    assert (
        rag_service.list_chat_documents(
            db_path=settings.rag_db_path, chat_id=chat.id, include_archived=True
        )
        == []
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
