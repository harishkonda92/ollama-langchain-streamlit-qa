"""Unit tests for ollama_qa.services.chat_store."""

from __future__ import annotations

from pathlib import Path

import pytest

from ollama_qa.services.chat_store import DEFAULT_CHAT_TITLE, SQLiteChatStore


def test_chat_store_lifecycle_and_archiving(tmp_path: Path) -> None:
    db_path = tmp_path / "chat_store.sqlite3"
    store = SQLiteChatStore(db_path)

    chat = store.create_chat()
    assert chat.title == DEFAULT_CHAT_TITLE
    assert chat.is_archived is False

    store.append_message(chat.id, role="user", content="What is LangChain?")
    store.append_message(
        chat.id,
        role="assistant",
        content="LangChain helps build LLM apps.",
        stats={"elapsed_s": 0.8, "words": 5, "chunks": 2, "mode": "streamed"},
        sources=[{"label": "notes.md", "snippet": "LangChain overview"}],
    )

    loaded_chat = store.get_chat(chat.id)
    assert loaded_chat is not None
    assert loaded_chat.title == "What is LangChain?"
    assert loaded_chat.message_count == 2

    messages = store.load_messages(chat.id)
    assert len(messages) == 2
    assert messages[0] == {"role": "user", "content": "What is LangChain?"}
    assert messages[1]["stats"]["mode"] == "streamed"
    assert messages[1]["sources"] == [{"label": "notes.md", "snippet": "LangChain overview"}]

    # Re-open SQLite DB (simulating app restart / refresh)
    reopened = SQLiteChatStore(db_path)
    assert len(reopened.list_chats(archived=False)) == 1
    assert len(reopened.load_messages(chat.id)) == 2

    # Archive & unarchive
    reopened.archive_chat(chat.id)
    assert reopened.list_chats(archived=False) == []
    archived = reopened.list_chats(archived=True)
    assert len(archived) == 1
    assert archived[0].is_archived is True
    assert archived[0].archived_at is not None

    reopened.unarchive_chat(chat.id)
    assert len(reopened.list_chats(archived=False)) == 1
    assert reopened.list_chats(archived=True) == []

    # Clear messages resets title
    reopened.clear_messages(chat.id)
    assert reopened.load_messages(chat.id) == []
    cleared = reopened.get_chat(chat.id)
    assert cleared is not None
    assert cleared.title == DEFAULT_CHAT_TITLE

    # Delete removes chat permanently
    reopened.delete_chat(chat.id)
    assert reopened.get_chat(chat.id) is None


def test_append_message_rejects_unknown_chat(tmp_path: Path) -> None:
    store = SQLiteChatStore(tmp_path / "chat_store.sqlite3")
    with pytest.raises(ValueError, match="does not exist"):
        store.append_message("missing-id", role="user", content="Hi")
