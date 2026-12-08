"""Unit tests for ollama_qa.services.rag_store."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from langchain_core.documents import Document

from ollama_qa.services.rag_store import SQLiteChunkStore


def test_sqlite_chunk_store_save_load_and_clear(tmp_path: Path) -> None:
    db_path = tmp_path / "rag_store.sqlite3"
    store = SQLiteChunkStore(db_path)

    assert store.list_documents() == []
    assert store.load_all_chunks() == []
    assert store.corpus_fingerprint() == ""

    chunks_a = [
        Document(
            page_content="Page one text",
            metadata={"source": "report.pdf", "page": 1, "chunk_index": 1},
        ),
        Document(
            page_content="Page two text",
            metadata={"source": "report.pdf", "page": 2, "chunk_index": 2},
        ),
    ]
    store.save_document("fp-a", "report.pdf", chunks_a)
    assert store.has_fingerprint("fp-a") is True
    assert store.has_fingerprint("fp-missing") is False

    docs = store.list_documents()
    assert len(docs) == 1
    assert docs[0].filename == "report.pdf"
    assert docs[0].chunk_count == 2

    loaded = store.load_all_chunks()
    assert len(loaded) == 2
    assert loaded[0].page_content == "Page one text"
    assert loaded[0].metadata == {"source": "report.pdf", "page": 1, "chunk_index": 1}
    assert loaded[1].metadata == {"source": "report.pdf", "page": 2, "chunk_index": 2}
    assert store.corpus_fingerprint() != ""

    # Re-opening from the same SQLite file preserves data
    reopened = SQLiteChunkStore(db_path)
    assert len(reopened.load_all_chunks()) == 2

    reopened.clear()
    assert reopened.list_documents() == []
    assert reopened.load_all_chunks() == []
    assert reopened.corpus_fingerprint() == ""


def test_sqlite_chunk_store_chat_scoping_and_archiving(tmp_path: Path) -> None:
    store = SQLiteChunkStore(tmp_path / "rag_store.sqlite3")
    store.save_document(
        "fp-1",
        "chat1.md",
        [Document(page_content="Chat one knowledge", metadata={"source": "chat1.md"})],
        chat_id="chat-1",
    )
    store.save_document(
        "fp-2",
        "chat2.md",
        [Document(page_content="Chat two knowledge", metadata={"source": "chat2.md"})],
        chat_id="chat-2",
    )

    assert [d.filename for d in store.list_documents("chat-1")] == ["chat1.md"]
    assert [d.filename for d in store.list_documents("chat-2")] == ["chat2.md"]

    archived_count = store.archive_documents("chat-1")
    assert archived_count == 1
    assert store.list_documents("chat-1", include_archived=False) == []
    assert store.load_all_chunks("chat-1", include_archived=False) == []

    archived_docs = store.list_documents("chat-1", include_archived=True)
    assert len(archived_docs) == 1
    assert archived_docs[0].is_archived is True
    assert len(store.load_all_chunks("chat-1", include_archived=True)) == 1
    # Chat 2 remains active and untouched
    assert [d.filename for d in store.list_documents("chat-2")] == ["chat2.md"]

    restored_count = store.unarchive_documents("chat-1")
    assert restored_count == 1
    assert [d.filename for d in store.list_documents("chat-1")] == ["chat1.md"]


def test_sqlite_chunk_store_migrates_legacy_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_rag.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE rag_documents (
                fingerprint TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE rag_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_fingerprint TEXT NOT NULL,
                source TEXT NOT NULL,
                page INTEGER,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL
            );
            INSERT INTO rag_documents VALUES ('legacy-fp', 'old.txt', 1, '2026-01-01T00:00:00Z');
            INSERT INTO rag_chunks (doc_fingerprint, source, page, chunk_index, content)
            VALUES ('legacy-fp', 'old.txt', NULL, 1, 'Legacy chunk content');
            """
        )

    migrated = SQLiteChunkStore(db_path)
    docs = migrated.list_documents(chat_id="default")
    assert len(docs) == 1
    assert docs[0].filename == "old.txt"
    chunks = migrated.load_all_chunks(chat_id="default")
    assert [c.page_content for c in chunks] == ["Legacy chunk content"]
