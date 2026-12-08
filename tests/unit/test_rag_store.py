"""Unit tests for ollama_qa.services.rag_store."""

from __future__ import annotations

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
