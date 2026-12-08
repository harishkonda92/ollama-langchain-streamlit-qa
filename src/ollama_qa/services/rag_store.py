"""SQLite persistence layer for uploaded RAG document chunks and metadata."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document


@dataclass(frozen=True)
class StoredDocument:
    """Metadata for a persisted RAG source document."""

    fingerprint: str
    filename: str
    chunk_count: int
    created_at: str


class SQLiteChunkStore:
    """File-backed SQLite store for parsed RAG chunks and document fingerprints."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS rag_documents (
                    fingerprint TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rag_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_fingerprint TEXT NOT NULL,
                    source TEXT NOT NULL,
                    page INTEGER,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    FOREIGN KEY (doc_fingerprint)
                        REFERENCES rag_documents(fingerprint)
                        ON DELETE CASCADE
                );
                """
            )

    def list_documents(self) -> list[StoredDocument]:
        """Return all persisted documents in insertion order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT fingerprint, filename, chunk_count, created_at
                FROM rag_documents
                ORDER BY rowid ASC
                """
            ).fetchall()
        return [
            StoredDocument(
                fingerprint=row[0],
                filename=row[1],
                chunk_count=int(row[2]),
                created_at=row[3],
            )
            for row in rows
        ]

    def has_fingerprint(self, fingerprint: str) -> bool:
        """Return True if a document with ``fingerprint`` is already stored."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM rag_documents WHERE fingerprint = ? LIMIT 1",
                (fingerprint,),
            ).fetchone()
        return row is not None

    def save_document(
        self,
        fingerprint: str,
        filename: str,
        chunks: Sequence[Document],
    ) -> None:
        """Persist a document and its chunks atomically (replaces matching fingerprint)."""
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM rag_documents WHERE fingerprint = ?",
                (fingerprint,),
            )
            conn.execute(
                """
                INSERT INTO rag_documents (fingerprint, filename, chunk_count, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (fingerprint, filename, len(chunks), created_at),
            )
            conn.executemany(
                """
                INSERT INTO rag_chunks (
                    doc_fingerprint, source, page, chunk_index, content
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        fingerprint,
                        str(chunk.metadata.get("source", filename)),
                        chunk.metadata.get("page"),
                        int(chunk.metadata.get("chunk_index", idx)),
                        chunk.page_content,
                    )
                    for idx, chunk in enumerate(chunks, start=1)
                ],
            )

    def load_all_chunks(self) -> list[Document]:
        """Load all persisted chunks as LangChain ``Document`` instances."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source, page, chunk_index, content
                FROM rag_chunks
                ORDER BY id ASC
                """
            ).fetchall()

        documents: list[Document] = []
        for source, page, chunk_index, content in rows:
            metadata: dict[str, object] = {
                "source": source,
                "chunk_index": int(chunk_index),
            }
            if page is not None:
                metadata["page"] = int(page)
            documents.append(Document(page_content=content, metadata=metadata))
        return documents

    def corpus_fingerprint(self) -> str:
        """Compute a combined SHA-256 fingerprint across all stored documents."""
        docs = self.list_documents()
        if not docs:
            return ""
        hasher = hashlib.sha256()
        for doc in sorted(docs, key=lambda item: (item.filename, item.fingerprint)):
            hasher.update(doc.fingerprint.encode("utf-8"))
            hasher.update(b":")
            hasher.update(doc.filename.encode("utf-8"))
            hasher.update(b"\x00")
        return hasher.hexdigest()

    def clear(self) -> None:
        """Remove all persisted documents and chunks."""
        with self._connect() as conn:
            conn.execute("DELETE FROM rag_chunks")
            conn.execute("DELETE FROM rag_documents")
