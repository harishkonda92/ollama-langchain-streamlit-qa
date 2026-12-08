"""SQLite persistence layer for chat-scoped active and archived RAG document chunks."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document

DEFAULT_CHAT_ID = "default"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class StoredDocument:
    """Metadata for a persisted RAG source document."""

    fingerprint: str
    filename: str
    chunk_count: int
    created_at: str
    chat_id: str = DEFAULT_CHAT_ID
    is_archived: bool = False
    archived_at: str | None = None


class SQLiteChunkStore:
    """File-backed SQLite store for parsed RAG chunks, scoped by ``chat_id``."""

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
            existing_table = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='rag_documents'"
            ).fetchone()

            if existing_table is None:
                self._create_tables(conn)
                return

            columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(rag_documents)").fetchall()
            }
            if "chat_id" in columns and "is_archived" in columns:
                return

            # Migrate legacy single-chat schema cleanly without losing stored chunks
            conn.executescript(
                """
                PRAGMA foreign_keys = OFF;
                ALTER TABLE rag_documents RENAME TO rag_documents_legacy;
                ALTER TABLE rag_chunks RENAME TO rag_chunks_legacy;
                """
            )
            self._create_tables(conn)
            conn.executescript(
                """
                INSERT INTO rag_documents (
                    chat_id, fingerprint, filename, chunk_count, is_archived, created_at, archived_at
                )
                SELECT 'default', fingerprint, filename, chunk_count, 0, created_at, NULL
                FROM rag_documents_legacy;

                INSERT INTO rag_chunks (
                    doc_chat_id, doc_fingerprint, source, page, chunk_index, content
                )
                SELECT 'default', doc_fingerprint, source, page, chunk_index, content
                FROM rag_chunks_legacy;

                DROP TABLE rag_chunks_legacy;
                DROP TABLE rag_documents_legacy;
                PRAGMA foreign_keys = ON;
                """
            )

    @staticmethod
    def _create_tables(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS rag_documents (
                chat_id TEXT NOT NULL DEFAULT 'default',
                fingerprint TEXT NOT NULL,
                filename TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                is_archived INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                archived_at TEXT,
                PRIMARY KEY (chat_id, fingerprint)
            );

            CREATE TABLE IF NOT EXISTS rag_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_chat_id TEXT NOT NULL DEFAULT 'default',
                doc_fingerprint TEXT NOT NULL,
                source TEXT NOT NULL,
                page INTEGER,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                FOREIGN KEY (doc_chat_id, doc_fingerprint)
                    REFERENCES rag_documents(chat_id, fingerprint)
                    ON DELETE CASCADE
            );
            """
        )

    def list_documents(
        self,
        chat_id: str = DEFAULT_CHAT_ID,
        *,
        include_archived: bool = False,
    ) -> list[StoredDocument]:
        """Return persisted documents for ``chat_id`` in insertion order."""
        archive_clause = "" if include_archived else "AND is_archived = 0"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT fingerprint, filename, chunk_count, created_at,
                       chat_id, is_archived, archived_at
                FROM rag_documents
                WHERE chat_id = ? {archive_clause}
                ORDER BY rowid ASC
                """,
                (chat_id,),
            ).fetchall()
        return [
            StoredDocument(
                fingerprint=row[0],
                filename=row[1],
                chunk_count=int(row[2]),
                created_at=row[3],
                chat_id=row[4],
                is_archived=bool(row[5]),
                archived_at=row[6],
            )
            for row in rows
        ]

    def has_fingerprint(
        self,
        fingerprint: str,
        chat_id: str = DEFAULT_CHAT_ID,
    ) -> bool:
        """Return True if ``fingerprint`` is already stored for ``chat_id``."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM rag_documents
                WHERE chat_id = ? AND fingerprint = ? AND is_archived = 0
                LIMIT 1
                """,
                (chat_id, fingerprint),
            ).fetchone()
        return row is not None

    def save_document(
        self,
        fingerprint: str,
        filename: str,
        chunks: Sequence[Document],
        *,
        chat_id: str = DEFAULT_CHAT_ID,
    ) -> None:
        """Persist a document and its chunks atomically for ``chat_id``."""
        created_at = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM rag_documents WHERE chat_id = ? AND fingerprint = ?",
                (chat_id, fingerprint),
            )
            conn.execute(
                """
                INSERT INTO rag_documents (
                    chat_id, fingerprint, filename, chunk_count,
                    is_archived, created_at, archived_at
                ) VALUES (?, ?, ?, ?, 0, ?, NULL)
                """,
                (chat_id, fingerprint, filename, len(chunks), created_at),
            )
            conn.executemany(
                """
                INSERT INTO rag_chunks (
                    doc_chat_id, doc_fingerprint, source, page, chunk_index, content
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chat_id,
                        fingerprint,
                        str(chunk.metadata.get("source", filename)),
                        chunk.metadata.get("page"),
                        int(chunk.metadata.get("chunk_index", idx)),
                        chunk.page_content,
                    )
                    for idx, chunk in enumerate(chunks, start=1)
                ],
            )

    def load_all_chunks(
        self,
        chat_id: str = DEFAULT_CHAT_ID,
        *,
        include_archived: bool = False,
    ) -> list[Document]:
        """Load persisted chunks for ``chat_id`` as LangChain ``Document`` instances."""
        archive_clause = "" if include_archived else "AND d.is_archived = 0"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT c.source, c.page, c.chunk_index, c.content
                FROM rag_chunks c
                INNER JOIN rag_documents d
                    ON d.chat_id = c.doc_chat_id
                    AND d.fingerprint = c.doc_fingerprint
                WHERE c.doc_chat_id = ? {archive_clause}
                ORDER BY c.id ASC
                """,
                (chat_id,),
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

    def corpus_fingerprint(
        self,
        chat_id: str = DEFAULT_CHAT_ID,
        *,
        include_archived: bool = False,
    ) -> str:
        """Compute a combined SHA-256 fingerprint across stored documents for ``chat_id``."""
        docs = self.list_documents(chat_id=chat_id, include_archived=include_archived)
        if not docs:
            return ""
        hasher = hashlib.sha256()
        for doc in sorted(docs, key=lambda item: (item.filename, item.fingerprint)):
            hasher.update(doc.fingerprint.encode("utf-8"))
            hasher.update(b":")
            hasher.update(doc.filename.encode("utf-8"))
            hasher.update(b":")
            hasher.update(b"1" if doc.is_archived else b"0")
            hasher.update(b"\x00")
        return hasher.hexdigest()

    def archive_documents(self, chat_id: str) -> int:
        """Mark all RAG documents belonging to ``chat_id`` as archived."""
        now = _utc_now()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE rag_documents
                SET is_archived = 1, archived_at = ?
                WHERE chat_id = ? AND is_archived = 0
                """,
                (now, chat_id),
            )
        return cursor.rowcount

    def unarchive_documents(self, chat_id: str) -> int:
        """Restore archived RAG documents belonging to ``chat_id`` back to active."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE rag_documents
                SET is_archived = 0, archived_at = NULL
                WHERE chat_id = ? AND is_archived = 1
                """,
                (chat_id,),
            )
        return cursor.rowcount

    def count_documents_by_chat(
        self,
        *,
        include_archived: bool = False,
    ) -> dict[str, int]:
        """Return a mapping of ``chat_id`` to persisted document count."""
        where_clause = "" if include_archived else "WHERE is_archived = 0"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT chat_id, COUNT(*)
                FROM rag_documents
                {where_clause}
                GROUP BY chat_id
                """
            ).fetchall()
        return {str(row[0]): int(row[1]) for row in rows}

    def clear(self, chat_id: str | None = None) -> None:
        """Remove persisted documents and chunks for ``chat_id`` (or all if None)."""
        with self._connect() as conn:
            if chat_id is None:
                conn.execute("DELETE FROM rag_chunks")
                conn.execute("DELETE FROM rag_documents")
            else:
                conn.execute("DELETE FROM rag_chunks WHERE doc_chat_id = ?", (chat_id,))
                conn.execute("DELETE FROM rag_documents WHERE chat_id = ?", (chat_id,))
