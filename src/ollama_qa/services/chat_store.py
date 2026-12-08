"""SQLite persistence layer for active and archived chat conversations."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CHAT_TITLE = "New Chat"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _summarize_title(question: str, max_length: int = 55) -> str:
    collapsed = " ".join(question.strip().split())
    if not collapsed:
        return DEFAULT_CHAT_TITLE
    if len(collapsed) <= max_length:
        return collapsed
    return f"{collapsed[: max_length - 3].rstrip()}..."


@dataclass(frozen=True)
class ChatSession:
    """Metadata describing a persisted chat conversation."""

    id: str
    title: str
    is_archived: bool
    created_at: str
    updated_at: str
    archived_at: str | None
    message_count: int = 0
    is_auto_named: bool = False


class SQLiteChatStore:
    """File-backed SQLite store for active and archived chat sessions."""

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
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    is_archived INTEGER NOT NULL DEFAULT 0,
                    is_auto_named INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    archived_at TEXT
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    stats_json TEXT,
                    sources_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (chat_id)
                        REFERENCES chats(id)
                        ON DELETE CASCADE
                );
                """
            )
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(chats)").fetchall()
            }
            if "is_auto_named" not in columns:
                conn.execute(
                    "ALTER TABLE chats ADD COLUMN is_auto_named INTEGER NOT NULL DEFAULT 0"
                )

    def create_chat(
        self,
        title: str = DEFAULT_CHAT_TITLE,
        *,
        chat_id: str | None = None,
    ) -> ChatSession:
        """Create and persist a new active chat session."""
        session_id = chat_id or str(uuid.uuid4())
        clean_title = title.strip() or DEFAULT_CHAT_TITLE
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chats (
                    id, title, is_archived, is_auto_named, created_at, updated_at, archived_at
                )
                VALUES (?, ?, 0, 0, ?, ?, NULL)
                """,
                (session_id, clean_title, now, now),
            )
        return ChatSession(
            id=session_id,
            title=clean_title,
            is_archived=False,
            created_at=now,
            updated_at=now,
            archived_at=None,
            message_count=0,
            is_auto_named=False,
        )

    def get_chat(self, chat_id: str) -> ChatSession | None:
        """Fetch a single chat session by ID, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.is_archived,
                    c.created_at,
                    c.updated_at,
                    c.archived_at,
                    COUNT(m.id) AS message_count,
                    c.is_auto_named
                FROM chats c
                LEFT JOIN chat_messages m ON m.chat_id = c.id
                WHERE c.id = ?
                GROUP BY c.id
                """,
                (chat_id,),
            ).fetchone()
        if row is None:
            return None
        return ChatSession(
            id=row[0],
            title=row[1],
            is_archived=bool(row[2]),
            created_at=row[3],
            updated_at=row[4],
            archived_at=row[5],
            message_count=int(row[6]),
            is_auto_named=bool(row[7]),
        )

    def list_chats(self, *, archived: bool = False) -> list[ChatSession]:
        """List active or archived chats ordered by most recently updated."""
        flag = 1 if archived else 0
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.is_archived,
                    c.created_at,
                    c.updated_at,
                    c.archived_at,
                    COUNT(m.id) AS message_count,
                    c.is_auto_named
                FROM chats c
                LEFT JOIN chat_messages m ON m.chat_id = c.id
                WHERE c.is_archived = ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.rowid DESC
                """,
                (flag,),
            ).fetchall()
        return [
            ChatSession(
                id=row[0],
                title=row[1],
                is_archived=bool(row[2]),
                created_at=row[3],
                updated_at=row[4],
                archived_at=row[5],
                message_count=int(row[6]),
                is_auto_named=bool(row[7]),
            )
            for row in rows
        ]

    def append_message(
        self,
        chat_id: str,
        *,
        role: str,
        content: str,
        stats: Mapping[str, Any] | None = None,
        sources: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Persist a chat message and auto-title new chats on the first user turn."""
        now = _utc_now()
        stats_json = json.dumps(dict(stats)) if stats else None
        sources_json = json.dumps([dict(s) for s in sources]) if sources else None

        with self._connect() as conn:
            row = conn.execute(
                "SELECT title FROM chats WHERE id = ?",
                (chat_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Chat '{chat_id}' does not exist.")

            conn.execute(
                """
                INSERT INTO chat_messages (
                    chat_id, role, content, stats_json, sources_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (chat_id, role, content, stats_json, sources_json, now),
            )

            current_title = row[0]
            new_title = (
                _summarize_title(content)
                if role == "user" and current_title == DEFAULT_CHAT_TITLE
                else current_title
            )
            conn.execute(
                "UPDATE chats SET title = ?, is_auto_named = 0, updated_at = ? WHERE id = ?",
                (new_title, now, chat_id),
            )

    def load_messages(self, chat_id: str) -> list[dict[str, Any]]:
        """Load ordered message dicts for ``chat_id``."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, stats_json, sources_json
                FROM chat_messages
                WHERE chat_id = ?
                ORDER BY id ASC
                """,
                (chat_id,),
            ).fetchall()

        messages: list[dict[str, Any]] = []
        for role, content, stats_json, sources_json in rows:
            entry: dict[str, Any] = {"role": role, "content": content}
            if stats_json:
                entry["stats"] = json.loads(stats_json)
            if sources_json:
                entry["sources"] = json.loads(sources_json)
            messages.append(entry)
        return messages

    def rename_chat(
        self,
        chat_id: str,
        title: str,
        *,
        mark_auto_named: bool = False,
        preserve_updated_at: bool = False,
    ) -> None:
        """Update a chat session's title."""
        clean_title = title.strip() or DEFAULT_CHAT_TITLE
        auto_flag = 1 if mark_auto_named else 0
        with self._connect() as conn:
            if preserve_updated_at:
                conn.execute(
                    "UPDATE chats SET title = ?, is_auto_named = ? WHERE id = ?",
                    (clean_title, auto_flag, chat_id),
                )
            else:
                conn.execute(
                    "UPDATE chats SET title = ?, is_auto_named = ?, updated_at = ? WHERE id = ?",
                    (clean_title, auto_flag, _utc_now(), chat_id),
                )

    def archive_chat(self, chat_id: str) -> None:
        """Mark a chat session as archived."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE chats
                SET is_archived = 1, archived_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (now, now, chat_id),
            )

    def unarchive_chat(self, chat_id: str) -> None:
        """Restore an archived chat session back to active."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE chats
                SET is_archived = 0, archived_at = NULL, updated_at = ?
                WHERE id = ?
                """,
                (now, chat_id),
            )

    def clear_messages(self, chat_id: str) -> None:
        """Delete all messages in ``chat_id`` and reset its title to default."""
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_messages WHERE chat_id = ?", (chat_id,))
            conn.execute(
                "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
                (DEFAULT_CHAT_TITLE, _utc_now(), chat_id),
            )

    def delete_chat(self, chat_id: str) -> None:
        """Permanently delete a chat and all of its persisted messages."""
        with self._connect() as conn:
            conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
