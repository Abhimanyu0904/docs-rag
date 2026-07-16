"""Conversation storage. SQLite MVP behind a small interface (Postgres-swappable).

Path: .memory/conversations.sqlite3 (gitignored, local-only). stdlib sqlite3 — no deps.
A separate connection per call keeps it safe across the API's worker threads.
"""
import uuid
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from configs.settings import ROOT


@dataclass
class Conversation:
    id: str
    title: str | None
    created_at: str
    updated_at: str


@dataclass
class Message:
    id: str
    conversation_id: str
    role: str
    content: str
    mode: str | None
    created_at: str


@dataclass
class MessageSource:
    id: str
    message_id: str
    citation_number: int | None
    chunk_id: str | None
    library: str | None
    file_path: str | None
    github_url: str | None
    heading_path: str | None
    symbol: str | None
    created_at: str


DDL = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    mode TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
);

CREATE TABLE IF NOT EXISTS message_sources (
    id TEXT PRIMARY KEY,
    message_id TEXT NOT NULL,
    citation_number INTEGER,
    chunk_id TEXT,
    library TEXT,
    file_path TEXT,
    github_url TEXT,
    heading_path TEXT,
    symbol TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (message_id) REFERENCES messages(id)
);

CREATE TABLE IF NOT EXISTS conversation_summaries (
    conversation_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
);

CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, created_at);
CREATE INDEX IF NOT EXISTS idx_sources_msg ON message_sources(message_id);
"""

MEMORY_DIR = ROOT / ".memory"
DB_PATH = MEMORY_DIR / "conversations.sqlite3"

# Source fields we persist (references only — never the chunk's full text).
_SOURCE_FIELDS = ("citation_number", "chunk_id", "library", "file_path",
                  "github_url", "heading_path", "symbol")


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ConversationStore:
    """Interface. A PostgresConversationStore can implement the same methods later."""
    def create_conversation(self, title=None): raise NotImplementedError
    def get_conversation(self, conversation_id): raise NotImplementedError
    def list_conversations(self, limit=50): raise NotImplementedError
    def delete_conversation(self, conversation_id): raise NotImplementedError
    def add_message(self, conversation_id, role, content, mode=None): raise NotImplementedError
    def get_recent_messages(self, conversation_id, limit=8): raise NotImplementedError
    def get_messages(self, conversation_id): raise NotImplementedError
    def add_message_sources(self, message_id, sources): raise NotImplementedError
    def get_message_sources(self, message_id): raise NotImplementedError


class SQLiteConversationStore(ConversationStore):
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(DDL)

    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    # --- conversations ---
    def create_conversation(self, title: str | None = None) -> Conversation:
        cid, now = _uuid(), _now()
        with self._conn() as c:
            c.execute("INSERT INTO conversations(id,title,created_at,updated_at) "
                      "VALUES(?,?,?,?)", (cid, title, now, now))
        return Conversation(cid, title, now, now)

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM conversations WHERE id=?",
                          (conversation_id,)).fetchone()
        return Conversation(**r) if r else None

    def list_conversations(self, limit: int = 50) -> list[Conversation]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM conversations ORDER BY updated_at DESC "
                             "LIMIT ?", (limit,)).fetchall()
        return [Conversation(**r) for r in rows]

    def delete_conversation(self, conversation_id: str) -> None:
        with self._conn() as c:
            ids = [r["id"] for r in c.execute(
                "SELECT id FROM messages WHERE conversation_id=?",
                (conversation_id,)).fetchall()]
            for mid in ids:
                c.execute("DELETE FROM message_sources WHERE message_id=?", (mid,))
            c.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
            c.execute("DELETE FROM conversation_summaries WHERE conversation_id=?",
                      (conversation_id,))
            c.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))

    # --- messages ---
    def add_message(self, conversation_id: str, role: str, content: str,
                    mode: str | None = None) -> Message:
        mid, now = _uuid(), _now()
        with self._conn() as c:
            c.execute("INSERT INTO messages(id,conversation_id,role,content,mode,created_at)"
                      " VALUES(?,?,?,?,?,?)", (mid, conversation_id, role, content, mode, now))
            c.execute("UPDATE conversations SET updated_at=? WHERE id=?",
                      (now, conversation_id))
            # title from the first user message if not set
            if role == "user":
                row = c.execute("SELECT title FROM conversations WHERE id=?",
                                (conversation_id,)).fetchone()
                if row and not row["title"]:
                    c.execute("UPDATE conversations SET title=? WHERE id=?",
                              (content[:60], conversation_id))
        return Message(mid, conversation_id, role, content, mode, now)

    def get_messages(self, conversation_id: str) -> list[Message]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM messages WHERE conversation_id=? "
                             "ORDER BY created_at ASC", (conversation_id,)).fetchall()
        return [Message(**r) for r in rows]

    def get_recent_messages(self, conversation_id: str, limit: int = 8) -> list[Message]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM messages WHERE conversation_id=? "
                             "ORDER BY created_at DESC LIMIT ?",
                             (conversation_id, limit)).fetchall()
        return [Message(**r) for r in reversed(rows)]   # chronological

    # --- sources ---
    def add_message_sources(self, message_id: str, sources: list[dict]) -> None:
        if not sources:
            return
        now = _uuid  # noqa
        with self._conn() as c:
            for s in sources:
                c.execute(
                    "INSERT INTO message_sources(id,message_id,citation_number,chunk_id,"
                    "library,file_path,github_url,heading_path,symbol,created_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (_uuid(), message_id, s.get("citation_number") or s.get("n"),
                     s.get("chunk_id"), s.get("library"),
                     s.get("file_path") or s.get("file"), s.get("github_url") or s.get("url"),
                     s.get("heading_path") or s.get("heading"), s.get("symbol"), _now()))

    def get_message_sources(self, message_id: str) -> list[MessageSource]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM message_sources WHERE message_id=? "
                             "ORDER BY citation_number", (message_id,)).fetchall()
        return [MessageSource(**r) for r in rows]


_default: SQLiteConversationStore | None = None


def get_store() -> SQLiteConversationStore:
    """Process-wide default store (lazily created)."""
    global _default
    if _default is None:
        _default = SQLiteConversationStore()
    return _default
