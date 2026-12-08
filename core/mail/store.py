"""Thread-safe local SQLite FTS5 cache for read-only email metadata and snippets (Stage 7B-2)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Iterable, Mapping

DEFAULT_MAIL_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "victor_mail.db"
MAX_BODY_CHARS = 8000

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_QUERY_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "any",
        "are",
        "check",
        "email",
        "emails",
        "find",
        "for",
        "from",
        "in",
        "inbox",
        "is",
        "latest",
        "look",
        "mail",
        "mails",
        "me",
        "my",
        "new",
        "of",
        "on",
        "recent",
        "search",
        "show",
        "summarize",
        "the",
        "to",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _build_fts_terms(query: str) -> list[str]:
    raw = _TOKEN_RE.findall(query or "")
    filtered = [t for t in raw if t.lower() not in _QUERY_STOPWORDS]
    tokens = filtered if filtered else raw
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            out.append(tok)
    return out[:10]


def _normalize_labels_json(labels: Any) -> str:
    if isinstance(labels, str):
        stripped = labels.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return json.dumps([str(x) for x in parsed if str(x).strip()], ensure_ascii=False)
            except Exception:
                pass
        return json.dumps([stripped] if stripped else [], ensure_ascii=False)
    if isinstance(labels, (list, tuple, set)):
        clean = [str(x).strip() for x in labels if str(x).strip()]
        return json.dumps(clean, ensure_ascii=False)
    return "[]"


def _parse_labels_json(raw: Any) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(str(raw))
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    return []


class MailStore:
    """Thread-safe pure-stdlib SQLite + FTS5 local read-only mail cache."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_MAIL_DB_PATH,
        *,
        max_body_chars: int = MAX_BODY_CHARS,
    ) -> None:
        raw_path = str(db_path)
        self.is_in_memory = raw_path == ":memory:" or raw_path.startswith("file::memory:")
        self.db_path = Path(raw_path) if not self.is_in_memory else Path(":memory:")
        if not self.is_in_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_body_chars = max(256, int(max_body_chars))
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            raw_path,
            check_same_thread=False,
            timeout=5.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("MailStore connection is closed.")
        return self._conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._require_conn()
            conn.execute("PRAGMA busy_timeout = 5000;")
            if not self.is_in_memory:
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    msg_id TEXT NOT NULL UNIQUE,
                    thread_id TEXT NOT NULL DEFAULT '',
                    sender TEXT NOT NULL DEFAULT '',
                    subject TEXT NOT NULL DEFAULT '',
                    received_at TEXT NOT NULL DEFAULT '',
                    snippet TEXT NOT NULL DEFAULT '',
                    body_text TEXT NOT NULL DEFAULT '',
                    labels_json TEXT NOT NULL DEFAULT '[]',
                    synced_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_msg_id ON messages(msg_id);
                CREATE INDEX IF NOT EXISTS idx_messages_received_at ON messages(received_at DESC);

                CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                    msg_id UNINDEXED,
                    sender,
                    subject,
                    snippet,
                    body_text,
                    tokenize = 'porter unicode61'
                );
                """
            )
            conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def count_messages(self) -> int:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute("SELECT COUNT(*) FROM messages;").fetchone()
            return int(row[0]) if row else 0

    def upsert_message(self, message: Mapping[str, Any]) -> bool:
        """Insert or update one cached read-only email record by msg_id. Returns True if newly inserted."""
        return self.upsert_messages([message])["inserted"] > 0

    def upsert_messages(self, messages: Iterable[Mapping[str, Any]]) -> dict[str, int]:
        """Deduplicate and upsert a batch of read-only email records inside one transaction."""
        now = _utc_now_iso()
        inserted = 0
        updated = 0
        with self._lock:
            conn = self._require_conn()
            for item in messages:
                msg_id = str(item.get("msg_id") or "").strip()
                if not msg_id:
                    continue
                thread_id = str(item.get("thread_id") or "").strip()
                sender = str(item.get("sender") or "").strip()
                subject = str(item.get("subject") or "").strip()
                received_at = str(item.get("received_at") or "").strip()
                snippet = str(item.get("snippet") or "").strip()
                raw_body = str(item.get("body_text") or "").strip()
                body_text = raw_body[: self.max_body_chars]
                labels_json = _normalize_labels_json(
                    item.get("labels_json") if "labels_json" in item else item.get("labels")
                )
                synced_at = str(item.get("synced_at") or now).strip() or now

                existing = conn.execute(
                    "SELECT id FROM messages WHERE msg_id = ?;",
                    (msg_id,),
                ).fetchone()
                if existing is not None:
                    conn.execute(
                        """
                        UPDATE messages
                        SET thread_id = ?, sender = ?, subject = ?, received_at = ?,
                            snippet = ?, body_text = ?, labels_json = ?, synced_at = ?
                        WHERE msg_id = ?;
                        """,
                        (thread_id, sender, subject, received_at, snippet, body_text, labels_json, synced_at, msg_id),
                    )
                    conn.execute("DELETE FROM messages_fts WHERE msg_id = ?;", (msg_id,))
                    updated += 1
                else:
                    conn.execute(
                        """
                        INSERT INTO messages
                            (msg_id, thread_id, sender, subject, received_at, snippet, body_text, labels_json, synced_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (msg_id, thread_id, sender, subject, received_at, snippet, body_text, labels_json, synced_at),
                    )
                    inserted += 1

                conn.execute(
                    "INSERT INTO messages_fts (msg_id, sender, subject, snippet, body_text) VALUES (?, ?, ?, ?, ?);",
                    (msg_id, sender, subject, snippet, body_text),
                )
            conn.commit()
        return {"inserted": inserted, "updated": updated, "total": self.count_messages()}

    def list_recent(self, *, limit: int = 5, sender: str | None = None) -> list[dict[str, Any]]:
        """Return recent cached emails ordered newest-first, optionally filtered by sender."""
        lim = max(1, min(20, int(limit)))
        clean_sender = (sender or "").strip().lower()
        with self._lock:
            conn = self._require_conn()
            if clean_sender:
                rows = conn.execute(
                    """
                    SELECT msg_id, thread_id, sender, subject, received_at, snippet, body_text, labels_json, synced_at
                    FROM messages
                    WHERE LOWER(sender) LIKE ?
                    ORDER BY received_at DESC, id DESC
                    LIMIT ?;
                    """,
                    (f"%{clean_sender}%", lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT msg_id, thread_id, sender, subject, received_at, snippet, body_text, labels_json, synced_at
                    FROM messages
                    ORDER BY received_at DESC, id DESC
                    LIMIT ?;
                    """,
                    (lim,),
                ).fetchall()
        return [self._row_to_dict(row, score=1.0) for row in rows]

    def search(
        self,
        query: str = "",
        *,
        sender: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search cached read-only emails via SQLite FTS5 bm25() with optional sender filter."""
        limit = max(1, min(20, int(top_k)))
        clean_sender = (sender or "").strip().lower()
        terms = _build_fts_terms(query)
        if not terms:
            if clean_sender:
                return self.list_recent(limit=limit, sender=clean_sender)
            return []

        match_and = " AND ".join(f'"{t}"' for t in terms)
        match_or = " OR ".join(f'"{t}"' for t in terms)

        with self._lock:
            conn = self._require_conn()
            rows = self._run_fts(conn, match_and, clean_sender, limit)
            if not rows and len(terms) > 1:
                rows = self._run_fts(conn, match_or, clean_sender, limit)
        return [
            self._row_to_dict(
                row,
                score=round(-float(row["score"]), 4) if row["score"] is not None else 0.0,
            )
            for row in rows
        ]

    @staticmethod
    def _run_fts(
        conn: sqlite3.Connection,
        match_expr: str,
        clean_sender: str,
        limit: int,
    ) -> list[sqlite3.Row]:
        if clean_sender:
            return conn.execute(
                """
                SELECT m.msg_id, m.thread_id, m.sender, m.subject, m.received_at,
                       m.snippet, m.body_text, m.labels_json, m.synced_at,
                       bm25(messages_fts) AS score
                FROM messages_fts
                JOIN messages m ON m.msg_id = messages_fts.msg_id
                WHERE messages_fts MATCH ?
                  AND LOWER(m.sender) LIKE ?
                ORDER BY score ASC, m.received_at DESC
                LIMIT ?;
                """,
                (match_expr, f"%{clean_sender}%", limit),
            ).fetchall()
        return conn.execute(
            """
            SELECT m.msg_id, m.thread_id, m.sender, m.subject, m.received_at,
                   m.snippet, m.body_text, m.labels_json, m.synced_at,
                   bm25(messages_fts) AS score
            FROM messages_fts
            JOIN messages m ON m.msg_id = messages_fts.msg_id
            WHERE messages_fts MATCH ?
            ORDER BY score ASC, m.received_at DESC
            LIMIT ?;
            """,
            (match_expr, limit),
        ).fetchall()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row, *, score: float) -> dict[str, Any]:
        return {
            "msg_id": str(row["msg_id"]),
            "thread_id": str(row["thread_id"]),
            "sender": str(row["sender"]),
            "subject": str(row["subject"]),
            "received_at": str(row["received_at"]),
            "snippet": " ".join(str(row["snippet"] or "").split()),
            "body_text": str(row["body_text"] or ""),
            "labels": _parse_labels_json(row["labels_json"]),
            "synced_at": str(row["synced_at"]),
            "score": score,
            "source": "mail",
        }

    @staticmethod
    def format_context_block(items: list[dict[str, Any]], *, max_chars: int = 2400) -> str:
        """Render retrieved cached emails into bounded plain-text context for local-only LLM framing."""
        if not items:
            return ""
        parts: list[str] = []
        used = 0
        for idx, item in enumerate(items, start=1):
            sender = str(item.get("sender") or "unknown").strip()
            subject = str(item.get("subject") or "(no subject)").strip()
            received = str(item.get("received_at") or "").strip()
            excerpt = str(item.get("body_text") or item.get("snippet") or "").strip()
            excerpt = " ".join(excerpt.split())
            if len(excerpt) > 500:
                excerpt = f"{excerpt[:497].rstrip()}..."
            entry = (
                f"[{idx}] From: {sender} | Subject: {subject}"
                + (f" | Date: {received}" if received else "")
                + f"\n{excerpt}"
            )
            if used + len(entry) + 2 > max_chars:
                remaining = max_chars - used - 2
                if remaining > 48:
                    parts.append(f"{entry[:remaining - 3].rstrip()}...")
                break
            parts.append(entry)
            used += len(entry) + 2
        return "\n\n".join(parts)
