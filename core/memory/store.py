"""Thread-safe pure-stdlib SQLite store for persistent memory, turns, and tasks."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Sequence

DEFAULT_MEMORY_DB_PATH = Path("data") / "victor_memory.db"
_CURRENT_SCHEMA_VERSION = 3
ALLOWED_TURN_SOURCES = frozenset({"user", "model", "web", "tool", "mail", "local_rag"})
_WORD_RE = re.compile(r"[a-z0-9]+")
_MEMORY_STOPWORDS = frozenset(
    {
        "about",
        "am",
        "an",
        "and",
        "any",
        "app",
        "are",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "current",
        "currently",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "give",
        "has",
        "have",
        "here",
        "how",
        "in",
        "is",
        "it",
        "its",
        "just",
        "know",
        "me",
        "music",
        "my",
        "now",
        "of",
        "on",
        "or",
        "play",
        "playing",
        "please",
        "should",
        "show",
        "song",
        "tell",
        "that",
        "the",
        "there",
        "this",
        "to",
        "track",
        "use",
        "was",
        "were",
        "what",
        "whats",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
        "you",
        "your",
    }
)
_SELF_MEMORY_QUERY_RE = re.compile(
    r"(?:\babout\s+me\b|\bdo\s+you\s+remember\b|\bwhat\s+do\s+you\s+(?:know|remember)\b|"
    r"\bwho\s+am\s+i\b|\bremember\s+about\s+me\b|\bwhat(?:'s|s|\s+is|\s+are)?\s+my\b|"
    r"\bmy\s+(?:laptop|pc|computer|gpu|cpu|ram|specs|setup|system|name|age|job|work|"
    r"city|home|favorite|editor|theme|language|preferences?|details?|info|profile)\b)",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _normalize_fact_key(key: str) -> str:
    return re.sub(r"\s+", " ", (key or "").strip()).lower()


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _fact_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "key": str(row["key"]),
        "value": str(row["value"]),
        "category": str(row["category"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def _turn_from_row(row: sqlite3.Row) -> dict[str, Any]:
    raw_tools = str(row["tools_json"] or "[]")
    try:
        parsed_tools = json.loads(raw_tools)
        if not isinstance(parsed_tools, list):
            parsed_tools = []
    except json.JSONDecodeError:
        parsed_tools = []
    row_keys = row.keys() if hasattr(row, "keys") else ()
    raw_source = str(row["source"]).strip().lower() if ("source" in row_keys and row["source"]) else "user"
    return {
        "id": int(row["id"]),
        "user_text": str(row["user_text"]),
        "assistant_text": str(row["assistant_text"]),
        "route": str(row["route"]),
        "source": raw_source if raw_source in ALLOWED_TURN_SOURCES else "user",
        "latency_ms": float(row["latency_ms"]),
        "tools": parsed_tools,
        "tools_json": raw_tools,
        "created_at": str(row["created_at"]),
    }


def _task_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "title": str(row["title"]),
        "status": str(row["status"]),
        "due_hint": str(row["due_hint"] or ""),
        "created_at": str(row["created_at"]),
        "completed_at": str(row["completed_at"]) if row["completed_at"] is not None else None,
    }


def _normalize_date_iso(raw: str) -> str:
    clean = (raw or "").strip()
    try:
        dt = datetime.strptime(clean, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date '{raw}'; expected YYYY-MM-DD.") from exc
    return dt.strftime("%Y-%m-%d")


def _meeting_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "date_iso": str(row["date_iso"]),
        "time_str": str(row["time_str"] or ""),
        "title": str(row["title"]),
        "created_by": str(row["created_by"] or "user"),
        "created_at": str(row["created_at"]),
    }


class MemoryStore:
    """Thread-safe local SQLite store for durable facts, turn logs, and personal tasks."""

    def __init__(self, db_path: str | Path = DEFAULT_MEMORY_DB_PATH) -> None:
        raw_path = str(db_path)
        self.is_in_memory = raw_path == ":memory:" or raw_path.startswith("file::memory:")
        self.db_path = Path(raw_path) if not self.is_in_memory else Path(":memory:")
        if not self.is_in_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            raw_path,
            check_same_thread=False,
            timeout=5.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_and_migrate()

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("MemoryStore connection is closed.")
        return self._conn

    def _configure_and_migrate(self) -> None:
        with self._lock:
            conn = self._require_conn()
            conn.execute("PRAGMA busy_timeout = 5000;")
            if not self.is_in_memory:
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )
            row = conn.execute("SELECT MAX(version) AS v FROM schema_version;").fetchone()
            current_version = int(row["v"]) if (row is not None and row["v"] is not None) else 0
            if current_version < 1:
                self._apply_v1_schema(conn)
            if current_version < 2:
                self._apply_v2_schema(conn)
            if current_version < 3:
                self._apply_v3_schema(conn)
            conn.commit()

    def _apply_v1_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL UNIQUE,
                value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_facts_updated_at ON facts(updated_at DESC, id DESC);

            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_text TEXT NOT NULL,
                assistant_text TEXT NOT NULL,
                route TEXT NOT NULL,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                tools_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_turns_created_at ON turns(created_at DESC, id DESC);

            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open', 'done')),
                due_hint TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                completed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_tasks_status_id ON tasks(status, id DESC);
            """
        )
        conn.execute(
            "INSERT OR REPLACE INTO schema_version(version, applied_at) VALUES (?, ?);",
            (1, _utc_now_iso()),
        )

    def _apply_v2_schema(self, conn: sqlite3.Connection) -> None:
        if not self.is_in_memory:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
        cols = {str(r["name"]).lower() for r in conn.execute("PRAGMA table_info(turns);").fetchall()}
        if "source" not in cols:
            conn.execute("ALTER TABLE turns ADD COLUMN source TEXT NOT NULL DEFAULT 'user';")
        conn.execute(
            "INSERT OR REPLACE INTO schema_version(version, applied_at) VALUES (?, ?);",
            (2, _utc_now_iso()),
        )

    def _apply_v3_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS calendar_meetings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date_iso TEXT NOT NULL,
                time_str TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                created_by TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_calendar_meetings_date
                ON calendar_meetings(date_iso, time_str, id);
            """
        )
        conn.execute(
            "INSERT OR REPLACE INTO schema_version(version, applied_at) VALUES (?, ?);",
            (_CURRENT_SCHEMA_VERSION, _utc_now_iso()),
        )

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._conn is None

    def get_journal_mode(self) -> str:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def save_fact(
        self,
        key: str,
        value: str,
        *,
        category: str = "general",
    ) -> dict[str, Any]:
        """Insert or update a durable user fact keyed by normalized label."""
        norm_key = _normalize_fact_key(key)
        clean_value = re.sub(r"\s+", " ", (value or "").strip())
        clean_category = re.sub(r"\s+", " ", (category or "general").strip()).lower() or "general"
        if not norm_key:
            raise ValueError("Fact key cannot be empty.")
        if not clean_value:
            raise ValueError("Fact value cannot be empty.")

        now = _utc_now_iso()
        with self._lock:
            conn = self._require_conn()
            conn.execute(
                """
                INSERT INTO facts(key, value, category, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    updated_at = excluded.updated_at;
                """,
                (norm_key, clean_value, clean_category, now, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, key, value, category, created_at, updated_at FROM facts WHERE key = ?;",
                (norm_key,),
            ).fetchone()
            assert row is not None
            return _fact_from_row(row)

    def list_facts(self, *, query: str = "", limit: int = 50) -> list[dict[str, Any]]:
        """List saved facts ordered most-recently-updated first, optionally filtered."""
        bounded_limit = max(1, min(200, int(limit)))
        clean_query = (query or "").strip()
        with self._lock:
            conn = self._require_conn()
            if clean_query:
                like = f"%{_escape_like(clean_query.lower())}%"
                rows = conn.execute(
                    """
                    SELECT id, key, value, category, created_at, updated_at
                    FROM facts
                    WHERE lower(key) LIKE ? ESCAPE '\\'
                       OR lower(value) LIKE ? ESCAPE '\\'
                       OR lower(category) LIKE ? ESCAPE '\\'
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?;
                    """,
                    (like, like, like, bounded_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, key, value, category, created_at, updated_at
                    FROM facts
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?;
                    """,
                    (bounded_limit,),
                ).fetchall()
            return [_fact_from_row(r) for r in rows]

    def search_facts(self, query: str = "", *, limit: int = 20) -> list[dict[str, Any]]:
        """Alias for list_facts filtered by keyword."""
        return self.list_facts(query=query, limit=limit)

    def delete_fact(self, fact_id: int) -> bool:
        """Delete one fact by primary key id."""
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute("DELETE FROM facts WHERE id = ?;", (int(fact_id),))
            conn.commit()
            return cur.rowcount > 0

    def forget_facts(self, topic_or_id: str | int) -> int:
        """Delete fact(s) matching id, exact normalized key, or substring on key/value."""
        if isinstance(topic_or_id, int):
            return 1 if self.delete_fact(topic_or_id) else 0

        raw = (topic_or_id or "").strip()
        if not raw:
            return 0

        with self._lock:
            conn = self._require_conn()
            if raw.isdigit():
                cur = conn.execute("DELETE FROM facts WHERE id = ?;", (int(raw),))
                conn.commit()
                if cur.rowcount > 0:
                    return int(cur.rowcount)

            norm_key = _normalize_fact_key(raw)
            cur = conn.execute("DELETE FROM facts WHERE key = ?;", (norm_key,))
            if cur.rowcount > 0:
                conn.commit()
                return int(cur.rowcount)

            escaped = _escape_like(norm_key)
            if not escaped.replace("\\", ""):
                return 0
            like = f"%{escaped}%"
            cur = conn.execute(
                """
                DELETE FROM facts
                WHERE lower(key) LIKE ? ESCAPE '\\'
                   OR lower(value) LIKE ? ESCAPE '\\';
                """,
                (like, like),
            )
            conn.commit()
            return int(cur.rowcount)

    def clear_facts(self) -> int:
        """Remove all stored facts and return deleted count."""
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute("DELETE FROM facts;")
            conn.commit()
            return int(cur.rowcount)

    def log_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        route: str = "CONVERSATION",
        source: str = "user",
        latency_ms: float = 0.0,
        tools: Sequence[dict[str, Any] | str] | None = None,
    ) -> dict[str, Any]:
        """Persist one completed user/assistant turn with provenance source."""
        clean_user = (user_text or "").strip()
        clean_assistant = (assistant_text or "").strip()
        if not clean_user and not clean_assistant:
            raise ValueError("Cannot log an empty turn.")

        clean_source = (source or "user").strip().lower() or "user"
        if clean_source not in ALLOWED_TURN_SOURCES:
            raise ValueError(
                f"Unsupported turn source {source!r}; expected one of {sorted(ALLOWED_TURN_SOURCES)}."
            )

        tools_list = list(tools) if tools else []
        tools_json = json.dumps(tools_list, ensure_ascii=False)
        now = _utc_now_iso()

        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                """
                INSERT INTO turns(user_text, assistant_text, route, source, latency_ms, tools_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    clean_user,
                    clean_assistant,
                    str(route or "CONVERSATION"),
                    clean_source,
                    float(latency_ms),
                    tools_json,
                    now,
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, user_text, assistant_text, route, source, latency_ms, tools_json, created_at FROM turns WHERE id = ?;",
                (int(cur.lastrowid),),
            ).fetchone()
            assert row is not None
            return _turn_from_row(row)

    def list_turns(self, *, limit: int = 30) -> list[dict[str, Any]]:
        """Return recent persisted turns newest-first."""
        bounded_limit = max(1, min(200, int(limit)))
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                """
                SELECT id, user_text, assistant_text, route, source, latency_ms, tools_json, created_at
                FROM turns
                ORDER BY id DESC
                LIMIT ?;
                """,
                (bounded_limit,),
            ).fetchall()
            return [_turn_from_row(r) for r in rows]

    def clear_turns(self) -> int:
        """Delete all persisted turns."""
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute("DELETE FROM turns;")
            conn.commit()
            return int(cur.rowcount)

    def add_task(self, title: str, *, due_hint: str = "") -> dict[str, Any]:
        """Create a personal task/reminder with status='open'."""
        clean_title = re.sub(r"\s+", " ", (title or "").strip())
        clean_due = re.sub(r"\s+", " ", (due_hint or "").strip())
        if not clean_title:
            raise ValueError("Task title cannot be empty.")
        now = _utc_now_iso()
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                """
                INSERT INTO tasks(title, status, due_hint, created_at, completed_at)
                VALUES (?, 'open', ?, ?, NULL);
                """,
                (clean_title, clean_due, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, title, status, due_hint, created_at, completed_at FROM tasks WHERE id = ?;",
                (int(cur.lastrowid),),
            ).fetchone()
            assert row is not None
            return _task_from_row(row)

    def list_tasks(self, *, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """List personal tasks with open tasks prioritized before completed tasks."""
        bounded_limit = max(1, min(200, int(limit)))
        with self._lock:
            conn = self._require_conn()
            if status in ("open", "done"):
                rows = conn.execute(
                    """
                    SELECT id, title, status, due_hint, created_at, completed_at
                    FROM tasks
                    WHERE status = ?
                    ORDER BY id DESC
                    LIMIT ?;
                    """,
                    (status, bounded_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, title, status, due_hint, created_at, completed_at
                    FROM tasks
                    ORDER BY CASE WHEN status = 'open' THEN 0 ELSE 1 END, id DESC
                    LIMIT ?;
                    """,
                    (bounded_limit,),
                ).fetchall()
            return [_task_from_row(r) for r in rows]

    def toggle_task(self, task_id: int) -> dict[str, Any] | None:
        """Toggle task status between 'open' and 'done'."""
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT id, title, status, due_hint, created_at, completed_at FROM tasks WHERE id = ?;",
                (int(task_id),),
            ).fetchone()
            if row is None:
                return None
            new_status = "done" if str(row["status"]) == "open" else "open"
            completed_at = _utc_now_iso() if new_status == "done" else None
            conn.execute(
                "UPDATE tasks SET status = ?, completed_at = ? WHERE id = ?;",
                (new_status, completed_at, int(task_id)),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT id, title, status, due_hint, created_at, completed_at FROM tasks WHERE id = ?;",
                (int(task_id),),
            ).fetchone()
            assert updated is not None
            return _task_from_row(updated)

    def complete_task(self, target: str | int) -> dict[str, Any] | None:
        """Mark a task done by numeric id or case-insensitive title match."""
        raw = str(target or "").strip()
        if not raw:
            return None
        with self._lock:
            conn = self._require_conn()
            row: sqlite3.Row | None = None
            if isinstance(target, int) or raw.isdigit():
                row = conn.execute(
                    "SELECT id, title, status, due_hint, created_at, completed_at FROM tasks WHERE id = ?;",
                    (int(raw),),
                ).fetchone()
            if row is None:
                like = f"%{_escape_like(raw.lower())}%"
                row = conn.execute(
                    """
                    SELECT id, title, status, due_hint, created_at, completed_at
                    FROM tasks
                    WHERE lower(title) LIKE ? ESCAPE '\\'
                    ORDER BY CASE WHEN status = 'open' THEN 0 ELSE 1 END, id DESC
                    LIMIT 1;
                    """,
                    (like,),
                ).fetchone()
            if row is None:
                return None
            completed_at = str(row["completed_at"]) if row["status"] == "done" and row["completed_at"] else _utc_now_iso()
            conn.execute(
                "UPDATE tasks SET status = 'done', completed_at = ? WHERE id = ?;",
                (completed_at, int(row["id"])),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT id, title, status, due_hint, created_at, completed_at FROM tasks WHERE id = ?;",
                (int(row["id"]),),
            ).fetchone()
            assert updated is not None
            return _task_from_row(updated)

    def delete_task(self, task_id: int) -> bool:
        """Delete one task by id."""
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute("DELETE FROM tasks WHERE id = ?;", (int(task_id),))
            conn.commit()
            return cur.rowcount > 0

    def add_meeting(
        self,
        date_iso: str,
        title: str,
        *,
        time_str: str = "",
        created_by: str = "user",
    ) -> dict[str, Any]:
        """Persist a scheduled meeting anchored to YYYY-MM-DD."""
        norm_date = _normalize_date_iso(date_iso)
        clean_title = re.sub(r"\s+", " ", (title or "").strip())
        if not clean_title:
            raise ValueError("Meeting title cannot be empty.")
        clean_time = re.sub(r"\s+", " ", (time_str or "").strip())[:20]
        clean_by = re.sub(r"\s+", " ", (created_by or "user").strip()).lower()[:24] or "user"
        now = _utc_now_iso()
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                """
                INSERT INTO calendar_meetings(date_iso, time_str, title, created_by, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (norm_date, clean_time, clean_title, clean_by, now),
            )
            conn.commit()
            row = conn.execute(
                """
                SELECT id, date_iso, time_str, title, created_by, created_at
                FROM calendar_meetings WHERE id = ?;
                """,
                (int(cur.lastrowid),),
            ).fetchone()
            assert row is not None
            return _meeting_from_row(row)

    def list_meetings(
        self,
        *,
        date_iso: str | None = None,
        start_date_iso: str | None = None,
        end_date_iso: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List saved calendar meetings ordered chronologically."""
        bounded_limit = max(1, min(300, int(limit)))
        clauses: list[str] = []
        params: list[Any] = []
        if date_iso is not None and str(date_iso).strip():
            clauses.append("date_iso = ?")
            params.append(_normalize_date_iso(date_iso))
        else:
            if start_date_iso is not None and str(start_date_iso).strip():
                clauses.append("date_iso >= ?")
                params.append(_normalize_date_iso(start_date_iso))
            if end_date_iso is not None and str(end_date_iso).strip():
                clauses.append("date_iso <= ?")
                params.append(_normalize_date_iso(end_date_iso))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, date_iso, time_str, title, created_by, created_at
            FROM calendar_meetings
            {where_sql}
            ORDER BY date_iso ASC, time_str ASC, id ASC
            LIMIT ?;
        """
        params.append(bounded_limit)
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [_meeting_from_row(r) for r in rows]

    def delete_meeting(self, target: int | str) -> dict[str, Any] | None:
        """Delete a calendar meeting by numeric id or case-insensitive title match."""
        raw = str(target or "").strip()
        if not raw:
            return None
        with self._lock:
            conn = self._require_conn()
            row: sqlite3.Row | None = None
            if (isinstance(target, int) and not isinstance(target, bool)) or raw.isdigit():
                row = conn.execute(
                    """
                    SELECT id, date_iso, time_str, title, created_by, created_at
                    FROM calendar_meetings WHERE id = ?;
                    """,
                    (int(raw),),
                ).fetchone()
            if row is None:
                like = f"%{_escape_like(raw.lower())}%"
                row = conn.execute(
                    """
                    SELECT id, date_iso, time_str, title, created_by, created_at
                    FROM calendar_meetings
                    WHERE lower(title) LIKE ? ESCAPE '\\'
                    ORDER BY date_iso DESC, id DESC
                    LIMIT 1;
                    """,
                    (like,),
                ).fetchone()
            if row is None:
                return None
            deleted = _meeting_from_row(row)
            conn.execute("DELETE FROM calendar_meetings WHERE id = ?;", (deleted["id"],))
            conn.commit()
            return deleted

    def build_context_snippet(
        self,
        query: str,
        *,
        previous_query: str = "",
        max_chars: int = 600,
        max_facts: int = 8,
    ) -> str:
        """Build a <= max_chars fact snippet filtered by keyword relevance or self-memory recall."""
        if max_chars <= 0:
            return ""
        facts = self.list_facts(limit=50)
        if not facts:
            return ""

        combined_text = f"{query or ''} {previous_query or ''}".lower()
        query_tokens = {
            tok
            for tok in _WORD_RE.findall(combined_text)
            if len(tok) >= 2 and tok not in _MEMORY_STOPWORDS
        }

        ordered: list[dict[str, Any]] = []
        if query_tokens:
            scored: list[tuple[int, int, dict[str, Any]]] = []
            for idx, fact in enumerate(facts):
                fact_tokens = {
                    tok
                    for tok in _WORD_RE.findall(f"{fact['key']} {fact['value']}".lower())
                    if len(tok) >= 2 and tok not in _MEMORY_STOPWORDS
                }
                overlap = len(query_tokens & fact_tokens)
                if overlap > 0:
                    scored.append((overlap, -idx, fact))
            scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
            ordered = [item[2] for item in scored[:max_facts]]

        if not ordered:
            if _SELF_MEMORY_QUERY_RE.search(query or ""):
                ordered = facts[:max_facts]
            else:
                return ""

        lines: list[str] = []
        used = 0
        for fact in ordered:
            line = f"- {fact['key']}: {fact['value']}"
            sep_len = 1 if lines else 0
            if used + sep_len + len(line) <= max_chars:
                lines.append(line)
                used += sep_len + len(line)
                continue
            if not lines:
                clipped = line[: max(0, max_chars - 3)].rstrip()
                if max_chars >= 4 and len(line) > max_chars:
                    clipped = f"{clipped}..."
                else:
                    clipped = line[:max_chars]
                if clipped:
                    lines.append(clipped)
            break

        return "\n".join(lines)[:max_chars]

    def close(self) -> None:
        """Checkpoint WAL (if file-backed) and close the SQLite connection."""
        with self._lock:
            if self._conn is None:
                return
            try:
                if not self.is_in_memory:
                    try:
                        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    except sqlite3.Error:
                        pass
                self._conn.close()
            finally:
                self._conn = None

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
