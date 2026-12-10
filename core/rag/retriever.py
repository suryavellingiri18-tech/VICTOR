"""Local SQLite FTS5 Document Retriever for Stage 7B-1."""

from __future__ import annotations

from pathlib import Path
import re
import sqlite3
from typing import Any

from core.policy import PolicyEngine
from core.rag.indexer import DEFAULT_RAG_DB_PATH, LocalRAGIndexer, is_credential_filename

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_QUERY_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "documents",
        "files",
        "find",
        "for",
        "from",
        "in",
        "is",
        "look",
        "me",
        "my",
        "of",
        "on",
        "search",
        "the",
        "to",
    }
)


def _build_fts_terms(query: str) -> list[str]:
    raw = _TOKEN_RE.findall(query or "")
    filtered = [t for t in raw if t.lower() not in _QUERY_STOPWORDS]
    tokens = filtered if filtered else raw
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            out.append(tok)
    return out[:10]


class LocalRAGRetriever:
    """Read-only FTS5 search over locally indexed user documents."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_RAG_DB_PATH,
        *,
        indexer: LocalRAGIndexer | None = None,
        policy_engine: PolicyEngine | None = None,
    ) -> None:
        self._indexer = indexer
        self.db_path = indexer.db_path if indexer is not None else Path(db_path)
        self.policy_engine = policy_engine or (indexer.policy_engine if indexer is not None else PolicyEngine())

    def count_documents(self) -> int:
        """Return total indexed documents in victor_rag.db without mutating the DB."""
        if self._indexer is not None:
            try:
                return int(self._indexer.get_stats().get("documents", 0))
            except Exception:
                return 0
        if not self.db_path.is_file():
            return 0
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                f"file:{self.db_path.resolve().as_posix()}?mode=ro",
                uri=True,
                timeout=5.0,
            )
            conn.execute("PRAGMA busy_timeout = 5000;")
            row = conn.execute("SELECT COUNT(*) FROM documents;").fetchone()
            return int(row[0]) if row else 0
        except sqlite3.Error:
            return 0
        finally:
            if conn is not None:
                conn.close()

    def has_documents(self) -> bool:
        """Return True when at least one document is indexed."""
        return self.count_documents() > 0

    def search(self, query: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Return ranked FTS5 matches strictly inside PolicyEngine-allowed paths."""
        terms = _build_fts_terms(query)
        if not terms:
            return []

        limit = max(1, min(20, int(top_k)))
        match_expr_and = " AND ".join(f'"{t}"' for t in terms)
        match_expr_or = " OR ".join(f'"{t}"' for t in terms)

        rows: list[sqlite3.Row] = []
        if self._indexer is not None:
            with self._indexer._lock:
                conn = self._indexer._require_conn()
                rows = self._run_fts_query(conn, match_expr_and, match_expr_or, limit)
        else:
            if not self.db_path.is_file():
                return []
            conn = sqlite3.connect(
                f"file:{self.db_path.resolve().as_posix()}?mode=ro",
                uri=True,
                timeout=5.0,
            )
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA busy_timeout = 5000;")
                rows = self._run_fts_query(conn, match_expr_and, match_expr_or, limit)
            finally:
                conn.close()

        results: list[dict[str, Any]] = []
        for row in rows:
            doc_path = str(row["path"])
            if is_credential_filename(doc_path):
                continue
            ok_p, _res, _err = self.policy_engine.evaluate_path(doc_path)
            if not ok_p:
                continue
            raw_score = float(row["score"]) if row["score"] is not None else 0.0
            results.append(
                {
                    "path": doc_path,
                    "title": str(row["title"]),
                    "snippet": " ".join(str(row["snippet"] or "").split()),
                    "score": round(-raw_score, 4),  # bm25() returns smaller/negative for better matches
                    "source": "local_rag",
                }
            )
        return results

    @staticmethod
    def _run_fts_query(
        conn: sqlite3.Connection,
        match_and: str,
        match_or: str,
        limit: int,
    ) -> list[sqlite3.Row]:
        sql = """
            SELECT
                path,
                title,
                snippet(docs_fts, 2, '[', ']', '...', 24) AS snippet,
                bm25(docs_fts) AS score
            FROM docs_fts
            WHERE docs_fts MATCH ?
            ORDER BY bm25(docs_fts) ASC
            LIMIT ?;
        """
        try:
            rows = conn.execute(sql, (match_and, limit)).fetchall()
            if not rows and match_or != match_and:
                rows = conn.execute(sql, (match_or, limit)).fetchall()
            return rows
        except sqlite3.OperationalError:
            return []

    @staticmethod
    def format_context_block(results: list[dict[str, Any]], *, max_chars: int = 2400) -> str:
        """Format retrieved chunks cleanly into a bounded snippet string."""
        if not results:
            return ""
        chunks: list[str] = []
        used = 0
        for item in results:
            block = f"[{item.get('title', 'doc')} | {item.get('path', '')}]\n{item.get('snippet', '')}"
            if used + len(block) + 2 > max_chars:
                remaining = max_chars - used
                if remaining > 40:
                    chunks.append(block[: remaining - 3].rstrip() + "...")
                break
            chunks.append(block)
            used += len(block) + 2
        return "\n\n".join(chunks)
