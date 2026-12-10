"""Local SQLite FTS5 Document Indexer gated strictly by PolicyEngine (Stage 7B-1)."""

from __future__ import annotations

from datetime import datetime, timezone
import fnmatch
import hashlib
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Sequence

from core.policy import PolicyEngine

DEFAULT_RAG_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "victor_rag.db"
INDEXED_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {".txt", ".md", ".py", ".ts", ".tsx", ".json", ".csv"}
)
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {".git", ".victor", "node_modules", ".venv", "__pycache__", "dist"}
)
CREDENTIAL_DENYLIST_PATTERNS: tuple[str, ...] = (
    "credentials*.json",
    "client_secret*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "*secret*",
    "*token*",
    ".env*",
)
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MB cap per file


def is_credential_filename(name_or_path: str | Path) -> bool:
    """Return True if filename matches any case-insensitive credential/key/token denylist pattern."""
    low = Path(name_or_path).name.strip().lower()
    if not low:
        return True
    return any(fnmatch.fnmatchcase(low, pat) for pat in CREDENTIAL_DENYLIST_PATTERNS)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        return child.is_relative_to(parent)
    except AttributeError:  # pragma: no cover
        try:
            child.relative_to(parent)
            return True
        except ValueError:
            return False


class LocalRAGIndexer:
    """Thread-safe local SQLite FTS5 indexer scoped to PolicyProfile.allowed_dirs."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_RAG_DB_PATH,
        *,
        policy_engine: PolicyEngine | None = None,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> None:
        raw_path = str(db_path)
        self.is_in_memory = raw_path == ":memory:" or raw_path.startswith("file::memory:")
        self.db_path = Path(raw_path) if not self.is_in_memory else Path(":memory:")
        if not self.is_in_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.policy_engine = policy_engine or PolicyEngine()
        self.max_file_bytes = max(1024, int(max_file_bytes))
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
            raise RuntimeError("LocalRAGIndexer connection is closed.")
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
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    indexed_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(path);

                CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                    path UNINDEXED,
                    title,
                    content,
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

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute("SELECT COUNT(*) FROM documents;").fetchone()
            return {
                "db_path": str(self.db_path),
                "exists": True if self.is_in_memory else self.db_path.is_file(),
                "documents": int(row[0]) if row else 0,
            }

    def _flush_batch(
        self,
        batch: list[tuple[str, str, int, int, str, str, str]],
    ) -> int:
        if not batch:
            return 0
        written = 0
        with self._lock:
            conn = self._require_conn()
            for canon_str, title, mtime_ns, size_bytes, content_hash, now_iso, text in batch:
                conn.execute(
                    """
                    INSERT INTO documents(path, title, mtime_ns, size_bytes, content_hash, indexed_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(path) DO UPDATE SET
                        title = excluded.title,
                        mtime_ns = excluded.mtime_ns,
                        size_bytes = excluded.size_bytes,
                        content_hash = excluded.content_hash,
                        indexed_at = excluded.indexed_at;
                    """,
                    (canon_str, title, mtime_ns, size_bytes, content_hash, now_iso),
                )
                conn.execute("DELETE FROM docs_fts WHERE path = ?;", (canon_str,))
                conn.execute(
                    "INSERT INTO docs_fts(path, title, content) VALUES (?, ?, ?);",
                    (canon_str, title, text),
                )
                written += 1
            conn.commit()
        batch.clear()
        return written

    def index_directories(
        self,
        directories: Sequence[str | Path] | None = None,
        *,
        max_files: int | None = None,
        max_seconds: float | None = None,
        batch_size: int = 200,
    ) -> dict[str, int]:
        """Incrementally index readable text/code files in batches, releasing lock between commits."""
        roots = (
            tuple(Path(d) for d in directories)
            if directories is not None
            else self.policy_engine.profile.allowed_dirs
        )
        effective_batch = max(1, int(batch_size))
        deadline_mono = (
            time.monotonic() + max(0.05, float(max_seconds))
            if max_seconds is not None
            else None
        )
        file_cap = max(1, int(max_files)) if max_files is not None else None
        stats = {
            "indexed": 0,
            "skipped_unchanged": 0,
            "skipped_policy": 0,
            "skipped_other": 0,
            "pruned": 0,
        }

        scanned_roots: list[Path] = []
        seen_paths: set[str] = set()
        pending_batch: list[tuple[str, str, int, int, str, str, str]] = []
        completed_full_scan = True
        examined_candidates = 0

        with self._lock:
            conn = self._require_conn()
            existing_rows = {
                str(r["path"]): (int(r["mtime_ns"]), int(r["size_bytes"]))
                for r in conn.execute("SELECT path, mtime_ns, size_bytes FROM documents;").fetchall()
            }

        for raw_root in roots:
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                completed_full_scan = False
                break
            if file_cap is not None and examined_candidates >= file_cap:
                completed_full_scan = False
                break

            ok_root, resolved_root, _err = self.policy_engine.evaluate_path(str(raw_root))
            if not ok_root or resolved_root is None or not resolved_root.is_dir() or resolved_root.is_symlink():
                stats["skipped_policy"] += 1
                continue
            scanned_roots.append(resolved_root)

            for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
                if deadline_mono is not None and time.monotonic() >= deadline_mono:
                    completed_full_scan = False
                    break
                if file_cap is not None and examined_candidates >= file_cap:
                    completed_full_scan = False
                    break

                # Prune dev-noise folders and symlinks early
                kept_dirs: list[str] = []
                for dname in dirnames:
                    if dname.lower() in SKIP_DIR_NAMES:
                        continue
                    dpath = Path(dirpath) / dname
                    if dpath.is_symlink():
                        continue
                    ok_d, _res_d, _derr = self.policy_engine.evaluate_path(str(dpath))
                    if ok_d:
                        kept_dirs.append(dname)
                dirnames[:] = kept_dirs

                for fname in filenames:
                    if deadline_mono is not None and time.monotonic() >= deadline_mono:
                        completed_full_scan = False
                        break
                    if file_cap is not None and examined_candidates >= file_cap:
                        completed_full_scan = False
                        break
                    examined_candidates += 1

                    fpath = Path(dirpath) / fname
                    if fpath.is_symlink():
                        stats["skipped_policy"] += 1
                        continue
                    if is_credential_filename(fname):
                        stats["skipped_policy"] += 1
                        continue
                    if fpath.suffix.lower() not in INDEXED_TEXT_EXTENSIONS:
                        stats["skipped_other"] += 1
                        continue

                    ok_f, resolved_f, _ferr = self.policy_engine.evaluate_path(str(fpath))
                    if not ok_f or resolved_f is None:
                        stats["skipped_policy"] += 1
                        continue

                    try:
                        # Re-check canonical target with strict=True right before reading (TOCTOU guard)
                        canon_real = resolved_f.resolve(strict=True)
                        ok_real, _, _ = self.policy_engine.evaluate_path(str(canon_real))
                        if not ok_real or not canon_real.is_file() or is_credential_filename(canon_real.name):
                            stats["skipped_policy"] += 1
                            continue
                        st = canon_real.stat()
                    except OSError:
                        stats["skipped_other"] += 1
                        continue

                    if st.st_size > self.max_file_bytes:
                        stats["skipped_other"] += 1
                        continue

                    canon_str = str(canon_real)
                    seen_paths.add(canon_str)
                    prev_meta = existing_rows.get(canon_str)
                    if prev_meta is not None and prev_meta == (st.st_mtime_ns, st.st_size):
                        stats["skipped_unchanged"] += 1
                        continue

                    try:
                        raw_bytes = canon_real.read_bytes()
                    except OSError:
                        stats["skipped_other"] += 1
                        continue

                    if len(raw_bytes) > self.max_file_bytes or b"\x00" in raw_bytes:
                        stats["skipped_other"] += 1
                        continue
                    try:
                        text = raw_bytes.decode("utf-8-sig")
                    except UnicodeDecodeError:
                        stats["skipped_other"] += 1
                        continue

                    content_hash = hashlib.sha256(raw_bytes).hexdigest()
                    now_iso = _utc_now_iso()
                    title = canon_real.name
                    pending_batch.append(
                        (canon_str, title, st.st_mtime_ns, st.st_size, content_hash, now_iso, text)
                    )
                    if len(pending_batch) >= effective_batch:
                        stats["indexed"] += self._flush_batch(pending_batch)

            if not completed_full_scan:
                break

        if pending_batch:
            stats["indexed"] += self._flush_batch(pending_batch)

        # Prune removed or no-longer-allowed documents only after a complete full scan
        if completed_full_scan:
            to_prune = [
                old_path
                for old_path in existing_rows.keys()
                if old_path not in seen_paths
                and any(_is_subpath(Path(old_path), root_p) for root_p in scanned_roots)
            ]
            for start_i in range(0, len(to_prune), effective_batch):
                chunk = to_prune[start_i : start_i + effective_batch]
                with self._lock:
                    conn = self._require_conn()
                    for old_path in chunk:
                        conn.execute("DELETE FROM documents WHERE path = ?;", (old_path,))
                        conn.execute("DELETE FROM docs_fts WHERE path = ?;", (old_path,))
                        stats["pruned"] += 1
                    conn.commit()

        return stats
