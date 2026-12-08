"""Structured append-only JSONL audit logger with secret scrubbing."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import threading
from typing import Any, Callable

DEFAULT_AUDIT_LOG_PATH = Path(__file__).resolve().parents[2] / "logs" / "audit.log"

_SECRET_TOKEN_RE = re.compile(
    r"(?:(?<=[^A-Za-z0-9])|(?<=_)|^)"
    r"(?:sk[-_]|gsk_|nvapi-|AIza|ghp_|github_pat_|xox[abprs]-|hf_|pplx-|xai-)[A-Za-z0-9_\-]{6,}\b"
)
_AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")
_BEARER_TOKEN_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{8,}\b")
_URL_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)([^\s/@:]+:[^\s/@]+)@")
_QUERY_PARAM_RE = re.compile(
    r"(?i)([?&](?:api[_-]?key|token|secret|password|passwd|pwd|auth|access_token|refresh_token)=)([^&\s]+)"
)
_CLI_FLAG_RE = re.compile(
    r"(?i)(--(?:password|passwd|pwd|token|api[-_]?key|secret|auth)(?:=|\s+))(\"[^\"]*\"|'[^']*'|\S+)"
)
_KV_SECRET_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])"
    r"((?:api[_-]?key|token|secret|password|passwd|pwd|cookie|session|pin|dsn|connection[_-]?string|authorization|access[_-]?token|refresh[_-]?token)"
    r"(?![A-Za-z0-9_])\s*[:=]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s,&;]+)"
)
# Note: 32+ char hex redaction intentionally also masks file hashes and commit SHAs in free-text logs.
_HEX_SECRET_RE = re.compile(r"\b[0-9a-fA-F]{32,}\b")
_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|[_-])(?:cookie|session|pwd|pin|dsn|connection[_-]?string|api[_-]?key|token|secret|password|passwd|authorization|auth|credential|credentials|private[_-]?key)(?:$|[_-])",
    re.IGNORECASE,
)


def scrub_secret_text(raw: str, max_chars: int = 240) -> str:
    """Redact credential-like tokens from text and clip cleanly."""
    collapsed = " ".join((raw or "").split())
    if not collapsed:
        return ""
    scrubbed = _URL_CRED_RE.sub(r"\1[REDACTED]@", collapsed)
    scrubbed = _QUERY_PARAM_RE.sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _CLI_FLAG_RE.sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _JWT_RE.sub("[REDACTED]", scrubbed)
    scrubbed = _AWS_KEY_RE.sub("[REDACTED]", scrubbed)
    scrubbed = _SECRET_TOKEN_RE.sub("[REDACTED]", scrubbed)
    scrubbed = _BEARER_TOKEN_RE.sub("Bearer [REDACTED]", scrubbed)
    scrubbed = _KV_SECRET_RE.sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _HEX_SECRET_RE.sub("[REDACTED]", scrubbed)
    if len(scrubbed) > max_chars:
        return f"{scrubbed[: max_chars - 3].rstrip()}..."
    return scrubbed


def sanitize_args_summary(
    value: Any,
    *,
    key_hint: str = "",
    depth: int = 0,
    tool_name: str = "",
) -> Any:
    """Return a JSON-safe, secret-scrubbed summary of tool/action arguments."""
    if key_hint and _SENSITIVE_KEY_RE.search(key_hint):
        return "[REDACTED]"
    if depth >= 4:
        return "[TRUNCATED]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return scrub_secret_text(value, max_chars=240)
    if isinstance(value, Path):
        return scrub_secret_text(str(value), max_chars=240)
    if isinstance(value, dict):
        is_file_write = depth == 0 and (tool_name or "").strip().lower() in {
            "file_write",
            "self_dev_apply_patch",
        }
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(value.items()):
            if idx >= 20:
                out["_truncated"] = True
                break
            ks = str(k)
            if is_file_write and ks == "content":
                raw_bytes = (v if isinstance(v, bytes) else str(v or "").encode("utf-8"))
                out["content_bytes"] = len(raw_bytes)
                out["content_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
                continue
            out[ks] = sanitize_args_summary(v, key_hint=ks, depth=depth + 1)
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        summarized = [sanitize_args_summary(item, depth=depth + 1) for item in items[:20]]
        if len(items) > 20:
            summarized.append("[TRUNCATED]")
        return summarized
    return scrub_secret_text(repr(value), max_chars=240)


class AuditLogger:
    """Thread-safe append-only JSONL audit trail at logs/audit.log."""

    def __init__(
        self,
        log_path: str | Path = DEFAULT_AUDIT_LOG_PATH,
        *,
        enabled: bool = True,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.enabled = bool(enabled)
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()

    def log_event(
        self,
        *,
        source: str,
        tool_name: str,
        tier: str,
        decision: str,
        args: Any = None,
        success: bool,
        latency_ms: float = 0.0,
        reason: str = "",
        action_id: str = "",
    ) -> dict[str, Any]:
        """Serialize a sanitized JSONL audit event and append it atomically."""
        entry: dict[str, Any] = {
            "timestamp": self._now_fn().isoformat(timespec="milliseconds"),
            "source": str(source or "unknown").strip() or "unknown",
            "tool_name": str(tool_name or "").strip(),
            "tier": str(tier or "blocked").strip(),
            "decision": str(decision or "error").strip(),
            "args_summary": sanitize_args_summary(
                args if args is not None else {},
                tool_name=str(tool_name or ""),
            ),
            "success": bool(success),
            "latency_ms": round(max(0.0, float(latency_ms)), 4),
        }
        if reason:
            entry["reason"] = scrub_secret_text(str(reason), max_chars=240)
        if action_id:
            entry["action_id"] = str(action_id).strip()

        if not self.enabled:
            return entry

        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        return entry

    def read_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Read the most recent JSONL entries (used by tests and diagnostics)."""
        if not self.log_path.is_file():
            return []
        bounded = max(1, int(limit))
        with self._lock:
            try:
                raw_lines = self.log_path.read_text(encoding="utf-8").splitlines()
            except OSError:
                return []
        entries: list[dict[str, Any]] = []
        for raw in raw_lines[-bounded:]:
            text = raw.strip()
            if not text:
                continue
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                entries.append(parsed)
        return entries

    def count_entries(self) -> int:
        if not self.log_path.is_file():
            return 0
        with self._lock:
            try:
                with self.log_path.open("r", encoding="utf-8") as fh:
                    return sum(1 for line in fh if line.strip())
            except OSError:
                return 0
