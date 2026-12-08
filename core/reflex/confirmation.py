"""Server-side short-lived pending confirmation store for destructive/privileged actions."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Callable, Mapping

CONTENT_BOUND_TOOLS: frozenset[str] = frozenset(
    {
        "file_write",
        "file_move",
        "file_delete",
        "memory_clear",
        "memory_delete",
        "task_delete",
        "image_edit",
        "image_vectorize",
        "video_edit",
        "video_transcribe",
        "self_dev_prepare_branch",
        "self_dev_apply_patch",
        "self_dev_run_tests",
    }
)


class PendingConfirmationCapacityError(RuntimeError):
    """Raised when PendingConfirmationStore reaches total or per-source capacity."""


def canonical_args_digest(args: Mapping[str, Any] | None) -> str:
    """Compute a deterministic SHA-256 digest over canonical JSON-serialized arguments."""
    normalized = dict(args or {})
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def summarize_action_args(tool_name: str, args: Mapping[str, Any] | None) -> str:
    """Build a short, secret-scrubbed preview snippet for confirmation prompts."""
    if not args:
        return ""
    from core.policy.audit import scrub_secret_text

    name = (tool_name or "").strip().lower().removeprefix("tool:")
    if name == "file_write":
        content = str(args.get("content") or "")
        n_bytes = len(content.encode("utf-8"))
        if not content.strip():
            return f"({n_bytes} B)"
        preview = scrub_secret_text(content, max_chars=36)
        return f"({n_bytes} B: '{preview}')"
    if name == "file_move":
        dest = str(args.get("destination") or args.get("dest") or "").strip()
        return f"(-> {scrub_secret_text(dest, max_chars=40)})" if dest else ""
    if name == "memory_delete":
        if args.get("id") is not None:
            return f"(id={args['id']})"
        if args.get("query"):
            return f"(query='{scrub_secret_text(str(args['query']), max_chars=32)}')"
    if name == "memory_clear" and "count" in args:
        return f"({args['count']} fact(s))"
    if name == "task_delete" and args.get("id") is not None:
        return f"(id={args['id']})"
    if name in {"image_edit", "image_vectorize", "video_edit", "video_transcribe"}:
        out_p = str(args.get("output_path") or "").strip()
        op = str(args.get("operation") or args.get("color_mode") or name).strip()
        return f"({op} -> {Path(out_p).name})" if out_p else f"({op})"
    if name == "self_dev_prepare_branch":
        slug = str(args.get("slug") or "").strip()
        return f"(branch=self-dev/{slug})" if slug else ""
    if name == "self_dev_apply_patch":
        rel = str(args.get("rel_path") or "").strip()
        n_bytes = len(str(args.get("content") or "").encode("utf-8"))
        return f"({rel}, {n_bytes} B)" if rel else f"({n_bytes} B)"
    if name == "self_dev_run_tests":
        mod = str(args.get("test_module") or "").strip()
        return f"(module={mod or 'discover:tests'})"
    return ""


@dataclass(frozen=True)
class PendingConfirmation:
    """Represents a single pending destructive or privileged action awaiting confirmation."""

    action_id: str
    action: str
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)
    created_mono: float = 0.0
    expires_at_mono: float = 0.0
    source: str = "hud"
    target_key: str = ""
    args_digest: str = ""

    def is_expired(self, now_mono: float) -> bool:
        return now_mono > self.expires_at_mono


class PendingConfirmationStore:
    """Thread-safe FIFO/keyed store for short-lived pending confirmations (shared by HUD & voice)."""

    def __init__(
        self,
        *,
        ttl_s: float = 30.0,
        clock_fn: Callable[[], float] | None = None,
        max_total: int = 16,
        max_per_source: int = 8,
    ) -> None:
        self._ttl_s = max(1.0, float(ttl_s))
        self._clock_fn = clock_fn or time.monotonic
        self.max_total = max(1, int(max_total))
        self.max_per_source = max(1, int(max_per_source))
        self._lock = threading.Lock()
        self._items: dict[str, PendingConfirmation] = {}
        self._approved: dict[str, PendingConfirmation] = {}

    @property
    def ttl_s(self) -> float:
        return self._ttl_s

    def _prune_locked(self, now_mono: float) -> None:
        expired_ids = [aid for aid, item in self._items.items() if item.is_expired(now_mono)]
        for aid in expired_ids:
            self._items.pop(aid, None)
        expired_approved = [aid for aid, item in self._approved.items() if item.is_expired(now_mono)]
        for aid in expired_approved:
            self._approved.pop(aid, None)

    def issue(
        self,
        *,
        action: str,
        summary: str,
        payload: dict[str, Any] | None = None,
        ttl_s: float | None = None,
        source: str = "hud",
        target_key: str = "",
        args_digest: str = "",
    ) -> PendingConfirmation:
        """Issue or deduplicate a short-lived PendingConfirmation under total and per-source caps."""
        now_mono = self._clock_fn()
        effective_ttl = self._ttl_s if ttl_s is None else max(0.0, float(ttl_s))
        clean_action = str(action).strip()
        clean_summary = str(summary).strip()
        clean_source = str(source or "hud").strip() or "hud"
        clean_target = str(target_key or "").strip()
        clean_digest = str(args_digest or "").strip()

        with self._lock:
            self._prune_locked(now_mono)
            # Deduplicate identical pending (action, target_key, args_digest)
            for existing_id, existing in list(self._items.items()):
                if (
                    existing.action == clean_action
                    and existing.target_key == clean_target
                    and existing.args_digest == clean_digest
                ):
                    refreshed = PendingConfirmation(
                        action_id=existing_id,
                        action=clean_action,
                        summary=clean_summary or existing.summary,
                        payload=dict(payload or existing.payload),
                        created_mono=now_mono,
                        expires_at_mono=now_mono + effective_ttl,
                        source=clean_source,
                        target_key=clean_target,
                        args_digest=clean_digest,
                    )
                    self._items[existing_id] = refreshed
                    return refreshed

            if len(self._items) >= self.max_total:
                raise PendingConfirmationCapacityError(
                    f"Pending confirmation queue is full ({self.max_total} max). Confirm or cancel existing requests first."
                )
            source_count = sum(1 for it in self._items.values() if it.source == clean_source)
            if source_count >= self.max_per_source:
                raise PendingConfirmationCapacityError(
                    f"Too many pending confirmations from '{clean_source}' ({self.max_per_source} max). Confirm or cancel existing requests first."
                )

            action_id = secrets.token_urlsafe(12)
            item = PendingConfirmation(
                action_id=action_id,
                action=clean_action,
                summary=clean_summary,
                payload=dict(payload or {}),
                created_mono=now_mono,
                expires_at_mono=now_mono + effective_ttl,
                source=clean_source,
                target_key=clean_target,
                args_digest=clean_digest,
            )
            self._items[action_id] = item
        return item

    def approve_by_action_id(self, action_id: str) -> PendingConfirmation | None:
        """Promote an unexpired pending confirmation to a one-shot approved grant."""
        clean_id = str(action_id or "").strip()
        if not clean_id:
            return None
        now_mono = self._clock_fn()
        with self._lock:
            self._prune_locked(now_mono)
            item = self._items.pop(clean_id, None)
            if item is None:
                return None
            self._approved[clean_id] = item
            return item

    def consume_approved(
        self,
        *,
        action: str,
        target_key: str,
        args_digest: str = "",
    ) -> PendingConfirmation | None:
        """Consume one unexpired approved grant requiring exact match on action, target_key, and args_digest."""
        clean_action = str(action or "").strip()
        clean_target = str(target_key or "").strip()
        clean_digest = str(args_digest or "").strip()
        if not clean_action:
            return None
        now_mono = self._clock_fn()
        with self._lock:
            self._prune_locked(now_mono)
            for aid, item in list(self._approved.items()):
                if (
                    item.action == clean_action
                    and item.target_key == clean_target
                    and item.args_digest == clean_digest
                ):
                    return self._approved.pop(aid, None)
        return None

    def grant_approved(self, item: PendingConfirmation) -> bool:
        """Register an unexpired consumed PendingConfirmation as a one-shot approved grant."""
        now_mono = self._clock_fn()
        if item.is_expired(now_mono):
            return False
        with self._lock:
            self._prune_locked(now_mono)
            self._approved[item.action_id] = item
        return True

    def peek(self, action_id: str | None = None) -> PendingConfirmation | None:
        """Inspect a non-expired confirmation by action_id or the most recently issued one."""
        now_mono = self._clock_fn()
        with self._lock:
            self._prune_locked(now_mono)
            if not self._items:
                return None
            if action_id is not None:
                return self._items.get(action_id)
            last_key = next(reversed(self._items))
            return self._items[last_key]

    def consume_by_action_id(self, action_id: str) -> PendingConfirmation | None:
        """Consume and return a non-expired confirmation matching action_id, or None."""
        clean_id = str(action_id or "").strip()
        if not clean_id:
            return None
        now_mono = self._clock_fn()
        with self._lock:
            self._prune_locked(now_mono)
            return self._items.pop(clean_id, None)

    def list_pending(self) -> tuple[PendingConfirmation, ...]:
        """Return all active non-expired pending confirmations in insertion order."""
        now_mono = self._clock_fn()
        with self._lock:
            self._prune_locked(now_mono)
            return tuple(self._items.values())

    def consume_by_index(self, index: int) -> PendingConfirmation | None:
        """Consume and return the 1-based indexed pending confirmation, or None."""
        idx = int(index)
        if idx < 1:
            return None
        now_mono = self._clock_fn()
        with self._lock:
            self._prune_locked(now_mono)
            keys = list(self._items.keys())
            if idx > len(keys):
                return None
            return self._items.pop(keys[idx - 1], None)

    def consume_single_latest(self) -> tuple[PendingConfirmation | None, bool]:
        """Consume the sole active confirmation; return (None, True) without popping if >1 exist."""
        now_mono = self._clock_fn()
        with self._lock:
            self._prune_locked(now_mono)
            if not self._items:
                return None, False
            if len(self._items) > 1:
                return None, True
            only_key = next(iter(self._items))
            return self._items.pop(only_key, None), False

    def consume_latest(self) -> PendingConfirmation | None:
        """Consume and return the active confirmation only when unambiguous (<= 1 pending)."""
        item, _ambiguous = self.consume_single_latest()
        return item

    def clear(self) -> int:
        """Remove all pending and unconsumed approved confirmations and return how many were cleared."""
        with self._lock:
            count = len(self._items) + len(self._approved)
            self._items.clear()
            self._approved.clear()
            return count

    def has_pending(self) -> bool:
        return self.peek() is not None
