"""Server-side short-lived pending confirmation store for destructive/privileged actions."""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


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

    def is_expired(self, now_mono: float) -> bool:
        return now_mono > self.expires_at_mono


class PendingConfirmationStore:
    """Thread-safe FIFO/keyed store for short-lived pending confirmations (shared by HUD & voice)."""

    def __init__(
        self,
        *,
        ttl_s: float = 30.0,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._ttl_s = max(1.0, float(ttl_s))
        self._clock_fn = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._items: dict[str, PendingConfirmation] = {}

    @property
    def ttl_s(self) -> float:
        return self._ttl_s

    def _prune_locked(self, now_mono: float) -> None:
        expired_ids = [aid for aid, item in self._items.items() if item.is_expired(now_mono)]
        for aid in expired_ids:
            self._items.pop(aid, None)

    def issue(
        self,
        *,
        action: str,
        summary: str,
        payload: dict[str, Any] | None = None,
        ttl_s: float | None = None,
        source: str = "hud",
    ) -> PendingConfirmation:
        """Issue a new pending confirmation with an opaque nonce action_id."""
        now_mono = self._clock_fn()
        effective_ttl = self._ttl_s if ttl_s is None else max(0.0, float(ttl_s))
        action_id = secrets.token_urlsafe(12)
        item = PendingConfirmation(
            action_id=action_id,
            action=str(action).strip(),
            summary=str(summary).strip(),
            payload=dict(payload or {}),
            created_mono=now_mono,
            expires_at_mono=now_mono + effective_ttl,
            source=str(source or "hud").strip() or "hud",
        )
        with self._lock:
            self._prune_locked(now_mono)
            # Keep store single-pending or bounded cleanly? Preserve insertion order so consume_latest gets newest.
            self._items[action_id] = item
        return item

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

    def consume_latest(self) -> PendingConfirmation | None:
        """Consume and return the most recently issued non-expired confirmation (e.g. voice confirm.yes)."""
        now_mono = self._clock_fn()
        with self._lock:
            self._prune_locked(now_mono)
            if not self._items:
                return None
            last_key = next(reversed(self._items))
            return self._items.pop(last_key, None)

    def clear(self) -> int:
        """Remove all pending confirmations and return how many were cleared."""
        with self._lock:
            count = len(self._items)
            self._items.clear()
            return count

    def has_pending(self) -> bool:
        return self.peek() is not None
