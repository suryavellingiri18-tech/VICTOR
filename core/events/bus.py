"""VICTOR — Thread-Safe Internal Event Bus.

Stage 4A-1: Coordinates ordered monotonic VictorEvent delivery, bounded
replay snapshots for reconnecting HUD clients, and subscriber fault isolation.
"""

from __future__ import annotations

import collections
import logging
import threading
from typing import Any, Callable

from core.events.contracts import AssistantState, EventType, VictorEvent, utc_now_iso

logger = logging.getLogger("victor.events.bus")

EventListener = Callable[[VictorEvent], None]


class EventBus:
    """Thread-safe pub/sub event bus with monotonic sequence numbers and replay buffer."""

    def __init__(self, history_size: int = 100) -> None:
        self._lock = threading.Lock()
        self._seq: int = 0
        self._state: AssistantState = AssistantState.IDLE
        self._history: collections.deque[VictorEvent] = collections.deque(
            maxlen=max(1, int(history_size))
        )
        self._subscribers: list[EventListener] = []

    @property
    def current_state(self) -> AssistantState:
        """Return the latest recorded AssistantState."""
        with self._lock:
            return self._state

    @property
    def seq(self) -> int:
        """Return the most recently assigned monotonic sequence number."""
        with self._lock:
            return self._seq

    def subscribe(self, fn: EventListener) -> EventListener:
        """Register a listener callable invoked for each emitted event."""
        with self._lock:
            if fn not in self._subscribers:
                self._subscribers.append(fn)
        return fn

    def unsubscribe(self, fn: EventListener) -> None:
        """Unregister a previously subscribed listener (no-op if absent)."""
        with self._lock:
            self._subscribers = [sub for sub in self._subscribers if sub != fn]

    def _notify_listeners(self, listeners: list[EventListener], event: VictorEvent) -> None:
        for fn in listeners:
            try:
                fn(event)
            except Exception as exc:
                logger.warning(
                    "[EventBus] Subscriber %r raised on %s (seq=%d): %s",
                    fn,
                    event.type.value,
                    event.seq,
                    exc,
                    exc_info=True,
                )

    def emit(
        self,
        event_type: EventType | str,
        payload: dict[str, Any] | None = None,
        *,
        record_history: bool = True,
    ) -> VictorEvent:
        """Create and broadcast a VictorEvent in strict sequence order."""
        etype = event_type if isinstance(event_type, EventType) else EventType(str(event_type))
        with self._lock:
            self._seq += 1
            event = VictorEvent(
                type=etype,
                timestamp=utc_now_iso(),
                seq=self._seq,
                payload=dict(payload or {}),
            )
            if record_history:
                self._history.append(event)
            listeners = list(self._subscribers)

        self._notify_listeners(listeners, event)
        return event

    def set_state(self, state: AssistantState | str, reason: str = "") -> VictorEvent:
        """Update assistant state and emit a STATE_CHANGED event."""
        target = state if isinstance(state, AssistantState) else AssistantState(str(state))
        with self._lock:
            previous = self._state
            self._state = target
            self._seq += 1
            event = VictorEvent(
                type=EventType.STATE_CHANGED,
                timestamp=utc_now_iso(),
                seq=self._seq,
                payload={
                    "state": target.value,
                    "previous_state": previous.value,
                    "reason": reason,
                },
            )
            self._history.append(event)
            listeners = list(self._subscribers)

        self._notify_listeners(listeners, event)
        return event

    def get_snapshot(self, limit: int = 20) -> dict[str, Any]:
        """Return current state, sequence cursor, and recent buffered events."""
        cap = max(0, int(limit))
        with self._lock:
            recent = list(self._history)[-cap:] if cap > 0 else []
            return {
                "state": self._state.value,
                "seq": self._seq,
                "events": [ev.to_dict() for ev in recent],
            }
