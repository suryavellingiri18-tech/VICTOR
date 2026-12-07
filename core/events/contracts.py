"""VICTOR — Event Bus & HUD WebSocket Bridge Contracts.

Stage 4A-1: Typed, immutable event envelopes and assistant lifecycle states
shared between VictorAssistant, EventBus, WebSocketEventBridge, and HUD clients.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
from typing import Any


class AssistantState(str, Enum):
    """High-level runtime state rendered by HUD clients."""

    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    ERROR = "ERROR"


class EventType(str, Enum):
    """Canonical event types broadcast over EventBus and WebSocket."""

    SNAPSHOT = "SNAPSHOT"
    STATE_CHANGED = "STATE_CHANGED"
    USER_TRANSCRIPT = "USER_TRANSCRIPT"
    ASSISTANT_RESPONSE = "ASSISTANT_RESPONSE"
    TOOL_CALLED = "TOOL_CALLED"
    GESTURE_DETECTED = "GESTURE_DETECTED"
    VISION_STATE = "VISION_STATE"
    HAND_LANDMARKS = "HAND_LANDMARKS"
    SYSTEM_NOTICE = "SYSTEM_NOTICE"
    MEMORY_UPDATED = "MEMORY_UPDATED"
    TASKS_UPDATED = "TASKS_UPDATED"
    HISTORY_UPDATED = "HISTORY_UPDATED"
    VOICE_STATE = "VOICE_STATE"
    AUDIO_LEVEL = "audio_level"
    ERROR = "ERROR"
    TELEMETRY_UPDATED = "telemetry_updated"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class VictorEvent:
    """Immutable versioned event envelope emitted by EventBus."""

    type: EventType
    timestamp: str
    seq: int
    payload: dict[str, Any] = field(default_factory=dict)
    version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        """Serialize event envelope into a JSON-compatible dictionary."""
        return {
            "type": self.type.value,
            "timestamp": self.timestamp,
            "seq": self.seq,
            "payload": dict(self.payload),
            "version": self.version,
        }

    def to_json(self) -> str:
        """Serialize event envelope to compact UTF-8 JSON."""
        return json.dumps(self.to_dict(), ensure_ascii=False)
