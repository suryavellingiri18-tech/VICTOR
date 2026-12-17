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
    CALENDAR_UPDATED = "CALENDAR_UPDATED"
    HISTORY_UPDATED = "HISTORY_UPDATED"
    VOICE_STATE = "VOICE_STATE"
    CONFIRM_REQUIRED = "confirm_required"
    AUDIO_LEVEL = "audio_level"
    SETUP_STATUS = "SETUP_STATUS"
    ERROR = "ERROR"
    TELEMETRY_UPDATED = "telemetry_updated"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def _is_iso_date_str(raw: str) -> bool:
    clean = (raw or "").strip()
    if len(clean) != 10:
        return False
    try:
        datetime.strptime(clean, "%Y-%m-%d")
        return True
    except ValueError:
        return False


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


ALLOWED_WS_COMMANDS = frozenset(
    {
        "auth",
        "ask",
        "stop_tts",
        "listen_once",
        "cancel_listen",
        "set_voice_output",
        "set_volume",
        "set_mute",
        "set_vision",
        "set_vision_feed",
        "open_app",
        "media_control",
        "quick_action",
        "confirm_action",
        "cancel_action",
        "sync_archive",
        "memory_delete",
        "memory_clear",
        "task_add",
        "task_toggle",
        "task_delete",
        "list_meetings",
        "add_meeting",
        "delete_meeting",
        "get_setup_status",
        "index_rag",
    }
)


def validate_inbound_ws_command(payload: Any) -> tuple[bool, dict[str, Any] | None, str]:
    """Validate and normalize an inbound JSON WebSocket command payload."""
    if not isinstance(payload, dict):
        return False, None, "Command payload must be a JSON object."

    raw_cmd = payload.get("cmd")
    if not isinstance(raw_cmd, str) or not raw_cmd.strip():
        return False, None, "Missing non-empty string 'cmd'."

    cmd = raw_cmd.strip().lower()
    if cmd not in ALLOWED_WS_COMMANDS:
        return False, None, f"Unsupported command '{cmd}'."

    if cmd == "auth":
        token = payload.get("token")
        if not isinstance(token, str) or not token.strip() or len(token) > 256:
            return False, None, "auth requires non-empty string 'token'."
        return True, {"cmd": "auth", "token": token.strip()}, ""

    if cmd == "ask":
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return False, None, "ask requires non-empty string 'text'."
        clean = text.strip()
        if len(clean) > 2000:
            return False, None, "ask 'text' exceeds 2000 character limit."
        return True, {"cmd": "ask", "text": clean}, ""

    if cmd in {
        "stop_tts",
        "listen_once",
        "cancel_listen",
        "sync_archive",
        "memory_clear",
        "get_setup_status",
        "index_rag",
    }:
        return True, {"cmd": cmd}, ""

    if cmd == "set_voice_output":
        enabled = payload.get("enabled", True)
        if not isinstance(enabled, bool):
            return False, None, "set_voice_output 'enabled' must be a boolean."
        return True, {"cmd": cmd, "enabled": enabled}, ""

    if cmd == "set_volume":
        raw_level = payload.get("level")
        if isinstance(raw_level, bool) or not isinstance(raw_level, int):
            return False, None, "set_volume requires integer 'level' 0-100."
        level = max(0, min(100, raw_level))
        return True, {"cmd": cmd, "level": level}, ""

    if cmd == "set_mute":
        mute = payload.get("mute", True)
        if not isinstance(mute, bool):
            return False, None, "set_mute 'mute' must be a boolean."
        return True, {"cmd": cmd, "mute": mute}, ""

    if cmd == "set_vision":
        enabled = payload.get("enabled", False)
        if not isinstance(enabled, bool):
            return False, None, "set_vision 'enabled' must be a boolean."
        out: dict[str, Any] = {"cmd": cmd, "enabled": enabled}
        if "show_feed" in payload and payload["show_feed"] is not None:
            if not isinstance(payload["show_feed"], bool):
                return False, None, "set_vision 'show_feed' must be a boolean."
            out["show_feed"] = payload["show_feed"]
        return True, out, ""

    if cmd == "set_vision_feed":
        enabled = payload.get("enabled", True)
        if not isinstance(enabled, bool):
            return False, None, "set_vision_feed 'enabled' must be a boolean."
        return True, {"cmd": cmd, "enabled": enabled}, ""

    if cmd == "open_app":
        app = payload.get("app")
        if not isinstance(app, str) or not app.strip() or len(app.strip()) > 80:
            return False, None, "open_app requires non-empty string 'app'."
        return True, {"cmd": cmd, "app": app.strip()}, ""

    if cmd == "media_control":
        action = payload.get("action")
        if not isinstance(action, str) or action.strip().lower() not in {"play_pause", "next", "prev"}:
            return False, None, "media_control requires 'play_pause', 'next', or 'prev'."
        return True, {"cmd": cmd, "action": action.strip().lower()}, ""

    if cmd == "quick_action":
        action = payload.get("action")
        if not isinstance(action, str) or action.strip().lower() != "lock":
            return False, None, "quick_action only supports action='lock'."
        # Intentionally discard any client-supplied 'confirmed' flag; server enforces confirmation.
        return True, {"cmd": cmd, "action": "lock"}, ""

    if cmd == "confirm_action":
        action_id = payload.get("action_id")
        if not isinstance(action_id, str) or not action_id.strip() or len(action_id.strip()) > 128:
            return False, None, "confirm_action requires non-empty string 'action_id'."
        return True, {"cmd": cmd, "action_id": action_id.strip()}, ""

    if cmd == "cancel_action":
        raw_id = payload.get("action_id")
        if raw_id is not None and (not isinstance(raw_id, str) or len(raw_id.strip()) > 128):
            return False, None, "cancel_action 'action_id' must be a string."
        clean_id = raw_id.strip() if isinstance(raw_id, str) else ""
        return True, {"cmd": cmd, **({"action_id": clean_id} if clean_id else {})}, ""

    if cmd == "memory_delete":
        raw_id = payload.get("id")
        raw_query = payload.get("query")
        if raw_id is not None:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                return False, None, "memory_delete 'id' must be an integer."
            return True, {"cmd": cmd, "id": raw_id}, ""
        if isinstance(raw_query, str) and raw_query.strip() and len(raw_query.strip()) <= 120:
            return True, {"cmd": cmd, "query": raw_query.strip()}, ""
        return False, None, "memory_delete requires integer 'id' or non-empty string 'query'."

    if cmd == "task_add":
        title = payload.get("title")
        if not isinstance(title, str) or not title.strip() or len(title.strip()) > 200:
            return False, None, "task_add requires non-empty string 'title'."
        due_hint = payload.get("due_hint", "")
        if not isinstance(due_hint, str) or len(due_hint.strip()) > 80:
            return False, None, "task_add 'due_hint' must be a string."
        return True, {"cmd": cmd, "title": title.strip(), "due_hint": due_hint.strip()}, ""

    if cmd in {"task_toggle", "task_delete"}:
        raw_id = payload.get("id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int):
            return False, None, f"{cmd} requires integer 'id'."
        return True, {"cmd": cmd, "id": raw_id}, ""

    if cmd == "list_meetings":
        raw_date = payload.get("date_iso")
        if raw_date is not None:
            if not isinstance(raw_date, str) or (raw_date.strip() and not _is_iso_date_str(raw_date.strip())):
                return False, None, "list_meetings 'date_iso' must be YYYY-MM-DD."
            clean_date = raw_date.strip()
            return True, {"cmd": cmd, **({"date_iso": clean_date} if clean_date else {})}, ""
        return True, {"cmd": cmd}, ""

    if cmd == "add_meeting":
        raw_date = payload.get("date_iso")
        title = payload.get("title")
        time_str = payload.get("time_str", "")
        if not isinstance(raw_date, str) or not _is_iso_date_str(raw_date.strip()):
            return False, None, "add_meeting requires valid YYYY-MM-DD 'date_iso'."
        if not isinstance(title, str) or not title.strip() or len(title.strip()) > 120:
            return False, None, "add_meeting requires non-empty string 'title' (<=120 chars)."
        if time_str is not None and (not isinstance(time_str, str) or len(time_str.strip()) > 20):
            return False, None, "add_meeting 'time_str' must be a string (<=20 chars)."
        return True, {
            "cmd": cmd,
            "date_iso": raw_date.strip(),
            "title": title.strip(),
            "time_str": time_str.strip() if isinstance(time_str, str) else "",
        }, ""

    if cmd == "delete_meeting":
        raw_id = payload.get("id")
        raw_title = payload.get("title")
        if raw_id is not None:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                return False, None, "delete_meeting 'id' must be an integer."
            return True, {"cmd": cmd, "id": raw_id}, ""
        if isinstance(raw_title, str) and raw_title.strip() and len(raw_title.strip()) <= 120:
            return True, {"cmd": cmd, "title": raw_title.strip()}, ""
        return False, None, "delete_meeting requires integer 'id' or non-empty string 'title'."

    return False, None, f"Unsupported command '{cmd}'."
