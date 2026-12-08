"""VICTOR — Internal Event Bus & Localhost WebSocket Event Bridge."""

from __future__ import annotations

from core.events.bus import EventBus, EventListener
from core.events.contracts import (
    ALLOWED_WS_COMMANDS,
    AssistantState,
    EventType,
    VictorEvent,
    utc_now_iso,
    validate_inbound_ws_command,
)
from core.events.media_session import MediaSessionReader, should_ignore_media_session
from core.events.telemetry import SystemTelemetrySampler
from core.events.ws_bridge import (
    ALLOWED_LOOPBACK_HOSTS,
    DEFAULT_AUTH_TIMEOUT_S,
    DEFAULT_HUD_HOST,
    DEFAULT_HUD_ORIGINS,
    DEFAULT_HUD_PORT,
    MAX_CLIENT_FRAME_BYTES,
    UnmaskedClientFrameError,
    WebSocketEventBridge,
    compute_ws_accept_key,
    encode_ws_frame,
    read_ws_frame,
)

__all__ = [
    "AssistantState",
    "EventType",
    "VictorEvent",
    "ALLOWED_WS_COMMANDS",
    "validate_inbound_ws_command",
    "utc_now_iso",
    "EventBus",
    "EventListener",
    "SystemTelemetrySampler",
    "MediaSessionReader",
    "should_ignore_media_session",
    "ALLOWED_LOOPBACK_HOSTS",
    "DEFAULT_AUTH_TIMEOUT_S",
    "DEFAULT_HUD_HOST",
    "DEFAULT_HUD_ORIGINS",
    "DEFAULT_HUD_PORT",
    "MAX_CLIENT_FRAME_BYTES",
    "UnmaskedClientFrameError",
    "WebSocketEventBridge",
    "compute_ws_accept_key",
    "encode_ws_frame",
    "read_ws_frame",
]
