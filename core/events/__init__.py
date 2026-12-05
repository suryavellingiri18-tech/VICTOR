"""VICTOR — Internal Event Bus & Localhost WebSocket Event Bridge."""

from __future__ import annotations

from core.events.bus import EventBus, EventListener
from core.events.contracts import AssistantState, EventType, VictorEvent, utc_now_iso
from core.events.media_session import MediaSessionReader, should_ignore_media_session
from core.events.telemetry import SystemTelemetrySampler
from core.events.ws_bridge import (
    ALLOWED_LOOPBACK_HOSTS,
    DEFAULT_HUD_HOST,
    DEFAULT_HUD_PORT,
    MAX_CLIENT_FRAME_BYTES,
    WebSocketEventBridge,
    compute_ws_accept_key,
    encode_ws_frame,
    read_ws_frame,
)

__all__ = [
    "AssistantState",
    "EventType",
    "VictorEvent",
    "utc_now_iso",
    "EventBus",
    "EventListener",
    "SystemTelemetrySampler",
    "MediaSessionReader",
    "should_ignore_media_session",
    "ALLOWED_LOOPBACK_HOSTS",
    "DEFAULT_HUD_HOST",
    "DEFAULT_HUD_PORT",
    "MAX_CLIENT_FRAME_BYTES",
    "WebSocketEventBridge",
    "compute_ws_accept_key",
    "encode_ws_frame",
    "read_ws_frame",
]
