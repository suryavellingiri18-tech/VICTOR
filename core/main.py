"""VICTOR - Core Entry Point, System Health Check, Text CLI, and Voice CLI Mode.

Phase 0 -> Stage 2B:
- Default (`python -m core.main`): prints system health status JSON and exits 0.
- `--text` (`python -m core.main --text`): interactive terminal REPL without audio.
- `--voice` (`python -m core.main --voice [--wake|--no-wake]`): live VoicePipeline
  -> IntentRouter -> ReflexDispatcher -> WindowsSapiTTS loop with Ctrl+C cleanup.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import socket
import sqlite3
import sys
import threading
import time
from typing import Any, Callable, Sequence
import urllib.parse
import urllib.request

from core import __app_name__, __phase__, __version__


def _dispatch_text_turn_to_bus(
    text: str,
    *,
    router: Any,
    dispatcher: Any,
    dispatch_lock: threading.Lock,
    bus: Any | None,
    source: str = "text",
    memory_store: Any | None = None,
    idle_on_complete: bool = True,
) -> tuple[Any, Any]:
    """Classify and dispatch one text turn safely with EventBus updates."""
    from core.events import AssistantState, EventType
    from core.router import RouteType

    clean = (text or "").strip()
    if bus is not None and clean:
        bus.emit(EventType.USER_TRANSCRIPT, {"text": clean, "source": source})
        bus.set_state(AssistantState.THINKING, reason=f"{source}_turn")

    with dispatch_lock:
        route_res = router.classify(text)
        reflex_res = dispatcher.dispatch(route_res)

    data_dict = reflex_res.data if isinstance(reflex_res.data, dict) else {}
    reply_text = (reflex_res.response_text or "").strip()
    is_private_reflex = bool(
        data_dict.get("mail_tainted")
        or data_dict.get("rag_tainted")
        or data_dict.get("source") in {"mail", "local_rag"}
    )
    already_recorded_by_brain = bool(data_dict.get("provider"))
    if route_res.route != RouteType.CONVERSATION and not already_recorded_by_brain and clean and reply_text:
        llm_brain = getattr(dispatcher, "llm", None)
        if llm_brain is not None and hasattr(llm_brain, "record_turn"):
            try:
                llm_brain.record_turn(clean, reply_text, private=is_private_reflex)
            except TypeError:
                llm_brain.record_turn(clean, reply_text)
            except Exception:
                pass
    if bus is not None:
        bus.emit(
            EventType.ASSISTANT_RESPONSE,
            {
                "text": reflex_res.response_text,
                "route": route_res.route.value,
                "intent": reflex_res.intent,
                "latency_ms": round(reflex_res.latency_ms, 2),
                "provider": data_dict.get("provider"),
                "model": data_dict.get("model"),
                "handled": reflex_res.handled,
            },
        )
        if reflex_res.error or route_res.route == RouteType.ERROR:
            bus.emit(
                EventType.ERROR,
                {
                    "source": "dispatch",
                    "intent": reflex_res.intent,
                    "message": reflex_res.error or reflex_res.response_text,
                },
            )
        if idle_on_complete:
            bus.set_state(AssistantState.IDLE, reason="turn_complete")

    if memory_store is not None and clean and not getattr(memory_store, "closed", False):
        try:
            raw_tools = data_dict.get("tool_results")
            tools_seq = raw_tools if isinstance(raw_tools, (list, tuple)) else None
            turn_source = (
                "web"
                if data_dict.get("web_tainted")
                else (
                    "mail"
                    if (data_dict.get("mail_tainted") or data_dict.get("source") == "mail")
                    else (
                        "local_rag"
                        if (data_dict.get("rag_tainted") or data_dict.get("source") == "local_rag")
                        else ("tool" if tools_seq else "user")
                    )
                )
            )
            memory_store.log_turn(
                clean,
                reflex_res.response_text,
                route=route_res.route.value,
                source=turn_source,
                latency_ms=round(reflex_res.latency_ms, 2),
                tools=tools_seq,
            )
            if bus is not None:
                bus.emit(
                    EventType.HISTORY_UPDATED,
                    {"turns": memory_store.list_turns(limit=30)},
                )
        except Exception:
            pass

    return route_res, reflex_res


class _HudBridgeController:
    """Coordinates WebSocketEventBridge, SystemTelemetrySampler, and inbound HUD commands."""

    def __init__(
        self,
        *,
        bus: Any,
        ws_port: int | None,
        on_ask: Callable[[str], None] | None,
        on_set_volume: Callable[[int], tuple[bool, str]] | None = None,
        on_system_intent: Callable[[str, dict[str, Any]], Any] | None = None,
        on_stop_tts: Callable[[], None] | None = None,
        on_listen_once: Callable[[], bool] | None = None,
        on_cancel_listen: Callable[[], None] | None = None,
        on_set_voice_output: Callable[[bool], bool] | None = None,
        on_emit_voice_state: Callable[[], None] | None = None,
        output_fn: Callable[[str], None] = print,
        telemetry_sampler: Any | None = None,
        vision_engine: Any | None = None,
        vision_enabled: bool = False,
        memory_store: Any | None = None,
        confirmation_store: Any | None = None,
        policy_engine: Any | None = None,
        audit_logger: Any | None = None,
        tool_executor: Any | None = None,
        cloud_only: bool = False,
    ) -> None:
        from core.events import EventType, SystemTelemetrySampler, WebSocketEventBridge
        from core.policy import AuditLogger, PolicyEngine
        from core.reflex.confirmation import PendingConfirmationStore
        from core.vision import VisionGestureEngine

        self.bus = bus
        self._on_ask = on_ask
        self._on_set_volume = on_set_volume
        self._on_system_intent = on_system_intent
        self._on_stop_tts = on_stop_tts
        self._on_listen_once = on_listen_once
        self._on_cancel_listen = on_cancel_listen
        self._on_set_voice_output = on_set_voice_output
        self._on_emit_voice_state = on_emit_voice_state
        self._output_fn = output_fn
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="VictorHUDCmd")
        self._closing = False
        self._initial_vision_enabled = bool(vision_enabled)
        self.memory_store = memory_store
        self.confirmation_store = confirmation_store or PendingConfirmationStore()
        self.policy_engine = policy_engine or PolicyEngine()
        self.audit_logger = audit_logger or AuditLogger(self.policy_engine.profile.audit_log_path)
        self.tool_executor = tool_executor
        self._cloud_only = bool(cloud_only)
        self.sampler = telemetry_sampler or SystemTelemetrySampler(bus)
        self.vision = vision_engine or VisionGestureEngine(
            bus,
            on_action=self._handle_gesture_action,
            on_has_pending_confirm=self._has_pending_confirmation,
            show_feed=False,
        )
        self.bridge = WebSocketEventBridge(bus, port=ws_port, on_command=self.handle_command)
        self._event_type = EventType

    def _has_pending_confirmation(self) -> bool:
        try:
            return bool(self.confirmation_store.has_pending())
        except Exception:
            return False

    def start(self) -> None:
        self.bridge.start()
        self.sampler.start()
        if self._initial_vision_enabled:
            self.vision.set_enabled(True)
        else:
            self.bus.emit(self._event_type.VISION_STATE, self.vision.get_state_payload())
        self._emit_archive_snapshots()
        if self._on_emit_voice_state is not None:
            self._on_emit_voice_state()
        self._output_fn(f"[WS] HUD bridge listening on ws://{self.bridge.host}:{self.bridge.port}")
        if self.bridge.auto_generated_token and self.bridge.ws_token:
            self._output_fn(
                f"[WS] Open HUD: http://127.0.0.1:5173/?port={self.bridge.port}#token={self.bridge.ws_token}"
            )

    def stop(self) -> None:
        self._closing = True
        self.vision.stop()
        self.bridge.stop()
        self.sampler.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def handle_command(self, cmd: dict[str, Any]) -> None:
        if self._closing:
            return
        name = str(cmd.get("cmd", "")).strip().lower()
        if name == "stop_tts":
            if self._on_stop_tts is not None:
                self._on_stop_tts()
            else:
                self.bus.emit(
                    self._event_type.SYSTEM_NOTICE,
                    {"source": "ws_bridge", "message": "stop_tts acknowledged."},
                )
            return

        if name == "listen_once":
            if self._on_listen_once is None:
                self.bus.emit(
                    self._event_type.ERROR,
                    {"source": "ws_bridge", "message": "Click-to-talk is not active in this mode."},
                )
                return
            self._on_listen_once()
            return

        if name == "cancel_listen":
            if self._on_cancel_listen is not None:
                self._on_cancel_listen()
            elif self._on_stop_tts is not None:
                self._on_stop_tts()
            return

        if name == "set_voice_output":
            enabled = bool(cmd.get("enabled", True))
            if self._on_set_voice_output is not None:
                self._on_set_voice_output(enabled)
            else:
                self.bus.emit(
                    self._event_type.VOICE_STATE,
                    {"voice_output": enabled, "listening": False},
                )
            return

        if name == "ask":
            text = str(cmd.get("text", "")).strip()
            if not text or self._on_ask is None:
                return
            if self._on_stop_tts is not None:
                self._on_stop_tts()
            try:
                self._executor.submit(self._run_ask_safe, text)
            except RuntimeError:
                pass
            return

        if name == "set_volume":
            raw_level = cmd.get("level")
            if raw_level is None or isinstance(raw_level, bool):
                self.bus.emit(
                    self._event_type.ERROR,
                    {"source": "ws_bridge", "message": "set_volume requires integer 'level' 0-100."},
                )
                return
            try:
                level = max(0, min(100, int(raw_level)))
            except (TypeError, ValueError):
                self.bus.emit(
                    self._event_type.ERROR,
                    {"source": "ws_bridge", "message": "set_volume 'level' must be an integer."},
                )
                return
            try:
                self._executor.submit(self._run_volume_safe, level)
            except RuntimeError:
                pass
            return

        if name == "set_mute":
            mute = bool(cmd.get("mute", True))
            if hasattr(self.vision, "classifier"):
                self.vision.classifier.sync_muted(mute)
            try:
                self._executor.submit(
                    self._run_system_intent_safe,
                    "audio.mute",
                    {"mute": mute},
                    tool_name="mute_audio",
                    refresh_telemetry=True,
                )
            except RuntimeError:
                pass
            return

        if name == "set_vision":
            enabled = bool(cmd.get("enabled", False))
            show_feed = cmd.get("show_feed")
            show_feed_arg = bool(show_feed) if show_feed is not None else None
            if not enabled:
                try:
                    self.vision.stop(wait=False)
                except Exception as exc:
                    self.bus.emit(self._event_type.ERROR, {"source": "vision", "message": str(exc)})
                return
            threading.Thread(
                target=self._run_set_vision_safe,
                args=(True, show_feed_arg),
                name="VictorVisionStart",
                daemon=True,
            ).start()
            return

        if name == "set_vision_feed":
            show_feed = bool(cmd.get("enabled", True))
            try:
                self._executor.submit(self._run_set_vision_feed_safe, show_feed)
            except RuntimeError:
                pass
            return

        if name == "open_app":
            app = str(cmd.get("app", "")).strip()
            if not app:
                self.bus.emit(
                    self._event_type.ERROR,
                    {"source": "ws_bridge", "message": "open_app requires non-empty 'app'."},
                )
                return
            decision = self.policy_engine.evaluate("open_app", {"app": app}, context={"source": "ws_bridge"})
            if decision.tier == "blocked":
                self.audit_logger.log_event(
                    source="ws_bridge",
                    tool_name="open_app",
                    tier="blocked",
                    decision="denied",
                    args={"app": app},
                    success=False,
                    reason=decision.reason,
                )
                self.bus.emit(
                    self._event_type.ERROR,
                    {"source": "policy", "message": decision.reason},
                )
                return
            if decision.tier == "confirm":
                self._issue_confirmation(
                    action=decision.action,
                    summary=decision.summary or f"Launch '{app}'",
                    payload={"tool_name": "open_app", "arguments": {"app": app}, "target_key": decision.target_key},
                    target_key=decision.target_key,
                )
                return
            self.audit_logger.log_event(
                source="ws_bridge",
                tool_name="open_app",
                tier=decision.tier,
                decision="allow",
                args={"app": app},
                success=True,
                reason=decision.reason,
            )
            try:
                self._executor.submit(
                    self._run_system_intent_safe,
                    "app.open",
                    {"app": app},
                    tool_name="open_app",
                    refresh_telemetry=False,
                )
            except RuntimeError:
                pass
            return

        if name == "media_control":
            action = str(cmd.get("action", "")).strip().lower()
            if action not in ("play_pause", "next", "prev"):
                self.bus.emit(
                    self._event_type.ERROR,
                    {"source": "ws_bridge", "message": "media_control requires 'play_pause', 'next', or 'prev'."},
                )
                return
            try:
                self._executor.submit(
                    self._run_system_intent_safe,
                    "audio.media",
                    {"action": action},
                    tool_name="media_control",
                    refresh_telemetry=False,
                )
            except RuntimeError:
                pass
            return

        if name == "quick_action":
            action = str(cmd.get("action", "")).strip().lower()
            if action != "lock":
                self.bus.emit(
                    self._event_type.ERROR,
                    {"source": "ws_bridge", "message": f"Unsupported quick_action: {action}"},
                )
                return
            self._issue_confirmation(
                action="lock",
                summary="Lock Windows workstation",
                payload={},
                target_key="system:lock",
            )
            return

        if name == "confirm_action":
            action_id = str(cmd.get("action_id", "")).strip()
            pending = self.confirmation_store.consume_by_action_id(action_id)
            if pending is None:
                self.audit_logger.log_event(
                    source="ws_bridge",
                    tool_name="confirm_action",
                    tier="confirm",
                    decision="denied",
                    args={"action_id": action_id},
                    success=False,
                    reason="Confirmation expired or invalid action_id.",
                    action_id=action_id,
                )
                self.bus.emit(
                    self._event_type.ERROR,
                    {
                        "source": "confirmation",
                        "message": "Confirmation expired or invalid action_id.",
                        "action_id": action_id,
                    },
                )
                return
            try:
                self._executor.submit(self.execute_confirmed_pending, pending)
            except RuntimeError:
                pass
            return

        if name == "cancel_action":
            action_id = str(cmd.get("action_id", "")).strip()
            pending = (
                self.confirmation_store.consume_by_action_id(action_id)
                if action_id
                else self.confirmation_store.consume_latest()
            )
            if pending is not None:
                self.audit_logger.log_event(
                    source="ws_bridge",
                    tool_name=pending.action,
                    tier="confirm",
                    decision="denied",
                    args=pending.payload,
                    success=False,
                    reason="Cancelled by user via HUD cancel_action.",
                    action_id=pending.action_id,
                )
            self.bus.emit(
                self._event_type.SYSTEM_NOTICE,
                {
                    "source": "confirmation",
                    "action_id": action_id,
                    "cancelled": True,
                    "message": (
                        f"Cancelled {pending.summary.lower()}."
                        if pending is not None
                        else "No active confirmation to cancel."
                    ),
                },
            )
            return

        if name in {
            "sync_archive",
            "memory_delete",
            "memory_clear",
            "task_add",
            "task_toggle",
            "task_delete",
            "list_meetings",
            "add_meeting",
            "delete_meeting",
        }:
            try:
                self._executor.submit(self._run_archive_command_safe, name, dict(cmd))
            except RuntimeError:
                pass
            return

        if name == "get_setup_status":
            try:
                self._executor.submit(self._run_setup_status_safe)
            except RuntimeError:
                pass
            return

        if name == "index_rag":
            try:
                self._executor.submit(self._run_index_rag_safe)
            except RuntimeError:
                pass
            return

    def _run_setup_status_safe(self) -> None:
        if self._closing:
            return
        try:
            doctor = run_doctor_check()
            ollama_reachable = bool(doctor["ollama"].get("reachable"))
            local_only = (not self._cloud_only) and ollama_reachable
            payload = {
                "app_name": doctor.get("app_name"),
                "version": doctor.get("version"),
                "cloud_only": self._cloud_only,
                "local_only": local_only,
                "private_boundaries_local_only": True,
                "ollama": {
                    "base_url": doctor["ollama"].get("base_url"),
                    "configured_model": doctor["ollama"].get("configured_model"),
                    "reachable": bool(doctor["ollama"].get("reachable")),
                    "model_present": bool(doctor["ollama"].get("model_present")),
                    "keep_alive": doctor["ollama"].get("keep_alive"),
                },
                "cookbook": doctor.get("cookbook") or {},
                "mail": doctor.get("mail") or {},
                "rag": doctor.get("rag") or {},
                "cloud_keys": {
                    "groq": doctor["env"]["keys"].get("VICTOR_CLOUD_API_KEY") == "SET",
                    "nim": doctor["env"]["keys"].get("VICTOR_NIM_API_KEY") == "SET",
                    "gemini": doctor["env"]["keys"].get("VICTOR_GEMINI_API_KEY") == "SET",
                },
            }
            self.bus.emit(self._event_type.SETUP_STATUS, payload)
        except Exception as exc:
            self.bus.emit(self._event_type.ERROR, {"source": "setup_status", "message": str(exc)})

    def _run_index_rag_safe(self) -> None:
        if self._closing:
            return
        try:
            from core.rag import LocalRAGIndexer

            indexer = LocalRAGIndexer()
            try:
                stats = indexer.index_directories()
                totals = indexer.get_stats()
            finally:
                indexer.close()
            msg = (
                f"Indexed {stats['indexed']} local file(s) "
                f"(unchanged={stats['skipped_unchanged']}, total={totals['documents']})."
            )
            self.bus.emit(
                self._event_type.TOOL_CALLED,
                {"tool_name": "index_rag", "ok": True, "summary": msg, "intent": "rag.index"},
            )
            self.bus.emit(
                self._event_type.SYSTEM_NOTICE,
                {"source": "rag", "message": msg},
            )
            self._run_setup_status_safe()
        except Exception as exc:
            self.bus.emit(self._event_type.ERROR, {"source": "rag", "message": str(exc)})

    def _run_ask_safe(self, text: str) -> None:
        if self._closing or self._on_ask is None:
            return
        try:
            self._on_ask(text)
        except Exception as exc:
            self.bus.emit(self._event_type.ERROR, {"source": "hud_ask", "message": str(exc)})

    def _run_volume_safe(self, level: int) -> None:
        if self._closing:
            return
        try:
            if self._on_set_volume is not None:
                ok, msg = self._on_set_volume(level)
            elif self._on_system_intent is not None:
                res = self._on_system_intent("audio.volume", {"action": "set", "level": level})
                ok, msg = bool(res.handled), str(res.response_text)
            else:
                return
            if not ok:
                self.bus.emit(self._event_type.ERROR, {"source": "hud_volume", "message": msg})
            self.sampler.emit_once()
        except Exception as exc:
            self.bus.emit(self._event_type.ERROR, {"source": "hud_volume", "message": str(exc)})

    def _run_system_intent_safe(
        self,
        intent: str,
        args: dict[str, Any],
        *,
        tool_name: str,
        refresh_telemetry: bool,
    ) -> None:
        if self._closing or self._on_system_intent is None:
            return
        try:
            res = self._on_system_intent(intent, args)
            ok = bool(res.handled)
            msg = str(res.response_text)
            self.bus.emit(
                self._event_type.TOOL_CALLED,
                {"tool_name": tool_name, "ok": ok, "summary": msg, "intent": intent},
            )
            if ok:
                self.bus.emit(
                    self._event_type.SYSTEM_NOTICE,
                    {"source": tool_name, "message": msg},
                )
            else:
                self.bus.emit(
                    self._event_type.ERROR,
                    {"source": tool_name, "intent": intent, "message": msg},
                )
            if refresh_telemetry:
                self.sampler.emit_once()
        except Exception as exc:
            self.bus.emit(self._event_type.ERROR, {"source": tool_name, "message": str(exc)})

    def control_vision(self, enabled: bool) -> tuple[bool, str]:
        """Toggle webcam hand tracking from text/voice reflex intents."""
        if self._closing:
            return False, "HUD bridge is shutting down."
        target = bool(enabled)
        if target:
            state = self.vision.set_enabled(True)
            if state.get("active"):
                return True, "Hand tracking enabled."
            err = str(state.get("error") or "Camera unavailable.")
            return True, f"Could not enable hand tracking: {err}"
        self.vision.stop(wait=False)
        return True, "Hand tracking turned off."

    def control_vision_feed(self, show_feed: bool) -> tuple[bool, str]:
        """Toggle raw camera feed underlay independently from hand tracking."""
        if self._closing:
            return False, "HUD bridge is shutting down."
        target = bool(show_feed)
        if hasattr(self.vision, "set_show_feed"):
            self.vision.set_show_feed(target)
        return True, "Camera feed shown." if target else "Camera feed hidden (2D landmarks only)."

    def _run_set_vision_safe(self, enabled: bool, show_feed: bool | None = None) -> None:
        if self._closing:
            return
        try:
            if enabled:
                self.vision.set_enabled(True, show_feed=show_feed)
            else:
                self.vision.stop(wait=False)
        except Exception as exc:
            self.bus.emit(self._event_type.ERROR, {"source": "vision", "message": str(exc)})

    def _run_set_vision_feed_safe(self, show_feed: bool) -> None:
        if self._closing:
            return
        try:
            if hasattr(self.vision, "set_show_feed"):
                self.vision.set_show_feed(show_feed)
        except Exception as exc:
            self.bus.emit(self._event_type.ERROR, {"source": "vision", "message": str(exc)})

    def _handle_gesture_action(self, intent: str, args: dict[str, Any]) -> None:
        from core.vision import ALLOWED_GESTURE_INTENTS

        if self._closing or intent not in ALLOWED_GESTURE_INTENTS:
            return
        if intent == "tts.stop":
            if self._on_stop_tts is not None:
                self._on_stop_tts()
            self.bus.emit(
                self._event_type.TOOL_CALLED,
                {"tool_name": "gesture_stop_tts", "ok": True, "summary": "Stopped speech playback.", "intent": "tts.stop"},
            )
            return
        if intent == "listen.cancel":
            if self._on_cancel_listen is not None:
                self._on_cancel_listen()
            elif self._on_stop_tts is not None:
                self._on_stop_tts()
            self.bus.emit(
                self._event_type.TOOL_CALLED,
                {"tool_name": "gesture_cancel_listen", "ok": True, "summary": "Aborted active listening.", "intent": "listen.cancel"},
            )
            return
        if intent == "action.cancel":
            self.handle_command({"cmd": "cancel_action"})
            self.bus.emit(
                self._event_type.TOOL_CALLED,
                {"tool_name": "gesture_cancel_action", "ok": True, "summary": "Cancelled pending confirmation.", "intent": "action.cancel"},
            )
            return
        if intent == "audio.volume":
            level = max(0, min(100, int(args.get("level", 50))))
            self._run_volume_safe(level)
            return
        if intent == "audio.mute":
            self._run_system_intent_safe(
                "audio.mute",
                {"mute": bool(args.get("mute", True))},
                tool_name="gesture_mute",
                refresh_telemetry=True,
            )
            return
        if intent == "audio.media":
            action = str(args.get("action", "play_pause"))
            self._run_system_intent_safe(
                "audio.media",
                {"action": action},
                tool_name="gesture_media",
                refresh_telemetry=False,
            )

    def _emit_memory_snapshot(self) -> None:
        if self.memory_store is None or getattr(self.memory_store, "closed", False):
            return
        self.bus.emit(
            self._event_type.MEMORY_UPDATED,
            {"facts": self.memory_store.list_facts(limit=50)},
        )

    def _emit_tasks_snapshot(self) -> None:
        if self.memory_store is None or getattr(self.memory_store, "closed", False):
            return
        self.bus.emit(
            self._event_type.TASKS_UPDATED,
            {"tasks": self.memory_store.list_tasks(limit=50)},
        )

    def _emit_history_snapshot(self) -> None:
        if self.memory_store is None or getattr(self.memory_store, "closed", False):
            return
        self.bus.emit(
            self._event_type.HISTORY_UPDATED,
            {"turns": self.memory_store.list_turns(limit=30)},
        )

    def _emit_calendar_snapshot(self) -> None:
        if self.memory_store is None or getattr(self.memory_store, "closed", False):
            return
        self.bus.emit(
            self._event_type.CALENDAR_UPDATED,
            {"meetings": self.memory_store.list_meetings(limit=150)},
        )

    def _emit_archive_snapshots(self) -> None:
        if self.memory_store is None or getattr(self.memory_store, "closed", False):
            return
        try:
            self._emit_memory_snapshot()
            self._emit_tasks_snapshot()
            self._emit_history_snapshot()
            self._emit_calendar_snapshot()
        except Exception as exc:
            self.bus.emit(self._event_type.ERROR, {"source": "memory", "message": str(exc)})

    def _run_archive_command_safe(self, name: str, cmd: dict[str, Any]) -> None:
        if self._closing:
            return
        if self.memory_store is None or getattr(self.memory_store, "closed", False):
            self.bus.emit(
                self._event_type.ERROR,
                {"source": "memory", "message": "Persistent memory store is not available."},
            )
            return
        try:
            if name == "sync_archive":
                self._emit_archive_snapshots()
                return

            if name == "memory_delete":
                raw_id = cmd.get("id")
                raw_query = str(cmd.get("query", "")).strip()
                if raw_id is not None and not isinstance(raw_id, bool):
                    fact_id = int(raw_id)
                    facts = self.memory_store.list_facts(limit=500)
                    match = next((f for f in facts if int(f.get("id", -1)) == fact_id), None)
                    preview = (
                        f"{match.get('key')}: {match.get('value')}"
                        if match is not None
                        else f"#{fact_id}"
                    )
                    self._issue_confirmation(
                        action="memory_delete",
                        summary=f"Delete saved memory fact ({preview})",
                        payload={"id": fact_id},
                    )
                    return
                if raw_query:
                    facts = self.memory_store.list_facts(limit=500)
                    q_lower = raw_query.lower()
                    matches = [
                        f
                        for f in facts
                        if q_lower in str(f.get("key", "")).lower()
                        or q_lower in str(f.get("value", "")).lower()
                    ]
                    count = len(matches)
                    self._issue_confirmation(
                        action="memory_delete",
                        summary=f"Delete {count} saved memory fact(s) matching '{raw_query}'",
                        payload={"query": raw_query, "count": count},
                    )
                    return
                self.bus.emit(
                    self._event_type.ERROR,
                    {"source": "memory", "message": "memory_delete requires 'id' or 'query'."},
                )
                return

            if name == "memory_clear":
                count = len(self.memory_store.list_facts(limit=1000))
                self._issue_confirmation(
                    action="memory_clear",
                    summary=f"Clear all {count} saved memory fact(s)",
                    payload={"count": count},
                )
                return

            if name == "task_add":
                title = str(cmd.get("title", "")).strip()
                due_hint = str(cmd.get("due_hint", "")).strip()
                if not title:
                    self.bus.emit(
                        self._event_type.ERROR,
                        {"source": "tasks", "message": "task_add requires non-empty 'title'."},
                    )
                    return
                self.memory_store.add_task(title, due_hint=due_hint)
                self._emit_tasks_snapshot()
                return

            if name == "task_toggle":
                raw_id = cmd.get("id")
                if raw_id is None or isinstance(raw_id, bool):
                    self.bus.emit(
                        self._event_type.ERROR,
                        {"source": "tasks", "message": "task_toggle requires integer 'id'."},
                    )
                    return
                self.memory_store.toggle_task(int(raw_id))
                self._emit_tasks_snapshot()
                return

            if name == "task_delete":
                raw_id = cmd.get("id")
                if raw_id is None or isinstance(raw_id, bool):
                    self.bus.emit(
                        self._event_type.ERROR,
                        {"source": "tasks", "message": "task_delete requires integer 'id'."},
                    )
                    return
                task_id = int(raw_id)
                tasks = self.memory_store.list_tasks(limit=200)
                match = next((t for t in tasks if int(t.get("id", -1)) == task_id), None)
                title = str(match.get("title", "")).strip() if match is not None else ""
                summary = f"Delete task '{title}'" if title else f"Delete task #{task_id}"
                self._issue_confirmation(
                    action="task_delete",
                    summary=summary,
                    payload={"id": task_id},
                )
                return

            if name == "list_meetings":
                self._emit_calendar_snapshot()
                return

            if name == "add_meeting":
                date_iso = str(cmd.get("date_iso", "")).strip()
                title = str(cmd.get("title", "")).strip()
                time_str = str(cmd.get("time_str", "")).strip()
                if not date_iso or not title:
                    self.bus.emit(
                        self._event_type.ERROR,
                        {"source": "calendar", "message": "add_meeting requires 'date_iso' and 'title'."},
                    )
                    return
                self.memory_store.add_meeting(date_iso, title, time_str=time_str, created_by="hud")
                self._emit_calendar_snapshot()
                return

            if name == "delete_meeting":
                raw_id = cmd.get("id")
                raw_title = str(cmd.get("title", "")).strip()
                target: int | str = (
                    int(raw_id)
                    if (raw_id is not None and not isinstance(raw_id, bool))
                    else raw_title
                )
                if not str(target).strip():
                    self.bus.emit(
                        self._event_type.ERROR,
                        {"source": "calendar", "message": "delete_meeting requires 'id' or 'title'."},
                    )
                    return
                self.memory_store.delete_meeting(target)
                self._emit_calendar_snapshot()
                return
        except Exception as exc:
            self.bus.emit(self._event_type.ERROR, {"source": "memory", "message": str(exc)})

    def _issue_confirmation(
        self,
        *,
        action: str,
        summary: str,
        payload: dict[str, Any],
        source: str = "hud",
        target_key: str = "",
    ) -> None:
        from core.reflex.confirmation import (
            CONTENT_BOUND_TOOLS,
            PendingConfirmationCapacityError,
            canonical_args_digest,
            summarize_action_args,
        )

        norm_action = str(action or "").strip().lower()
        base_tool = norm_action.removeprefix("tool:")
        args_digest = (
            canonical_args_digest(payload)
            if (norm_action in CONTENT_BOUND_TOOLS or base_tool in CONTENT_BOUND_TOOLS)
            else ""
        )
        preview = summarize_action_args(base_tool, payload)
        full_summary = f"{summary} {preview}".strip() if (preview and preview not in summary) else summary

        try:
            pending = self.confirmation_store.issue(
                action=action,
                summary=full_summary,
                payload=payload,
                source=source,
                target_key=target_key,
                args_digest=args_digest,
            )
        except PendingConfirmationCapacityError as cap_err:
            try:
                self.audit_logger.log_event(
                    source=source,
                    tool_name=action,
                    tier="confirm",
                    decision="denied",
                    args=payload,
                    success=False,
                    reason=str(cap_err),
                )
            except Exception:
                pass
            self.bus.emit(
                self._event_type.ERROR,
                {"source": "confirmation", "message": str(cap_err)},
            )
            return

        try:
            self.audit_logger.log_event(
                source=source,
                tool_name=action,
                tier="confirm",
                decision="confirm_required",
                args=payload,
                success=False,
                reason=full_summary,
                action_id=pending.action_id,
            )
        except Exception as audit_err:
            self.confirmation_store.consume_by_action_id(pending.action_id)
            self.bus.emit(
                self._event_type.ERROR,
                {"source": "audit", "message": f"Audit logging failed; confirmation aborted: {audit_err}"},
            )
            return

        self.bus.emit(
            self._event_type.CONFIRM_REQUIRED,
            {
                "action_id": pending.action_id,
                "action": pending.action,
                "summary": pending.summary,
                "expires_in_s": int(round(self.confirmation_store.ttl_s)),
            },
        )

    def execute_confirmed_pending(self, pending: Any) -> dict[str, Any]:
        """Execute a server-verified PendingConfirmation (invoked from HUD confirm_action or voice confirm.yes)."""
        if self._closing:
            return {"handled": False, "action": pending.action, "error": "Controller closing."}
        action = str(pending.action or "").strip().lower()
        payload = dict(pending.payload or {})
        try:
            if action.startswith("tool:") or payload.get("tool_name"):
                tool_name = str(payload.get("tool_name") or action.removeprefix("tool:")).strip()
                tool_args = dict(payload.get("arguments") or {})
                if self.tool_executor is not None:
                    from core.llm.contracts import LLMToolCall

                    self.confirmation_store.grant_approved(pending)
                    res_dict = self.tool_executor(
                        LLMToolCall(
                            id=f"confirm_{pending.action_id}",
                            name=tool_name,
                            arguments=tool_args,
                        )
                    )
                    ok = bool(res_dict.get("ok", False))
                    msg = str(res_dict.get("message") or res_dict.get("error") or f"Executed {tool_name}.")
                    self.bus.emit(
                        self._event_type.SYSTEM_NOTICE if ok else self._event_type.ERROR,
                        {"source": "policy", "message": msg, "action_id": pending.action_id},
                    )
                    return {
                        "handled": ok,
                        "action": action,
                        "action_id": pending.action_id,
                        "response_text": msg,
                        "error": res_dict.get("error"),
                    }
                if tool_name == "open_app":
                    self._run_system_intent_safe(
                        "app.open",
                        tool_args,
                        tool_name="open_app",
                        refresh_telemetry=False,
                    )
                    self.audit_logger.log_event(
                        source=getattr(pending, "source", "hud"),
                        tool_name="open_app",
                        tier="confirm",
                        decision="confirmed",
                        args=tool_args,
                        success=True,
                        reason="Confirmed open_app.",
                        action_id=pending.action_id,
                    )
                    return {
                        "handled": True,
                        "action": action,
                        "action_id": pending.action_id,
                        "response_text": f"Opening {tool_args.get('app', 'app')}.",
                    }

            if action == "lock":
                self._run_system_intent_safe(
                    "system.lock",
                    {"confirmed": True},
                    tool_name="lock_workstation",
                    refresh_telemetry=False,
                )
                self.audit_logger.log_event(
                    source=getattr(pending, "source", "hud"),
                    tool_name="lock_workstation",
                    tier="confirm",
                    decision="confirmed",
                    args=payload,
                    success=True,
                    reason="Confirmed workstation lock.",
                    action_id=pending.action_id,
                )
                return {
                    "handled": True,
                    "action": "lock",
                    "action_id": pending.action_id,
                    "response_text": "Locking the workstation.",
                }

            if self.memory_store is None or getattr(self.memory_store, "closed", False):
                self.bus.emit(
                    self._event_type.ERROR,
                    {"source": "memory", "message": "Persistent memory store is not available."},
                )
                return {
                    "handled": False,
                    "action": action,
                    "error": "Persistent memory store is not available.",
                }

            if action == "memory_delete":
                raw_id = payload.get("id")
                raw_query = str(payload.get("query") or "").strip()
                deleted = 0
                if raw_id is not None and not isinstance(raw_id, bool):
                    deleted = 1 if self.memory_store.delete_fact(int(raw_id)) else 0
                elif raw_query:
                    deleted = int(self.memory_store.forget_facts(raw_query))
                self._emit_memory_snapshot()
                msg = f"Deleted {deleted} saved memory fact(s)."
                self.audit_logger.log_event(
                    source=getattr(pending, "source", "hud"),
                    tool_name="memory_delete",
                    tier="confirm",
                    decision="confirmed",
                    args=payload,
                    success=True,
                    reason=msg,
                    action_id=pending.action_id,
                )
                self.bus.emit(
                    self._event_type.SYSTEM_NOTICE,
                    {"source": "memory", "message": msg},
                )
                return {
                    "handled": True,
                    "action": "memory_delete",
                    "deleted": deleted,
                    "action_id": pending.action_id,
                    "response_text": msg,
                }

            if action == "memory_clear":
                deleted = int(self.memory_store.clear_facts())
                self._emit_memory_snapshot()
                msg = f"Cleared {deleted} saved memory fact(s)."
                self.audit_logger.log_event(
                    source=getattr(pending, "source", "hud"),
                    tool_name="memory_clear",
                    tier="confirm",
                    decision="confirmed",
                    args=payload,
                    success=True,
                    reason=msg,
                    action_id=pending.action_id,
                )
                self.bus.emit(
                    self._event_type.SYSTEM_NOTICE,
                    {"source": "memory", "message": msg},
                )
                return {
                    "handled": True,
                    "action": "memory_clear",
                    "deleted": deleted,
                    "action_id": pending.action_id,
                    "response_text": msg,
                }

            if action == "task_delete":
                task_id = int(payload.get("id", payload.get("task_id", 0)))
                deleted = bool(self.memory_store.delete_task(task_id)) if task_id > 0 else False
                self._emit_tasks_snapshot()
                msg = "Deleted scheduled task." if deleted else "Task not found."
                self.audit_logger.log_event(
                    source=getattr(pending, "source", "hud"),
                    tool_name="task_delete",
                    tier="confirm",
                    decision="confirmed",
                    args=payload,
                    success=deleted,
                    reason=msg,
                    action_id=pending.action_id,
                )
                self.bus.emit(
                    self._event_type.SYSTEM_NOTICE,
                    {"source": "tasks", "message": msg},
                )
                return {
                    "handled": deleted,
                    "action": "task_delete",
                    "deleted": deleted,
                    "task_id": task_id,
                    "action_id": pending.action_id,
                    "response_text": msg,
                }

            self.bus.emit(
                self._event_type.ERROR,
                {"source": "confirmation", "message": f"Unsupported pending action: {action}"},
            )
            return {"handled": False, "action": action, "error": f"Unsupported action: {action}"}
        except Exception as exc:
            self.bus.emit(self._event_type.ERROR, {"source": "confirmation", "message": str(exc)})
            return {"handled": False, "action": action, "error": str(exc)}


def _wire_memory_callbacks(dispatcher: Any, bus: Any | None, memory_store: Any | None) -> None:
    """Attach MemoryStore to dispatcher and emit EventBus snapshots on mutations."""
    if memory_store is None:
        return
    if getattr(dispatcher, "memory_store", None) is None:
        dispatcher.memory_store = memory_store
    if bus is None:
        return
    from core.events import EventType

    prev_mem_cb = getattr(dispatcher, "on_memory_change", None)
    prev_task_cb = getattr(dispatcher, "on_tasks_change", None)
    prev_cal_cb = getattr(dispatcher, "on_calendar_change", None)

    def _on_mem() -> None:
        if prev_mem_cb is not None:
            prev_mem_cb()
        if not getattr(memory_store, "closed", False):
            bus.emit(EventType.MEMORY_UPDATED, {"facts": memory_store.list_facts(limit=50)})

    def _on_tasks() -> None:
        if prev_task_cb is not None:
            prev_task_cb()
        if not getattr(memory_store, "closed", False):
            bus.emit(EventType.TASKS_UPDATED, {"tasks": memory_store.list_tasks(limit=50)})

    def _on_cal() -> None:
        if prev_cal_cb is not None:
            prev_cal_cb()
        if not getattr(memory_store, "closed", False):
            bus.emit(EventType.CALENDAR_UPDATED, {"meetings": memory_store.list_meetings(limit=150)})

    dispatcher.on_memory_change = _on_mem
    dispatcher.on_tasks_change = _on_tasks
    dispatcher.on_calendar_change = _on_cal


def get_system_status() -> dict[str, Any]:
    """Retrieve the core system health and environment status.

    Returns:
        dict[str, Any]: A structured status report containing runtime details,
        app metadata, and foundation health state.
    """
    return {
        "app_name": __app_name__,
        "version": __version__,
        "phase": __phase__,
        "status": "healthy",
        "system": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "os_name": platform.system(),
            "architecture": platform.machine(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
    }


def run_text_cli(
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    dispatcher: Any | None = None,
    bridge_enabled: bool = False,
    ws_port: int | None = None,
    event_bus: Any | None = None,
    telemetry_sampler: Any | None = None,
    vision_enabled: bool = False,
    memory_store: Any | None = None,
) -> int:
    """Run an interactive terminal loop over IntentRouter and ReflexDispatcher."""
    from core.events import AssistantState, EventBus, EventType
    from core.llm import HybridLLMBrain
    from core.memory import MemoryStore
    from core.reflex import (
        ReflexDispatcher,
        SystemReflexHandler,
        create_default_system_backend,
    )
    from core.router import IntentRouter

    router = IntentRouter()
    owns_memory_store = False
    active_memory_store = memory_store
    if dispatcher is None:
        if active_memory_store is None:
            active_memory_store = MemoryStore()
            owns_memory_store = True
        brain = HybridLLMBrain.from_env()
        system_handler = SystemReflexHandler(action_backend=create_default_system_backend())
        active_dispatcher = ReflexDispatcher(
            system_handler=system_handler,
            llm=brain,
            voice_mode=False,
            memory_store=active_memory_store,
        )
    else:
        active_dispatcher = dispatcher
        if active_memory_store is None:
            active_memory_store = getattr(active_dispatcher, "memory_store", None)

    dispatch_lock = threading.Lock()
    bus: EventBus | None = event_bus if event_bus is not None else (EventBus() if bridge_enabled else None)
    _wire_memory_callbacks(active_dispatcher, bus, active_memory_store)
    if bus is not None:
        from core.assistant import bind_dispatcher_live_context

        bind_dispatcher_live_context(active_dispatcher, bus)
    hud_ctrl: _HudBridgeController | None = None

    if bus is not None:
        prev_tool_cb = getattr(active_dispatcher, "on_tool_call", None)

        def _on_tool(tool_info: dict[str, Any]) -> None:
            if prev_tool_cb is not None:
                prev_tool_cb(tool_info)
            bus.emit(EventType.TOOL_CALLED, dict(tool_info))

        active_dispatcher.on_tool_call = _on_tool

        if bridge_enabled:
            def _hud_ask(query_text: str) -> None:
                route_res, reflex_res = _dispatch_text_turn_to_bus(
                    query_text,
                    router=router,
                    dispatcher=active_dispatcher,
                    dispatch_lock=dispatch_lock,
                    bus=bus,
                    source="hud",
                    memory_store=active_memory_store,
                )
                output_fn(
                    f"\n[HUD | {route_res.route.value} | {reflex_res.intent} | "
                    f"{reflex_res.latency_ms:.2f} ms] {reflex_res.response_text}"
                )

            def _hud_set_vol(level: int) -> tuple[bool, str]:
                with dispatch_lock:
                    res = active_dispatcher.system_handler.handle(
                        "audio.volume", {"action": "set", "level": level}
                    )
                return res.handled, res.response_text

            def _hud_sys_intent(intent: str, args: dict[str, Any]) -> Any:
                with dispatch_lock:
                    return active_dispatcher.system_handler.handle(intent, args)

            hud_ctrl = _HudBridgeController(
                bus=bus,
                ws_port=ws_port,
                on_ask=_hud_ask,
                on_set_volume=_hud_set_vol,
                on_system_intent=_hud_sys_intent,
                on_stop_tts=lambda: bus.emit(
                    EventType.SYSTEM_NOTICE,
                    {"source": "ws_bridge", "message": "stop_tts acknowledged in text mode."},
                ),
                output_fn=output_fn,
                telemetry_sampler=telemetry_sampler,
                vision_enabled=vision_enabled,
                memory_store=active_memory_store,
                confirmation_store=active_dispatcher.confirmation_store,
                policy_engine=getattr(active_dispatcher, "policy_engine", None),
                audit_logger=getattr(active_dispatcher, "audit_logger", None),
                tool_executor=getattr(active_dispatcher, "_tool_executor", None),
            )
            active_dispatcher.on_store_confirm = hud_ctrl.execute_confirmed_pending
            active_dispatcher.on_confirm_required = lambda payload: bus.emit(EventType.CONFIRM_REQUIRED, payload)
            active_dispatcher.on_vision_control = hud_ctrl.control_vision
            active_dispatcher.on_vision_feed = hud_ctrl.control_vision_feed
            active_dispatcher.on_vision_status = hud_ctrl.vision.get_state_payload
            hud_ctrl.start()
        bus.emit(EventType.SYSTEM_NOTICE, {"source": "text_cli", "message": "Text mode ready."})

    output_fn(f"{__app_name__} v{__version__} Interactive Text Mode (type 'exit' or 'quit' to stop)")
    try:
        while True:
            try:
                line = input_fn("victor> ")
            except (EOFError, KeyboardInterrupt):
                output_fn("\nExiting text mode.")
                break

            if line.strip().lower() in {"exit", "quit", ":q"}:
                output_fn("Exiting text mode.")
                break

            route_res, reflex_res = _dispatch_text_turn_to_bus(
                line,
                router=router,
                dispatcher=active_dispatcher,
                dispatch_lock=dispatch_lock,
                bus=bus,
                source="text",
                memory_store=active_memory_store,
            )
            output_fn(
                f"[{route_res.route.value} | {reflex_res.intent} | conf={route_res.confidence:.2f} | "
                f"{reflex_res.latency_ms:.2f} ms] {reflex_res.response_text}"
            )
    finally:
        if bus is not None:
            bus.set_state(AssistantState.IDLE, reason="stopped")
        if hud_ctrl is not None:
            hud_ctrl.stop()
        if owns_memory_store and active_memory_store is not None:
            active_memory_store.close()

    return 0


def _default_esc_pressed() -> bool:
    """Non-blocking Windows console poll returning True when Esc is pressed."""
    if sys.platform != "win32":
        return False
    try:
        import msvcrt
    except ImportError:
        return False

    pressed = False
    while msvcrt.kbhit():
        ch = msvcrt.getch()
        if ch in (b"\x00", b"\xe0") and msvcrt.kbhit():
            _ = msvcrt.getch()
        elif ch == b"\x1b":
            pressed = True
    return pressed


def run_voice_cli(
    wake_enabled: bool = True,
    threshold: float = 0.50,
    voice_name: str = "",
    tts_engine: str | None = None,
    tts_voice: str = "",
    output_fn: Callable[[str], None] = print,
    assistant: Any | None = None,
    stop_key_checker: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    bridge_enabled: bool = False,
    ws_port: int | None = None,
    event_bus: Any | None = None,
    telemetry_sampler: Any | None = None,
    vision_enabled: bool = False,
    memory_store: Any | None = None,
) -> int:
    """Run the live voice assistant loop until Ctrl+C with clean shutdown."""
    from core.assistant import TurnMetrics, VictorAssistant
    from core.audio import (
        TTSConfig,
        VoicePipeline,
        VoicePipelineConfig,
        WakeWordConfig,
        create_tts_engine,
    )
    from core.events import EventBus, EventType
    from core.memory import MemoryStore
    from core.reflex import ReflexResult
    from core.router import RouteResult

    def _on_turn(metrics: TurnMetrics, route_res: RouteResult, _reflex_res: ReflexResult) -> None:
        output_fn(f"[STT] {metrics.transcript}")
        output_fn(
            f"[{metrics.route} | {metrics.intent} | conf={route_res.confidence:.2f} | "
            f"stt={metrics.stt_ms:.1f}ms router={metrics.router_ms:.2f}ms "
            f"reflex={metrics.reflex_ms:.2f}ms tts={metrics.tts_ms:.1f}ms] {metrics.response_text}"
        )

    bus: EventBus | None = event_bus
    if bus is None and assistant is not None:
        bus = getattr(assistant, "event_bus", None)
    if bus is None and bridge_enabled:
        bus = EventBus()

    owns_memory_store = False
    active_memory_store = memory_store
    if assistant is None:
        from core.llm import HybridLLMBrain
        from core.reflex import (
            ReflexDispatcher,
            SystemReflexHandler,
            create_default_system_backend,
        )

        if active_memory_store is None:
            active_memory_store = MemoryStore()
            owns_memory_store = True

        brain = HybridLLMBrain.from_env()
        live_dispatcher = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=create_default_system_backend()),
            llm=brain,
            voice_mode=True,
            memory_store=active_memory_store,
        )
        pipeline_cfg = VoicePipelineConfig(
            wake=WakeWordConfig(
                enabled=wake_enabled,
                model_path="models/hey_victor.onnx",
                melspec_model_path="models/melspectrogram.onnx",
                embedding_model_path="models/embedding_model.onnx",
                threshold=threshold,
            ),
            tts=TTSConfig(voice_name=voice_name),
        )
        pipeline = VoicePipeline(
            config=pipeline_cfg,
            on_wake=lambda ev: output_fn(f"[WAKE] 'Hey Victor' detected (score={ev.score:.3f})"),
            on_error=lambda err: output_fn(f"[ERROR] {err}"),
        )
        tts_backend = create_tts_engine(
            engine=tts_engine,
            config=pipeline_cfg.tts,
            voice=(tts_voice or None),
        )
        active_assistant = VictorAssistant(
            pipeline=pipeline,
            dispatcher=live_dispatcher,
            llm=brain,
            pipeline_config=pipeline_cfg,
            tts_config=pipeline_cfg.tts,
            tts=tts_backend,
            on_turn=_on_turn,
            event_bus=bus,
            memory_store=active_memory_store,
        )
    else:
        active_assistant = assistant
        if active_memory_store is None:
            active_memory_store = getattr(active_assistant, "memory_store", None)
        if active_assistant.on_turn is None:
            active_assistant.on_turn = _on_turn

    hud_ctrl: _HudBridgeController | None = None
    if bridge_enabled and bus is not None:
        def _voice_stop_tts() -> None:
            try:
                active_assistant.tts.stop()
                output_fn("[TTS] Playback stopped (HUD).")
                bus.emit(
                    EventType.SYSTEM_NOTICE,
                    {"source": "ws_bridge", "message": "Playback stopped from HUD."},
                )
            except Exception as stop_err:
                output_fn(f"[ERROR] Could not stop TTS playback: {stop_err}")

        def _voice_hud_ask(query_text: str) -> None:
            if hasattr(active_assistant, "process_text"):
                active_assistant.process_text(query_text, segment_id="hud", source="hud", speak=True)

        def _voice_set_vol(level: int) -> tuple[bool, str]:
            disp = getattr(active_assistant, "dispatcher", None)
            if disp is None:
                return False, "No system dispatcher attached."
            lock = getattr(active_assistant, "_dispatch_lock", None)
            if lock is not None:
                with lock:
                    res = disp.system_handler.handle("audio.volume", {"action": "set", "level": level})
            else:
                res = disp.system_handler.handle("audio.volume", {"action": "set", "level": level})
            return res.handled, res.response_text

        def _voice_sys_intent(intent: str, args: dict[str, Any]) -> Any:
            disp = getattr(active_assistant, "dispatcher", None)
            if disp is None:
                from core.reflex.contracts import ReflexResult

                return ReflexResult(handled=False, intent=intent, response_text="No system dispatcher attached.")
            lock = getattr(active_assistant, "_dispatch_lock", None)
            if lock is not None:
                with lock:
                    return disp.system_handler.handle(intent, args)
            return disp.system_handler.handle(intent, args)

        voice_disp = getattr(active_assistant, "dispatcher", None)
        hud_ctrl = _HudBridgeController(
            bus=bus,
            ws_port=ws_port,
            on_ask=_voice_hud_ask,
            on_set_volume=_voice_set_vol,
            on_system_intent=_voice_sys_intent,
            on_stop_tts=_voice_stop_tts,
            output_fn=output_fn,
            telemetry_sampler=telemetry_sampler,
            vision_enabled=vision_enabled,
            memory_store=active_memory_store,
            confirmation_store=getattr(voice_disp, "confirmation_store", None),
            policy_engine=getattr(voice_disp, "policy_engine", None),
            audit_logger=getattr(voice_disp, "audit_logger", None),
            tool_executor=getattr(voice_disp, "_tool_executor", None),
        )
        if voice_disp is not None:
            voice_disp.on_store_confirm = hud_ctrl.execute_confirmed_pending
            voice_disp.on_confirm_required = lambda payload: bus.emit(EventType.CONFIRM_REQUIRED, payload)
        hud_ctrl.start()

    mode_label = "WAKE-WORD ('Hey Victor')" if wake_enabled else "DIRECT VAD (--no-wake)"
    output_fn(
        f"{__app_name__} v{__version__} Voice Mode [{mode_label}] — "
        "Press Esc to stop TTS, Ctrl+C to exit."
    )
    key_poll = stop_key_checker or _default_esc_pressed

    try:
        active_assistant.start()
        while True:
            if key_poll():
                try:
                    active_assistant.tts.stop()
                    output_fn("[TTS] Playback stopped (Esc).")
                except Exception as stop_err:
                    output_fn(f"[ERROR] Could not stop TTS playback: {stop_err}")
            (sleep_fn or time.sleep)(0.05)
    except KeyboardInterrupt:
        output_fn("\nStopping VICTOR voice assistant...")
    finally:
        active_assistant.close()
        if hud_ctrl is not None:
            hud_ctrl.stop()
        if owns_memory_store and active_memory_store is not None:
            active_memory_store.close()

    return 0


def run_hud_cli(
    output_fn: Callable[[str], None] = print,
    ws_port: int | None = None,
    dispatcher: Any | None = None,
    event_bus: Any | None = None,
    telemetry_sampler: Any | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    vision_enabled: bool = False,
    vision_engine: Any | None = None,
    memory_store: Any | None = None,
    tts_engine: str | None = None,
    tts_voice: str = "",
    voice_name: str = "",
    voice_session: Any | None = None,
    voice_output: bool = True,
    prewarm: bool | None = None,
    cloud_only: bool = False,
    stdin_watchdog: bool = False,
) -> int:
    """Run headless HUD backend (EventBus + WebSocketEventBridge + Telemetry + Opt-In Voice)."""
    from core.audio import HudVoiceSession
    from core.events import AssistantState, EventBus, EventType
    from core.llm import HybridLLMBrain
    from core.memory import MemoryStore
    from core.reflex import (
        ReflexDispatcher,
        SystemReflexHandler,
        create_default_system_backend,
    )
    from core.router import IntentRouter

    effective_vision = False if cloud_only else bool(vision_enabled)
    effective_tts_engine = tts_engine if (tts_engine is not None or not cloud_only) else "sapi"

    router = IntentRouter()
    owns_memory_store = False
    active_memory_store = memory_store
    if dispatcher is None:
        if active_memory_store is None:
            active_memory_store = MemoryStore()
            owns_memory_store = True
        brain = HybridLLMBrain.from_env(cloud_only=cloud_only)
        active_dispatcher = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=create_default_system_backend()),
            llm=brain,
            voice_mode=False,
            memory_store=active_memory_store,
        )
    else:
        active_dispatcher = dispatcher
        if active_memory_store is None:
            active_memory_store = getattr(active_dispatcher, "memory_store", None)

    dispatch_lock = threading.Lock()
    bus = event_bus or EventBus()
    _wire_memory_callbacks(active_dispatcher, bus, active_memory_store)
    from core.assistant import bind_dispatcher_live_context

    bind_dispatcher_live_context(active_dispatcher, bus)

    prev_tool_cb = getattr(active_dispatcher, "on_tool_call", None)

    def _on_tool(tool_info: dict[str, Any]) -> None:
        if prev_tool_cb is not None:
            prev_tool_cb(tool_info)
        bus.emit(EventType.TOOL_CALLED, dict(tool_info))

    active_dispatcher.on_tool_call = _on_tool

    def _dispatch_hud_turn(query_text: str, source: str, *, idle_on_complete: bool) -> str:
        route_res, reflex_res = _dispatch_text_turn_to_bus(
            query_text,
            router=router,
            dispatcher=active_dispatcher,
            dispatch_lock=dispatch_lock,
            bus=bus,
            source=source,
            memory_store=active_memory_store,
            idle_on_complete=idle_on_complete,
        )
        output_fn(
            f"[HUD | {route_res.route.value} | {reflex_res.intent} | "
            f"{reflex_res.latency_ms:.2f} ms] {reflex_res.response_text}"
        )
        return reflex_res.response_text

    active_voice_session = voice_session or HudVoiceSession(
        bus=bus,
        on_turn_text=lambda text: _dispatch_hud_turn(
            text,
            "hud_voice",
            idle_on_complete=not active_voice_session.voice_output_enabled,
        ),
        tts_engine=effective_tts_engine,
        tts_voice=tts_voice,
        voice_name=voice_name,
        voice_output_enabled=voice_output,
        output_fn=output_fn,
    )

    def _hud_ask(query_text: str) -> None:
        speak_enabled = active_voice_session.voice_output_enabled
        reply_text = _dispatch_hud_turn(
            query_text,
            "hud",
            idle_on_complete=not speak_enabled,
        )
        if speak_enabled and (reply_text or "").strip():
            active_voice_session.speak_reply(reply_text)
        if bus.current_state != AssistantState.IDLE:
            bus.set_state(AssistantState.IDLE, reason="turn_complete")

    def _hud_set_vol(level: int) -> tuple[bool, str]:
        with dispatch_lock:
            res = active_dispatcher.system_handler.handle(
                "audio.volume", {"action": "set", "level": level}
            )
        return res.handled, res.response_text

    def _hud_sys_intent(intent: str, args: dict[str, Any]) -> Any:
        with dispatch_lock:
            return active_dispatcher.system_handler.handle(intent, args)

    hud_ctrl = _HudBridgeController(
        bus=bus,
        ws_port=ws_port,
        on_ask=_hud_ask,
        on_set_volume=_hud_set_vol,
        on_system_intent=_hud_sys_intent,
        on_stop_tts=active_voice_session.stop_tts,
        on_listen_once=active_voice_session.start_listen_once,
        on_cancel_listen=active_voice_session.cancel_listen,
        on_set_voice_output=active_voice_session.set_voice_output,
        on_emit_voice_state=active_voice_session.emit_voice_state,
        output_fn=output_fn,
        telemetry_sampler=telemetry_sampler,
        vision_engine=vision_engine,
        vision_enabled=effective_vision,
        memory_store=active_memory_store,
        confirmation_store=active_dispatcher.confirmation_store,
        policy_engine=getattr(active_dispatcher, "policy_engine", None),
        audit_logger=getattr(active_dispatcher, "audit_logger", None),
        tool_executor=getattr(active_dispatcher, "_tool_executor", None),
        cloud_only=cloud_only,
    )
    active_dispatcher.on_store_confirm = hud_ctrl.execute_confirmed_pending
    active_dispatcher.on_confirm_required = lambda payload: bus.emit(EventType.CONFIRM_REQUIRED, payload)
    active_dispatcher.on_vision_control = hud_ctrl.control_vision
    active_dispatcher.on_vision_feed = hud_ctrl.control_vision_feed
    active_dispatcher.on_vision_status = hud_ctrl.vision.get_state_payload
    should_prewarm = False if cloud_only else ((dispatcher is None) if prewarm is None else bool(prewarm))
    prewarm_stop = threading.Event()

    def _run_background_prewarm() -> None:
        if prewarm_stop.is_set():
            return
        if hasattr(active_voice_session, "prewarm"):
            try:
                active_voice_session.prewarm()
            except Exception:
                pass
        if prewarm_stop.is_set():
            return
        active_llm = getattr(active_dispatcher, "llm", None)
        if active_llm is not None and hasattr(active_llm, "prewarm"):
            try:
                active_llm.prewarm()
            except Exception:
                pass

    shutdown_event = threading.Event()
    if stdin_watchdog:
        def _watch_stdin_eof() -> None:
            try:
                stream = getattr(sys.stdin, "buffer", None) or sys.stdin
                while not shutdown_event.is_set():
                    chunk = stream.read(1)
                    if not chunk:
                        break
            except Exception:
                pass
            shutdown_event.set()

        threading.Thread(
            target=_watch_stdin_eof,
            name="VictorStdinWatchdog",
            daemon=True,
        ).start()

    output_fn(f"{__app_name__} v{__version__} Headless HUD Mode — Press Ctrl+C to exit.")
    try:
        hud_ctrl.start()
        bus.set_state(AssistantState.IDLE, reason="hud_ready")
        bus.emit(EventType.SYSTEM_NOTICE, {"source": "hud_cli", "message": "Headless HUD backend ready."})
        if should_prewarm:
            threading.Thread(
                target=_run_background_prewarm,
                name="VictorHUDPrewarm",
                daemon=True,
            ).start()
        while not shutdown_event.is_set():
            (sleep_fn or time.sleep)(0.1)
    except KeyboardInterrupt:
        output_fn("\nStopping VICTOR headless HUD backend...")
    finally:
        shutdown_event.set()
        prewarm_stop.set()
        bus.set_state(AssistantState.IDLE, reason="stopped")
        active_voice_session.close()
        hud_ctrl.stop()
        if owns_memory_store and active_memory_store is not None:
            active_memory_store.close()

    return 0


def _read_env_keys_readonly(env_path: Path) -> dict[str, bool]:
    """Inspect .env + process env presence cleanly as booleans (never reads values out)."""
    found: dict[str, bool] = {}
    if env_path.is_file():
        try:
            with open(env_path, "r", encoding="utf-8-sig") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    k = key.strip()
                    v = val.strip().strip('"').strip("'")
                    if k:
                        found[k] = bool(v)
        except OSError:
            pass
    for key in (
        "VICTOR_CLOUD_API_KEY",
        "VICTOR_NIM_API_KEY",
        "VICTOR_GEMINI_API_KEY",
        "VICTOR_OLLAMA_BASE_URL",
        "VICTOR_OLLAMA_MODEL",
        "VICTOR_TTS_ENGINE",
        "VICTOR_TTS_VOICE",
    ):
        env_val = os.environ.get(key, "").strip()
        if env_val:
            found[key] = True
        elif key not in found:
            found[key] = False
    return found


def run_doctor_check(
    *,
    env_file: str | Path = ".env",
    memory_db_path: str | Path = Path("data") / "victor_memory.db",
    models_dir: str | Path = Path("models") / "kokoro",
    hud_dir: str | Path = Path("ui") / "hud",
    urlopen_fn: Callable[..., Any] | None = None,
    connect_probe_fn: Callable[..., Any] | None = None,
    sd_module: Any | None = None,
) -> dict[str, Any]:
    """Run read-only Stage 6C diagnostics without mutating files or leaking secrets."""
    env_path = Path(env_file)
    env_keys = _read_env_keys_readonly(env_path)
    env_status = {
        "env_file_exists": env_path.is_file(),
        "keys": {k: ("SET" if env_keys.get(k) else "MISSING") for k in (
            "VICTOR_CLOUD_API_KEY",
            "VICTOR_NIM_API_KEY",
            "VICTOR_GEMINI_API_KEY",
            "VICTOR_OLLAMA_BASE_URL",
            "VICTOR_OLLAMA_MODEL",
            "VICTOR_TTS_ENGINE",
            "VICTOR_TTS_VOICE",
        )},
    }

    ollama_url = os.environ.get("VICTOR_OLLAMA_BASE_URL", "http://localhost:11434").strip() or "http://localhost:11434"
    ollama_model = os.environ.get("VICTOR_OLLAMA_MODEL", "llama3.2:3b").strip() or "llama3.2:3b"
    ollama_keep_alive = os.environ.get("VICTOR_OLLAMA_KEEP_ALIVE", "30m").strip() or "30m"
    try:
        ollama_num_ctx = max(512, int(os.environ.get("VICTOR_OLLAMA_NUM_CTX", "2048").strip() or "2048"))
    except ValueError:
        ollama_num_ctx = 2048
    parsed_ollama = urllib.parse.urlsplit(ollama_url)
    o_host = parsed_ollama.hostname or "127.0.0.1"
    o_port = parsed_ollama.port or (443 if parsed_ollama.scheme == "https" else 80)
    probe_fn = connect_probe_fn or socket.create_connection
    open_fn = urlopen_fn or urllib.request.urlopen

    ollama_reachable = False
    model_present = False
    ollama_models: list[str] = []
    ollama_model_sizes: dict[str, int] = {}
    ollama_error: str | None = None
    try:
        sock = probe_fn((o_host, o_port), timeout=0.8)
        if sock is not None:
            sock.close()
        ollama_reachable = True
        tags_url = f"{ollama_url.rstrip('/')}/api/tags"
        req = urllib.request.Request(tags_url, method="GET")
        with open_fn(req, timeout=1.5) as resp:
            raw_tags = resp.read().decode("utf-8", errors="replace")
        tags_data = json.loads(raw_tags)
        for item in tags_data.get("models", []) if isinstance(tags_data, dict) else []:
            if isinstance(item, dict) and item.get("name"):
                m_name = str(item["name"])
                ollama_models.append(m_name)
                if isinstance(item.get("size"), int) and item["size"] > 0:
                    ollama_model_sizes[m_name] = int(item["size"])
        model_present = any(
            m == ollama_model or m.split(":", 1)[0] == ollama_model.split(":", 1)[0]
            for m in ollama_models
        )
    except Exception as exc:
        ollama_error = str(exc)

    k_dir = Path(models_dir)
    int8_path = k_dir / "kokoro-v1.0.int8.onnx"
    fp32_path = k_dir / "kokoro-v1.0.onnx"
    voices_path = k_dir / "voices-v1.0.bin"
    active_model_path = int8_path if int8_path.is_file() else (fp32_path if fp32_path.is_file() else None)
    try:
        import kokoro_onnx  # noqa: F401
        kokoro_pkg = True
    except Exception:
        kokoro_pkg = False
    kokoro_status = {
        "package_installed": kokoro_pkg,
        "model_ready": bool(active_model_path and voices_path.is_file() and voices_path.stat().st_size > 0),
        "model_file": str(active_model_path) if active_model_path else None,
        "model_bytes": active_model_path.stat().st_size if active_model_path else 0,
        "voices_exists": voices_path.is_file(),
        "voices_bytes": voices_path.stat().st_size if voices_path.is_file() else 0,
    }

    audio_status: dict[str, Any] = {
        "available": False,
        "input_devices": 0,
        "output_devices": 0,
        "default_input": None,
        "default_output": None,
        "error": None,
    }
    try:
        sd = sd_module
        if sd is None:
            import sounddevice as sd  # type: ignore[no-redef]
        devices = list(sd.query_devices())
        in_devs = [d for d in devices if int(d.get("max_input_channels", 0)) > 0]
        out_devs = [d for d in devices if int(d.get("max_output_channels", 0)) > 0]
        default_pair = getattr(getattr(sd, "default", None), "device", (None, None))
        in_idx = default_pair[0] if isinstance(default_pair, (list, tuple)) and len(default_pair) >= 2 else None
        out_idx = default_pair[1] if isinstance(default_pair, (list, tuple)) and len(default_pair) >= 2 else None
        audio_status.update(
            {
                "available": True,
                "input_devices": len(in_devs),
                "output_devices": len(out_devs),
                "default_input": (
                    str(devices[in_idx].get("name"))
                    if isinstance(in_idx, int) and 0 <= in_idx < len(devices)
                    else None
                ),
                "default_output": (
                    str(devices[out_idx].get("name"))
                    if isinstance(out_idx, int) and 0 <= out_idx < len(devices)
                    else None
                ),
            }
        )
    except Exception as exc:
        audio_status["error"] = str(exc)

    db_path = Path(memory_db_path)
    db_status: dict[str, Any] = {
        "path": str(db_path),
        "exists": db_path.is_file(),
        "size_bytes": db_path.stat().st_size if db_path.is_file() else 0,
        "facts": None,
        "turns": None,
        "tasks": None,
        "error": None,
    }
    if db_path.is_file():
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
            for tbl in ("facts", "turns", "tasks"):
                row = conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()
                db_status[tbl] = int(row[0]) if row else 0
        except Exception as exc:
            db_status["error"] = str(exc)
        finally:
            if conn is not None:
                conn.close()

    h_dir = Path(hud_dir)
    hud_status = {
        "package_json": (h_dir / "package.json").is_file(),
        "node_modules": (h_dir / "node_modules").is_dir(),
        "dist_built": (h_dir / "dist" / "index.html").is_file(),
        "logo_svg": (h_dir / "public" / "victor-logo.svg").is_file(),
        "obsidian_bg": (h_dir / "public" / "backgrounds" / "victor-web-obsidian.png").is_file(),
        "porcelain_bg": (h_dir / "public" / "backgrounds" / "victor-web-porcelain.png").is_file(),
    }

    from core.mail import DEFAULT_MAIL_DB_PATH, ReadOnlyGmailClient
    from core.policy import AuditLogger, PolicyProfile
    from core.rag import DEFAULT_RAG_DB_PATH

    policy_profile = PolicyProfile.from_config()
    audit_path = Path(policy_profile.audit_log_path)
    audit_entries = AuditLogger(audit_path, enabled=False).count_entries() if audit_path.is_file() else 0
    policy_status = {
        "allowed_dirs": len(policy_profile.allowed_dirs),
        "safe_apps": len(policy_profile.safe_apps),
        "confirm_apps": len(policy_profile.confirm_apps),
        "blocked_tools": len(policy_profile.blocked_tools),
        "audit_log_path": str(audit_path),
        "audit_log_exists": audit_path.is_file(),
        "audit_entries": audit_entries,
    }

    rag_db_path = Path(DEFAULT_RAG_DB_PATH)
    rag_docs = 0
    if rag_db_path.is_file():
        rag_conn: sqlite3.Connection | None = None
        try:
            rag_conn = sqlite3.connect(f"file:{rag_db_path.resolve().as_posix()}?mode=ro", uri=True)
            row = rag_conn.execute("SELECT COUNT(*) FROM documents;").fetchone()
            rag_docs = int(row[0]) if row else 0
        except Exception:
            rag_docs = 0
        finally:
            if rag_conn is not None:
                rag_conn.close()
    rag_status = {
        "db_path": str(rag_db_path),
        "exists": rag_db_path.is_file(),
        "documents": rag_docs,
    }

    mail_db_path = Path(DEFAULT_MAIL_DB_PATH)
    mail_msgs = 0
    if mail_db_path.is_file():
        mail_conn: sqlite3.Connection | None = None
        try:
            mail_conn = sqlite3.connect(f"file:{mail_db_path.resolve().as_posix()}?mode=ro", uri=True)
            row = mail_conn.execute("SELECT COUNT(*) FROM messages;").fetchone()
            mail_msgs = int(row[0]) if row else 0
        except Exception:
            mail_msgs = 0
        finally:
            if mail_conn is not None:
                mail_conn.close()
    mail_oauth_configured = False
    try:
        mail_oauth_configured = ReadOnlyGmailClient().is_configured()
    except Exception:
        mail_oauth_configured = False
    mail_status = {
        "db_path": str(mail_db_path),
        "exists": mail_db_path.is_file(),
        "messages": mail_msgs,
        "oauth_configured": mail_oauth_configured,
    }

    import importlib.util
    import shutil
    from core.llm.cookbook import detect_host_cookbook
    from core.self_dev import SelfDevWorkspace

    cookbook_status = detect_host_cookbook(
        ollama_model,
        installed_model_sizes=ollama_model_sizes,
        num_ctx=ollama_num_ctx,
        keep_alive=ollama_keep_alive,
    )

    media_status = {
        "pillow": bool(importlib.util.find_spec("PIL")),
        "opencv": bool(importlib.util.find_spec("cv2")),
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "ffprobe": bool(shutil.which("ffprobe")),
        "faster_whisper": bool(importlib.util.find_spec("faster_whisper")),
        "vtracer": bool(importlib.util.find_spec("vtracer")),
        "svgo": bool(shutil.which("svgo")),
    }

    self_dev_status = SelfDevWorkspace().get_status()

    return {
        "app_name": __app_name__,
        "version": __version__,
        "env": env_status,
        "ollama": {
            "base_url": ollama_url,
            "configured_model": ollama_model,
            "keep_alive": ollama_keep_alive,
            "reachable": ollama_reachable,
            "model_present": model_present,
            "installed_models": ollama_models,
            "error": ollama_error,
        },
        "cookbook": cookbook_status,
        "kokoro": kokoro_status,
        "audio": audio_status,
        "memory_db": db_status,
        "hud": hud_status,
        "policy": policy_status,
        "rag": rag_status,
        "mail": mail_status,
        "media": media_status,
        "self_dev": {
            "branch": self_dev_status.get("branch") or "none",
            "on_self_dev_branch": bool(self_dev_status.get("on_self_dev_branch")),
            "dirty": bool(self_dev_status.get("dirty")),
            "isolation_ready": bool(self_dev_status.get("isolation_ready")),
            "git_available": bool(self_dev_status.get("git_available")),
        },
    }


def format_doctor_report(report: dict[str, Any]) -> str:
    """Format run_doctor_check() output into a crisp terminal summary without secret values."""
    env_sec = report["env"]
    oll = report["ollama"]
    kok = report["kokoro"]
    aud = report["audio"]
    db = report["memory_db"]
    hud = report["hud"]

    lines = [
        "=" * 56,
        f" {report['app_name']} v{report['version']} Doctor Report (Read-Only)",
        "=" * 56,
        f"[.env] File: {'PRESENT' if env_sec['env_file_exists'] else 'MISSING'}",
    ]
    for key_name, state in env_sec["keys"].items():
        lines.append(f"  - {key_name}: {state}")

    oll_state = (
        f"REACHABLE ({oll['configured_model']}: {'READY' if oll['model_present'] else 'MISSING'})"
        if oll["reachable"]
        else f"OFFLINE ({oll['error'] or 'unreachable'})"
    )
    lines.append(f"[Ollama] {oll['base_url']} -> {oll_state} | keep_alive={oll.get('keep_alive', '30m')}")
    cb = report.get("cookbook")
    if isinstance(cb, dict):
        lines.append(f"[Cookbook] {cb.get('fit_status', 'unknown').upper()} | {cb.get('reason', '')}")
    lines.append(
        f"[Kokoro] pkg={'OK' if kok['package_installed'] else 'MISSING'} | "
        f"models={'READY' if kok['model_ready'] else 'MISSING'}"
    )
    if aud["available"]:
        lines.append(
            f"[Audio] mics={aud['input_devices']} ({aud['default_input'] or 'none'}) | "
            f"speakers={aud['output_devices']} ({aud['default_output'] or 'none'})"
        )
    else:
        lines.append(f"[Audio] UNAVAILABLE ({aud['error'] or 'sounddevice missing'})")

    if db["exists"]:
        lines.append(
            f"[Memory DB] {db['path']} ({db['size_bytes']} B) | "
            f"facts={db['facts']}, turns={db['turns']}, tasks={db['tasks']}"
        )
    else:
        lines.append(f"[Memory DB] {db['path']} -> NOT CREATED YET")

    lines.append(
        f"[HUD] pkg={'OK' if hud['package_json'] else 'MISSING'} | "
        f"node_modules={'OK' if hud['node_modules'] else 'MISSING'} | "
        f"dist={'OK' if hud['dist_built'] else 'MISSING'} | "
        f"bgs={'OK' if (hud['obsidian_bg'] and hud['porcelain_bg']) else 'PARTIAL/MISSING'}"
    )
    pol = report.get("policy")
    if isinstance(pol, dict):
        audit_state = (
            f"{pol['audit_log_path']} ({pol['audit_entries']} entries)"
            if pol.get("audit_log_exists")
            else f"{pol.get('audit_log_path', 'logs/audit.log')} (not written yet)"
        )
        lines.append(
            f"[Policy] allowed_dirs={pol.get('allowed_dirs', 0)} | safe_apps={pol.get('safe_apps', 0)} | "
            f"confirm_apps={pol.get('confirm_apps', 0)} | audit={audit_state}"
        )
    rag = report.get("rag")
    if isinstance(rag, dict):
        rag_state = (
            f"{rag['db_path']} ({rag['documents']} documents)"
            if rag.get("exists")
            else f"{rag.get('db_path', 'data/victor_rag.db')} -> NOT INDEXED YET"
        )
        lines.append(f"[RAG] {rag_state}")
    mail = report.get("mail")
    if isinstance(mail, dict):
        oauth_state = "CONFIGURED" if mail.get("oauth_configured") else "UNCONFIGURED"
        mail_state = (
            f"{mail['db_path']} ({mail['messages']} messages) | oauth={oauth_state}"
            if mail.get("exists")
            else f"{mail.get('db_path', 'data/victor_mail.db')} -> NOT CACHED YET | oauth={oauth_state}"
        )
        lines.append(f"[Mail] {mail_state}")
    media = report.get("media")
    if isinstance(media, dict):
        lines.append(
            f"[Media] pillow={'OK' if media.get('pillow') else 'MISSING'} | "
            f"cv2={'OK' if media.get('opencv') else 'MISSING'} | "
            f"ffmpeg={'OK' if media.get('ffmpeg') else 'MISSING'} | "
            f"vtracer={'OK' if media.get('vtracer') else 'MISSING'} | "
            f"svgo={'OK' if media.get('svgo') else 'MISSING'}"
        )
    sdev = report.get("self_dev")
    if isinstance(sdev, dict):
        lines.append(
            f"[Self-Dev] branch={sdev.get('branch') or 'none'} | "
            f"isolated={'YES' if sdev.get('on_self_dev_branch') else 'NO'} | "
            f"dirty={'YES' if sdev.get('dirty') else 'NO'} | "
            f"isolation_ready={'READY' if sdev.get('isolation_ready') else 'BLOCKED'}"
        )
    lines.append("=" * 56)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for health check, --text, and --voice modes."""
    parser = argparse.ArgumentParser(description="VICTOR Core CLI")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--text",
        action="store_true",
        help="Start interactive text CLI for testing Stage 2A router and reflexes.",
    )
    mode_group.add_argument(
        "--voice",
        action="store_true",
        help="Start live voice assistant (VoicePipeline -> Router -> Reflex -> TTS).",
    )
    mode_group.add_argument(
        "--hud",
        action="store_true",
        help="Start headless HUD WebSocket bridge and telemetry sampler without stdin/mic.",
    )
    mode_group.add_argument(
        "--doctor",
        action="store_true",
        help="Run a read-only diagnostic check (.env, Ollama, Kokoro, sounddevice, memory DB, HUD).",
    )
    mode_group.add_argument(
        "--index-rag",
        action="store_true",
        help="Build or incrementally refresh the local SQLite FTS5 RAG document index.",
    )
    wake_group = parser.add_mutually_exclusive_group()
    wake_group.add_argument(
        "--wake",
        dest="wake_enabled",
        action="store_true",
        default=True,
        help="Require 'Hey Victor' wake word in --voice mode (default).",
    )
    wake_group.add_argument(
        "--no-wake",
        dest="wake_enabled",
        action="store_false",
        help="Use direct VAD listening without wake word in --voice mode.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Wake-word activation threshold in --voice --wake mode (default: 0.50).",
    )
    parser.add_argument(
        "--voice-name",
        type=str,
        default="",
        help="Optional Windows SAPI voice name for TTS output.",
    )
    parser.add_argument(
        "--tts-engine",
        type=str,
        choices=["auto", "kokoro", "sapi"],
        default=None,
        help="TTS backend engine: auto (Kokoro CPU with SAPI fallback), kokoro, or sapi.",
    )
    parser.add_argument(
        "--tts-voice",
        type=str,
        default="",
        help="Optional Kokoro neural TTS voice (e.g. bm_george, bm_lewis, am_michael, af_sarah).",
    )
    parser.add_argument(
        "--bridge",
        action="store_true",
        help="Start localhost WebSocket HUD event bridge (Stage 4A-1).",
    )
    parser.add_argument(
        "--ws-port",
        type=int,
        default=None,
        help="Port for the localhost WebSocket HUD bridge (default: 8765 or VICTOR_HUD_PORT).",
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        default=False,
        help="Opt-in webcam 21-landmark hand gesture control on startup (default: off).",
    )
    parser.add_argument(
        "--cloud-only",
        action="store_true",
        default=False,
        help="Zero-GPU tryout mode: skip local Ollama/Kokoro/Whisper/Vision startup and use cloud APIs.",
    )
    parser.add_argument(
        "--stdin-watchdog",
        action="store_true",
        default=False,
        help="Shut down cleanly when stdin hits EOF (used by Tauri sidecar host).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for running core health check, `--text`, or `--voice` CLI."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.text:
        return run_text_cli(
            bridge_enabled=args.bridge,
            ws_port=args.ws_port,
            vision_enabled=args.vision,
        )

    if args.voice:
        return run_voice_cli(
            wake_enabled=args.wake_enabled,
            threshold=args.threshold,
            voice_name=args.voice_name,
            tts_engine=args.tts_engine,
            tts_voice=args.tts_voice,
            bridge_enabled=args.bridge,
            ws_port=args.ws_port,
            vision_enabled=args.vision,
        )

    if args.hud:
        return run_hud_cli(
            ws_port=args.ws_port,
            vision_enabled=args.vision,
            tts_engine=args.tts_engine,
            tts_voice=args.tts_voice,
            voice_name=args.voice_name,
            cloud_only=args.cloud_only,
            stdin_watchdog=args.stdin_watchdog,
        )

    if args.doctor:
        print(format_doctor_report(run_doctor_check()))
        return 0

    if args.index_rag:
        from core.rag import LocalRAGIndexer

        indexer = LocalRAGIndexer()
        try:
            stats = indexer.index_directories()
            totals = indexer.get_stats()
        finally:
            indexer.close()
        print(
            f"[RAG] Indexed {stats['indexed']} file(s) | "
            f"unchanged={stats['skipped_unchanged']} | pruned={stats['pruned']} | "
            f"total={totals['documents']} ({totals['db_path']})"
        )
        return 0

    status_report = get_system_status()
    print("=" * 50)
    print(f" {status_report['app_name']} System Status Check ")
    print("=" * 50)
    print(json.dumps(status_report, indent=2))
    print("=" * 50)
    print(f"Core health: {status_report['status'].upper()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
