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
import platform
import sys
import threading
import time
from typing import Any, Callable, Sequence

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

    reply_text = (reflex_res.response_text or "").strip()
    if route_res.route != RouteType.CONVERSATION and clean and reply_text:
        llm_brain = getattr(dispatcher, "llm", None)
        if llm_brain is not None and hasattr(llm_brain, "record_turn"):
            try:
                llm_brain.record_turn(clean, reply_text)
            except Exception:
                pass

    data_dict = reflex_res.data if isinstance(reflex_res.data, dict) else {}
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
        bus.set_state(AssistantState.IDLE, reason="turn_complete")

    if memory_store is not None and clean and not getattr(memory_store, "closed", False):
        try:
            raw_tools = data_dict.get("tool_results")
            tools_seq = raw_tools if isinstance(raw_tools, (list, tuple)) else None
            memory_store.log_turn(
                clean,
                reflex_res.response_text,
                route=route_res.route.value,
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
        output_fn: Callable[[str], None] = print,
        telemetry_sampler: Any | None = None,
        vision_engine: Any | None = None,
        vision_enabled: bool = False,
        memory_store: Any | None = None,
    ) -> None:
        from core.events import EventType, SystemTelemetrySampler, WebSocketEventBridge
        from core.vision import VisionGestureEngine

        self.bus = bus
        self._on_ask = on_ask
        self._on_set_volume = on_set_volume
        self._on_system_intent = on_system_intent
        self._on_stop_tts = on_stop_tts
        self._output_fn = output_fn
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="VictorHUDCmd")
        self._closing = False
        self._initial_vision_enabled = bool(vision_enabled)
        self.memory_store = memory_store
        self.sampler = telemetry_sampler or SystemTelemetrySampler(bus)
        self.vision = vision_engine or VisionGestureEngine(bus, on_action=self._handle_gesture_action)
        self.bridge = WebSocketEventBridge(bus, port=ws_port, on_command=self.handle_command)
        self._event_type = EventType

    def start(self) -> None:
        self.bridge.start()
        self.sampler.start()
        if self._initial_vision_enabled:
            self.vision.set_enabled(True)
        else:
            self.bus.emit(self._event_type.VISION_STATE, self.vision.get_state_payload())
        self._emit_archive_snapshots()
        self._output_fn(f"[WS] HUD bridge listening on ws://{self.bridge.host}:{self.bridge.port}")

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

        if name == "ask":
            text = str(cmd.get("text", "")).strip()
            if not text or self._on_ask is None:
                return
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
            try:
                self._executor.submit(self._run_set_vision_safe, enabled, show_feed_arg)
            except RuntimeError:
                pass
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
            if not bool(cmd.get("confirmed", False)):
                self.bus.emit(
                    self._event_type.ERROR,
                    {"source": "ws_bridge", "message": "Workstation lock requires confirmed=true."},
                )
                return
            try:
                self._executor.submit(
                    self._run_system_intent_safe,
                    "system.lock",
                    {"confirmed": True},
                    tool_name="lock_workstation",
                    refresh_telemetry=False,
                )
            except RuntimeError:
                pass
            return

        if name in {"sync_archive", "memory_delete", "memory_clear", "task_add", "task_toggle", "task_delete"}:
            try:
                self._executor.submit(self._run_archive_command_safe, name, dict(cmd))
            except RuntimeError:
                pass
            return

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

    def _run_set_vision_safe(self, enabled: bool, show_feed: bool | None = None) -> None:
        if self._closing:
            return
        try:
            self.vision.set_enabled(enabled, show_feed=show_feed)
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

    def _emit_archive_snapshots(self) -> None:
        if self.memory_store is None or getattr(self.memory_store, "closed", False):
            return
        try:
            self._emit_memory_snapshot()
            self._emit_tasks_snapshot()
            self._emit_history_snapshot()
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
                    self.memory_store.delete_fact(int(raw_id))
                elif raw_query:
                    self.memory_store.forget_facts(raw_query)
                else:
                    self.bus.emit(
                        self._event_type.ERROR,
                        {"source": "memory", "message": "memory_delete requires 'id' or 'query'."},
                    )
                    return
                self._emit_memory_snapshot()
                return

            if name == "memory_clear":
                self.memory_store.clear_facts()
                self._emit_memory_snapshot()
                self.bus.emit(
                    self._event_type.SYSTEM_NOTICE,
                    {"source": "memory", "message": "Cleared saved memory facts."},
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
                self.memory_store.delete_task(int(raw_id))
                self._emit_tasks_snapshot()
                return
        except Exception as exc:
            self.bus.emit(self._event_type.ERROR, {"source": "memory", "message": str(exc)})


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

    dispatcher.on_memory_change = _on_mem
    dispatcher.on_tasks_change = _on_tasks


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
            )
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
    from core.audio import TTSConfig, VoicePipeline, VoicePipelineConfig, WakeWordConfig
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
        active_assistant = VictorAssistant(
            pipeline=pipeline,
            dispatcher=live_dispatcher,
            llm=brain,
            pipeline_config=pipeline_cfg,
            tts_config=pipeline_cfg.tts,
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
        )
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
) -> int:
    """Run headless HUD backend (EventBus + WebSocketEventBridge + Telemetry) without stdin/mic."""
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
            f"[HUD | {route_res.route.value} | {reflex_res.intent} | "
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
            {"source": "ws_bridge", "message": "stop_tts acknowledged in HUD headless mode."},
        ),
        output_fn=output_fn,
        telemetry_sampler=telemetry_sampler,
        vision_engine=vision_engine,
        vision_enabled=vision_enabled,
        memory_store=active_memory_store,
    )
    output_fn(f"{__app_name__} v{__version__} Headless HUD Mode — Press Ctrl+C to exit.")
    try:
        hud_ctrl.start()
        bus.set_state(AssistantState.IDLE, reason="hud_ready")
        bus.emit(EventType.SYSTEM_NOTICE, {"source": "hud_cli", "message": "Headless HUD backend ready."})
        while True:
            (sleep_fn or time.sleep)(0.1)
    except KeyboardInterrupt:
        output_fn("\nStopping VICTOR headless HUD backend...")
    finally:
        bus.set_state(AssistantState.IDLE, reason="stopped")
        hud_ctrl.stop()
        if owns_memory_store and active_memory_store is not None:
            active_memory_store.close()

    return 0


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
            bridge_enabled=args.bridge,
            ws_port=args.ws_port,
            vision_enabled=args.vision,
        )

    if args.hud:
        return run_hud_cli(ws_port=args.ws_port, vision_enabled=args.vision)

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
