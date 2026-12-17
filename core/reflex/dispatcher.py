"""VICTOR — Deterministic Reflex Dispatcher.

Stage 2A: Coordinates execution of RouteResult objects across math, system,
and window reflexes, managing explicit confirmation state for destructive actions.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable

from core import __app_name__, __phase__, __version__
from core.llm.contracts import LLMToolCall
from core.llm.tools import ALLOWLISTED_TOOL_SCHEMAS, AllowlistedToolExecutor
from core.policy import TIER_BLOCKED, TIER_CONFIRM, AuditLogger, PolicyEngine
from core.reflex.confirmation import PendingConfirmation, PendingConfirmationStore
from core.reflex.contracts import ReflexResult
from core.reflex.math_eval import SafeMathEvaluator
from core.reflex.system_reflex import SystemReflexHandler
from core.reflex.window_control import WindowControlHandler, WindowInfo
from core.router.contracts import RouteResult, RouteType


@dataclass(frozen=True)
class _PendingClose:
    hwnd: int
    title: str
    expires_at_mono: float


@dataclass(frozen=True)
class _PendingDisambiguation:
    intent: str
    args: dict[str, Any]
    candidates: tuple[WindowInfo, ...]
    expires_at_mono: float


_SOURCE_APP_ALIASES: dict[str, str] = {
    "chrome": "Chrome",
    "google.chrome": "Chrome",
    "msedge": "Edge",
    "edge": "Edge",
    "brave": "Brave",
    "firefox": "Firefox",
    "opera": "Opera",
    "vivaldi": "Vivaldi",
    "arc": "Arc",
    "spotify": "Spotify",
    "spotifyab.music": "Spotify",
    "youtubemusic": "YouTube Music",
    "youtube music": "YouTube Music",
    "applemusic": "Apple Music",
    "apple music": "Apple Music",
    "itunes": "iTunes",
    "foobar2000": "foobar2000",
    "musicbee": "MusicBee",
    "tidal": "TIDAL",
    "deezer": "Deezer",
    "soundcloud": "SoundCloud",
    "aimp": "AIMP",
    "winamp": "Winamp",
}


def format_media_source_app(source_app: str) -> str:
    """Convert raw executable or AUMID strings into a clean display app name."""
    raw = (source_app or "").strip()
    if not raw:
        return ""
    if "!" in raw:
        raw = raw.split("!", 1)[0]
    if "\\" in raw or "/" in raw:
        raw = raw.replace("\\", "/").rsplit("/", 1)[-1]
    low = raw.lower()
    if low.endswith(".exe"):
        raw = raw[:-4]
        low = raw.lower()
    for token, label in _SOURCE_APP_ALIASES.items():
        if token in low:
            return label
    cleaned = raw.replace("_", " ").strip()
    return cleaned[:1].upper() + cleaned[1:] if cleaned else ""


class ReflexDispatcher:
    """Dispatches RouteResult outputs cleanly with sub-millisecond reflex latency."""

    def __init__(
        self,
        math_evaluator: SafeMathEvaluator | None = None,
        system_handler: SystemReflexHandler | None = None,
        window_handler: WindowControlHandler | None = None,
        llm: Any | None = None,
        voice_mode: bool = False,
        confirmation_ttl_s: float = 30.0,
        app_launch_wait_s: float = 1.5,
        clock_fn: Callable[[], float] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
        memory_store: Any | None = None,
        on_memory_change: Callable[[], None] | None = None,
        on_tasks_change: Callable[[], None] | None = None,
        on_calendar_change: Callable[[], None] | None = None,
        media_reader: Any | None = None,
        live_context_fn: Callable[[], str] | None = None,
        confirmation_store: PendingConfirmationStore | None = None,
        on_store_confirm: Callable[[PendingConfirmation], Any] | None = None,
        policy_engine: PolicyEngine | None = None,
        audit_logger: AuditLogger | None = None,
        on_confirm_required: Callable[[dict[str, Any]], None] | None = None,
        rag_retriever: Any | None = None,
        mail_store: Any | None = None,
        mail_client: Any | None = None,
        on_vision_control: Callable[[bool], Any] | None = None,
        on_vision_feed: Callable[[bool], Any] | None = None,
        on_vision_status: Callable[[], dict[str, Any]] | None = None,
        weather_city: str = "",
    ) -> None:
        self.math_evaluator = math_evaluator or SafeMathEvaluator()
        self.system_handler = system_handler or SystemReflexHandler()
        self.window_handler = window_handler or WindowControlHandler()
        self.llm = llm
        self.voice_mode = voice_mode
        self.confirmation_ttl_s = confirmation_ttl_s
        self._clock = clock_fn or time.perf_counter
        self.memory_store = memory_store
        self.on_memory_change = on_memory_change
        self.on_tasks_change = on_tasks_change
        self.on_calendar_change = on_calendar_change
        self.media_reader = media_reader
        self.live_context_fn = live_context_fn
        self.confirmation_store = confirmation_store or PendingConfirmationStore(
            ttl_s=confirmation_ttl_s,
            clock_fn=self._clock,
        )
        self.on_store_confirm = on_store_confirm
        self.policy_engine = policy_engine or PolicyEngine()
        self.audit_logger = audit_logger or AuditLogger(self.policy_engine.profile.audit_log_path)
        self.rag_retriever = rag_retriever
        self.mail_store = mail_store
        self.mail_client = mail_client
        self.on_vision_control = on_vision_control
        self.on_vision_feed = on_vision_feed
        self.on_vision_status = on_vision_status
        self.weather_city = str(weather_city or "").strip()
        self.cached_media_fn: Callable[[], tuple[bool, dict[str, Any] | None]] | None = None
        self.cached_telemetry_fn: Callable[[], dict[str, Any] | None] | None = None
        self._default_media_reader: Any | None = None
        self._pending_close: _PendingClose | None = None
        self._pending_disambiguation: _PendingDisambiguation | None = None
        self._tool_executor = AllowlistedToolExecutor(
            math_evaluator=self.math_evaluator,
            system_handler=self.system_handler,
            window_handler=self.window_handler,
            app_launch_wait_s=app_launch_wait_s,
            clock_fn=self._clock,
            on_tool_call=on_tool_call,
            policy_engine=self.policy_engine,
            audit_logger=self.audit_logger,
            confirmation_store=self.confirmation_store,
            on_confirm_required=on_confirm_required,
            source="voice_llm_tool" if voice_mode else "llm_tool",
            rag_retriever=self.rag_retriever,
        )

    @property
    def on_tool_call(self) -> Callable[[dict[str, Any]], None] | None:
        """Callback invoked when an allowlisted LLM tool executes."""
        return self._tool_executor.on_tool_call

    @on_tool_call.setter
    def on_tool_call(self, fn: Callable[[dict[str, Any]], None] | None) -> None:
        self._tool_executor.on_tool_call = fn

    @property
    def on_confirm_required(self) -> Callable[[dict[str, Any]], None] | None:
        """Callback invoked when a confirm-tier tool issues a PendingConfirmation."""
        return self._tool_executor.on_confirm_required

    @on_confirm_required.setter
    def on_confirm_required(self, fn: Callable[[dict[str, Any]], None] | None) -> None:
        self._tool_executor.on_confirm_required = fn

    @property
    def has_pending_confirmation(self) -> bool:
        """Return True if an unexpired destructive action awaits user confirmation."""
        if self._pending_close is not None:
            if self._clock() > self._pending_close.expires_at_mono:
                self._pending_close = None
            else:
                return True
        return self.confirmation_store.has_pending()

    @property
    def has_pending_disambiguation(self) -> bool:
        """Return True if an unexpired multi-window selection awaits user choice."""
        if self._pending_disambiguation is None:
            return False
        if self._clock() > self._pending_disambiguation.expires_at_mono:
            self._pending_disambiguation = None
            return False
        return True

    def clear_pending_confirmation(self) -> None:
        """Clear any pending close or disambiguation state."""
        self._pending_close = None
        self._pending_disambiguation = None

    def dispatch(self, route_result: RouteResult) -> ReflexResult:
        """Dispatch a classified RouteResult and measure handler latency."""
        t0 = self._clock()
        result = self._dispatch_inner(route_result, t0)
        latency_ms = round(max(0.0, (self._clock() - t0) * 1000.0), 4)
        return ReflexResult(
            handled=result.handled,
            intent=result.intent,
            response_text=result.response_text,
            data=result.data,
            requires_confirmation=result.requires_confirmation,
            latency_ms=latency_ms,
            error=result.error,
        )

    def _dispatch_inner(self, route_result: RouteResult, now_mono: float) -> ReflexResult:
        if route_result.route == RouteType.ERROR:
            self.clear_pending_confirmation()
            msg = route_result.error or "Invalid request."
            return ReflexResult(
                handled=False,
                intent=route_result.intent,
                response_text=f"Error: {msg}",
                error=msg,
            )

        if route_result.route == RouteType.AMBIGUOUS:
            self.clear_pending_confirmation()
            prompt = str(route_result.args.get("prompt", "Could you clarify what you want me to do?"))
            return ReflexResult(
                handled=False,
                intent=route_result.intent,
                response_text=prompt,
                data=dict(route_result.args),
            )

        if route_result.route == RouteType.CONVERSATION:
            self.clear_pending_confirmation()
            if self.llm is None:
                return ReflexResult(
                    handled=False,
                    intent=route_result.intent,
                    response_text="AI conversation isn't connected yet. That arrives in Stage 3.",
                    data=dict(route_result.args),
                )

            query = str(route_result.args.get("query", route_result.normalized_text))
            ask_params = inspect.signature(self.llm.ask).parameters
            supports_tools = (
                "tools" in ask_params and "tool_executor" in ask_params
            ) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ask_params.values())
            supports_memory = (
                "memory_context" in ask_params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ask_params.values())
            )
            supports_live = (
                "live_context" in ask_params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ask_params.values())
            )
            memory_context = ""
            if self.memory_store is not None and supports_memory:
                prev_user_query = ""
                history_seq = getattr(self.llm, "history", ()) or ()
                for hist_msg in reversed(history_seq):
                    if getattr(hist_msg, "role", "") == "user":
                        prev_user_query = str(getattr(hist_msg, "content", "") or "").strip()
                        break
                snippet_sig = inspect.signature(self.memory_store.build_context_snippet).parameters
                if "previous_query" in snippet_sig:
                    memory_context = self.memory_store.build_context_snippet(
                        query,
                        previous_query=prev_user_query,
                        max_chars=600,
                    )
                else:
                    memory_context = self.memory_store.build_context_snippet(query, max_chars=600)
            live_context = ""
            if self.live_context_fn is not None and supports_live:
                try:
                    live_context = str(self.live_context_fn() or "").strip()
                except Exception:
                    live_context = ""

            ask_kwargs: dict[str, Any] = {"voice_mode": self.voice_mode}
            if supports_tools:
                ask_kwargs.update(
                    {
                        "tools": ALLOWLISTED_TOOL_SCHEMAS,
                        "tool_executor": self._tool_executor,
                        "max_tool_rounds": 2,
                    }
                )
            if supports_memory and memory_context:
                ask_kwargs["memory_context"] = memory_context
            if supports_live and live_context:
                ask_kwargs["live_context"] = live_context

            llm_resp = self.llm.ask(query, **ask_kwargs)

            tool_results = getattr(llm_resp, "tool_results", ())
            data = {
                **dict(route_result.args),
                "provider": llm_resp.provider,
                "model": llm_resp.model,
                "used_fallback": llm_resp.used_fallback,
                "llm_latency_ms": llm_resp.latency_ms,
                "web_tainted": bool(getattr(llm_resp, "web_tainted", False)),
                "rag_tainted": bool(getattr(llm_resp, "rag_tainted", False)),
                "mail_tainted": bool(getattr(llm_resp, "mail_tainted", False)),
                "local_only": bool(getattr(llm_resp, "local_only", False)),
            }
            if tool_results:
                data["tool_results"] = list(tool_results)
            return ReflexResult(
                handled=llm_resp.error is None,
                intent=route_result.intent,
                response_text=llm_resp.text,
                data=data,
                error=llm_resp.error,
            )

        intent = route_result.intent

        # Handle numbered / ordinal choice against active pending window disambiguation or confirmation queue
        if intent == "confirm.select":
            self._pending_close = None
            idx = int(route_result.args.get("index", 0))
            if self.has_pending_disambiguation and self._pending_disambiguation is not None:
                pending_dis = self._pending_disambiguation
                if not (1 <= idx <= len(pending_dis.candidates)):
                    return ReflexResult(
                        handled=False,
                        intent=intent,
                        response_text=f"Please choose a number between 1 and {len(pending_dis.candidates)}.",
                        error="Selection out of range.",
                    )
                self._pending_disambiguation = None
                chosen = pending_dis.candidates[idx - 1]
                res = self.window_handler.execute_window_action(
                    pending_dis.intent,
                    chosen,
                    pending_dis.args,
                )
                if res.requires_confirmation and "hwnd" in res.data and "title" in res.data:
                    self._pending_close = _PendingClose(
                        hwnd=int(res.data["hwnd"]),
                        title=str(res.data["title"]),
                        expires_at_mono=now_mono + self.confirmation_ttl_s,
                    )
                return res

            pending_items = self.confirmation_store.list_pending()
            if pending_items:
                if not (1 <= idx <= len(pending_items)):
                    return ReflexResult(
                        handled=False,
                        intent=intent,
                        response_text=f"Please choose a confirmation between 1 and {len(pending_items)}.",
                        error="Confirmation selection out of range.",
                    )
                chosen_item = self.confirmation_store.consume_by_index(idx)
                if chosen_item is not None:
                    return self._execute_pending_store_action(chosen_item)

            return ReflexResult(
                handled=False,
                intent=intent,
                response_text="There is no pending selection.",
                error="No pending disambiguation.",
            )

        # Handle confirmation responses against active pending close or shared store
        if intent == "confirm.yes":
            self._pending_disambiguation = None
            if self._pending_close is not None:
                if self._clock() <= self._pending_close.expires_at_mono:
                    pending = self._pending_close
                    self._pending_close = None
                    return self.window_handler.execute_confirmed_close(pending.hwnd, pending.title)
                self._pending_close = None
            pending_action, ambiguous = self.confirmation_store.consume_single_latest()
            if ambiguous:
                items = self.confirmation_store.list_pending()
                numbered = "; ".join(f"{i}: {it.summary}" for i, it in enumerate(items, start=1))
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    requires_confirmation=True,
                    response_text=(
                        f"There are {len(items)} pending actions: {numbered}. "
                        "Say 'confirm 1', 'confirm 2', or 'cancel'."
                    ),
                    data={
                        "ambiguous": True,
                        "pending_count": len(items),
                        "summaries": [it.summary for it in items],
                    },
                )
            if pending_action is not None:
                return self._execute_pending_store_action(pending_action)
            return ReflexResult(
                handled=False,
                intent=intent,
                response_text="There is no pending action to confirm.",
            )

        if intent == "confirm.no":
            if self._pending_close is not None and self._clock() <= self._pending_close.expires_at_mono:
                title = self._pending_close.title
                self.clear_pending_confirmation()
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text=f"Cancelled closing '{title}'.",
                )
            pending_items = self.confirmation_store.list_pending()
            if pending_items:
                self.confirmation_store.clear()
                for pending_action in pending_items:
                    try:
                        self.audit_logger.log_event(
                            source="voice" if self.voice_mode else "text",
                            tool_name=pending_action.action,
                            tier=TIER_CONFIRM,
                            decision="denied",
                            args=pending_action.payload,
                            success=False,
                            reason="Cancelled by user via confirm.no.",
                            action_id=pending_action.action_id,
                        )
                    except Exception:
                        pass
                self.clear_pending_confirmation()
                msg = (
                    f"Cancelled {pending_items[0].summary.lower()}."
                    if len(pending_items) == 1
                    else f"Cancelled all {len(pending_items)} pending actions."
                )
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text=msg,
                )
            if self.has_pending_disambiguation:
                self.clear_pending_confirmation()
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text="Cancelled window selection.",
                )
            self.clear_pending_confirmation()
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text="Cancelled.",
            )

        # Any new non-confirmation reflex clears stale pending confirmation or disambiguation
        self.clear_pending_confirmation()

        if intent == "math.evaluate":
            expr = str(route_result.args.get("expression", route_result.normalized_text))
            try:
                value = self.math_evaluator.evaluate(expr)
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text=f"The result is {value}.",
                    data={"expression": expr, "value": value},
                )
            except ValueError as exc:
                return ReflexResult(
                    handled=False,
                    intent=intent,
                    response_text=f"Math error: {exc}",
                    data={"expression": expr},
                    error=str(exc),
                )

        if intent.startswith("memory."):
            return self._handle_memory_intent(intent, route_result.args)

        if intent.startswith("task."):
            return self._handle_task_intent(intent, route_result.args)

        if intent.startswith("calendar."):
            return self._handle_calendar_intent(intent, route_result.args)

        if intent == "assistant.greeting":
            return ReflexResult(
                handled=True,
                intent="assistant.greeting",
                response_text="Online and ready. How can I help?",
                data={"local": True},
            )

        if intent == "media.now_playing":
            return self._handle_media_now_playing()

        if intent == "vision.control":
            return self._handle_vision_control(route_result.args)

        if intent == "vision.feed":
            return self._handle_vision_feed(route_result.args)

        if intent == "weather.check":
            return self._handle_weather_check()

        if intent in {"system.status", "system.doctor"}:
            return self._handle_system_status(intent=intent)

        if intent == "system.lock":
            return self._handle_system_lock_request()

        if intent == "app.open":
            app_name = str(route_result.args.get("app", "")).strip()
            if app_name:
                decision = self.policy_engine.evaluate(
                    "open_app",
                    {"app": app_name},
                    context={"source": "voice" if self.voice_mode else "text"},
                )
                if decision.tier == TIER_BLOCKED:
                    allowed_apps = sorted(
                        self.policy_engine.profile.safe_apps | self.policy_engine.profile.confirm_apps
                    )
                    return ReflexResult(
                        handled=False,
                        intent="app.open",
                        response_text=decision.reason,
                        data={
                            "app": app_name,
                            "policy_blocked": True,
                            "allowed_apps": allowed_apps,
                        },
                        error=decision.reason,
                    )
            return self.system_handler.handle(intent, route_result.args)

        if intent == "system.info":
            if (
                getattr(self.system_handler, "telemetry_fn", None) is None
                and self.cached_telemetry_fn is not None
            ):
                self.system_handler.telemetry_fn = self.cached_telemetry_fn
            return self.system_handler.handle(intent, route_result.args)

        if intent.startswith(("system.", "app.", "audio.")):
            return self.system_handler.handle(intent, route_result.args)

        if intent.startswith("window."):
            res = self.window_handler.handle(intent, route_result.args)
            if res.requires_confirmation and "hwnd" in res.data and "title" in res.data:
                self._pending_close = _PendingClose(
                    hwnd=int(res.data["hwnd"]),
                    title=str(res.data["title"]),
                    expires_at_mono=now_mono + self.confirmation_ttl_s,
                )
            elif (
                not res.handled
                and res.error == "Ambiguous window target."
                and isinstance(res.data.get("candidates"), list)
                and res.data["candidates"]
            ):
                candidates = tuple(
                    WindowInfo(hwnd=int(c["hwnd"]), title=str(c["title"]))
                    for c in res.data["candidates"]
                )
                self._pending_disambiguation = _PendingDisambiguation(
                    intent=intent,
                    args=dict(route_result.args),
                    candidates=candidates,
                    expires_at_mono=now_mono + self.confirmation_ttl_s,
                )
            return res

        if intent == "rag.index":
            return self._handle_rag_index()

        if intent == "rag.search":
            return self._handle_rag_search(route_result)

        if intent in {"mail.search", "mail.summary"}:
            return self._handle_mail_intent(route_result)

        return ReflexResult(
            handled=False,
            intent=intent,
            response_text=f"No reflex handler registered for '{intent}'.",
            error=f"Unhandled intent: {intent}",
        )

    def _handle_vision_control(self, args: dict[str, Any]) -> ReflexResult:
        enabled = bool(args.get("enabled", True))
        cb = self.on_vision_control
        if cb is None:
            return ReflexResult(
                handled=True,
                intent="vision.control",
                response_text=(
                    "Hand tracking is only available when the HUD bridge is active "
                    "(press G in the HUD or ask while HUD mode is running)."
                ),
                data={"enabled": enabled, "available": False},
            )
        try:
            out = cb(enabled)
        except Exception as exc:
            return ReflexResult(
                handled=False,
                intent="vision.control",
                response_text=f"Could not toggle hand tracking: {exc}",
                data={"enabled": enabled},
                error=str(exc),
            )
        if isinstance(out, ReflexResult):
            return out
        ok, msg = out
        return ReflexResult(
            handled=bool(ok),
            intent="vision.control",
            response_text=str(msg),
            data={"enabled": enabled},
        )

    def _handle_vision_feed(self, args: dict[str, Any]) -> ReflexResult:
        show_feed = bool(args.get("show_feed", True))
        cb = self.on_vision_feed
        if cb is None:
            return ReflexResult(
                handled=True,
                intent="vision.feed",
                response_text="Camera video feed toggle is only available while the HUD bridge is running.",
                data={"show_feed": show_feed, "available": False},
            )
        try:
            out = cb(show_feed)
        except Exception as exc:
            return ReflexResult(
                handled=False,
                intent="vision.feed",
                response_text=f"Could not update camera feed display: {exc}",
                data={"show_feed": show_feed},
                error=str(exc),
            )
        if isinstance(out, ReflexResult):
            return out
        ok, msg = out
        return ReflexResult(
            handled=bool(ok),
            intent="vision.feed",
            response_text=str(msg),
            data={"show_feed": show_feed},
        )

    def _handle_system_lock_request(self) -> ReflexResult:
        from core.reflex.confirmation import PendingConfirmationCapacityError

        try:
            pending = self.confirmation_store.issue(
                action="lock",
                summary="Lock Windows workstation",
                payload={},
                source="voice" if self.voice_mode else "text",
                target_key="system:lock",
            )
        except PendingConfirmationCapacityError as exc:
            return ReflexResult(
                handled=False,
                intent="system.lock",
                response_text=str(exc),
                error=str(exc),
            )
        return ReflexResult(
            handled=True,
            intent="system.lock",
            requires_confirmation=True,
            response_text="Lock Windows workstation? Reply 'yes' to confirm or 'cancel' to abort.",
            data={"action": "lock", "action_id": pending.action_id, "target_key": "system:lock"},
        )

    def _handle_weather_check(self) -> ReflexResult:
        city = self.weather_city or os.environ.get("VICTOR_WEATHER_CITY", "").strip()
        if not city:
            return ReflexResult(
                handled=True,
                intent="weather.check",
                response_text=(
                    "Weather city isn't set yet — click 'Set city' on the Weather tile "
                    "or tell me your city."
                ),
                data={"configured": False},
            )
        if self.llm is not None:
            llm_resp = self.llm.ask(
                f"What is the current weather forecast in {city}?",
                voice_mode=self.voice_mode,
            )
            return ReflexResult(
                handled=llm_resp.error is None,
                intent="weather.check",
                response_text=llm_resp.text,
                data={"configured": True, "city": city, "provider": llm_resp.provider},
                error=llm_resp.error,
            )
        return ReflexResult(
            handled=True,
            intent="weather.check",
            response_text=f"Weather city is configured as {city}; live forecast requires an active LLM/lookup session.",
            data={"configured": True, "city": city},
        )

    @staticmethod
    def _fast_sqlite_count(db_path: Path, table_name: str) -> int:
        if not db_path.is_file():
            return 0
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                f"file:{db_path.resolve().as_posix()}?mode=ro",
                uri=True,
                timeout=0.5,
            )
            row = conn.execute(f"SELECT COUNT(*) FROM {table_name};").fetchone()
            return int(row[0]) if row else 0
        except Exception:
            return 0
        finally:
            if conn is not None:
                conn.close()

    def _handle_system_status(self, *, intent: str = "system.status") -> ReflexResult:
        from core.mail import DEFAULT_MAIL_DB_PATH, ReadOnlyGmailClient
        from core.rag import DEFAULT_RAG_DB_PATH

        profile = self.policy_engine.profile
        allowed_dirs = len(profile.allowed_dirs)
        safe_apps = len(profile.safe_apps)
        confirm_apps = len(profile.confirm_apps)

        if self.rag_retriever is not None and hasattr(self.rag_retriever, "count_documents"):
            try:
                rag_docs = int(self.rag_retriever.count_documents())
            except Exception:
                rag_docs = 0
        else:
            rag_docs = self._fast_sqlite_count(Path(DEFAULT_RAG_DB_PATH), "documents")

        if self.mail_store is not None and hasattr(self.mail_store, "count_messages"):
            try:
                mail_msgs = int(self.mail_store.count_messages())
            except Exception:
                mail_msgs = 0
        else:
            mail_msgs = self._fast_sqlite_count(Path(DEFAULT_MAIL_DB_PATH), "messages")

        try:
            client = self.mail_client if self.mail_client is not None else ReadOnlyGmailClient()
            oauth_ready = bool(client.is_configured())
        except Exception:
            oauth_ready = False

        vision_state = "off"
        if self.on_vision_status is not None:
            try:
                vs = self.on_vision_status() or {}
                if vs.get("active"):
                    vision_state = f"active ({int(round(float(vs.get('fps') or 0)))} fps)"
                elif vs.get("error"):
                    vision_state = "unavailable"
            except Exception:
                vision_state = "off"

        gpu_state = "standby"
        if self.cached_telemetry_fn is not None:
            try:
                snap = self.cached_telemetry_fn() or {}
                if snap.get("gpu_pct") is not None:
                    gpu_state = f"{float(snap['gpu_pct']):.0f}%"
            except Exception:
                pass

        oauth_label = "CONFIGURED" if oauth_ready else "UNCONFIGURED"
        summary = (
            f"{__app_name__} v{__version__} ({__phase__}) {'[Doctor] ' if intent == 'system.doctor' else ''}is HEALTHY. "
            f"Policy: {allowed_dirs} dirs, {safe_apps} safe / {confirm_apps} confirm apps | "
            f"RAG: {rag_docs} indexed | Mail: {mail_msgs} cached (oauth={oauth_label}) | "
            f"Vision: {vision_state} | GPU: {gpu_state}."
        )
        return ReflexResult(
            handled=True,
            intent=intent,
            response_text=summary,
            data={
                "status": "healthy",
                "policy": {
                    "allowed_dirs": allowed_dirs,
                    "safe_apps": safe_apps,
                    "confirm_apps": confirm_apps,
                },
                "rag_documents": rag_docs,
                "mail_messages": mail_msgs,
                "mail_oauth_configured": oauth_ready,
                "vision": vision_state,
                "gpu": gpu_state,
            },
        )

    def _handle_mail_intent(self, route_result: RouteResult) -> ReflexResult:
        intent = route_result.intent
        query = str(route_result.args.get("query", "")).strip()
        sender = str(route_result.args.get("sender", "")).strip()
        limit = max(1, min(10, int(route_result.args.get("limit", 5))))

        if intent == "mail.search" and not query and not sender:
            return ReflexResult(
                handled=False,
                intent=intent,
                response_text="What keyword or sender should I search for in your emails?",
                error="Empty mail search query.",
            )

        store = self.mail_store
        if store is None:
            from core.mail import MailStore

            store = MailStore()
            self.mail_store = store

        from core.mail.client import ReadOnlyGmailClient

        client = self.mail_client
        if client is None:
            client = ReadOnlyGmailClient(store=store)

        oauth_configured = False
        sync_error: str | None = None
        try:
            oauth_configured = bool(hasattr(client, "is_configured") and client.is_configured())
        except Exception:
            oauth_configured = False

        should_auto_sync = oauth_configured and (
            self.mail_client is not None or store.count_messages() == 0
        )
        if should_auto_sync:
            try:
                sync_res = client.sync_recent(max_results=max(10, limit))
                if isinstance(sync_res, dict) and not sync_res.get("ok") and sync_res.get("error"):
                    sync_error = str(sync_res.get("error"))
            except Exception as exc:
                sync_error = str(exc)

        if intent == "mail.summary" and not query:
            results = store.list_recent(limit=limit, sender=sender or None)
        else:
            results = store.search(query, sender=sender or None, top_k=limit)

        if not results:
            target = sender or query
            if not oauth_configured:
                creds_path = getattr(client, "credentials_path", "~/.victor/mail/credentials.json")
                token_path = getattr(client, "token_path", "~/.victor/mail/token.json")
                prefix = (
                    f"No cached emails matched '{target}', and read-only Gmail OAuth is not configured yet (oauth=UNCONFIGURED)."
                    if target
                    else "Gmail read-only OAuth is not configured yet (oauth=UNCONFIGURED), and your local mail cache is empty."
                )
                msg = (
                    f"{prefix} Place OAuth credentials/token JSON with `https://www.googleapis.com/auth/gmail.readonly` scope at "
                    f"`{creds_path}` and `{token_path}` (or set `VICTOR_MAIL_CREDENTIALS_PATH` / `VICTOR_MAIL_TOKEN_PATH`), "
                    "then run `python -m core.main --doctor` to verify `[Mail]` status."
                )
            elif sync_error:
                msg = f"Local mail cache is empty and read-only Gmail sync could not reach Gmail: {sync_error}"
            else:
                msg = (
                    f"I couldn't find any emails matching '{target}'."
                    if target
                    else "Your synced read-only mailbox has no recent emails matching this view."
                )
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=msg,
                data={
                    "query": query,
                    "sender": sender,
                    "results": [],
                    "source": "mail",
                    "local_only": True,
                    "mail_tainted": True,
                    "web_tainted": False,
                    "oauth_configured": oauth_configured,
                    "sync_error": sync_error,
                },
            )

        context_block = store.format_context_block(results, max_chars=2400)
        if self.llm is not None:
            ask_params = inspect.signature(self.llm.ask).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ask_params.values())
            mail_kwargs: dict[str, Any] = {"voice_mode": self.voice_mode}
            if "local_only" in ask_params or has_varkw:
                mail_kwargs["local_only"] = True
            if "query_source" in ask_params or has_varkw:
                mail_kwargs["query_source"] = "mail"
            if "mail_context" in ask_params or has_varkw:
                mail_kwargs["mail_context"] = context_block
            if "tools" in ask_params and "tool_executor" in ask_params:
                mail_kwargs["tools"] = ALLOWLISTED_TOOL_SCHEMAS
                mail_kwargs["tool_executor"] = self._tool_executor

            if intent == "mail.summary":
                prompt = "Summarize these recent cached emails concisely using only the provided mail snippets."
            elif sender and not query:
                prompt = f"Answer concisely about emails from {sender} using only the provided mail snippets."
            else:
                prompt = f"Answer the user's email query '{query}' using only the provided mail snippets."

            llm_resp = self.llm.ask(prompt, **mail_kwargs)
            return ReflexResult(
                handled=llm_resp.error is None,
                intent=intent,
                response_text=llm_resp.text,
                data={
                    "query": query,
                    "sender": sender,
                    "results": results,
                    "source": "mail",
                    "local_only": True,
                    "mail_tainted": True,
                    "web_tainted": False,
                    "provider": llm_resp.provider,
                    "model": llm_resp.model,
                    "llm_latency_ms": llm_resp.latency_ms,
                },
                error=llm_resp.error,
            )

        top_lines = "; ".join(f"{r['sender']}: {r['subject']}" for r in results[:3])
        return ReflexResult(
            handled=True,
            intent=intent,
            response_text=f"Found {len(results)} cached email(s): {top_lines}",
            data={
                "query": query,
                "sender": sender,
                "results": results,
                "source": "mail",
                "local_only": True,
                "mail_tainted": True,
                "web_tainted": False,
            },
        )

    def _handle_rag_index(self) -> ReflexResult:
        from core.rag import LocalRAGIndexer, LocalRAGRetriever

        retriever = self.rag_retriever
        indexer = getattr(retriever, "_indexer", None) if retriever is not None else None
        owns_indexer = False
        if indexer is None:
            db_path = getattr(retriever, "db_path", None)
            if db_path is not None:
                indexer = LocalRAGIndexer(db_path=db_path, policy_engine=self.policy_engine)
            else:
                indexer = LocalRAGIndexer(policy_engine=self.policy_engine)
            owns_indexer = True

        try:
            stats = indexer.index_directories()
            totals = indexer.get_stats()
            if retriever is None:
                self.rag_retriever = LocalRAGRetriever(
                    db_path=indexer.db_path,
                    policy_engine=self.policy_engine,
                )
                if getattr(self._tool_executor, "rag_retriever", None) is None:
                    self._tool_executor.rag_retriever = self.rag_retriever
        finally:
            if owns_indexer:
                indexer.close()

        total_docs = int(totals.get("documents", 0))
        msg = (
            f"Indexed {stats['indexed']} new/updated file(s) "
            f"({total_docs} total in local document index; {stats['skipped_unchanged']} unchanged, "
            f"{stats['pruned']} pruned)."
        )
        return ReflexResult(
            handled=True,
            intent="rag.index",
            response_text=msg,
            data={**stats, "total_documents": total_docs, "db_path": str(totals.get("db_path", ""))},
        )

    def _handle_rag_search(self, route_result: RouteResult) -> ReflexResult:
        query = str(route_result.args.get("query", route_result.normalized_text)).strip()
        if not query:
            return ReflexResult(
                handled=False,
                intent="rag.search",
                response_text="What would you like me to search for in your local documents?",
                error="Empty RAG query.",
            )
        retriever = self.rag_retriever
        if retriever is None:
            from core.rag import LocalRAGRetriever

            retriever = LocalRAGRetriever(policy_engine=self.policy_engine)
            self.rag_retriever = retriever
        if getattr(self._tool_executor, "rag_retriever", None) is None:
            self._tool_executor.rag_retriever = retriever

        doc_count = retriever.count_documents() if hasattr(retriever, "count_documents") else 0
        if doc_count <= 0:
            try:
                from core.rag import LocalRAGIndexer

                attached_idx = getattr(retriever, "_indexer", None)
                if attached_idx is not None:
                    attached_idx.index_directories(max_files=250, max_seconds=2.5)
                else:
                    temp_idx = LocalRAGIndexer(db_path=retriever.db_path, policy_engine=self.policy_engine)
                    try:
                        temp_idx.index_directories(max_files=250, max_seconds=2.5)
                    finally:
                        temp_idx.close()
                doc_count = retriever.count_documents() if hasattr(retriever, "count_documents") else 0
            except Exception:
                doc_count = 0

        if doc_count <= 0:
            return ReflexResult(
                handled=True,
                intent="rag.search",
                response_text=(
                    "Local document index is empty (0 files indexed). "
                    "Say 'index my documents' or run --index-rag to build it."
                ),
                data={
                    "query": query,
                    "results": [],
                    "indexed_count": 0,
                    "source": "local_rag",
                    "local_only": True,
                    "rag_tainted": True,
                },
            )

        results = retriever.search(query, top_k=5)
        if not results:
            return ReflexResult(
                handled=True,
                intent="rag.search",
                response_text=f"I couldn't find any matching snippets for '{query}' across {doc_count} local indexed document(s).",
                data={
                    "query": query,
                    "results": [],
                    "indexed_count": doc_count,
                    "source": "local_rag",
                    "local_only": True,
                    "rag_tainted": True,
                },
            )

        context_block = retriever.format_context_block(results, max_chars=2400)
        if self.llm is not None:
            ask_params = inspect.signature(self.llm.ask).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ask_params.values())
            rag_kwargs: dict[str, Any] = {"voice_mode": self.voice_mode}
            if "local_only" in ask_params or has_varkw:
                rag_kwargs["local_only"] = True
            if "query_source" in ask_params or has_varkw:
                rag_kwargs["query_source"] = "local_rag"
            if "rag_context" in ask_params or has_varkw:
                rag_kwargs["rag_context"] = context_block
            if "tools" in ask_params and "tool_executor" in ask_params:
                rag_kwargs["tools"] = ALLOWLISTED_TOOL_SCHEMAS
                rag_kwargs["tool_executor"] = self._tool_executor

            prompt = f"Answer the user's question using only the retrieved local document snippets. Question: {query}"
            llm_resp = self.llm.ask(prompt, **rag_kwargs)
            return ReflexResult(
                handled=llm_resp.error is None,
                intent="rag.search",
                response_text=llm_resp.text,
                data={
                    "query": query,
                    "results": results,
                    "source": "local_rag",
                    "local_only": True,
                    "rag_tainted": True,
                    "web_tainted": False,
                    "provider": llm_resp.provider,
                    "model": llm_resp.model,
                    "llm_latency_ms": llm_resp.latency_ms,
                },
                error=llm_resp.error,
            )

        top_lines = "; ".join(f"{r['title']}: {r['snippet']}" for r in results[:3])
        return ReflexResult(
            handled=True,
            intent="rag.search",
            response_text=f"Found {len(results)} local document match(es): {top_lines}",
            data={
                "query": query,
                "results": results,
                "source": "local_rag",
                "local_only": True,
                "rag_tainted": True,
            },
        )

    def _notify_memory_change(self) -> None:
        if self.on_memory_change is not None:
            try:
                self.on_memory_change()
            except Exception:
                pass

    def _notify_tasks_change(self) -> None:
        if self.on_tasks_change is not None:
            try:
                self.on_tasks_change()
            except Exception:
                pass

    def _notify_calendar_change(self) -> None:
        if self.on_calendar_change is not None:
            try:
                self.on_calendar_change()
            except Exception:
                pass

    def _handle_memory_intent(self, intent: str, args: dict[str, Any]) -> ReflexResult:
        if self.memory_store is None:
            return ReflexResult(
                handled=False,
                intent=intent,
                response_text="Persistent memory store is not connected.",
                error="MemoryStore unavailable.",
            )

        if intent == "memory.save":
            key = str(args.get("key", "")).strip()
            value = str(args.get("value", "")).strip()
            category = str(args.get("category", "general")).strip() or "general"
            if not key or not value:
                return ReflexResult(
                    handled=False,
                    intent=intent,
                    response_text="What would you like me to remember?",
                    error="Empty fact key or value.",
                )
            fact = self.memory_store.save_fact(key, value, category=category)
            self._notify_memory_change()
            reply = (
                f"Remembered: {fact['key']} is {fact['value']}."
                if args.get("explicit_kv")
                else f"Got it — I'll remember: {fact['value']}."
            )
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=reply,
                data={"fact": fact},
            )

        if intent == "memory.recall":
            query = str(args.get("query", "")).strip()
            facts = self.memory_store.search_facts(query, limit=12)
            if not facts:
                msg = (
                    f"I don't have any saved memories matching '{query}'."
                    if query
                    else "I don't have any saved memories yet."
                )
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text=msg,
                    data={"facts": []},
                )
            preview = "; ".join(f"{f['key']}: {f['value']}" for f in facts[:5])
            suffix = f" (+{len(facts) - 5} more)" if len(facts) > 5 else ""
            prefix = f"About '{query}': " if query else "Saved memory: "
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=f"{prefix}{preview}{suffix}.",
                data={"facts": facts},
            )

        if intent == "memory.forget":
            topic = str(args.get("topic", "")).strip()
            if not topic:
                return ReflexResult(
                    handled=False,
                    intent=intent,
                    response_text="What would you like me to forget?",
                    error="Empty forget topic.",
                )
            deleted = self.memory_store.forget_facts(topic)
            if deleted > 0:
                self._notify_memory_change()
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text=f"Forgot {deleted} saved item(s) matching '{topic}'.",
                    data={"deleted": deleted, "topic": topic},
                )
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=f"I didn't find any saved memory matching '{topic}'.",
                data={"deleted": 0, "topic": topic},
            )

        if intent == "memory.resume":
            turns = self.memory_store.list_turns(limit=6)
            filtered = [
                t
                for t in turns
                if not re.search(
                    r"\b(?:where\s+did\s+we\s+leave\s+off|continue\s+what\s+we\s+were\s+doing)\b",
                    str(t.get("user_text") or ""),
                    re.IGNORECASE,
                )
            ]
            chosen = list(reversed(filtered[:2]))
            has_web_source = any(
                str(t.get("source") or "").lower() in {"web", "local_rag", "mail"}
                for t in (chosen or turns)
            )
            if has_web_source and self.llm is not None and hasattr(self.llm, "mark_history_tainted"):
                self.llm.mark_history_tainted(True)
            if not chosen:
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text="We haven't saved any earlier turns in this session yet — what would you like to start on?",
                    data={"turns": [], "web_tainted": has_web_source},
                )

            def _clip(text: str, limit: int = 130) -> str:
                clean = " ".join((text or "").split())
                return f"{clean[: limit - 3].rstrip()}..." if len(clean) > limit else clean

            latest = chosen[-1]
            latest_u = _clip(str(latest.get("user_text") or ""), 80)
            latest_a = _clip(str(latest.get("assistant_text") or ""), 130)
            if len(chosen) == 1:
                msg = f"Last time you asked '{latest_u}' and I replied: {latest_a}"
            else:
                prev_u = _clip(str(chosen[0].get("user_text") or ""), 70)
                msg = (
                    f"Earlier we covered '{prev_u}', and most recently you asked "
                    f"'{latest_u}': {latest_a} Ready to continue."
                )
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=msg,
                data={"turns": chosen, "web_tainted": has_web_source},
            )

        return ReflexResult(
            handled=False,
            intent=intent,
            response_text=f"Unsupported memory intent: {intent}",
            error=f"Unsupported intent: {intent}",
        )

    def _handle_task_intent(self, intent: str, args: dict[str, Any]) -> ReflexResult:
        if self.memory_store is None:
            return ReflexResult(
                handled=False,
                intent=intent,
                response_text="Persistent task store is not connected.",
                error="MemoryStore unavailable.",
            )

        if intent == "task.add":
            title = str(args.get("title", "")).strip()
            due_hint = str(args.get("due_hint", "")).strip()
            if not title:
                return ReflexResult(
                    handled=False,
                    intent=intent,
                    response_text="What task would you like me to add?",
                    error="Empty task title.",
                )
            task = self.memory_store.add_task(title, due_hint=due_hint)
            self._notify_tasks_change()
            due_suffix = f" ({task['due_hint']})" if task["due_hint"] else ""
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=f"Added task #{task['id']}: {task['title']}{due_suffix}.",
                data={"task": task},
            )

        if intent == "task.list":
            open_tasks = self.memory_store.list_tasks(status="open", limit=12)
            if not open_tasks:
                all_tasks = self.memory_store.list_tasks(limit=5)
                msg = (
                    "All saved tasks are completed."
                    if all_tasks
                    else "You have no tasks saved."
                )
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text=msg,
                    data={"tasks": open_tasks},
                )
            preview = "; ".join(f"#{t['id']} {t['title']}" for t in open_tasks[:6])
            suffix = f" (+{len(open_tasks) - 6} more)" if len(open_tasks) > 6 else ""
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=f"Open tasks: {preview}{suffix}.",
                data={"tasks": open_tasks},
            )

        if intent == "task.complete":
            target = str(args.get("target", "")).strip()
            if not target:
                return ReflexResult(
                    handled=False,
                    intent=intent,
                    response_text="Which task would you like me to mark done?",
                    error="Empty task target.",
                )
            task = self.memory_store.complete_task(target)
            if task is None:
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text=f"I couldn't find a task matching '{target}'.",
                    data={"target": target},
                )
            self._notify_tasks_change()
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=f"Marked task #{task['id']} '{task['title']}' as done.",
                data={"task": task},
            )

        return ReflexResult(
            handled=False,
            intent=intent,
            response_text=f"Unsupported task intent: {intent}",
            error=f"Unsupported intent: {intent}",
        )

    def _handle_calendar_intent(self, intent: str, args: dict[str, Any]) -> ReflexResult:
        if self.memory_store is None:
            return ReflexResult(
                handled=False,
                intent=intent,
                response_text="Persistent calendar store is not connected.",
                error="MemoryStore unavailable.",
            )

        from datetime import datetime, timedelta

        if intent == "calendar.add":
            date_iso = str(args.get("date_iso", "")).strip() or datetime.now().date().isoformat()
            time_str = str(args.get("time_str", "")).strip()
            title = str(args.get("title", "")).strip()
            if not title:
                return ReflexResult(
                    handled=False,
                    intent=intent,
                    response_text="What should I title that meeting?",
                    error="Empty meeting title.",
                )
            meeting = self.memory_store.add_meeting(
                date_iso,
                title,
                time_str=time_str,
                created_by="voice" if self.voice_mode else "user",
            )
            self._notify_calendar_change()
            when_str = f"{meeting['date_iso']} at {meeting['time_str']}" if meeting["time_str"] else meeting["date_iso"]
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=f"Marked meeting '{meeting['title']}' on {when_str}.",
                data={"meeting": meeting},
            )

        if intent == "calendar.list":
            scope = str(args.get("scope", "upcoming")).strip().lower()
            date_iso = str(args.get("date_iso", "")).strip()
            today_d = datetime.now().date()
            if scope in {"today", "tomorrow", "date"} and date_iso:
                rows = self.memory_store.list_meetings(date_iso=date_iso, limit=25)
                label = "today" if scope == "today" else ("tomorrow" if scope == "tomorrow" else date_iso)
            elif scope == "week":
                end_iso = (today_d + timedelta(days=6)).isoformat()
                rows = self.memory_store.list_meetings(
                    start_date_iso=today_d.isoformat(),
                    end_date_iso=end_iso,
                    limit=25,
                )
                label = "this week"
            else:
                rows = self.memory_store.list_meetings(
                    start_date_iso=today_d.isoformat(),
                    limit=25,
                )
                label = "upcoming"

            if not rows:
                msg = (
                    "You have no upcoming meetings scheduled."
                    if label == "upcoming"
                    else f"You have no meetings scheduled for {label}."
                )
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text=msg,
                    data={"meetings": [], "scope": scope},
                )

            preview = "; ".join(
                f"{m['date_iso']}{' ' + m['time_str'] if m['time_str'] else ''}: {m['title']}"
                for m in rows[:5]
            )
            suffix = f" (+{len(rows) - 5} more)" if len(rows) > 5 else ""
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=f"Meetings ({label}): {preview}{suffix}.",
                data={"meetings": rows, "scope": scope},
            )

        if intent == "calendar.delete":
            target = str(args.get("target", "")).strip()
            if not target:
                return ReflexResult(
                    handled=False,
                    intent=intent,
                    response_text="Which meeting would you like me to cancel?",
                    error="Empty meeting target.",
                )
            deleted = self.memory_store.delete_meeting(target)
            if deleted is None:
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text=f"I couldn't find a meeting matching '{target}'.",
                    data={"target": target},
                )
            self._notify_calendar_change()
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=f"Cancelled meeting '{deleted['title']}' ({deleted['date_iso']}).",
                data={"meeting": deleted},
            )

        return ReflexResult(
            handled=False,
            intent=intent,
            response_text=f"Unsupported calendar intent: {intent}",
            error=f"Unsupported intent: {intent}",
        )

    def _read_media_session(self) -> dict[str, Any] | None:
        reader = self.media_reader
        if reader is not None:
            if callable(reader):
                return reader()
            if hasattr(reader, "read"):
                return reader.read()
            return None

        if callable(self.cached_media_fn):
            try:
                has_cached, cached = self.cached_media_fn()
                if has_cached:
                    return cached
            except Exception:
                pass

        if self._default_media_reader is None:
            from core.events.media_session import MediaSessionReader

            self._default_media_reader = MediaSessionReader(
                timeout_s=0.35,
                include_thumbnail=False,
            )
        return self._default_media_reader.read()

    def _handle_media_now_playing(self) -> ReflexResult:
        try:
            session = self._read_media_session()
        except Exception:
            session = None

        if not isinstance(session, dict) or not session.get("active", True):
            return ReflexResult(
                handled=True,
                intent="media.now_playing",
                response_text="Nothing is currently playing.",
                data={"active": False},
            )

        title = str(session.get("title") or "").strip()
        artist = str(session.get("artist") or "").strip()
        status = str(session.get("playback_status") or "playing").strip().lower()
        clean_app = format_media_source_app(str(session.get("source_app") or ""))
        if not title or status == "stopped":
            return ReflexResult(
                handled=True,
                intent="media.now_playing",
                response_text="Nothing is currently playing.",
                data={"active": False},
            )

        by_clause = f" by {artist}" if artist else ""
        app_clause = f" in {clean_app}" if clean_app else ""
        if status == "paused":
            msg = f"Paused on '{title}'{by_clause}{app_clause}."
        else:
            msg = f"Currently playing '{title}'{by_clause}{app_clause}."
        return ReflexResult(
            handled=True,
            intent="media.now_playing",
            response_text=msg,
            data={
                "active": True,
                "title": title,
                "artist": artist,
                "playback_status": status,
                "source_app": str(session.get("source_app") or ""),
                "source_app_name": clean_app,
            },
        )

    def _execute_pending_store_action(self, pending: PendingConfirmation) -> ReflexResult:
        if self.on_store_confirm is not None:
            res = self.on_store_confirm(pending)
            if isinstance(res, ReflexResult):
                return res
            if isinstance(res, dict):
                return ReflexResult(
                    handled=bool(res.get("handled", True)),
                    intent="confirm.yes",
                    response_text=str(res.get("response_text") or f"Confirmed {pending.summary}."),
                    data=res,
                    error=res.get("error"),
                )

        action = pending.action
        payload = pending.payload or {}
        if action.startswith("tool:") or payload.get("tool_name"):
            tool_name = str(payload.get("tool_name") or action.removeprefix("tool:")).strip()
            tool_args = dict(payload.get("arguments") or {})
            self.confirmation_store.grant_approved(pending)
            res_dict = self._tool_executor(
                LLMToolCall(
                    id=f"confirm_{pending.action_id}",
                    name=tool_name,
                    arguments=tool_args,
                )
            )
            ok = bool(res_dict.get("ok", False))
            msg = str(res_dict.get("message") or res_dict.get("error") or f"Executed {tool_name}.")
            return ReflexResult(
                handled=ok,
                intent="confirm.yes",
                response_text=msg,
                data={**res_dict, "action_id": pending.action_id},
                error=res_dict.get("error"),
            )

        if action == "lock":
            res = self.system_handler.handle("system.lock", {"confirmed": True})
            self.audit_logger.log_event(
                source="voice" if self.voice_mode else "text",
                tool_name="lock_workstation",
                tier=TIER_CONFIRM,
                decision="confirmed",
                args=payload,
                success=res.handled,
                reason="Confirmed via confirm.yes.",
                action_id=pending.action_id,
            )
            return ReflexResult(
                handled=res.handled,
                intent="confirm.yes",
                response_text=res.response_text,
                data={**res.data, "action": "lock", "action_id": pending.action_id},
                error=res.error,
            )
        if action == "memory_clear":
            deleted = 0
            if self.memory_store is not None:
                deleted = int(self.memory_store.clear_facts())
                if self.on_memory_change is not None:
                    self.on_memory_change()
            self.audit_logger.log_event(
                source="voice" if self.voice_mode else "text",
                tool_name="memory_clear",
                tier=TIER_CONFIRM,
                decision="confirmed",
                args=payload,
                success=True,
                reason="Confirmed via confirm.yes.",
                action_id=pending.action_id,
            )
            return ReflexResult(
                handled=True,
                intent="confirm.yes",
                response_text=f"Cleared {deleted} saved memory fact(s).",
                data={"action": "memory_clear", "deleted": deleted, "action_id": pending.action_id},
            )
        if action == "memory_delete":
            deleted = 0
            raw_id = payload.get("id")
            raw_query = str(payload.get("query") or "").strip()
            if self.memory_store is not None:
                if raw_id is not None and not isinstance(raw_id, bool):
                    deleted = 1 if self.memory_store.delete_fact(int(raw_id)) else 0
                elif raw_query:
                    deleted = int(self.memory_store.forget_facts(raw_query))
                if self.on_memory_change is not None:
                    self.on_memory_change()
            self.audit_logger.log_event(
                source="voice" if self.voice_mode else "text",
                tool_name="memory_delete",
                tier=TIER_CONFIRM,
                decision="confirmed",
                args=payload,
                success=deleted > 0,
                reason="Confirmed via confirm.yes.",
                action_id=pending.action_id,
            )
            return ReflexResult(
                handled=deleted > 0,
                intent="confirm.yes",
                response_text=f"Deleted {deleted} saved memory fact(s).",
                data={"action": "memory_delete", "deleted": deleted, "action_id": pending.action_id},
            )
        if action == "task_delete":
            task_id = int(payload.get("id", payload.get("task_id", 0)))
            deleted = False
            if self.memory_store is not None and task_id > 0:
                deleted = bool(self.memory_store.delete_task(task_id))
                if self.on_tasks_change is not None:
                    self.on_tasks_change()
            self.audit_logger.log_event(
                source="voice" if self.voice_mode else "text",
                tool_name="task_delete",
                tier=TIER_CONFIRM,
                decision="confirmed",
                args=payload,
                success=deleted,
                reason="Confirmed via confirm.yes.",
                action_id=pending.action_id,
            )
            return ReflexResult(
                handled=deleted,
                intent="confirm.yes",
                response_text="Deleted scheduled task." if deleted else "Task not found.",
                data={"action": "task_delete", "task_id": task_id, "deleted": deleted, "action_id": pending.action_id},
            )
        return ReflexResult(
            handled=False,
            intent="confirm.yes",
            response_text=f"Unsupported pending action: {action}.",
            error=f"Unsupported pending action: {action}",
        )
