"""VICTOR — End-to-End Voice Assistant Coordinator.

Stage 2B: Connects VoicePipeline (Microphone -> VAD -> STT) -> IntentRouter
-> ReflexDispatcher -> BaseTTS with a strict half-duplex echo guard and
per-turn latency logging.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
import re
import threading
import time
from typing import Any, Callable, Mapping

from core.audio.contracts import STTResult, TTSConfig, VoicePipelineConfig
from core.audio.pipeline import VoicePipeline
from core.audio.tts import BaseTTS, WindowsSapiTTS
from core.events import AssistantState, EventBus, EventType
from core.llm import HybridLLMBrain
from core.reflex import ReflexDispatcher, ReflexResult
from core.reflex.dispatcher import format_media_source_app
from core.router import IntentRouter, RouteResult, RouteType

logger = logging.getLogger("victor.assistant")

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?(?:```|$)")
_TILDE_FENCED_RE = re.compile(r"~~~[\s\S]*?(?:~~~|$)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_INLINE_CODE_RE = re.compile(r"`+([^`\n]+)`+")
_STRIKETHROUGH_RE = re.compile(r"~~([^\n~]+?)~~")
_BOLD_RE = re.compile(r"\*\*([^\n*]+?)\*\*|__([^\n_]+?)__")
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")
_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^_\n]+?)_(?!\w)")
_LINE_PREFIX_RE = re.compile(r"(?m)^\s{0,3}(?:#{1,6}\s+|>\s?|[-*+•]\s+|\d+[.)]\s+)")


def sanitize_for_tts(text: str) -> str:
    """Strip markdown formatting and fenced code blocks for clean spoken TTS output."""
    if not text or not text.strip():
        return ""

    cleaned = _FENCED_CODE_RE.sub(" I've printed the code in the terminal. ", text)
    cleaned = _TILDE_FENCED_RE.sub(" I've printed the code in the terminal. ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = _LINE_PREFIX_RE.sub("", cleaned)
    cleaned = _STRIKETHROUGH_RE.sub(r"\1", cleaned)
    cleaned = _BOLD_RE.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), cleaned)
    cleaned = _ITALIC_STAR_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_UNDER_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("~~", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


@dataclass(frozen=True)
class TurnMetrics:
    """Structured per-turn observability across STT, routing, reflex, and TTS."""

    segment_id: str
    transcript: str
    route: str
    intent: str
    response_text: str
    stt_ms: float
    router_ms: float
    reflex_ms: float
    tts_ms: float
    total_ms: float


def build_live_context_snapshot(telemetry: Mapping[str, Any] | None = None) -> str:
    """Build a compact <= 250-char ephemeral live telemetry snapshot for LLM requests."""
    now_local = datetime.now()
    date_part = now_local.strftime("%a %d %b %Y")
    time_part = now_local.strftime("%I:%M %p").lstrip("0")
    parts: list[str] = [f"Time: {date_part}, {time_part}"]

    snap = dict(telemetry or {})
    media = snap.get("media")
    if isinstance(media, Mapping) and media.get("active", True):
        title = str(media.get("title") or "").strip()
        status = str(media.get("playback_status") or "playing").strip().lower()
        if title and status != "stopped":
            artist = str(media.get("artist") or "").strip()
            clean_app = format_media_source_app(str(media.get("source_app") or ""))
            media_seg = f"Media ({status}): '{title}'"
            if artist:
                media_seg = f"{media_seg} by {artist}"
            if clean_app:
                media_seg = f"{media_seg} in {clean_app}"
            parts.append(media_seg)

    has_battery = snap.get("has_battery")
    battery_pct = snap.get("battery_pct")
    if has_battery and battery_pct is not None:
        try:
            pct = int(round(float(battery_pct)))
            pwr_state = "Plugged" if snap.get("battery_plugged_in") else "Battery"
            parts.append(f"Battery: {pct}% ({pwr_state})")
        except (TypeError, ValueError):
            pass

    volume_pct = snap.get("volume_pct")
    if volume_pct is not None:
        try:
            vol = int(round(float(volume_pct)))
            parts.append(f"Volume: {vol}%")
        except (TypeError, ValueError):
            pass

    summary = " | ".join(parts)
    if len(summary) > 250:
        summary = f"{summary[:247].rstrip()}..."
    return summary


def bind_dispatcher_live_context(dispatcher: Any, bus: EventBus | None) -> Callable[[], str]:
    """Attach EventBus telemetry caching and live_context_fn cleanly to a dispatcher."""
    lock = threading.Lock()
    latest: dict[str, Any] = {}
    updated_mono = 0.0

    if bus is not None:
        try:
            snap = bus.get_snapshot(limit=40)
            for ev in snap.get("events", ()):
                if isinstance(ev, dict) and ev.get("type") == EventType.TELEMETRY_UPDATED.value:
                    payload = ev.get("payload")
                    if isinstance(payload, dict):
                        with lock:
                            latest.update(payload)
                            updated_mono = time.monotonic()
        except Exception:
            pass

        def _on_telemetry(ev: object) -> None:
            nonlocal updated_mono
            if getattr(ev, "type", None) == EventType.TELEMETRY_UPDATED:
                payload = getattr(ev, "payload", None)
                if isinstance(payload, dict):
                    with lock:
                        latest.clear()
                        latest.update(payload)
                        updated_mono = time.monotonic()

        bus.subscribe(_on_telemetry)

    def _build() -> str:
        with lock:
            snap = dict(latest)
        return build_live_context_snapshot(snap)

    def _read_cached_media(max_age_s: float = 5.0) -> tuple[bool, dict[str, Any] | None]:
        with lock:
            if updated_mono <= 0.0 or (time.monotonic() - updated_mono) > max_age_s:
                return False, None
            media = latest.get("media")
            return True, (dict(media) if isinstance(media, Mapping) else None)

    def _read_cached_telemetry(max_age_s: float = 10.0) -> dict[str, Any] | None:
        with lock:
            if updated_mono <= 0.0 or (time.monotonic() - updated_mono) > max_age_s:
                return None
            return dict(latest)

    if getattr(dispatcher, "live_context_fn", None) is None:
        try:
            dispatcher.live_context_fn = _build
        except Exception:
            pass
    try:
        dispatcher.cached_media_fn = _read_cached_media
    except Exception:
        pass
    try:
        dispatcher.cached_telemetry_fn = _read_cached_telemetry
    except Exception:
        pass
    return _build


class VictorAssistant:
    """Coordinator tying VoicePipeline, IntentRouter, ReflexDispatcher, and BaseTTS."""

    def __init__(
        self,
        pipeline: VoicePipeline | None = None,
        router: IntentRouter | None = None,
        dispatcher: ReflexDispatcher | None = None,
        tts: BaseTTS | None = None,
        llm: HybridLLMBrain | None = None,
        pipeline_config: VoicePipelineConfig | None = None,
        tts_config: TTSConfig | None = None,
        on_turn: Callable[[TurnMetrics, RouteResult, ReflexResult], None] | None = None,
        event_bus: EventBus | None = None,
        memory_store: Any | None = None,
    ) -> None:
        self.config = pipeline_config or (pipeline.config if pipeline is not None else VoicePipelineConfig())
        self.tts_config = tts_config or self.config.tts
        self.router = router or IntentRouter()
        self.dispatcher = dispatcher or ReflexDispatcher(llm=llm, voice_mode=True, memory_store=memory_store)
        self.llm = llm if llm is not None else getattr(self.dispatcher, "llm", None)
        self.memory_store = (
            memory_store
            if memory_store is not None
            else getattr(self.dispatcher, "memory_store", None)
        )
        if self.memory_store is not None and getattr(self.dispatcher, "memory_store", None) is None:
            self.dispatcher.memory_store = self.memory_store
        self.tts: BaseTTS = tts or WindowsSapiTTS(config=self.tts_config)
        self.on_turn = on_turn
        self.event_bus = event_bus

        self.pipeline: VoicePipeline = pipeline or VoicePipeline(config=self.config)
        self.pipeline.on_transcript = self._handle_transcript

        self._turn_lock = threading.Lock()
        self._dispatch_lock = threading.Lock()
        self._turn_history: list[TurnMetrics] = []
        self._stopping = False

        self._build_live_context = bind_dispatcher_live_context(self.dispatcher, self.event_bus)

        if self.event_bus is not None:
            self._wire_event_bus(self.event_bus)

    def _wire_event_bus(self, bus: EventBus) -> None:
        """Attach EventBus listeners to dispatcher tools and pipeline notifications cleanly."""
        prev_tool_cb = getattr(self.dispatcher, "on_tool_call", None)

        def _on_tool(tool_info: dict[str, object]) -> None:
            if prev_tool_cb is not None:
                prev_tool_cb(tool_info)
            bus.emit(EventType.TOOL_CALLED, dict(tool_info))

        self.dispatcher.on_tool_call = _on_tool

        if self.memory_store is not None:
            mem_store = self.memory_store
            prev_mem_cb = getattr(self.dispatcher, "on_memory_change", None)
            prev_task_cb = getattr(self.dispatcher, "on_tasks_change", None)

            def _on_mem() -> None:
                if prev_mem_cb is not None:
                    prev_mem_cb()
                bus.emit(EventType.MEMORY_UPDATED, {"facts": mem_store.list_facts(limit=50)})

            def _on_tasks() -> None:
                if prev_task_cb is not None:
                    prev_task_cb()
                bus.emit(EventType.TASKS_UPDATED, {"tasks": mem_store.list_tasks(limit=50)})

            self.dispatcher.on_memory_change = _on_mem
            self.dispatcher.on_tasks_change = _on_tasks

        prev_on_error = self.pipeline.on_error

        def _on_pipeline_error(err: Exception) -> None:
            if prev_on_error is not None:
                prev_on_error(err)
            bus.emit(EventType.ERROR, {"source": "pipeline", "message": str(err)})
            bus.set_state(AssistantState.ERROR, reason=str(err))

        self.pipeline.on_error = _on_pipeline_error

        prev_on_notice = getattr(self.pipeline, "on_notice", None)

        def _on_pipeline_notice(message: str) -> None:
            if prev_on_notice is not None:
                prev_on_notice(message)
            bus.emit(EventType.SYSTEM_NOTICE, {"source": "pipeline", "message": message})

        self.pipeline.on_notice = _on_pipeline_notice

        prev_on_wake = self.pipeline.on_wake

        def _on_pipeline_wake(ev: object) -> None:
            if prev_on_wake is not None:
                prev_on_wake(ev)
            bus.emit(
                EventType.SYSTEM_NOTICE,
                {
                    "source": "wake",
                    "message": "Wake word detected.",
                    "score": getattr(ev, "score", None),
                },
            )

        self.pipeline.on_wake = _on_pipeline_wake

    @property
    def last_turn(self) -> TurnMetrics | None:
        """Return metrics for the most recently completed voice turn."""
        with self._turn_lock:
            return self._turn_history[-1] if self._turn_history else None

    @property
    def turn_history(self) -> list[TurnMetrics]:
        """Return a snapshot copy of recorded turn metrics."""
        with self._turn_lock:
            return list(self._turn_history)

    def start(self) -> None:
        """Start the underlying voice pipeline."""
        self._stopping = False
        self.pipeline.start()
        if self.event_bus is not None:
            self.event_bus.set_state(AssistantState.LISTENING, reason="pipeline_started")
            self.event_bus.emit(
                EventType.SYSTEM_NOTICE,
                {
                    "source": "assistant",
                    "message": "Voice assistant ready.",
                    "wake_enabled": bool(self.pipeline.config.wake.enabled),
                },
            )
        logger.info("[VictorAssistant] Started (wake_enabled=%s).", self.pipeline.config.wake.enabled)

    def stop(self) -> None:
        """Stop TTS first (unblocking any active speech), then stop VoicePipeline."""
        self._stopping = True
        try:
            self.tts.stop()
        except Exception as exc:
            logger.warning("[VictorAssistant] Error stopping TTS: %s", exc)
        self.pipeline.stop()
        if self.event_bus is not None:
            self.event_bus.set_state(AssistantState.IDLE, reason="stopped")
        logger.info("[VictorAssistant] Stopped.")

    def close(self) -> None:
        """Stop assistant and release TTS and pipeline resources."""
        self.stop()
        try:
            self.tts.close()
        except Exception as exc:
            logger.warning("[VictorAssistant] Error closing TTS: %s", exc)
        self.pipeline.close()
        logger.info("[VictorAssistant] Closed.")

    def _handle_transcript(self, stt_result: STTResult) -> None:
        """Process a finalized voice STTResult through process_text."""
        self.process_text(
            stt_result.cleaned_text,
            segment_id=stt_result.segment_id,
            source="voice",
            stt_ms=stt_result.inference_duration_ms,
            speak=True,
        )

    def process_text(
        self,
        raw_text: str,
        *,
        segment_id: str = "hud",
        source: str = "hud",
        stt_ms: float = 0.0,
        speak: bool = True,
    ) -> ReflexResult | None:
        """Process text or STT input: Route -> Reflex -> Half-Duplex TTS -> EventBus."""
        text = (raw_text or "").strip()
        if not text:
            logger.debug("[VictorAssistant] Ignoring empty input for segment %s.", segment_id)
            return None

        t_turn_start = time.perf_counter()

        if self.event_bus is not None:
            self.event_bus.emit(
                EventType.USER_TRANSCRIPT,
                {"segment_id": segment_id, "text": text, "source": source},
            )

        with self._dispatch_lock:
            # 1. Intent Routing
            t_route0 = time.perf_counter()
            route_res = self.router.classify(text)
            router_ms = (time.perf_counter() - t_route0) * 1000.0

            if self.event_bus is not None:
                self.event_bus.set_state(AssistantState.THINKING, reason=route_res.route.value)

            # 2. Reflex Dispatch
            reflex_res = self.dispatcher.dispatch(route_res)
            reflex_ms = reflex_res.latency_ms

        response = (reflex_res.response_text or "").strip()
        data_dict = reflex_res.data if isinstance(reflex_res.data, dict) else {}
        is_private_reflex = bool(
            data_dict.get("mail_tainted")
            or data_dict.get("rag_tainted")
            or data_dict.get("source") in {"mail", "local_rag"}
        )
        already_recorded_by_brain = bool(data_dict.get("provider"))

        if (
            route_res.route != RouteType.CONVERSATION
            and not already_recorded_by_brain
            and response
            and self.llm is not None
            and hasattr(self.llm, "record_turn")
        ):
            try:
                self.llm.record_turn(text, response, private=is_private_reflex)
            except TypeError:
                try:
                    self.llm.record_turn(text, response)
                except Exception as rec_err:
                    logger.debug("[VictorAssistant] Failed to record non-LLM turn into brain history: %s", rec_err)
            except Exception as rec_err:
                logger.debug("[VictorAssistant] Failed to record non-LLM turn into brain history: %s", rec_err)

        if self.event_bus is not None:
            provider = reflex_res.data.get("provider") if isinstance(reflex_res.data, dict) else None
            model = reflex_res.data.get("model") if isinstance(reflex_res.data, dict) else None
            self.event_bus.emit(
                EventType.ASSISTANT_RESPONSE,
                {
                    "text": response,
                    "route": route_res.route.value,
                    "intent": reflex_res.intent,
                    "latency_ms": round(reflex_res.latency_ms, 2),
                    "provider": provider,
                    "model": model,
                    "handled": reflex_res.handled,
                },
            )
            if reflex_res.error or route_res.route == RouteType.ERROR:
                self.event_bus.emit(
                    EventType.ERROR,
                    {
                        "source": "dispatch",
                        "intent": reflex_res.intent,
                        "message": reflex_res.error or response,
                    },
                )

        if self.memory_store is not None and not getattr(self.memory_store, "closed", False):
            try:
                data_dict = reflex_res.data if isinstance(reflex_res.data, dict) else {}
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
                self.memory_store.log_turn(
                    text,
                    response,
                    route=route_res.route.value,
                    source=turn_source,
                    latency_ms=round(reflex_res.latency_ms, 2),
                    tools=tools_seq,
                )
                if self.event_bus is not None:
                    self.event_bus.emit(
                        EventType.HISTORY_UPDATED,
                        {"turns": self.memory_store.list_turns(limit=30)},
                    )
            except Exception as mem_err:
                logger.warning("[VictorAssistant] Failed to persist turn in MemoryStore: %s", mem_err)

        # 3. Half-Duplex TTS Output with echo/self-trigger guard + markdown sanitization
        tts_ms = 0.0
        tts_text = sanitize_for_tts(response) if speak else ""
        if speak and tts_text and not self._stopping:
            self.pipeline.set_input_suppressed(True)
            if self.event_bus is not None:
                self.event_bus.set_state(AssistantState.SPEAKING, reason=reflex_res.intent)
            try:
                tts_ms = self.tts.speak(tts_text)
            except Exception as exc:
                logger.error("[VictorAssistant] TTS playback error: %s", exc, exc_info=True)
                if self.event_bus is not None:
                    self.event_bus.emit(EventType.ERROR, {"source": "tts", "message": str(exc)})
            finally:
                cooldown = self.tts_config.post_tts_cooldown_s
                self.pipeline.set_input_suppressed(False, cooldown_s=cooldown)

        if self.event_bus is not None:
            next_state = (
                AssistantState.LISTENING
                if (not self._stopping and self.pipeline.is_running)
                else AssistantState.IDLE
            )
            self.event_bus.set_state(next_state, reason="turn_complete")

        total_ms = float(stt_ms) + ((time.perf_counter() - t_turn_start) * 1000.0)
        metrics = TurnMetrics(
            segment_id=segment_id,
            transcript=text,
            route=route_res.route.value,
            intent=reflex_res.intent,
            response_text=response,
            stt_ms=round(float(stt_ms), 2),
            router_ms=round(router_ms, 3),
            reflex_ms=round(reflex_ms, 3),
            tts_ms=round(tts_ms, 2),
            total_ms=round(total_ms, 2),
        )

        with self._turn_lock:
            self._turn_history.append(metrics)

        logger.info(
            "[VictorAssistant] Turn complete: route=%s intent=%s stt=%.1fms router=%.2fms reflex=%.2fms tts=%.1fms total=%.1fms",
            metrics.route,
            metrics.intent,
            metrics.stt_ms,
            metrics.router_ms,
            metrics.reflex_ms,
            metrics.tts_ms,
            metrics.total_ms,
        )

        if self.on_turn is not None:
            try:
                self.on_turn(metrics, route_res, reflex_res)
            except Exception as cb_err:
                logger.error("[VictorAssistant] Exception in on_turn callback: %s", cb_err, exc_info=True)
        return reflex_res

    def __enter__(self) -> VictorAssistant:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()
