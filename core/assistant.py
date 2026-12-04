"""VICTOR — End-to-End Voice Assistant Coordinator.

Stage 2B: Connects VoicePipeline (Microphone -> VAD -> STT) -> IntentRouter
-> ReflexDispatcher -> BaseTTS with a strict half-duplex echo guard and
per-turn latency logging.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import threading
import time
from typing import Callable

from core.audio.contracts import STTResult, TTSConfig, VoicePipelineConfig
from core.audio.pipeline import VoicePipeline
from core.audio.tts import BaseTTS, WindowsSapiTTS
from core.llm import HybridLLMBrain
from core.reflex import ReflexDispatcher, ReflexResult
from core.router import IntentRouter, RouteResult

logger = logging.getLogger("victor.assistant")

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?(?:```|$)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_BOLD_RE = re.compile(r"\*\*([^\n*]+?)\*\*|__([^\n_]+?)__")
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")
_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^_\n]+?)_(?!\w)")
_LINE_PREFIX_RE = re.compile(r"(?m)^\s{0,3}(?:#{1,6}\s+|>\s?|[-*+]\s+|\d+\.\s+)")


def sanitize_for_tts(text: str) -> str:
    """Strip markdown formatting and fenced code blocks for clean spoken TTS output."""
    if not text or not text.strip():
        return ""

    cleaned = _FENCED_CODE_RE.sub(" I've printed the code in the terminal. ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = _LINE_PREFIX_RE.sub("", cleaned)
    cleaned = _BOLD_RE.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), cleaned)
    cleaned = _ITALIC_STAR_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_UNDER_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "")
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
    ) -> None:
        self.config = pipeline_config or (pipeline.config if pipeline is not None else VoicePipelineConfig())
        self.tts_config = tts_config or self.config.tts
        self.router = router or IntentRouter()
        self.dispatcher = dispatcher or ReflexDispatcher(llm=llm, voice_mode=True)
        self.tts: BaseTTS = tts or WindowsSapiTTS(config=self.tts_config)
        self.on_turn = on_turn

        self.pipeline: VoicePipeline = pipeline or VoicePipeline(config=self.config)
        self.pipeline.on_transcript = self._handle_transcript

        self._turn_lock = threading.Lock()
        self._turn_history: list[TurnMetrics] = []
        self._stopping = False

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
        logger.info("[VictorAssistant] Started (wake_enabled=%s).", self.pipeline.config.wake.enabled)

    def stop(self) -> None:
        """Stop TTS first (unblocking any active speech), then stop VoicePipeline."""
        self._stopping = True
        try:
            self.tts.stop()
        except Exception as exc:
            logger.warning("[VictorAssistant] Error stopping TTS: %s", exc)
        self.pipeline.stop()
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
        """Process a finalized transcript: Route -> Reflex -> Half-Duplex TTS."""
        text = (stt_result.cleaned_text or "").strip()
        if not text:
            logger.debug("[VictorAssistant] Ignoring empty transcript for segment %s.", stt_result.segment_id)
            return

        t_turn_start = time.perf_counter()

        # 1. Intent Routing
        t_route0 = time.perf_counter()
        route_res = self.router.classify(text)
        router_ms = (time.perf_counter() - t_route0) * 1000.0

        # 2. Reflex Dispatch
        reflex_res = self.dispatcher.dispatch(route_res)
        reflex_ms = reflex_res.latency_ms

        # 3. Half-Duplex TTS Output with echo/self-trigger guard + markdown sanitization
        tts_ms = 0.0
        response = (reflex_res.response_text or "").strip()
        tts_text = sanitize_for_tts(response)
        if tts_text and not self._stopping:
            self.pipeline.set_input_suppressed(True)
            try:
                tts_ms = self.tts.speak(tts_text)
            except Exception as exc:
                logger.error("[VictorAssistant] TTS playback error: %s", exc, exc_info=True)
            finally:
                cooldown = self.tts_config.post_tts_cooldown_s
                self.pipeline.set_input_suppressed(False, cooldown_s=cooldown)

        total_ms = stt_result.inference_duration_ms + ((time.perf_counter() - t_turn_start) * 1000.0)
        metrics = TurnMetrics(
            segment_id=stt_result.segment_id,
            transcript=text,
            route=route_res.route.value,
            intent=reflex_res.intent,
            response_text=response,
            stt_ms=round(stt_result.inference_duration_ms, 2),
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

    def __enter__(self) -> VictorAssistant:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()
