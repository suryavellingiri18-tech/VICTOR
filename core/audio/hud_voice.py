"""VICTOR — HUD Click-to-Talk Voice Controller (Stage 6B).

Coordinates opt-in single-utterance recording (`listen_once` / `cancel_listen`),
real-time RMS `audio_level` EventBus streaming for AudioWaveform, Faster-Whisper
STT transcription, Reflex/LLM dispatch, and interruptible Kokoro/SAPI spoken
replies synced with `set_voice_output`.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Callable

import numpy as np

from core.audio.capture import MicrophoneCapture
from core.audio.contracts import TTSConfig, VADConfig, VADState
from core.audio.segmenter import AudioSegmenter
from core.audio.stt import BaseSTT, FasterWhisperSTT
from core.audio.tts import BaseTTS, create_tts_engine
from core.audio.vad import SileroVAD
from core.events.bus import EventBus
from core.events.contracts import AssistantState, EventType

logger = logging.getLogger("victor.audio.hud_voice")


def compute_rms_level(frame: Any, gain: float = 5.5) -> tuple[float, float]:
    """Compute normalized (rms, peak) levels in [0.0, 1.0] from an int16/float PCM frame."""
    arr = np.asarray(frame, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0, 0.0
    if not np.issubdtype(np.asarray(frame).dtype, np.floating):
        arr = arr / 32768.0
    else:
        max_abs = float(np.max(np.abs(arr)))
        if max_abs > 1.5:
            arr = arr / 32768.0
    rms_raw = float(np.sqrt(np.mean(np.square(arr))))
    peak_raw = float(np.max(np.abs(arr)))
    rms = round(max(0.0, min(1.0, rms_raw * gain)), 4)
    peak = round(max(0.0, min(1.0, peak_raw)), 4)
    return rms, peak


class HudVoiceSession:
    """Opt-in click-to-talk + Kokoro/SAPI voice output session for `--hud` mode."""

    def __init__(
        self,
        *,
        bus: EventBus,
        on_turn_text: Callable[[str], str],
        tts_engine: str | None = None,
        tts_voice: str = "",
        voice_name: str = "",
        stt: BaseSTT | None = None,
        stt_factory: Callable[[], BaseSTT] | None = None,
        tts: BaseTTS | None = None,
        tts_factory: Callable[[], BaseTTS] | None = None,
        capture_factory: Callable[[], Any] | None = None,
        vad_factory: Callable[[], Any] | None = None,
        vad_config: VADConfig | None = None,
        voice_output_enabled: bool = True,
        silence_timeout_s: float = 8.0,
        level_interval_s: float = 0.05,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        self.bus = bus
        self._on_turn_text = on_turn_text
        self._tts_engine = tts_engine
        self._tts_voice = tts_voice
        self._voice_name = voice_name
        self._stt: BaseSTT | None = stt
        self._stt_factory = stt_factory or (lambda: FasterWhisperSTT())
        self._tts: BaseTTS | None = tts
        self._tts_factory = tts_factory or (
            lambda: create_tts_engine(
                engine=self._tts_engine,
                config=TTSConfig(voice_name=self._voice_name),
                voice=(self._tts_voice or None),
            )
        )
        self._capture_factory = capture_factory or (lambda: MicrophoneCapture())
        self._vad_config = vad_config or VADConfig()
        self._vad_factory = vad_factory or (lambda: SileroVAD(model_path=self._vad_config.model_path))
        self._cached_vad: Any | None = None
        self._voice_output_enabled = bool(voice_output_enabled)
        self._silence_timeout_s = max(0.5, float(silence_timeout_s))
        self._level_interval_s = max(0.01, float(level_interval_s))
        self._output_fn = output_fn

        self._state_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._stt_lock = threading.Lock()
        self._speak_gen = 0
        self._listening = False
        self._closed = False
        self._cancel_event = threading.Event()
        self._listen_thread: threading.Thread | None = None

    @property
    def voice_output_enabled(self) -> bool:
        with self._state_lock:
            return self._voice_output_enabled

    @property
    def is_listening(self) -> bool:
        with self._state_lock:
            return self._listening

    def get_voice_state_payload(self) -> dict[str, Any]:
        with self._state_lock:
            tts_backend = self._tts
            return {
                "voice_output": self._voice_output_enabled,
                "listening": self._listening,
                "tts_engine": type(tts_backend).__name__ if tts_backend is not None else (self._tts_engine or "auto"),
                "tts_voice": getattr(tts_backend, "voice", None) or self._tts_voice or "bm_george",
            }

    def emit_voice_state(self) -> None:
        self.bus.emit(EventType.VOICE_STATE, self.get_voice_state_payload())

    def prewarm(self) -> bool:
        """Initialize TTS (e.g. KokoroOnnxTTS) in the background without opening the mic."""
        if self._closed or not self.voice_output_enabled:
            return False
        try:
            self._ensure_tts()
            self.emit_voice_state()
            return True
        except Exception as exc:
            logger.debug("[HudVoiceSession] TTS prewarm skipped: %s", exc)
            return False

    def _emit_audio_level(self, rms: float, peak: float, speaking: bool) -> None:
        self.bus.emit(
            EventType.AUDIO_LEVEL,
            {"rms": rms, "peak": peak, "speaking": speaking},
            record_history=False,
        )

    def _ensure_stt(self) -> BaseSTT:
        with self._stt_lock:
            if self._stt is None:
                self._stt = self._stt_factory()
            return self._stt

    def _ensure_tts(self) -> BaseTTS:
        with self._tts_lock:
            if self._tts is None:
                self._tts = self._tts_factory()
            return self._tts

    def _ensure_vad(self) -> Any:
        if self._cached_vad is None:
            self._cached_vad = self._vad_factory()
        else:
            try:
                self._cached_vad.reset()
            except Exception:
                pass
        return self._cached_vad

    def set_voice_output(self, enabled: bool) -> bool:
        target = bool(enabled)
        with self._state_lock:
            changed = self._voice_output_enabled != target
            self._voice_output_enabled = target
            if not target:
                self._speak_gen += 1
        if not target:
            self.stop_tts()
        self.emit_voice_state()
        if changed:
            self.bus.emit(
                EventType.SYSTEM_NOTICE,
                {
                    "source": "hud_voice",
                    "message": "Voice output enabled." if target else "Voice output muted.",
                },
            )
        return target

    def stop_tts(self) -> None:
        with self._state_lock:
            self._speak_gen += 1
        tts = self._tts
        if tts is not None:
            try:
                tts.stop()
            except Exception as exc:
                logger.warning("[HudVoiceSession] Error stopping TTS: %s", exc)
        if self.bus.current_state == AssistantState.SPEAKING:
            self.bus.set_state(AssistantState.IDLE, reason="tts_stopped")

    def cancel_listen(self) -> None:
        self._cancel_event.set()
        self.stop_tts()

    def start_listen_once(self) -> bool:
        """Begin a single-utterance click-to-talk capture in a background thread."""
        with self._state_lock:
            if self._closed or self._listening:
                return False
            self._listening = True
            self._speak_gen += 1
        self.stop_tts()
        self._cancel_event.clear()

        th = threading.Thread(
            target=self._run_listen_once,
            name="VictorHUDListenOnce",
            daemon=True,
        )
        self._listen_thread = th
        th.start()
        return True

    def speak_reply(self, text: str) -> None:
        """Speak assistant reply via Kokoro/SAPI when voice output is enabled."""
        if self._closed or not self.voice_output_enabled:
            return
        from core.assistant import sanitize_for_tts

        spoken = sanitize_for_tts(text)
        if not spoken:
            return
        with self._state_lock:
            if self._closed or not self._voice_output_enabled or self._listening:
                return
            my_gen = self._speak_gen

        tts = self._ensure_tts()
        with self._state_lock:
            if self._closed or not self._voice_output_enabled or my_gen != self._speak_gen:
                return

        self.bus.set_state(AssistantState.SPEAKING, reason="hud_voice_tts")
        try:
            tts.speak(spoken)
        except Exception as exc:
            logger.warning("[HudVoiceSession] TTS speak error: %s", exc)
            self.bus.emit(
                EventType.ERROR,
                {"source": "hud_voice_tts", "message": f"TTS output failed: {exc}"},
            )
        finally:
            if self.bus.current_state == AssistantState.SPEAKING:
                self.bus.set_state(AssistantState.IDLE, reason="turn_complete")

    def _run_listen_once(self) -> None:
        capture: Any | None = None
        segment = None
        cancelled = False
        timed_out = False

        try:
            self.emit_voice_state()
            self.bus.set_state(AssistantState.LISTENING, reason="hud_listen_once")

            vad = self._ensure_vad()
            capture = self._capture_factory()
            segmenter = AudioSegmenter(capture=None, vad=vad, config=self._vad_config)
            capture.start()

            deadline = time.perf_counter() + self._silence_timeout_s
            last_level_emit = 0.0

            while not self._closed and not self._cancel_event.is_set():
                if getattr(capture, "has_stream_error", False):
                    err_msg = getattr(capture, "last_stream_error", None) or "Microphone disconnected."
                    raise RuntimeError(err_msg)

                try:
                    frame = capture.queue.get(timeout=0.05)
                except queue.Empty:
                    if segmenter.state == VADState.SILENCE_TRACKING and time.perf_counter() >= deadline:
                        timed_out = True
                        break
                    continue

                now = time.perf_counter()
                rms, peak = compute_rms_level(frame)
                seg = segmenter.process_frame(frame)
                is_speech_active = segmenter.state != VADState.SILENCE_TRACKING

                if (now - last_level_emit) >= self._level_interval_s:
                    self._emit_audio_level(rms, peak, is_speech_active)
                    last_level_emit = now

                if is_speech_active:
                    deadline = now + self._vad_config.max_utterance_duration_s

                if seg is not None:
                    segment = seg
                    break

            if self._cancel_event.is_set() or self._closed:
                cancelled = True
        except Exception as exc:
            logger.warning("[HudVoiceSession] Capture failed: %s", exc, exc_info=True)
            self.bus.emit(
                EventType.ERROR,
                {"source": "hud_voice_capture", "message": f"Microphone capture error: {exc}"},
            )
            self.bus.set_state(AssistantState.IDLE, reason="listen_error")
            return
        finally:
            self._emit_audio_level(0.0, 0.0, False)
            if capture is not None:
                try:
                    capture.stop()
                except Exception:
                    pass
            with self._state_lock:
                self._listening = False
            self.emit_voice_state()

        if cancelled:
            self.bus.set_state(AssistantState.IDLE, reason="listen_cancelled")
            return

        if timed_out or segment is None:
            self.bus.emit(
                EventType.SYSTEM_NOTICE,
                {"source": "hud_voice", "message": "Listening timed out — no speech detected."},
            )
            self.bus.set_state(AssistantState.IDLE, reason="listen_timeout")
            return

        try:
            self.bus.set_state(AssistantState.THINKING, reason="hud_voice_stt")
            stt = self._ensure_stt()
            stt_result = stt.transcribe(segment)
            transcript = (
                getattr(stt_result, "cleaned_text", None)
                or getattr(stt_result, "raw_text", None)
                or ""
            ).strip()
        except Exception as exc:
            logger.warning("[HudVoiceSession] STT failed: %s", exc, exc_info=True)
            self.bus.emit(
                EventType.ERROR,
                {"source": "hud_voice_stt", "message": f"Speech transcription failed: {exc}"},
            )
            self.bus.set_state(AssistantState.IDLE, reason="stt_error")
            return

        if not transcript or self._cancel_event.is_set() or self._closed:
            if not transcript:
                self.bus.emit(
                    EventType.SYSTEM_NOTICE,
                    {"source": "hud_voice", "message": "No speech detected in utterance."},
                )
            self.bus.set_state(AssistantState.IDLE, reason="empty_transcript")
            return

        try:
            reply_text = self._on_turn_text(transcript)
        except Exception as exc:
            logger.warning("[HudVoiceSession] Turn dispatch failed: %s", exc, exc_info=True)
            self.bus.emit(
                EventType.ERROR,
                {"source": "hud_voice_turn", "message": str(exc)},
            )
            self.bus.set_state(AssistantState.IDLE, reason="turn_error")
            return

        if self._cancel_event.is_set() or self._closed:
            if self.bus.current_state != AssistantState.IDLE:
                self.bus.set_state(AssistantState.IDLE, reason="listen_cancelled")
            return

        if self.voice_output_enabled and (reply_text or "").strip():
            self.speak_reply(reply_text)
        elif self.bus.current_state != AssistantState.IDLE:
            self.bus.set_state(AssistantState.IDLE, reason="turn_complete")

    def close(self) -> None:
        with self._state_lock:
            self._closed = True
            self._speak_gen += 1
        self._cancel_event.set()
        self.stop_tts()
        th = self._listen_thread
        if th is not None and th.is_alive() and threading.current_thread() is not th:
            th.join(timeout=1.5)
        if self._stt is not None:
            try:
                self._stt.close()
            except Exception:
                pass
            self._stt = None
        if self._tts is not None:
            try:
                self._tts.close()
            except Exception:
                pass
            self._tts = None
        if self._cached_vad is not None and hasattr(self._cached_vad, "close"):
            try:
                self._cached_vad.close()
            except Exception:
                pass
            self._cached_vad = None
