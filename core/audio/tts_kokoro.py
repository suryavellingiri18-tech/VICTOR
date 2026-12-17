"""VICTOR — Local CPU Neural TTS Backend via kokoro-onnx.

Stage 6A: Provides KokoroOnnxTTS implementing BaseTTS with:
- Strictly CPU execution (CPUExecutionProvider) so 0 MB VRAM is used
- Sentence chunking with lookahead pre-synthesis for fast time-to-first-audio
- Chunked sounddevice PCM playback with <50 ms Esc / Open-Palm stop() interruption
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

import numpy as np

from core.audio.contracts import TTSConfig
from core.audio.tts import BaseTTS

logger = logging.getLogger("victor.audio.tts_kokoro")

DEFAULT_KOKORO_VOICE = "bm_george"
DEFAULT_KOKORO_SPEED = 1.05
_MODEL_CANDIDATES = ("kokoro-v1.0.int8.onnx", "kokoro-v1.0.onnx")
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<=[.!?])\s+|\n+")

_TTS_PHONETIC_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bSQLite\b", re.IGNORECASE), "sequel-lite"),
    (re.compile(r"\bWi-?Fi\b", re.IGNORECASE), "why-fi"),
    (re.compile(r"\bVRAM\b"), "V-ram"),
    (re.compile(r"\bHUD\b"), "hud"),
    (re.compile(r"\bRAG\b"), "rag"),
    (re.compile(r"\bGPU\b"), "G P U"),
    (re.compile(r"\bCPU\b"), "C P U"),
    (re.compile(r"\bAPI\b"), "A P I"),
    (re.compile(r"\bTTS\b"), "T T S"),
    (re.compile(r"\bLLM\b"), "L L M"),
    (re.compile(r"\bSTT\b"), "S T T"),
)


def normalize_tts_phonetics(text: str) -> str:
    """Rewrite technical acronyms phonetically before neural TTS synthesis."""
    out = str(text or "")
    if not out:
        return ""
    for pattern, replacement in _TTS_PHONETIC_RULES:
        out = pattern.sub(replacement, out)
    return out


def infer_kokoro_lang(voice: str) -> str:
    """Map Kokoro voice prefix ('bm_'/'bf_' -> 'en-gb', others -> 'en-us')."""
    v = (voice or "").strip().lower()
    if v.startswith(("bm_", "bf_")):
        return "en-gb"
    return "en-us"


def split_sentences(text: str) -> list[str]:
    """Split text into clean spoken sentence chunks without splitting decimals/abbreviations."""
    cleaned = re.sub(r"[ \t]+", " ", (text or "").strip())
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p and p.strip()]
    return parts if parts else [cleaned]


def resolve_kokoro_paths(
    model_path: str | Path = "",
    voices_path: str | Path = "",
    models_dir: str | Path = "models/kokoro",
) -> tuple[Path, Path]:
    """Resolve model ONNX path and voices bin path from args, env vars, or models/kokoro/."""
    base_dir = Path(models_dir)

    raw_model = str(model_path or os.getenv("VICTOR_KOKORO_MODEL", "")).strip()
    if raw_model:
        resolved_model = Path(raw_model)
    else:
        resolved_model = base_dir / _MODEL_CANDIDATES[0]
        for candidate in _MODEL_CANDIDATES:
            cand_path = base_dir / candidate
            if cand_path.is_file() and cand_path.stat().st_size > 0:
                resolved_model = cand_path
                break

    raw_voices = str(voices_path or os.getenv("VICTOR_KOKORO_VOICES", "")).strip()
    resolved_voices = Path(raw_voices) if raw_voices else (base_dir / "voices-v1.0.bin")
    return resolved_model, resolved_voices


class KokoroOnnxTTS(BaseTTS):
    """CPU-only Kokoro-82M ONNX neural TTS backend behind BaseTTS."""

    def __init__(
        self,
        config: TTSConfig | None = None,
        *,
        model_path: str | Path = "",
        voices_path: str | Path = "",
        models_dir: str | Path = "models/kokoro",
        voice: str | None = None,
        speed: float | None = None,
        synthesizer: Any | None = None,
        session_factory: Any | None = None,
        sd_module: Any | None = None,
        frame_ms: int = 25,
    ) -> None:
        self.config = config or TTSConfig()
        raw_voice = (
            (voice or "").strip()
            or (self.config.voice_name or "").strip()
            or os.getenv("VICTOR_TTS_VOICE", "").strip()
            or DEFAULT_KOKORO_VOICE
        )
        self.voice = raw_voice
        self.lang = infer_kokoro_lang(self.voice)

        if speed is not None:
            raw_speed = float(speed)
        else:
            try:
                raw_speed = float(os.getenv("VICTOR_TTS_SPEED", str(DEFAULT_KOKORO_SPEED)))
            except ValueError:
                raw_speed = DEFAULT_KOKORO_SPEED
        self.speed = max(0.5, min(2.0, raw_speed))
        self._frame_ms = max(10, min(100, int(frame_ms)))

        self._sd = sd_module
        self._speak_lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._active_stream: Any = None
        self._speaking = False
        self._closed = False

        if synthesizer is not None:
            self._kokoro = synthesizer
            self.model_path = Path(model_path) if model_path else Path(models_dir) / _MODEL_CANDIDATES[0]
            self.voices_path = Path(voices_path) if voices_path else Path(models_dir) / "voices-v1.0.bin"
        else:
            m_path, v_path = resolve_kokoro_paths(model_path, voices_path, models_dir=models_dir)
            if not m_path.is_file() or m_path.stat().st_size <= 0:
                raise FileNotFoundError(
                    f"Kokoro ONNX model not found at {m_path}. Run scripts/download_kokoro.py first."
                )
            if not v_path.is_file() or v_path.stat().st_size <= 0:
                raise FileNotFoundError(
                    f"Kokoro voices file not found at {v_path}. Run scripts/download_kokoro.py first."
                )
            self.model_path = m_path
            self.voices_path = v_path

            import onnxruntime as ort
            from kokoro_onnx import Kokoro

            make_session = session_factory or ort.InferenceSession
            session = make_session(str(m_path), providers=["CPUExecutionProvider"])
            self._kokoro = Kokoro.from_session(session, str(v_path))

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def _get_sd(self) -> Any:
        if self._sd is None:
            import sounddevice as sd

            self._sd = sd
        return self._sd

    def _synth_chunk(self, sentence: str) -> tuple[np.ndarray, int]:
        spoken = normalize_tts_phonetics(sentence)
        samples, sr = self._kokoro.create(
            spoken,
            voice=self.voice,
            speed=self.speed,
            lang=self.lang,
        )
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
        vol = max(0, min(100, int(self.config.volume))) / 100.0
        if vol < 1.0 and pcm.size > 0:
            pcm = pcm * vol
        return pcm, int(sr)

    def _play_pcm_interruptible(self, pcm: np.ndarray, sample_rate: int) -> None:
        if pcm.size == 0 or self._stop_event.is_set():
            return
        sd = self._get_sd()
        chunk_frames = max(128, int(sample_rate * (self._frame_ms / 1000.0)))

        if hasattr(sd, "OutputStream"):
            stream = sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32")
            with self._stream_lock:
                self._active_stream = stream
            try:
                stream.start()
                for offset in range(0, int(pcm.shape[0]), chunk_frames):
                    if self._stop_event.is_set() or self._closed:
                        try:
                            stream.abort()
                        except Exception:
                            pass
                        break
                    block = pcm[offset : offset + chunk_frames].reshape(-1, 1)
                    stream.write(block)
            finally:
                with self._stream_lock:
                    if self._active_stream is stream:
                        self._active_stream = None
                try:
                    stream.stop()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
        else:
            sd.play(pcm, samplerate=sample_rate)
            sd.wait()

    def speak(self, text: str) -> float:
        """Synthesize and stream text sentence-by-sentence cleanly with immediate stop()."""
        cleaned = (text or "").strip()
        if not cleaned or self._closed:
            return 0.0

        chunks = split_sentences(cleaned)
        if not chunks:
            return 0.0

        with self._speak_lock:
            if self._closed:
                return 0.0
            self._stop_event.clear()
            self._speaking = True
            t0 = time.perf_counter()

            try:
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="VictorKokoroSynth") as pool:
                    next_future: Future[tuple[np.ndarray, int]] | None = pool.submit(
                        self._synth_chunk, chunks[0]
                    )

                    for idx in range(len(chunks)):
                        if self._stop_event.is_set() or self._closed:
                            break
                        assert next_future is not None
                        pcm, sr = next_future.result()
                        if self._stop_event.is_set() or self._closed:
                            break

                        # Start synthesizing the next sentence concurrently before playing current audio
                        if idx + 1 < len(chunks) and not self._stop_event.is_set():
                            next_future = pool.submit(self._synth_chunk, chunks[idx + 1])
                        else:
                            next_future = None

                        self._play_pcm_interruptible(pcm, sr)
            finally:
                self._speaking = False

            return round((time.perf_counter() - t0) * 1000.0, 2)

    def stop(self) -> None:
        """Interrupt ongoing synthesis & audio playback within <50 ms."""
        self._stop_event.set()
        with self._stream_lock:
            stream = self._active_stream
            if stream is not None and hasattr(stream, "abort"):
                try:
                    stream.abort()
                except Exception:
                    pass
        if self._sd is not None:
            try:
                self._sd.stop()
            except Exception:
                pass
        self._speaking = False

    def close(self) -> None:
        """Stop playback and release Kokoro ONNX session resources."""
        self._closed = True
        self.stop()
        self._kokoro = None
