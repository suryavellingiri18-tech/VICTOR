"""VICTOR — Audio Subsystem Contracts and Configuration.

Phase 1.4A: Production Audio Capture & VAD Segmenter.
Provides immutable data structures, enumeration states, telemetry trackers,
and configuration objects for the voice engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime
from enum import Enum
import time
from typing import Any


class AudioContract:
    """Canonical audio contract constants for VICTOR."""

    SAMPLE_RATE: int = 16000
    CHANNELS: int = 1
    SAMPLE_WIDTH_BYTES: int = 2  # 16-bit signed PCM
    FRAME_SAMPLES: int = 512
    FRAME_DURATION_MS: float = 32.0
    FRAME_BYTES: int = 1024  # 512 samples * 2 bytes


class VADState(str, Enum):
    """Voice Activity Detection state machine states."""

    SILENCE_TRACKING = "SILENCE_TRACKING"
    IN_SPEECH = "IN_SPEECH"
    ENDPOINTING = "ENDPOINTING"


@dataclass(frozen=True)
class AudioSegment:
    """Immutable audio payload passed from VAD to STT.

    Conforms to the specification defined in docs/architecture/VOICE_ENGINE_ARCHITECTURE.md.
    """

    segment_id: str
    audio_pcm: Any  # np.ndarray of shape (N,) int16 or float32
    sample_rate: int = AudioContract.SAMPLE_RATE
    duration_seconds: float = 0.0
    start_timestamp: float = 0.0  # Monotonic perf_counter
    end_timestamp: float = 0.0    # Monotonic perf_counter
    vad_confidence_avg: float = 0.0
    active_speech_duration: float = 0.0
    num_samples: int = 0

    def __post_init__(self) -> None:
        """Enforce read-only memory on underlying array to guarantee true immutability."""
        if self.audio_pcm is not None and hasattr(self.audio_pcm, "flags"):
            try:
                self.audio_pcm.flags.writeable = False
            except Exception:
                pass


@dataclass
class CaptureTelemetry:
    """Real-time observability and performance metrics for audio capture and VAD."""

    frames_captured: int = 0
    samples_captured: int = 0
    callback_overflows: int = 0
    callback_errors: int = 0
    queue_full_drops: int = 0
    segments_emitted: int = 0
    segments_dropped_too_short: int = 0
    vad_inference_count: int = 0
    vad_total_time_ms: float = 0.0

    @property
    def average_vad_latency_ms(self) -> float:
        """Calculate average VAD inference latency per chunk in milliseconds."""
        if self.vad_inference_count == 0:
            return 0.0
        return self.vad_total_time_ms / self.vad_inference_count

    def to_dict(self) -> dict[str, Any]:
        """Convert telemetry to a serializable dictionary."""
        return {
            "frames_captured": self.frames_captured,
            "samples_captured": self.samples_captured,
            "callback_overflows": self.callback_overflows,
            "callback_errors": self.callback_errors,
            "queue_full_drops": self.queue_full_drops,
            "segments_emitted": self.segments_emitted,
            "segments_dropped_too_short": self.segments_dropped_too_short,
            "vad_inference_count": self.vad_inference_count,
            "vad_total_time_ms": round(self.vad_total_time_ms, 3),
            "average_vad_latency_ms": round(self.average_vad_latency_ms, 4),
        }


@dataclass(frozen=True)
class AudioCaptureConfig:
    """Configuration for microphone capture stream."""

    device_index: int | None = None
    sample_rate: int = AudioContract.SAMPLE_RATE
    channels: int = AudioContract.CHANNELS
    frame_samples: int = AudioContract.FRAME_SAMPLES
    queue_size: int = 200  # 200 * 32ms = 6.4 seconds buffer headroom
    dtype: str = "int16"


@dataclass(frozen=True)
class VADConfig:
    """Empirically validated VAD and endpointing configuration."""

    model_path: str = ""
    sample_rate: int = AudioContract.SAMPLE_RATE
    onset_threshold: float = 0.50
    drop_threshold: float = 0.35
    onset_confirmation_frames: int = 3   # 3 * 32ms = 96 ms
    pre_speech_frames: int = 10          # 10 * 32ms = 320 ms (~300 ms pre-roll)
    hangover_frames: int = 14            # 14 * 32ms = 448 ms (~450 ms hangover)
    silence_timeout_frames: int = 21     # 21 * 32ms = 672 ms (~650 ms endpoint timeout)
    min_speech_duration_s: float = 0.20  # Minimum 200 ms active speech
    max_utterance_duration_s: float = 15.0  # Hard ceiling for continuous utterance


@dataclass(frozen=True)
class STTConfig:
    """Configuration for Faster-Whisper Speech-to-Text inference."""

    model_size_or_path: str = "base.en"
    models_dir: str = ""  # If empty, candidate paths in scratch/stt_benchmark/models are searched
    device: str = "cuda"  # "cuda" or "cpu"
    device_index: int = 0
    compute_type: str = "float16"  # "float16" for CUDA, "int8" for CPU
    cpu_threads: int = 4
    language: str = "en"
    beam_size: int = 1
    temperature: float = 0.0
    fallback_to_cpu: bool = True
    local_files_only: bool = True
    initial_prompt: str = (
        "Hey Victor, snap Chrome left, snap right, focus Visual Studio Code, "
        "minimize, maximize, restore, close, list windows, what time is it, "
        "percent of, square root of."
    )


@dataclass(frozen=True)
class STTResult:
    """Structured immutable transcription output emitted by STT engine.

    Conforms to docs/architecture/VOICE_ENGINE_ARCHITECTURE.md (ADR-V02).
    """

    segment_id: str
    raw_text: str
    cleaned_text: str
    language: str
    language_probability: float
    inference_duration_ms: float
    device_used: str  # "cuda" or "cpu"
    compute_type_used: str  # "float16" or "int8"
    vram_used_mb: float = 0.0
    active_speech_duration: float = 0.0
    start_timestamp: float = 0.0
    end_timestamp: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.datetime.now().isoformat())


@dataclass(frozen=True)
class WakeWordConfig:
    """Configuration for offline openWakeWord ONNX wake-word detection."""

    enabled: bool = False
    model_path: str = ""
    melspec_model_path: str = ""
    embedding_model_path: str = ""
    threshold: float = 0.50
    consecutive_hits: int = 2
    cooldown_s: float = 1.50
    activation_timeout_s: float = 5.00
    warmup_frames: int = 5
    sample_rate: int = AudioContract.SAMPLE_RATE
    target_frame_samples: int = 1280


@dataclass(frozen=True)
class WakeWordEvent:
    """Event emitted when the wake word triggers pipeline activation."""

    score: float
    threshold: float
    timestamp_mono: float
    model_name: str = "hey_victor"


@dataclass(frozen=True)
class TTSConfig:
    """Configuration for local Text-to-Speech synthesis and half-duplex echo guard."""

    voice_name: str = ""
    rate: int = 1
    volume: int = 100
    speak_timeout_s: float = 30.0
    post_tts_cooldown_s: float = 0.25


class PipelineStatus(str, Enum):
    """Lifecycle states of the complete voice processing pipeline."""

    STOPPED = "STOPPED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    ERROR = "ERROR"


@dataclass
class PipelineTelemetry:
    """Real-time observability and throughput telemetry for the voice pipeline."""

    segments_received: int = 0
    segments_transcribed: int = 0
    stt_queue_overflow_drops: int = 0
    transcription_errors: int = 0
    total_stt_latency_ms: float = 0.0
    wake_frames_processed: int = 0
    wake_detections: int = 0
    segments_blocked_no_wake: int = 0
    wake_timeouts: int = 0
    frame_dispatcher_lag_warnings: int = 0
    frames_suppressed_tts: int = 0
    device_reconnect_attempts: int = 0
    device_reconnect_successes: int = 0
    start_time_mono: float = 0.0
    stop_time_mono: float = 0.0

    @property
    def average_stt_latency_ms(self) -> float:
        """Calculate average STT latency per segment in milliseconds."""
        if self.segments_transcribed == 0:
            return 0.0
        return self.total_stt_latency_ms / self.segments_transcribed

    @property
    def uptime_seconds(self) -> float:
        """Calculate pipeline uptime in seconds."""
        if self.start_time_mono == 0.0:
            return 0.0
        end = self.stop_time_mono if self.stop_time_mono > 0.0 else time.perf_counter()
        return max(0.0, end - self.start_time_mono)

    def to_dict(self) -> dict[str, Any]:
        """Convert pipeline telemetry to serializable dictionary."""
        return {
            "segments_received": self.segments_received,
            "segments_transcribed": self.segments_transcribed,
            "stt_queue_overflow_drops": self.stt_queue_overflow_drops,
            "transcription_errors": self.transcription_errors,
            "total_stt_latency_ms": round(self.total_stt_latency_ms, 2),
            "average_stt_latency_ms": round(self.average_stt_latency_ms, 2),
            "wake_frames_processed": self.wake_frames_processed,
            "wake_detections": self.wake_detections,
            "segments_blocked_no_wake": self.segments_blocked_no_wake,
            "wake_timeouts": self.wake_timeouts,
            "frame_dispatcher_lag_warnings": self.frame_dispatcher_lag_warnings,
            "frames_suppressed_tts": self.frames_suppressed_tts,
            "device_reconnect_attempts": self.device_reconnect_attempts,
            "device_reconnect_successes": self.device_reconnect_successes,
            "uptime_seconds": round(self.uptime_seconds, 2),
        }


@dataclass(frozen=True)
class VoicePipelineConfig:
    """Configuration for the end-to-end voice pipeline orchestrator."""

    capture: AudioCaptureConfig = field(default_factory=AudioCaptureConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    wake: WakeWordConfig = field(default_factory=WakeWordConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    stt_queue_size: int = 10  # Bounded capacity between segmenter and STT worker
    drop_oldest_on_overflow: bool = False  # False = drop newest, True = drop oldest
    drain_on_shutdown: bool = True  # Drain remaining queued segments upon stop
    shutdown_drain_timeout_s: float = 3.0  # Maximum seconds to wait during shutdown drain
    stt_worker_join_timeout_s: float = 2.0  # Maximum seconds to wait for worker thread join
    reconnect_backoff_s: float = 1.0  # Delay before restarting after audio device disconnect
    max_reconnect_attempts: int = 3  # Cap device reconnect attempts before entering ERROR state


