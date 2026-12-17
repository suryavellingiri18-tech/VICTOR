"""VICTOR — Audio Subsystem.

Phase 1.4A: Production Audio Capture & VAD Segmenter.
Phase 1.4B: Production Faster-Whisper Speech-to-Text (STT) Subsystem.
Phase 1.4C: Voice Pipeline Orchestration.
Provides real-time PortAudio capture, Silero VAD v5 ONNX speech segmentation,
pre-speech buffering, hangover padding, silence endpointing, Faster-Whisper STT,
and end-to-end asynchronous voice pipeline orchestration.
"""

from __future__ import annotations

from core.audio.capture import MicrophoneCapture
from core.audio.contracts import (
    AudioCaptureConfig,
    AudioContract,
    AudioSegment,
    CaptureTelemetry,
    PipelineStatus,
    PipelineTelemetry,
    STTConfig,
    STTResult,
    TTSConfig,
    VADConfig,
    VADState,
    VoicePipelineConfig,
    WakeWordConfig,
    WakeWordEvent,
)
from core.audio.pipeline import VoicePipeline
from core.audio.segmenter import AudioSegmenter
from core.audio.stt import BaseSTT, FasterWhisperSTT, MockSTT
from core.audio.hud_voice import HudVoiceSession, compute_rms_level
from core.audio.tts import BaseTTS, MockTTS, WindowsSapiTTS, create_tts_engine
from core.audio.tts_kokoro import KokoroOnnxTTS, infer_kokoro_lang, normalize_tts_phonetics, split_sentences
from core.audio.vad import BaseVAD, MockVAD, SileroVAD
from core.audio.wake import AudioFrameAssembler, BaseWakeWord, MockWakeWord, OnnxWakeWord

__all__ = [
    "AudioContract",
    "AudioSegment",
    "VADState",
    "CaptureTelemetry",
    "AudioCaptureConfig",
    "VADConfig",
    "STTConfig",
    "STTResult",
    "TTSConfig",
    "WakeWordConfig",
    "WakeWordEvent",
    "PipelineStatus",
    "PipelineTelemetry",
    "VoicePipelineConfig",
    "MicrophoneCapture",
    "BaseVAD",
    "SileroVAD",
    "MockVAD",
    "AudioFrameAssembler",
    "BaseWakeWord",
    "OnnxWakeWord",
    "MockWakeWord",
    "AudioSegmenter",
    "BaseSTT",
    "FasterWhisperSTT",
    "MockSTT",
    "BaseTTS",
    "WindowsSapiTTS",
    "KokoroOnnxTTS",
    "HudVoiceSession",
    "compute_rms_level",
    "create_tts_engine",
    "split_sentences",
    "infer_kokoro_lang",
    "normalize_tts_phonetics",
    "MockTTS",
    "VoicePipeline",
]
