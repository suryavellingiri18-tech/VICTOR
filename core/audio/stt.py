"""VICTOR — Speech-to-Text (STT) Subsystem.

Phase 1.4B: Production STT Integration.
Provides Faster-Whisper base.en transcription on CUDA FP16 with automatic
CPU INT8 fallback, strictly consuming immutable AudioSegment payloads.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import gc
import logging
import os
import re
import subprocess
import sys
import time
from typing import Any

from core.audio.contracts import AudioSegment, STTConfig, STTResult

logger = logging.getLogger("victor.audio.stt")


class BaseSTT(ABC):
    """Abstract interface for Speech-to-Text transcription engines."""

    @abstractmethod
    def transcribe(self, segment: AudioSegment) -> STTResult:
        """Transcribe an AudioSegment into a structured STTResult."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release underlying model resources."""
        raise NotImplementedError


class FasterWhisperSTT(BaseSTT):
    """Production Faster-Whisper STT engine using CTranslate2 CUDA with CPU fallback.

    Adheres strictly to the architectural contract in docs/architecture/VOICE_ENGINE_ARCHITECTURE.md.
    """

    DEFAULT_MODEL_CANDIDATE_DIRS = [
        os.path.join("models"),
        os.path.join("scratch", "stt_benchmark", "models"),
    ]

    def __init__(self, config: STTConfig | None = None) -> None:
        """Initialize Faster-Whisper STT engine.

        Args:
            config: Configuration specifying model name, models dir, device, and precision.
        """
        self.config = config or STTConfig()
        self.models_dir = self._resolve_models_dir(self.config.models_dir)
        self._active_device = self.config.device
        self._active_compute_type = self.config.compute_type
        self._model: Any = None
        self._register_cuda_dlls()
        self._load_model()

    def _register_cuda_dlls(self) -> None:
        """Register NVIDIA CUDA runtime DLL directories on Windows."""
        if sys.platform != "win32":
            return

        prefixes = [sys.prefix, sys.base_prefix]
        for pfx in prefixes:
            cublas_bin = os.path.join(pfx, "Lib", "site-packages", "nvidia", "cublas", "bin")
            if os.path.isdir(cublas_bin):
                if cublas_bin not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = cublas_bin + os.pathsep + os.environ.get("PATH", "")
                try:
                    os.add_dll_directory(cublas_bin)
                except Exception:
                    pass

            nvrtc_bin = os.path.join(pfx, "Lib", "site-packages", "nvidia", "cuda_nvrtc", "bin")
            if os.path.isdir(nvrtc_bin):
                if nvrtc_bin not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = nvrtc_bin + os.pathsep + os.environ.get("PATH", "")
                try:
                    os.add_dll_directory(nvrtc_bin)
                except Exception:
                    pass

    def _resolve_models_dir(self, models_dir: str) -> str:
        """Resolve valid local model directory containing the pre-downloaded model."""
        if models_dir:
            cand = os.path.abspath(models_dir)
            if not os.path.isdir(cand):
                raise FileNotFoundError(f"Configured Faster-Whisper models directory does not exist: {cand}")
            entries = os.listdir(cand)
            if not any("base.en" in e for e in entries):
                raise FileNotFoundError(f"Model 'base.en' not found in configured directory: {cand}")
            return cand

        cwd = os.getcwd()
        for rel in self.DEFAULT_MODEL_CANDIDATE_DIRS:
            cand = os.path.abspath(os.path.join(cwd, rel))
            if os.path.isdir(cand):
                entries = os.listdir(cand)
                if any("base.en" in e for e in entries):
                    return cand

        raise FileNotFoundError(
            f"Faster-Whisper models directory not found or does not contain base.en. "
            f"Checked candidates: {self.DEFAULT_MODEL_CANDIDATE_DIRS}. "
            "Model download is prohibited by phase gate rules."
        )

    def _load_model(self) -> None:
        """Load Faster-Whisper model on target device with fallback capability."""
        try:
            from faster_whisper import WhisperModel
        except ImportError as err:
            raise ImportError(
                "faster-whisper is not installed. Please use the approved benchmark environment."
            ) from err

        target_device = self.config.device
        target_compute = self.config.compute_type

        # Primary attempt: Configured device (typically CUDA FP16)
        try:
            logger.info(
                "Loading Faster-Whisper '%s' on %s (%s) from %s...",
                self.config.model_size_or_path,
                target_device,
                target_compute,
                self.models_dir,
            )
            self._model = WhisperModel(
                self.config.model_size_or_path,
                device=target_device,
                device_index=self.config.device_index,
                compute_type=target_compute,
                download_root=self.models_dir,
                local_files_only=self.config.local_files_only,
            )
            self._active_device = target_device
            self._active_compute_type = target_compute
            logger.info("Faster-Whisper model successfully loaded on %s (%s).", target_device, target_compute)
            return

        except Exception as exc:
            logger.warning(
                "Failed to initialize Faster-Whisper on %s (%s): %s",
                target_device,
                target_compute,
                exc,
            )
            if not self.config.fallback_to_cpu or target_device == "cpu":
                raise

        # Fallback attempt: CPU INT8
        logger.info("Engaging CPU INT8 fallback for Faster-Whisper...")
        try:
            self._model = WhisperModel(
                self.config.model_size_or_path,
                device="cpu",
                compute_type="int8",
                cpu_threads=self.config.cpu_threads,
                download_root=self.models_dir,
                local_files_only=self.config.local_files_only,
            )
            self._active_device = "cpu"
            self._active_compute_type = "int8"
            logger.info("Faster-Whisper CPU INT8 fallback successfully initialized.")
        except Exception as cpu_exc:
            logger.error("Failed to initialize Faster-Whisper on CPU fallback: %s", cpu_exc)
            raise RuntimeError(
                f"Both primary STT ({target_device}) and CPU fallback failed: {cpu_exc}"
            ) from cpu_exc

    def _get_gpu_vram_mb(self) -> float:
        """Safely query current GPU VRAM usage in MB."""
        if self._active_device != "cuda":
            return 0.0
        try:
            cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=0.5)
            return float(res.stdout.strip().split("\n")[0])
        except Exception:
            return 0.0

    def _convert_pcm_to_float32(self, segment: AudioSegment) -> Any:
        """Validate and convert AudioSegment PCM into normalized 1D float32 ndarray."""
        import numpy as np

        if not isinstance(segment, AudioSegment):
            raise TypeError(f"Expected AudioSegment, received: {type(segment)}")

        if segment.sample_rate != 16000:
            raise ValueError(
                f"AudioSegment {segment.segment_id} sample rate {segment.sample_rate} != 16000 Hz. "
                "Resampling is prohibited in this pipeline stage."
            )

        pcm = segment.audio_pcm
        if pcm is None:
            raise ValueError("AudioSegment contains null audio_pcm.")

        audio = np.asarray(pcm)
        if audio.size == 0:
            raise ValueError(f"AudioSegment {segment.segment_id} contains empty audio data.")

        # Enforce single-channel mono constraint (reject multi-channel shapes)
        if audio.ndim > 2 or (audio.ndim == 2 and audio.shape[1] > 1):
            raise ValueError(
                f"AudioSegment {segment.segment_id} has invalid multi-channel shape {audio.shape}. "
                "Expected single-channel mono audio."
            )

        # Flatten to 1D
        if audio.ndim > 1:
            audio = audio.flatten()

        # Convert to float32 normalized to [-1.0, 1.0]
        if audio.dtype == np.int16:
            audio_float = audio.astype(np.float32) / 32768.0
        elif audio.dtype in (np.float32, np.float64):
            audio_float = np.clip(audio.astype(np.float32), -1.0, 1.0)
        else:
            audio_float = audio.astype(np.float32) / 32768.0

        return audio_float

    def transcribe(self, segment: AudioSegment) -> STTResult:
        """Transcribe an AudioSegment into an immutable STTResult.

        Args:
            segment: Finalized AudioSegment from VAD segmenter.

        Returns:
            STTResult: Structured transcription result with timings and metadata.
        """
        if self._model is None:
            raise RuntimeError("Faster-Whisper STT model is closed or not initialized.")

        audio_float = self._convert_pcm_to_float32(segment)

        import numpy as np

        # Silence / near-zero energy check: Avoid silence hallucinations
        max_amplitude = float(np.max(np.abs(audio_float)))
        if max_amplitude < 1e-4:
            logger.info(
                "AudioSegment %s has near-zero amplitude (%.6f). Suppressing inference.",
                segment.segment_id,
                max_amplitude,
            )
            return STTResult(
                segment_id=segment.segment_id,
                raw_text="",
                cleaned_text="",
                language=self.config.language,
                language_probability=1.0,
                inference_duration_ms=0.0,
                device_used=self._active_device,
                compute_type_used=self._active_compute_type,
                vram_used_mb=self._get_gpu_vram_mb(),
                active_speech_duration=segment.active_speech_duration,
                start_timestamp=segment.start_timestamp,
                end_timestamp=segment.end_timestamp,
            )

        t0 = time.perf_counter()
        try:
            segments, info = self._model.transcribe(
                audio_float,
                language=self.config.language,
                beam_size=self.config.beam_size,
                temperature=self.config.temperature,
                initial_prompt=self.config.initial_prompt or None,
            )
            raw_text = " ".join([s.text.strip() for s in segments]).strip()
            inference_ms = (time.perf_counter() - t0) * 1000.0

        except Exception as exc:
            # Runtime inference failure (e.g. CUDA OOM during execution)
            logger.warning("STT inference error on %s: %s", self._active_device, exc)
            if self.config.fallback_to_cpu and self._active_device != "cpu":
                logger.info("Executing runtime CPU fallback retry...")
                self._active_device = "cpu"
                self._active_compute_type = "int8"
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.config.model_size_or_path,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=self.config.cpu_threads,
                    download_root=self.models_dir,
                    local_files_only=self.config.local_files_only,
                )
                t0_retry = time.perf_counter()
                segments, info = self._model.transcribe(
                    audio_float,
                    language=self.config.language,
                    beam_size=self.config.beam_size,
                    temperature=self.config.temperature,
                    initial_prompt=self.config.initial_prompt or None,
                )
                raw_text = " ".join([s.text.strip() for s in segments]).strip()
                inference_ms = (time.perf_counter() - t0_retry) * 1000.0
            else:
                raise

        # Basic lexical normalization (collapse whitespace, strip leading/trailing)
        cleaned_text = re.sub(r"\s+", " ", raw_text).strip()

        result = STTResult(
            segment_id=segment.segment_id,
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            language=getattr(info, "language", self.config.language),
            language_probability=round(float(getattr(info, "language_probability", 1.0)), 4),
            inference_duration_ms=round(inference_ms, 2),
            device_used=self._active_device,
            compute_type_used=self._active_compute_type,
            vram_used_mb=self._get_gpu_vram_mb(),
            active_speech_duration=segment.active_speech_duration,
            start_timestamp=segment.start_timestamp,
            end_timestamp=segment.end_timestamp,
        )

        logger.info(
            "STT Transcribed [%s]: '%s' in %.2f ms (%s %s)",
            result.segment_id,
            result.raw_text,
            result.inference_duration_ms,
            result.device_used,
            result.compute_type_used,
        )
        return result

    def close(self) -> None:
        """Release Faster-Whisper model and run garbage collection."""
        self._model = None
        gc.collect()
        logger.info("Faster-Whisper STT model unloaded and resources released.")


class MockSTT(BaseSTT):
    """Deterministic mock STT engine for unit testing without Faster-Whisper dependencies."""

    def __init__(self, response_text: str = "mock transcription") -> None:
        self.response_text = response_text
        self.transcribe_count = 0
        self.is_closed = False

    def transcribe(self, segment: AudioSegment) -> STTResult:
        if self.is_closed:
            raise RuntimeError("MockSTT is closed.")

        if not isinstance(segment, AudioSegment):
            raise TypeError("Expected AudioSegment instance.")

        if segment.audio_pcm is None or len(segment.audio_pcm) == 0:
            raise ValueError("Empty or invalid audio_pcm.")

        self.transcribe_count += 1
        return STTResult(
            segment_id=segment.segment_id,
            raw_text=self.response_text,
            cleaned_text=self.response_text.strip(),
            language="en",
            language_probability=1.0,
            inference_duration_ms=1.5,
            device_used="mock",
            compute_type_used="mock",
            vram_used_mb=0.0,
            active_speech_duration=segment.active_speech_duration,
            start_timestamp=segment.start_timestamp,
            end_timestamp=segment.end_timestamp,
        )

    def close(self) -> None:
        self.is_closed = True
