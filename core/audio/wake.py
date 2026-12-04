"""VICTOR — Offline Wake-Word Detection Subsystem.

Provides CPU ONNX Runtime wake-word detection matching openWakeWord's
exact acoustic preprocessing pipeline:
512-sample (32 ms) 16 kHz mono int16 chunks -> 1280-sample (80 ms) blocks
-> melspectrogram.onnx (int16 cast directly to float32, spec / 10 + 2)
-> trailing 76-frame mel windows [1, 76, 32, 1] -> embedding_model.onnx (96-dim)
-> rolling 16-frame embedding buffer [1, 16, 96] -> hey_victor.onnx -> score.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import collections
import logging
import os
from typing import Any, Sequence

import numpy as np

from core.audio.contracts import WakeWordConfig

logger = logging.getLogger("victor.audio.wake")


class AudioFrameAssembler:
    """Zero-loss frame accumulator converting M-sample chunks into N-sample blocks."""

    def __init__(self, target_frame_size: int = 1280, sample_rate: int = 16000) -> None:
        if target_frame_size <= 0:
            raise ValueError(f"target_frame_size must be positive, got {target_frame_size}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")

        self.target_frame_size = target_frame_size
        self.sample_rate = sample_rate
        self._buffer: np.ndarray = np.empty(0, dtype=np.int16)
        self.total_input_samples = 0
        self.total_output_samples = 0
        self.total_blocks_produced = 0

    def process_chunk(self, chunk: np.ndarray) -> list[np.ndarray]:
        """Ingest a 1D PCM16 chunk and return zero or more contiguous target_frame_size blocks."""
        if not isinstance(chunk, np.ndarray):
            raise TypeError(f"chunk must be np.ndarray, got {type(chunk)}")
        if chunk.ndim != 1:
            raise ValueError(f"chunk must be 1D, got ndim={chunk.ndim}")

        if chunk.dtype != np.int16:
            if np.issubdtype(chunk.dtype, np.floating):
                chunk = np.clip(chunk * 32767.0, -32768.0, 32767.0).astype(np.int16)
            else:
                chunk = chunk.astype(np.int16)

        if len(chunk) == 0:
            return []

        self.total_input_samples += len(chunk)
        if len(self._buffer) == 0:
            self._buffer = chunk.copy()
        else:
            self._buffer = np.concatenate((self._buffer, chunk))

        blocks: list[np.ndarray] = []
        target = self.target_frame_size
        while len(self._buffer) >= target:
            blocks.append(self._buffer[:target].copy())
            self._buffer = self._buffer[target:]
            self.total_output_samples += target
            self.total_blocks_produced += 1

        return blocks

    @property
    def remainder_samples(self) -> int:
        """Number of unyielded samples currently buffered."""
        return len(self._buffer)

    def reset(self) -> None:
        """Clear buffered remainder and telemetry counters."""
        self._buffer = np.empty(0, dtype=np.int16)
        self.total_input_samples = 0
        self.total_output_samples = 0
        self.total_blocks_produced = 0


class BaseWakeWord(ABC):
    """Abstract interface for wake-word detection engines."""

    @abstractmethod
    def process_chunk(self, chunk_pcm16: np.ndarray) -> float:
        """Process an incoming PCM16 chunk and return max wake score in [0.0, 1.0]."""
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Reset rolling audio, mel, embedding, and warmup state."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release underlying inference resources."""
        raise NotImplementedError


class OnnxWakeWord(BaseWakeWord):
    """Offline openWakeWord-compatible ONNX Runtime CPU wake-word detector."""

    DEFAULT_MODEL_CANDIDATES = [
        os.path.join("models", "hey_victor.onnx"),
        "hey_victor.onnx",
    ]
    DEFAULT_MELSPEC_CANDIDATES = [
        os.path.join("models", "melspectrogram.onnx"),
        os.path.join("scratch", "wake_prototype", "models", "melspectrogram.onnx"),
    ]
    DEFAULT_EMBEDDING_CANDIDATES = [
        os.path.join("models", "embedding_model.onnx"),
        os.path.join("scratch", "wake_prototype", "models", "embedding_model.onnx"),
    ]

    MELSPEC_CONTEXT_SAMPLES = 480  # 3 * 160 samples lookback for STFT alignment
    MELSPEC_WINDOW_FRAMES = 76
    MELSPEC_BINS = 32
    MELSPEC_MAX_LEN = 10 * 97
    EMBEDDING_DIM = 96
    CLASSIFIER_FRAMES = 16
    FEATURE_BUFFER_MAX_LEN = 120

    def __init__(self, config: WakeWordConfig | None = None) -> None:
        self.config = config or WakeWordConfig()
        self.model_path = self._resolve_asset(
            self.config.model_path, self.DEFAULT_MODEL_CANDIDATES, "wake classifier"
        )
        self.melspec_path = self._resolve_asset(
            self.config.melspec_model_path, self.DEFAULT_MELSPEC_CANDIDATES, "melspectrogram"
        )
        self.embedding_path = self._resolve_asset(
            self.config.embedding_model_path, self.DEFAULT_EMBEDDING_CANDIDATES, "embedding_model"
        )

        self.assembler = AudioFrameAssembler(
            target_frame_size=self.config.target_frame_samples,
            sample_rate=self.config.sample_rate,
        )

        self._melspec_session: Any = None
        self._embedding_session: Any = None
        self._classifier_session: Any = None
        self._melspec_input_name: str = "input"
        self._embedding_input_name: str = "input_1"
        self._classifier_input_name: str = "onnx::Flatten_0"

        self._load_sessions()

        self._raw_data_buffer: collections.deque[int] = collections.deque(
            maxlen=self.config.sample_rate * 10
        )
        self._melspectrogram_buffer: np.ndarray = np.ones(
            (self.MELSPEC_WINDOW_FRAMES, self.MELSPEC_BINS), dtype=np.float32
        )
        self._feature_buffer: np.ndarray = np.empty((0, self.EMBEDDING_DIM), dtype=np.float32)
        self._blocks_scored: int = 0
        self._consecutive_hits: int = 0
        self._last_score: float = 0.0
        self._baseline_features: np.ndarray = self._build_baseline_features()
        self.reset()

    def _resolve_asset(self, explicit_path: str, candidates: list[str], label: str) -> str:
        if explicit_path:
            abs_path = os.path.abspath(explicit_path)
            if os.path.isfile(abs_path):
                return abs_path
            raise FileNotFoundError(f"Configured {label} ONNX model not found: {abs_path}")

        cwd = os.getcwd()
        for rel in candidates:
            cand = os.path.abspath(os.path.join(cwd, rel))
            if os.path.isfile(cand):
                return cand

        raise FileNotFoundError(
            f"Could not locate {label} ONNX model. Checked: {candidates}"
        )

    def _load_sessions(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError as err:
            raise ImportError(
                "onnxruntime is required for OnnxWakeWord. "
                "Ensure an environment with onnxruntime and numpy is active."
            ) from err

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3

        self._melspec_session = ort.InferenceSession(
            self.melspec_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._embedding_session = ort.InferenceSession(
            self.embedding_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._classifier_session = ort.InferenceSession(
            self.model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )

        self._melspec_input_name = self._melspec_session.get_inputs()[0].name
        self._embedding_input_name = self._embedding_session.get_inputs()[0].name
        clf_input = self._classifier_session.get_inputs()[0]
        self._classifier_input_name = clf_input.name

        expected_shape = [1, self.CLASSIFIER_FRAMES, self.EMBEDDING_DIM]
        if list(clf_input.shape) != expected_shape:
            raise ValueError(
                f"Wake classifier input shape mismatch: expected {expected_shape}, got {clf_input.shape}"
            )

        logger.info(
            "Loaded OnnxWakeWord models on CPU: classifier=%s, input=%s %s",
            self.model_path,
            self._classifier_input_name,
            clf_input.shape,
        )

    def _compute_melspectrogram(self, pcm16: np.ndarray) -> np.ndarray:
        """Compute melspectrogram from int16 audio cast directly to float32."""
        if pcm16.dtype != np.int16:
            raise ValueError(f"Expected int16 PCM audio for melspectrogram, got {pcm16.dtype}")
        x = pcm16[None, :].astype(np.float32)
        outputs = self._melspec_session.run(None, {self._melspec_input_name: x})
        spec = np.squeeze(outputs[0]).astype(np.float32)
        return spec / 10.0 + 2.0

    def _compute_embedding(self, mel_window: np.ndarray) -> np.ndarray:
        """Compute 96-dim speech embedding from a [76, 32] mel window."""
        if mel_window.shape != (self.MELSPEC_WINDOW_FRAMES, self.MELSPEC_BINS):
            raise ValueError(
                f"Expected mel window ({self.MELSPEC_WINDOW_FRAMES}, {self.MELSPEC_BINS}), "
                f"got {mel_window.shape}"
            )
        batch = mel_window.astype(np.float32)[None, :, :, None]
        emb = self._embedding_session.run(None, {self._embedding_input_name: batch})[0]
        return np.squeeze(emb).astype(np.float32)

    def _build_baseline_features(self) -> np.ndarray:
        """Build deterministic 4s low-level noise embeddings matching openWakeWord init."""
        rng = np.random.default_rng(0)
        noise = rng.integers(-1000, 1000, size=self.config.sample_rate * 4, dtype=np.int16)
        spec = self._compute_melspectrogram(noise)
        windows = [
            spec[i : i + self.MELSPEC_WINDOW_FRAMES]
            for i in range(0, spec.shape[0], 8)
            if spec[i : i + self.MELSPEC_WINDOW_FRAMES].shape[0] == self.MELSPEC_WINDOW_FRAMES
        ]
        batch = np.expand_dims(np.asarray(windows, dtype=np.float32), axis=-1)
        emb = self._embedding_session.run(None, {self._embedding_input_name: batch})[0]
        return np.squeeze(emb).astype(np.float32)

    def _score_block(self, block_int16: np.ndarray) -> float:
        """Process one 1280-sample int16 block and return classifier score."""
        self._raw_data_buffer.extend(block_int16.tolist())
        n_samples = len(block_int16)
        ctx = np.asarray(
            list(self._raw_data_buffer)[-n_samples - self.MELSPEC_CONTEXT_SAMPLES :],
            dtype=np.int16,
        )
        spec = self._compute_melspectrogram(ctx)
        self._melspectrogram_buffer = np.vstack((self._melspectrogram_buffer, spec)).astype(
            np.float32
        )
        if self._melspectrogram_buffer.shape[0] > self.MELSPEC_MAX_LEN:
            self._melspectrogram_buffer = self._melspectrogram_buffer[-self.MELSPEC_MAX_LEN :, :]

        mel_window = self._melspectrogram_buffer[-self.MELSPEC_WINDOW_FRAMES :]
        if mel_window.shape[0] == self.MELSPEC_WINDOW_FRAMES:
            emb = self._compute_embedding(mel_window)
            self._feature_buffer = np.vstack((self._feature_buffer, emb[None, :])).astype(
                np.float32
            )
            if self._feature_buffer.shape[0] > self.FEATURE_BUFFER_MAX_LEN:
                self._feature_buffer = self._feature_buffer[-self.FEATURE_BUFFER_MAX_LEN :, :]

        self._blocks_scored += 1
        if self._feature_buffer.shape[0] < self.CLASSIFIER_FRAMES:
            return 0.0

        features = self._feature_buffer[-self.CLASSIFIER_FRAMES :][None, :, :].astype(np.float32)
        raw_out = self._classifier_session.run(None, {self._classifier_input_name: features})[0]
        score = float(np.asarray(raw_out).reshape(-1)[0])

        if self._blocks_scored <= self.config.warmup_frames:
            self._consecutive_hits = 0
            return 0.0

        if score >= self.config.threshold:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0

        required_hits = max(1, int(self.config.consecutive_hits))
        if self._consecutive_hits < required_hits:
            return 0.0
        return score

    def process_chunk(self, chunk_pcm16: np.ndarray) -> float:
        """Ingest a 512-sample (or arbitrary 1D) PCM16 chunk and return max wake score."""
        if self._classifier_session is None:
            raise RuntimeError("OnnxWakeWord has been closed.")

        blocks = self.assembler.process_chunk(chunk_pcm16)
        if not blocks:
            return 0.0

        max_score = 0.0
        for block in blocks:
            score = self._score_block(block)
            if score > max_score:
                max_score = score

        self._last_score = max_score
        return max_score

    def reset(self) -> None:
        """Reset frame assembler, rolling audio/mel/embedding buffers, and warmup state."""
        self.assembler.reset()
        self._raw_data_buffer.clear()
        self._melspectrogram_buffer = np.ones(
            (self.MELSPEC_WINDOW_FRAMES, self.MELSPEC_BINS), dtype=np.float32
        )
        self._feature_buffer = self._baseline_features.copy()
        self._blocks_scored = 0
        self._consecutive_hits = 0
        self._last_score = 0.0

    def close(self) -> None:
        """Release ONNX Runtime sessions."""
        self._melspec_session = None
        self._embedding_session = None
        self._classifier_session = None


class MockWakeWord(BaseWakeWord):
    """Deterministic mock wake-word detector for offline unit and pipeline tests."""

    def __init__(self, scores: Sequence[float] | None = None, default_score: float = 0.0) -> None:
        self._scores = list(scores) if scores is not None else []
        self._default_score = float(default_score)
        self._index = 0
        self.chunks_processed = 0
        self.reset_count = 0
        self.closed = False

    def process_chunk(self, chunk_pcm16: np.ndarray) -> float:
        if self.closed:
            raise RuntimeError("MockWakeWord has been closed.")
        self.chunks_processed += 1
        if self._index < len(self._scores):
            val = float(self._scores[self._index])
            self._index += 1
            return val
        return self._default_score

    def reset(self) -> None:
        self._index = 0
        self.reset_count += 1

    def close(self) -> None:
        self.closed = True
