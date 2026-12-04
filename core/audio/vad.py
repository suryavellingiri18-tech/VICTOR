"""VICTOR — Voice Activity Detection (VAD) Engine.

Phase 1.4A: Production Audio Capture & VAD Segmenter.
Wraps the experimentally verified Silero VAD v5 ONNX model running on CPU.
Maintains recurrent state and context window across audio chunks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
import os
from typing import Any

logger = logging.getLogger("victor.audio.vad")


class BaseVAD(ABC):
    """Abstract interface for Voice Activity Detection engines."""

    @abstractmethod
    def process_frame(self, frame_pcm: Any) -> float:
        """Process an audio frame and return speech probability in range [0.0, 1.0]."""
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Reset internal recurrent states between utterances."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release underlying model resources."""
        raise NotImplementedError


class SileroVAD(BaseVAD):
    """Production Silero VAD v5 engine running via ONNX Runtime on CPU."""

    DEFAULT_CANDIDATE_PATHS = [
        os.path.join("models", "silero_vad.onnx"),
        os.path.join("scratch", "audio_benchmark", "silero_vad.onnx"),
        "silero_vad.onnx",
    ]

    def __init__(
        self,
        model_path: str = "",
        sample_rate: int = 16000,
    ) -> None:
        """Initialize Silero VAD ONNX engine.

        Args:
            model_path: Path to silero_vad.onnx model file. If empty, candidate paths are checked.
            sample_rate: Audio sampling rate (must be 8000 or 16000 for Silero VAD).
        """
        self.sample_rate = sample_rate
        self.model_path = self._resolve_model_path(model_path)
        self._session: Any = None
        self._state: Any = None
        self._context: Any = None
        self._sr_tensor: Any = None
        self._load_model()

    def _resolve_model_path(self, model_path: str) -> str:
        """Resolve valid model path from arguments or default locations."""
        if model_path and os.path.isfile(model_path):
            return os.path.abspath(model_path)

        cwd = os.getcwd()
        for rel_path in self.DEFAULT_CANDIDATE_PATHS:
            full_path = os.path.abspath(os.path.join(cwd, rel_path))
            if os.path.isfile(full_path):
                return full_path

        raise FileNotFoundError(
            f"Silero VAD ONNX model not found. Specified path: '{model_path}'. "
            f"Checked default candidates: {self.DEFAULT_CANDIDATE_PATHS}"
        )

    def _load_model(self) -> None:
        """Load ONNX Runtime inference session with CPU Execution Provider."""
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as err:
            raise ImportError(
                "Required dependencies for SileroVAD are missing (numpy or onnxruntime). "
                "Ensure the approved audio environment is active."
            ) from err

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3  # Errors only

        logger.info("Initializing Silero VAD v5 ONNX session from: %s", self.model_path)
        self._session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        self._sr_tensor = np.array(self.sample_rate, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        """Reset the recurrent state vector and context buffer for a new utterance."""
        import numpy as np

        # Silero VAD v5 recurrent state has shape (2, batch_size=1, 128)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        # Context window has shape (1, 64)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def process_frame(self, frame_pcm: Any) -> float:
        """Evaluate a 512-sample PCM chunk and return speech probability.

        Args:
            frame_pcm: 1D array of 512 samples. Can be int16 or float32.

        Returns:
            float: Speech probability between 0.0 and 1.0.
        """
        if self._session is None:
            raise RuntimeError("Silero VAD session is closed or not initialized.")

        try:
            import numpy as np

            # Normalize to 1D array
            audio = np.asarray(frame_pcm)
            if audio.ndim > 1:
                audio = audio.flatten()

            if len(audio) != 512:
                logger.warning(
                    "Unexpected frame length for Silero VAD: %d samples (expected 512).",
                    len(audio),
                )
                if len(audio) < 512:
                    audio = np.pad(audio, (0, 512 - len(audio)))
                else:
                    audio = audio[:512]

            # Scale to [-1.0, 1.0] float32
            if audio.dtype == np.int16:
                audio_float = audio.astype(np.float32) / 32768.0
            elif audio.dtype in (np.float32, np.float64):
                audio_float = audio.astype(np.float32)
            else:
                audio_float = audio.astype(np.float32) / 32768.0

            chunk_2d = audio_float.reshape(1, -1)
            # Concatenate 64-sample context with 512-sample chunk -> shape (1, 576)
            x = np.concatenate([self._context, chunk_2d], axis=1)
            self._context = x[:, -64:]

            inputs = {
                "input": x,
                "state": self._state,
                "sr": self._sr_tensor,
            }

            outs = self._session.run(None, inputs)
            prob = float(outs[0][0][0])
            self._state = outs[1]
            return prob

        except Exception as ex:
            logger.error("Silero VAD inference error: %s", ex, exc_info=False)
            return 0.0

    def close(self) -> None:
        """Release session references."""
        self._session = None
        self._state = None
        self._context = None
        logger.info("Silero VAD session closed.")


class MockVAD(BaseVAD):
    """Deterministic mock VAD engine for unit testing without ONNX runtime."""

    def __init__(self, probabilities: list[float] | None = None) -> None:
        self.probabilities = probabilities or []
        self._index = 0
        self.reset_count = 0

    def process_frame(self, frame_pcm: Any) -> float:
        if not self.probabilities:
            return 0.0
        prob = self.probabilities[min(self._index, len(self.probabilities) - 1)]
        self._index += 1
        return prob

    def reset(self) -> None:
        self.reset_count += 1

    def close(self) -> None:
        pass
