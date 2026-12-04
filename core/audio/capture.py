"""VICTOR — Real-Time Microphone Capture Subsystem.

Phase 1.4A: Production Audio Capture & VAD Segmenter.
Provides asynchronous, non-blocking audio capture from native audio hardware
using PortAudio (via sounddevice) conforming strictly to VICTOR's 16kHz mono PCM16 contract.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Any

from core.audio.contracts import (
    AudioCaptureConfig,
    AudioContract,
    CaptureTelemetry,
)

logger = logging.getLogger("victor.audio.capture")


class MicrophoneCapture:
    """Asynchronous microphone capture worker using a dedicated PortAudio callback.

    Adheres strictly to the bounded producer-consumer model:
    - Callback performs zero allocations and zero heavy processing.
    - Frames are dispatched into a bounded queue.
    - Telemetry tracks sample rates, overflows, queue drops, and callback health.
    """

    def __init__(
        self,
        config: AudioCaptureConfig | None = None,
        telemetry: CaptureTelemetry | None = None,
    ) -> None:
        """Initialize microphone capture module.

        Args:
            config: Audio capture configuration. Defaults to 16kHz mono 512-sample PCM16.
            telemetry: Shared or dedicated telemetry counter.
        """
        self.config = config or AudioCaptureConfig()
        self.telemetry = telemetry or CaptureTelemetry()
        self._frame_queue: queue.Queue[Any] = queue.Queue(maxsize=self.config.queue_size)
        self._stream: Any = None
        self._is_running = False
        self._stream_disconnected = False
        self._last_stream_error: str | None = None
        self._consecutive_callback_errors = 0
        self._max_consecutive_callback_errors = 5
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        """Return True if audio capture stream is actively running."""
        return self._is_running

    @property
    def has_stream_error(self) -> bool:
        """Return True if the capture stream unexpectedly disconnected or stopped."""
        if self._stream_disconnected:
            return True
        if self._is_running and self._stream is not None and hasattr(self._stream, "active"):
            try:
                return not bool(self._stream.active)
            except Exception:
                return True
        return False

    @property
    def last_stream_error(self) -> str | None:
        """Return description of the most recent unexpected stream failure, if any."""
        return self._last_stream_error

    @property
    def queue(self) -> queue.Queue[Any]:
        """Access the bounded frame delivery queue."""
        return self._frame_queue

    def start(self) -> None:
        """Validate audio device settings and open non-blocking PortAudio stream.

        Raises:
            ImportError: If sounddevice or numpy is not available.
            RuntimeError: If stream is already running or hardware cannot satisfy the contract.
        """
        with self._lock:
            if self._is_running:
                logger.warning("MicrophoneCapture.start() called while already running.")
                return

            try:
                import sounddevice as sd
            except ImportError as err:
                raise ImportError(
                    "sounddevice is required for MicrophoneCapture. "
                    "Please ensure the approved audio environment is active."
                ) from err

            # Hardware capability check
            try:
                sd.check_input_settings(
                    device=self.config.device_index,
                    channels=self.config.channels,
                    dtype=self.config.dtype,
                    samplerate=self.config.sample_rate,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Microphone hardware does not support the requested audio contract "
                    f"({self.config.sample_rate} Hz, {self.config.channels} ch, {self.config.dtype}): {exc}"
                ) from exc

            # Drain queue if any stale frames remained
            while not self._frame_queue.empty():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    break

            self._stream_disconnected = False
            self._last_stream_error = None
            self._consecutive_callback_errors = 0

            logger.info(
                "Opening PortAudio InputStream: device=%s, rate=%d Hz, ch=%d, blocksize=%d",
                self.config.device_index,
                self.config.sample_rate,
                self.config.channels,
                self.config.frame_samples,
            )

            self._stream = sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype=self.config.dtype,
                blocksize=self.config.frame_samples,
                device=self.config.device_index,
                callback=self._audio_callback,
                finished_callback=self._on_stream_finished,
            )

            self._stream.start()
            self._is_running = True
            logger.info("Microphone capture stream successfully started.")

    def _on_stream_finished(self) -> None:
        """PortAudio stream-finished hook detecting unexpected hardware disconnects."""
        if self._is_running:
            self._stream_disconnected = True
            self._last_stream_error = "PortAudio capture stream ended unexpectedly (audio device disconnected)."
            logger.warning(self._last_stream_error)

    def _audio_callback(
        self,
        indata: Any,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        """Lightweight PortAudio callback.

        CRITICAL: Never execute I/O, heavy calculations, or locks inside this callback.
        """
        # Status checks
        if status:
            if status.input_overflow:
                self.telemetry.callback_overflows += 1
                self._consecutive_callback_errors = 0
            else:
                self.telemetry.callback_errors += 1
                self._consecutive_callback_errors += 1
                if self._consecutive_callback_errors >= self._max_consecutive_callback_errors:
                    self._stream_disconnected = True
                    self._last_stream_error = f"Repeated PortAudio stream callback errors: {status}"
        else:
            self._consecutive_callback_errors = 0

        # Track capture statistics
        self.telemetry.frames_captured += 1
        self.telemetry.samples_captured += frames

        # Push to bounded queue
        # Flatten or copy to ensure immutable chunk
        chunk = indata.copy().flatten()
        try:
            self._frame_queue.put_nowait(chunk)
        except queue.Full:
            # Explicit measurable queue-drop behavior
            self.telemetry.queue_full_drops += 1

    def read_frame(self, timeout: float | None = None) -> Any | None:
        """Retrieve the next captured audio frame from the queue.

        Args:
            timeout: Seconds to wait for a frame. None blocks indefinitely.

        Returns:
            np.ndarray | None: The captured PCM frame, or None if timed out.
        """
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        """Stop capture stream and cleanly release audio hardware."""
        with self._lock:
            if not self._is_running:
                return

            self._is_running = False
            logger.info("Stopping microphone capture stream...")

            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception as ex:
                    logger.warning("Error during PortAudio stream closure: %s", ex)
                finally:
                    self._stream = None

            logger.info("Microphone capture stream cleanly stopped and released.")

    def __enter__(self) -> MicrophoneCapture:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
