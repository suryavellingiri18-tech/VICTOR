"""VICTOR — Real-Time VAD Speech Segmenter.

Phase 1.4A: Production Audio Capture & VAD Segmenter.
Asynchronously processes audio frames from microphone capture, detects speech onset
with pre-speech circular buffering, applies hangover padding, enforces silence endpointing,
and produces immutable AudioSegment payloads for speech-to-text inference.
"""

from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from typing import Any, Callable
import uuid

import numpy as np

from core.audio.capture import MicrophoneCapture
from core.audio.contracts import (
    AudioContract,
    AudioSegment,
    CaptureTelemetry,
    VADConfig,
    VADState,
)
from core.audio.vad import BaseVAD, SileroVAD

logger = logging.getLogger("victor.audio.segmenter")


class AudioSegmenter:
    """Asynchronous speech segmentation engine.

    Connects audio capture streams with Silero VAD v5 inference to isolate
    discrete, acoustic-padded speech utterances while filtering transient clicks.
    """

    def __init__(
        self,
        capture: MicrophoneCapture | None = None,
        vad: BaseVAD | None = None,
        config: VADConfig | None = None,
        telemetry: CaptureTelemetry | None = None,
        on_segment_callback: Callable[[AudioSegment], None] | None = None,
        should_suppress_frame: Callable[[], bool] | None = None,
        on_frame_suppressed: Callable[[], None] | None = None,
    ) -> None:
        """Initialize AudioSegmenter.

        Args:
            capture: MicrophoneCapture instance. If None, caller can feed frames manually.
            vad: VAD engine instance. If None, defaults to SileroVAD.
            config: Endpointing parameters. If None, defaults to validated baseline.
            telemetry: Telemetry counters. If None, uses capture telemetry or creates fresh.
            on_segment_callback: Optional direct callback dispatched when an AudioSegment is emitted.
        """
        self.config = config or VADConfig()
        self.vad = vad or SileroVAD(
            model_path=self.config.model_path,
            sample_rate=self.config.sample_rate,
        )
        self.capture = capture
        self.telemetry = telemetry or (capture.telemetry if capture else CaptureTelemetry())
        self.on_segment_callback = on_segment_callback
        self.should_suppress_frame = should_suppress_frame
        self.on_frame_suppressed = on_frame_suppressed

        self.output_queue: queue.Queue[AudioSegment] = queue.Queue()
        self._pre_buffer: collections.deque[np.ndarray] = collections.deque(
            maxlen=self.config.pre_speech_frames
        )
        self._accumulated_frames: list[np.ndarray] = []
        self._state = VADState.SILENCE_TRACKING

        # Counters & metrics for current utterance
        self._onset_counter = 0
        self._silence_counter = 0
        self._active_speech_frames = 0
        self._confidence_sum = 0.0
        self._confidence_count = 0
        self._segment_start_mono = 0.0

        # Concurrency management
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self.on_stream_error: Callable[[Exception], None] | None = None

    @property
    def state(self) -> VADState:
        """Current state of the VAD endpointing state machine."""
        return self._state

    @property
    def is_running(self) -> bool:
        """Return True if background segmentation worker is active."""
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def start(self) -> None:
        """Start audio capture and the asynchronous segmentation worker thread."""
        with self._lock:
            if self.is_running:
                logger.warning("AudioSegmenter.start() called while already running.")
                return

            self._stop_event.clear()
            self._reset_state_machine()

            if self.capture is not None and not self.capture.is_running:
                self.capture.start()

            self._worker_thread = threading.Thread(
                target=self._run_loop,
                name="VictorAudioSegmenterWorker",
                daemon=True,
            )
            self._worker_thread.start()
            logger.info("AudioSegmenter worker thread started.")

    def _reset_state_machine(self) -> None:
        """Reset internal buffers and VAD recurrent state."""
        self._state = VADState.SILENCE_TRACKING
        self._pre_buffer.clear()
        self._accumulated_frames.clear()
        self._onset_counter = 0
        self._silence_counter = 0
        self._active_speech_frames = 0
        self._confidence_sum = 0.0
        self._confidence_count = 0
        self._segment_start_mono = 0.0
        self.vad.reset()

    def _run_loop(self) -> None:
        """Worker thread loop consuming frames from capture queue."""
        if self.capture is None:
            logger.error("No capture stream configured for AudioSegmenter worker loop.")
            return

        frame_queue = self.capture.queue

        while not self._stop_event.is_set():
            if getattr(self.capture, "has_stream_error", False):
                msg = getattr(self.capture, "last_stream_error", None) or "Audio capture stream disconnected."
                err = RuntimeError(msg)
                logger.warning("AudioSegmenter detected stream error: %s", msg)
                if self.on_stream_error is not None:
                    self.on_stream_error(err)
                break

            try:
                frame = frame_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            if self.should_suppress_frame is not None and self.should_suppress_frame():
                if self.on_frame_suppressed is not None:
                    self.on_frame_suppressed()
                continue

            self.process_frame(frame)

        logger.info("AudioSegmenter worker loop terminated.")

    def process_frame(self, frame: np.ndarray) -> AudioSegment | None:
        """Process a single 512-sample PCM frame through the state machine.

        Args:
            frame: 1D array of 512 signed PCM16 samples.

        Returns:
            AudioSegment | None: Emitted segment if an utterance endpoint was reached, else None.
        """
        # 1. Run VAD inference and benchmark execution time
        t0 = time.perf_counter()
        prob = self.vad.process_frame(frame)
        t_vad_ms = (time.perf_counter() - t0) * 1000.0

        self.telemetry.vad_inference_count += 1
        self.telemetry.vad_total_time_ms += t_vad_ms

        emitted_segment: AudioSegment | None = None

        # 2. State Machine transitions
        if self._state == VADState.SILENCE_TRACKING:
            # Maintain pre-speech circular ring buffer (e.g. 10 frames = 320ms)
            self._pre_buffer.append(frame.copy())

            if prob >= self.config.onset_threshold:
                self._onset_counter += 1
                if self._onset_counter >= self.config.onset_confirmation_frames:
                    # Speech onset confirmed (e.g. 3 consecutive frames >= 0.50)
                    self._state = VADState.IN_SPEECH
                    logger.debug(
                        "VAD: Speech onset confirmed (%d frames >= %.2f). State -> IN_SPEECH",
                        self._onset_counter,
                        self.config.onset_threshold,
                    )
                    # Prepend pre-speech ring buffer
                    self._accumulated_frames.extend(list(self._pre_buffer))
                    self._pre_buffer.clear()
                    self._onset_counter = 0
                    self._silence_counter = 0

                    # Timestamp accounting
                    pre_buffer_sec = len(self._accumulated_frames) * (
                        AudioContract.FRAME_DURATION_MS / 1000.0
                    )
                    self._segment_start_mono = time.perf_counter() - pre_buffer_sec

                    # Track metrics
                    self._confidence_sum = prob
                    self._confidence_count = 1
                    self._active_speech_frames = 1
            else:
                self._onset_counter = 0

        elif self._state == VADState.IN_SPEECH:
            self._accumulated_frames.append(frame.copy())
            self._confidence_sum += prob
            self._confidence_count += 1

            total_frames = len(self._accumulated_frames)
            total_duration_s = total_frames * (AudioContract.FRAME_DURATION_MS / 1000.0)

            # Check maximum utterance duration safeguard (e.g. 15.0 s)
            if total_duration_s >= self.config.max_utterance_duration_s:
                logger.warning(
                    "VAD: Utterance exceeded max duration (%.1fs). Forcing endpoint cut.",
                    self.config.max_utterance_duration_s,
                )
                emitted_segment = self._finalize_segment(force=True)
            elif prob < self.config.drop_threshold:
                # Silence frame encountered during active speech
                self._state = VADState.ENDPOINTING
                self._silence_counter = 1
                logger.debug("VAD: Voice dropped below %.2f. State -> ENDPOINTING", self.config.drop_threshold)
            else:
                self._active_speech_frames += 1

        elif self._state == VADState.ENDPOINTING:
            self._accumulated_frames.append(frame.copy())
            self._confidence_sum += prob
            self._confidence_count += 1

            total_frames = len(self._accumulated_frames)
            total_duration_s = total_frames * (AudioContract.FRAME_DURATION_MS / 1000.0)

            if total_duration_s >= self.config.max_utterance_duration_s:
                logger.warning(
                    "VAD: Utterance exceeded max duration during endpointing (%.1fs). Forcing cut.",
                    self.config.max_utterance_duration_s,
                )
                emitted_segment = self._finalize_segment(force=True)
            elif prob >= self.config.onset_threshold:
                # Speaker resumed talking within silence window
                self._state = VADState.IN_SPEECH
                self._silence_counter = 0
                self._active_speech_frames += 1
                logger.debug("VAD: Speech resumed. State -> IN_SPEECH")
            else:
                self._silence_counter += 1
                if self._silence_counter >= self.config.silence_timeout_frames:
                    # Endpoint confirmed (e.g. 21 frames = 672ms continuous silence)
                    logger.debug(
                        "VAD: Silence timeout reached (%d frames / %.1f ms). Finalizing segment.",
                        self._silence_counter,
                        self._silence_counter * AudioContract.FRAME_DURATION_MS,
                    )
                    emitted_segment = self._finalize_segment(force=False)

        return emitted_segment

    def _finalize_segment(self, force: bool = False) -> AudioSegment | None:
        """Validate, trim hangover, and assemble finalized AudioSegment."""
        active_speech_s = self._active_speech_frames * (AudioContract.FRAME_DURATION_MS / 1000.0)

        # Validate minimum speech duration (filters clicks, coughs, transient room noise)
        if not force and active_speech_s < self.config.min_speech_duration_s:
            logger.info(
                "VAD: Discarding transient audio segment: active speech duration %.3fs < %.3fs",
                active_speech_s,
                self.config.min_speech_duration_s,
            )
            self.telemetry.segments_dropped_too_short += 1
            self._reset_state_machine()
            return None

        # Apply hangover trimming:
        # We collected self._silence_counter frames during endpointing (e.g. 21 frames).
        # We want to preserve exactly config.hangover_frames (14 frames = 448ms) of acoustic trailing context.
        frames_to_keep = list(self._accumulated_frames)
        if not force and self._silence_counter > self.config.hangover_frames:
            excess_silence_frames = self._silence_counter - self.config.hangover_frames
            if excess_silence_frames > 0 and len(frames_to_keep) > excess_silence_frames:
                frames_to_keep = frames_to_keep[:-excess_silence_frames]

        if not frames_to_keep:
            self._reset_state_machine()
            return None

        # Concatenate into a contiguous 1D numpy array
        concatenated_pcm = np.concatenate(frames_to_keep, axis=0)
        num_samples = len(concatenated_pcm)
        duration_s = num_samples / float(self.config.sample_rate)
        now_mono = time.perf_counter()

        avg_confidence = (
            self._confidence_sum / max(1, self._confidence_count)
        )

        segment = AudioSegment(
            segment_id=f"seg_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}",
            audio_pcm=concatenated_pcm,
            sample_rate=self.config.sample_rate,
            duration_seconds=duration_s,
            start_timestamp=self._segment_start_mono,
            end_timestamp=now_mono,
            vad_confidence_avg=round(avg_confidence, 4),
            active_speech_duration=round(active_speech_s, 4),
            num_samples=num_samples,
        )

        self.telemetry.segments_emitted += 1
        self.output_queue.put(segment)

        if self.on_segment_callback is not None:
            try:
                self.on_segment_callback(segment)
            except Exception as ex:
                logger.error("Error in on_segment_callback: %s", ex, exc_info=True)

        logger.info(
            "Emitted AudioSegment: id=%s, duration=%.2fs, active=%.2fs, samples=%d, vad_conf=%.2f",
            segment.segment_id,
            segment.duration_seconds,
            segment.active_speech_duration,
            segment.num_samples,
            segment.vad_confidence_avg,
        )

        self._reset_state_machine()
        return segment

    def get_segment(self, timeout: float | None = None) -> AudioSegment | None:
        """Retrieve a finalized AudioSegment from the output queue.

        Args:
            timeout: Maximum seconds to wait. None blocks indefinitely.

        Returns:
            AudioSegment | None: Next available audio segment or None if timeout expired.
        """
        try:
            return self.output_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def process_offline_frames(self, frames: list[np.ndarray]) -> list[AudioSegment]:
        """Convenience helper to pass pre-recorded frames through the segmenter.

        Useful for unit tests and offline corpus replay.
        """
        segments: list[AudioSegment] = []
        for frame in frames:
            seg = self.process_frame(frame)
            if seg is not None:
                segments.append(seg)
        return segments

    def stop(self) -> None:
        """Stop segmentation worker and release capture stream."""
        with self._lock:
            self._stop_event.set()

            if self._worker_thread is not None:
                self._worker_thread.join(timeout=1.0)
                self._worker_thread = None

            if self.capture is not None:
                self.capture.stop()

            self._reset_state_machine()
            logger.info("AudioSegmenter cleanly stopped.")

    def close(self) -> None:
        """Stop worker and release VAD model resources."""
        self.stop()
        self.vad.close()
        logger.info("AudioSegmenter resources closed.")

    def __enter__(self) -> AudioSegmenter:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
