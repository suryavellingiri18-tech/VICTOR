"""VICTOR — Voice Pipeline Orchestrator.

Phase 1.4C: Voice Pipeline Orchestration.
Coordinates the end-to-end asynchronous voice pipeline:
Microphone Capture → Audio Frames → VAD Segmenter → Sequential STT Worker → Transcript Events.

Guarantees:
- Non-blocking PortAudio capture and VAD processing.
- Strictly serialized STT inference on a dedicated worker thread.
- Zero concurrent CUDA inference collisions on the Faster-Whisper model.
- Bounded queueing with documented overflow handling and drop telemetry.
- Safe, thread-synchronized lifecycle (Start, Duplicate Start Prevention, Stop, Restart).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Callable

from core.audio.capture import MicrophoneCapture
from core.audio.contracts import (
    AudioContract,
    AudioSegment,
    PipelineStatus,
    PipelineTelemetry,
    STTResult,
    VADState,
    VoicePipelineConfig,
    WakeWordEvent,
)
from core.audio.segmenter import AudioSegmenter
from core.audio.stt import BaseSTT, FasterWhisperSTT
from core.audio.vad import BaseVAD, SileroVAD
from core.audio.wake import BaseWakeWord, OnnxWakeWord

logger = logging.getLogger("victor.audio.pipeline")


class VoicePipeline:
    """Asynchronous orchestrator for VICTOR's voice input, VAD, and STT subsystems."""

    def __init__(
        self,
        config: VoicePipelineConfig | None = None,
        capture: MicrophoneCapture | None = None,
        segmenter: AudioSegmenter | None = None,
        stt: BaseSTT | None = None,
        wake_detector: BaseWakeWord | None = None,
        on_transcript: Callable[[STTResult], None] | None = None,
        on_wake: Callable[[WakeWordEvent], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        on_notice: Callable[[str], None] | None = None,
    ) -> None:
        """Initialize the voice pipeline orchestrator.

        Args:
            config: Pipeline configuration (capacities, overflow policies, timeouts).
            capture: Optional MicrophoneCapture instance (injected for testing/custom dev).
            segmenter: Optional AudioSegmenter instance (injected for testing/custom VAD).
            stt: Optional BaseSTT instance (e.g. FasterWhisperSTT or MockSTT).
            wake_detector: Optional BaseWakeWord instance (e.g. OnnxWakeWord or MockWakeWord).
            on_transcript: Callback invoked whenever an STTResult is emitted.
            on_wake: Callback invoked whenever the wake word triggers activation.
            on_error: Callback invoked when a worker or transcription exception occurs.
            on_notice: Optional callback invoked on reconnect attempts and recoveries.
        """
        self.config = config or VoicePipelineConfig()
        self.telemetry = PipelineTelemetry()
        self.on_transcript = on_transcript
        self.on_wake = on_wake
        self.on_error = on_error
        self.on_notice = on_notice

        # Lifecycle synchronization
        self._status = PipelineStatus.STOPPED
        self._status_lock = threading.Lock()
        self._reconnect_lock = threading.Lock()
        self._reconnect_thread: threading.Thread | None = None
        self._reconnect_cancel_event = threading.Event()
        self._reconnecting = False
        self._manual_stop = False

        # Inter-thread queues
        self._stt_queue: queue.Queue[Any] = queue.Queue(maxsize=self.config.stt_queue_size)
        self._result_queue: queue.Queue[STTResult] = queue.Queue(maxsize=100)

        # Worker threads
        self._stt_worker_thread: threading.Thread | None = None
        self._stt_stop_event = threading.Event()
        self._frame_router_thread: threading.Thread | None = None
        self._frame_router_stop_event = threading.Event()

        # Wake-word activation & cooldown state
        self._wake_lock = threading.Lock()
        self._wake_activated = False
        self._wake_activated_at_mono = 0.0
        self._wake_expires_at_mono = 0.0
        self._wake_cooldown_until_mono = 0.0

        # Half-duplex TTS echo suppression state
        self._input_suppression_lock = threading.Lock()
        self._input_suppressed = False
        self._input_suppressed_until_mono = 0.0

        # Subsystems (lazy initialization or dependency injection)
        self._injected_capture = capture
        self._injected_segmenter = segmenter
        self._injected_stt = stt
        self._injected_wake = wake_detector

        self._capture: MicrophoneCapture | None = capture
        self._segmenter: AudioSegmenter | None = segmenter
        self._stt: BaseSTT | None = stt
        self._wake_detector: BaseWakeWord | None = wake_detector

    @property
    def status(self) -> PipelineStatus:
        """Current operational status of the voice pipeline."""
        with self._status_lock:
            return self._status

    @property
    def is_running(self) -> bool:
        """Return True if pipeline is actively running."""
        with self._status_lock:
            return self._status == PipelineStatus.RUNNING

    @property
    def capture(self) -> MicrophoneCapture:
        """Access the underlying MicrophoneCapture instance."""
        if self._capture is None:
            self._capture = self._injected_capture or MicrophoneCapture(config=self.config.capture)
        return self._capture

    @property
    def segmenter(self) -> AudioSegmenter:
        """Access the underlying AudioSegmenter instance."""
        if self._segmenter is None:
            self._segmenter = self._injected_segmenter or AudioSegmenter(
                capture=self.capture,
                config=self.config.vad,
            )
        return self._segmenter

    @property
    def stt(self) -> BaseSTT:
        """Access the underlying BaseSTT instance."""
        if self._stt is None:
            self._stt = self._injected_stt or FasterWhisperSTT(config=self.config.stt)
        return self._stt

    @property
    def wake_detector(self) -> BaseWakeWord | None:
        """Access the underlying BaseWakeWord instance when wake mode is enabled."""
        if self._wake_detector is None and (self.config.wake.enabled or self._injected_wake is not None):
            self._wake_detector = self._injected_wake or OnnxWakeWord(config=self.config.wake)
        return self._wake_detector

    def _reset_wake_state(self) -> None:
        """Reset wake activation, timeout, cooldown, and rolling detector buffers."""
        with self._wake_lock:
            self._wake_activated = False
            self._wake_activated_at_mono = 0.0
            self._wake_expires_at_mono = 0.0
            self._wake_cooldown_until_mono = 0.0
        if self._wake_detector is not None:
            self._wake_detector.reset()

    @property
    def is_input_suppressed(self) -> bool:
        """Return True while microphone frames are suppressed (during TTS or cooldown)."""
        now_mono = time.perf_counter()
        with self._input_suppression_lock:
            return self._input_suppressed or now_mono < self._input_suppressed_until_mono

    def set_input_suppressed(self, suppressed: bool, cooldown_s: float = 0.25) -> None:
        """Enable or release half-duplex microphone frame suppression for TTS playback."""
        now_mono = time.perf_counter()
        with self._input_suppression_lock:
            if suppressed:
                self._input_suppressed = True
                self._input_suppressed_until_mono = 0.0
            else:
                self._input_suppressed = False
                self._input_suppressed_until_mono = now_mono + max(0.0, cooldown_s)

        if suppressed:
            if self._segmenter is not None:
                self._segmenter._reset_state_machine()
            if self._wake_detector is not None:
                self._wake_detector.reset()

    def _record_suppressed_frame(self) -> None:
        self.telemetry.frames_suppressed_tts += 1

    def start(self) -> None:
        """Start all pipeline components in deterministic order.

        Deterministic Start Sequence:
        1. Initialize STT model and start sequential STT worker thread.
        2. Connect segmenter callback and start VAD segmenter.
        3. Transition state to RUNNING.

        Thread-safe: Prevents duplicate starts.
        """
        with self._status_lock:
            if self._status in (PipelineStatus.RUNNING, PipelineStatus.STARTING):
                logger.warning(
                    "[VoicePipeline] start() called while pipeline is %s. Ignoring duplicate start request.",
                    self._status.value,
                )
                return

            if self._status == PipelineStatus.STOPPING:
                raise RuntimeError("Cannot start VoicePipeline while it is currently stopping.")

            self._status = PipelineStatus.STARTING
            logger.info("[VoicePipeline] Starting voice pipeline components...")

            self._manual_stop = False
            self._reconnect_cancel_event.clear()
            self.telemetry.start_time_mono = time.perf_counter()
            self.telemetry.stop_time_mono = 0.0
            self._stt_stop_event.clear()

            # Drain any stale items in queues
            while not self._stt_queue.empty():
                try:
                    self._stt_queue.get_nowait()
                except queue.Empty:
                    break

            while not self._result_queue.empty():
                try:
                    self._result_queue.get_nowait()
                except queue.Empty:
                    break

            # 1. Ensure STT (and wake detector if enabled) are loaded
            _ = self.stt
            if self.config.wake.enabled:
                _ = self.wake_detector
            self._reset_wake_state()
            with self._input_suppression_lock:
                self._input_suppressed = False
                self._input_suppressed_until_mono = 0.0

            # 2. Launch sequential STT worker thread
            self._stt_worker_thread = threading.Thread(
                target=self._stt_worker_loop,
                name="VictorSTTWorker",
                daemon=True,
            )
            self._stt_worker_thread.start()

            # 3. Connect segmenter callback + half-duplex suppression and start frame routing
            self.segmenter.on_segment_callback = self._on_segment_finalized
            self.segmenter.on_stream_error = self._schedule_reconnect
            if self.segmenter.should_suppress_frame is None:
                self.segmenter.should_suppress_frame = lambda: self.is_input_suppressed
            if self.segmenter.on_frame_suppressed is None:
                self.segmenter.on_frame_suppressed = self._record_suppressed_frame
            if self.config.wake.enabled:
                self._frame_router_stop_event.clear()
                self.segmenter._reset_state_machine()
                if self.segmenter.capture is not None and not self.segmenter.capture.is_running:
                    self.segmenter.capture.start()
                self._frame_router_thread = threading.Thread(
                    target=self._frame_router_loop,
                    name="VictorWakeFrameRouter",
                    daemon=True,
                )
                self._frame_router_thread.start()
            else:
                self.segmenter.start()

            self._status = PipelineStatus.RUNNING
            logger.info("[VoicePipeline] Voice pipeline successfully started. Status: RUNNING.")

    def _frame_router_loop(self) -> None:
        """Single-reader frame router delivering every captured frame to wake detection and VAD in order."""
        capture = self.segmenter.capture
        if capture is None:
            logger.error("[VoicePipeline] No capture stream configured for wake frame router.")
            return

        frame_queue = capture.queue
        high_water = max(1, int(self.config.capture.queue_size * 0.8))

        while not self._frame_router_stop_event.is_set():
            if getattr(capture, "has_stream_error", False):
                msg = getattr(capture, "last_stream_error", None) or "Audio capture stream disconnected."
                logger.warning("[VoicePipeline] Frame router detected stream error: %s", msg)
                self._schedule_reconnect(RuntimeError(msg))
                break

            qsize = frame_queue.qsize()
            if qsize >= high_water:
                self.telemetry.frame_dispatcher_lag_warnings += 1
                logger.warning(
                    "[VoicePipeline] Capture queue backlog high (%d/%d); frame processing falling behind.",
                    qsize,
                    self.config.capture.queue_size,
                )

            try:
                frame = frame_queue.get(timeout=0.05)
            except queue.Empty:
                self._check_wake_timeout(time.perf_counter())
                continue

            self.process_wake_frame(frame)

        logger.info("[VoicePipeline] Wake frame router thread terminated.")

    def _schedule_reconnect(self, error: Exception) -> None:
        """Trigger bounded asynchronous pipeline restart on audio capture disconnect."""
        with self._reconnect_lock:
            if self._manual_stop or self._reconnecting:
                return
            self._reconnecting = True
            self._reconnect_thread = threading.Thread(
                target=self._reconnect_worker_loop,
                args=(error,),
                name="VictorReconnectWorker",
                daemon=True,
            )
            self._reconnect_thread.start()

    def _reconnect_worker_loop(self, initial_error: Exception) -> None:
        """Restart pipeline off the frame thread with bounded backoff and retry cap."""
        last_err: Exception = initial_error
        max_attempts = max(0, int(self.config.max_reconnect_attempts))
        backoff_s = max(0.0, float(self.config.reconnect_backoff_s))

        try:
            for attempt in range(1, max_attempts + 1):
                if self._manual_stop or self._reconnect_cancel_event.wait(backoff_s):
                    return

                self.telemetry.device_reconnect_attempts += 1
                logger.warning(
                    "[VoicePipeline] Audio device disconnect detected; attempting restart (%d/%d)...",
                    attempt,
                    max_attempts,
                )
                if self.on_notice is not None:
                    try:
                        self.on_notice(
                            f"Audio device disconnected; reconnecting ({attempt}/{max_attempts})..."
                        )
                    except Exception:
                        pass
                try:
                    self._stop_internal(from_reconnect=True)
                    if self._manual_stop:
                        return
                    self.start()
                    self.telemetry.device_reconnect_successes += 1
                    logger.info("[VoicePipeline] Audio capture recovered on attempt %d/%d.", attempt, max_attempts)
                    if self.on_notice is not None:
                        try:
                            self.on_notice(
                                f"Audio capture recovered on attempt {attempt}/{max_attempts}."
                            )
                        except Exception:
                            pass
                    return
                except Exception as exc:
                    last_err = exc
                    logger.warning(
                        "[VoicePipeline] Reconnect attempt %d/%d failed: %s",
                        attempt,
                        max_attempts,
                        exc,
                    )

            with self._status_lock:
                self._status = PipelineStatus.ERROR
            logger.error(
                "[VoicePipeline] Exhausted %d audio reconnect attempts; entering ERROR state: %s",
                max_attempts,
                last_err,
            )
            if self.on_error is not None:
                try:
                    self.on_error(last_err)
                except Exception as cb_err:
                    logger.error("[VoicePipeline] Exception in on_error callback: %s", cb_err, exc_info=True)
        finally:
            with self._reconnect_lock:
                self._reconnecting = False

    def _check_wake_timeout(self, now_mono: float) -> None:
        """Expire wake activation if activation_timeout_s elapsed and no speech segment is in progress."""
        segment_in_progress = (
            self._segmenter is not None and self._segmenter.state != VADState.SILENCE_TRACKING
        )
        with self._wake_lock:
            if (
                self._wake_activated
                and now_mono >= self._wake_expires_at_mono
                and not segment_in_progress
            ):
                self._wake_activated = False
                self._wake_activated_at_mono = 0.0
                self._wake_expires_at_mono = 0.0
                self.telemetry.wake_timeouts += 1
                logger.info(
                    "[VoicePipeline] Wake activation timed out after %.2fs; returning to wake listening.",
                    self.config.wake.activation_timeout_s,
                )

    def process_wake_frame(self, frame: Any) -> AudioSegment | None:
        """Process one 512-sample frame through wake detection and VAD segmenter in strict order."""
        if self.is_input_suppressed:
            self._record_suppressed_frame()
            return None

        now_mono = time.perf_counter()
        self._check_wake_timeout(now_mono)

        detector = self.wake_detector
        if detector is not None:
            score = detector.process_chunk(frame)
            self.telemetry.wake_frames_processed += 1

            wake_event: WakeWordEvent | None = None
            with self._wake_lock:
                if (
                    not self._wake_activated
                    and now_mono >= self._wake_cooldown_until_mono
                    and score >= self.config.wake.threshold
                ):
                    self._wake_activated = True
                    self._wake_activated_at_mono = now_mono
                    self._wake_expires_at_mono = now_mono + self.config.wake.activation_timeout_s
                    self.telemetry.wake_detections += 1
                    wake_event = WakeWordEvent(
                        score=score,
                        threshold=self.config.wake.threshold,
                        timestamp_mono=now_mono,
                    )
                    logger.info(
                        "[VoicePipeline] Wake word detected (score=%.3f >= %.2f). Activation window %.2fs.",
                        score,
                        self.config.wake.threshold,
                        self.config.wake.activation_timeout_s,
                    )

            if wake_event is not None and self.on_wake is not None:
                try:
                    self.on_wake(wake_event)
                except Exception as cb_err:
                    logger.error("[VoicePipeline] Exception in on_wake callback: %s", cb_err, exc_info=True)

        return self.segmenter.process_frame(frame)

    def _on_segment_finalized(self, segment: AudioSegment) -> None:
        """Callback invoked by AudioSegmenter when an utterance is finalized.

        Runs on the VAD worker thread. Must remain fast and non-blocking.
        """
        self.telemetry.segments_received += 1

        if not isinstance(segment, AudioSegment):
            logger.error("[VoicePipeline] Received invalid segment object: %s", type(segment))
            return

        # Enforce contract validation
        if segment.sample_rate != AudioContract.SAMPLE_RATE:
            logger.error(
                "[VoicePipeline] Segment %s rejected: sample rate %d != %d",
                segment.segment_id,
                segment.sample_rate,
                AudioContract.SAMPLE_RATE,
            )
            return

        # Enforce read-only writeable flag on array to prevent mutable buffer contamination
        if segment.audio_pcm is not None and hasattr(segment.audio_pcm, "flags"):
            try:
                segment.audio_pcm.flags.writeable = False
            except Exception:
                pass

        # Wake-word gate: when enabled, admit segment if it overlaps a valid wake activation window
        if self.config.wake.enabled:
            now_mono = time.perf_counter()
            seg_start = segment.start_timestamp
            seg_end = segment.end_timestamp
            if seg_start <= 0.0 and seg_end <= 0.0:
                seg_start = now_mono
                seg_end = now_mono
            elif seg_end < seg_start:
                seg_end = seg_start

            with self._wake_lock:
                overlaps_window = (
                    self._wake_activated
                    and seg_start <= self._wake_expires_at_mono
                    and seg_end >= self._wake_activated_at_mono
                )

                if not overlaps_window:
                    if self._wake_activated and now_mono >= self._wake_expires_at_mono:
                        self._wake_activated = False
                        self._wake_activated_at_mono = 0.0
                        self._wake_expires_at_mono = 0.0
                        self.telemetry.wake_timeouts += 1
                    self.telemetry.segments_blocked_no_wake += 1
                    logger.info(
                        "[VoicePipeline] Segment %s blocked (no overlap with active wake window).",
                        segment.segment_id,
                    )
                    return

                # Consume single-command activation and arm cooldown
                self._wake_activated = False
                self._wake_activated_at_mono = 0.0
                self._wake_expires_at_mono = 0.0
                self._wake_cooldown_until_mono = now_mono + self.config.wake.cooldown_s

        # Push into bounded STT queue
        try:
            self._stt_queue.put_nowait(segment)
            logger.debug(
                "[VoicePipeline] Enqueued segment %s for STT (queue size: %d/%d)",
                segment.segment_id,
                self._stt_queue.qsize(),
                self.config.stt_queue_size,
            )
        except queue.Full:
            self.telemetry.stt_queue_overflow_drops += 1
            if self.config.drop_oldest_on_overflow:
                try:
                    dropped = self._stt_queue.get_nowait()
                    self._stt_queue.task_done()
                    logger.warning(
                        "[VoicePipeline] STT queue full. Dropped oldest segment %s to admit newest segment %s.",
                        getattr(dropped, "segment_id", "unknown"),
                        segment.segment_id,
                    )
                except queue.Empty:
                    pass
                self._stt_queue.put_nowait(segment)
            else:
                logger.warning(
                    "[VoicePipeline] STT queue full (capacity %d). Dropped newest segment %s.",
                    self.config.stt_queue_size,
                    segment.segment_id,
                )

    def _stt_worker_loop(self) -> None:
        """Dedicated sequential STT worker loop.

        Sole owner of the STT model instance. All inferences are strictly serialized.
        Inference never executes on PortAudio callback or VAD worker thread.
        """
        logger.info("[VoicePipeline] Sequential STT worker thread active.")

        while not self._stt_stop_event.is_set():
            try:
                item = self._stt_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # Check shutdown sentinel
            if item is None:
                self._stt_queue.task_done()
                break

            segment: AudioSegment = item
            try:
                logger.debug("[VoicePipeline] STT worker transcribing segment %s...", segment.segment_id)
                t0 = time.perf_counter()
                result = self.stt.transcribe(segment)
                dur_ms = (time.perf_counter() - t0) * 1000.0

                self.telemetry.segments_transcribed += 1
                self.telemetry.total_stt_latency_ms += result.inference_duration_ms

                # Push to result queue
                try:
                    self._result_queue.put_nowait(result)
                except queue.Full:
                    # Drop oldest result if unconsumed
                    try:
                        self._result_queue.get_nowait()
                    except queue.Empty:
                        pass
                    self._result_queue.put_nowait(result)

                # Dispatch public transcript callback OUTSIDE internal locks
                if self.on_transcript is not None:
                    try:
                        self.on_transcript(result)
                    except Exception as cb_err:
                        logger.error("[VoicePipeline] Exception in on_transcript callback: %s", cb_err, exc_info=True)

            except Exception as stt_err:
                self.telemetry.transcription_errors += 1
                logger.error(
                    "[VoicePipeline] STT transcription failed for segment %s: %s",
                    segment.segment_id,
                    stt_err,
                    exc_info=True,
                )
                if self.on_error is not None:
                    try:
                        self.on_error(stt_err)
                    except Exception as err_cb_err:
                        logger.error("[VoicePipeline] Exception in on_error callback: %s", err_cb_err, exc_info=True)
            finally:
                self._stt_queue.task_done()

        logger.info("[VoicePipeline] Sequential STT worker thread terminated.")

    def stop(self) -> None:
        """Stop all pipeline components in deterministic order."""
        self._manual_stop = True
        self._reconnect_cancel_event.set()
        reconnect_thread: threading.Thread | None = None
        with self._reconnect_lock:
            reconnect_thread = self._reconnect_thread
        if (
            reconnect_thread is not None
            and reconnect_thread.is_alive()
            and threading.current_thread() is not reconnect_thread
        ):
            reconnect_thread.join(timeout=1.0)
        self._stop_internal(from_reconnect=False)

    def _stop_internal(self, *, from_reconnect: bool = False) -> None:
        """Internal deterministic teardown shared by stop() and reconnect recovery."""
        with self._status_lock:
            if self._status in (PipelineStatus.STOPPED, PipelineStatus.STOPPING):
                return
            self._status = PipelineStatus.STOPPING

        logger.info("[VoicePipeline] Stopping voice pipeline...")

        # 1. Stop wake frame router, segmenter, and capture stream first
        self._frame_router_stop_event.set()
        if (
            self._frame_router_thread is not None
            and self._frame_router_thread.is_alive()
            and threading.current_thread() is not self._frame_router_thread
        ):
            self._frame_router_thread.join(timeout=1.0)
            self._frame_router_thread = None

        if self._segmenter is not None:
            self._segmenter.stop()

        self._reset_wake_state()
        with self._input_suppression_lock:
            self._input_suppressed = False
            self._input_suppressed_until_mono = 0.0

        # 2. Shutdown STT worker according to policy (skip slow drain on reconnect)
        if self.config.drain_on_shutdown and not from_reconnect:
            logger.info("[VoicePipeline] Draining remaining queued segments before STT shutdown...")
            try:
                # Put None sentinel and wait for queue drain with timeout
                self._stt_queue.put(None, timeout=0.5)
                # Wait for queue to drain
                drain_deadline = time.perf_counter() + self.config.shutdown_drain_timeout_s
                while not self._stt_queue.empty() and time.perf_counter() < drain_deadline:
                    time.sleep(0.05)
            except Exception as ex:
                logger.warning("[VoicePipeline] Exception during queue drain: %s", ex)

        # Signal immediate stop to worker
        self._stt_stop_event.set()

        # 3. Join STT worker thread with timeout
        if self._stt_worker_thread is not None and self._stt_worker_thread.is_alive():
            self._stt_worker_thread.join(timeout=self.config.stt_worker_join_timeout_s)
            self._stt_worker_thread = None

        with self._status_lock:
            self._status = PipelineStatus.STOPPED
            self.telemetry.stop_time_mono = time.perf_counter()

        logger.info("[VoicePipeline] Voice pipeline cleanly stopped. Status: STOPPED.")

    def restart(self) -> None:
        """Convenience method to stop and restart the pipeline."""
        self.stop()
        self.start()

    def get_transcript(self, timeout: float | None = None) -> STTResult | None:
        """Retrieve the next completed transcript from the result queue.

        Args:
            timeout: Maximum seconds to wait. None blocks indefinitely.

        Returns:
            STTResult | None: The transcription result, or None if timed out.
        """
        try:
            return self._result_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_transcripts(self) -> list[STTResult]:
        """Drain and return all currently available completed transcripts."""
        results: list[STTResult] = []
        while not self._result_queue.empty():
            try:
                results.append(self._result_queue.get_nowait())
            except queue.Empty:
                break
        return results

    def close(self) -> None:
        """Stop pipeline and release all underlying model and audio resources."""
        self.stop()
        if self._wake_detector is not None:
            self._wake_detector.close()
            self._wake_detector = None
        if self._stt is not None:
            self._stt.close()
            self._stt = None
        logger.info("[VoicePipeline] All pipeline resources closed and released.")

    def __enter__(self) -> VoicePipeline:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
