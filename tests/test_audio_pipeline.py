"""Unit tests for VICTOR Voice Pipeline Orchestration.

Phase 1.4C: Voice Pipeline Orchestration.
Tests end-to-end orchestration, lifecycle management, duplicate start protection,
sequential STT execution, queue overflow policies, worker exceptions, shutdown drain,
restart behavior, and thread-isolation guarantees.
"""

from __future__ import annotations

import os
import queue
import threading
import time
import unittest

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None  # type: ignore

if HAS_NUMPY:
    from core.audio.contracts import (
        AudioContract,
        AudioSegment,
        CaptureTelemetry,
        PipelineStatus,
        PipelineTelemetry,
        STTConfig,
        STTResult,
        VADConfig,
        VoicePipelineConfig,
    )
    from core.audio.pipeline import VoicePipeline
    from core.audio.segmenter import AudioSegmenter
    from core.audio.stt import BaseSTT, FasterWhisperSTT, MockSTT
    from core.audio.vad import BaseVAD, MockVAD, SileroVAD
else:
    def setUpModule():
        raise unittest.SkipTest("Audio dependencies (numpy) not installed in this Python environment.")


class MockCaptureStub:
    """Lightweight capture stub to simulate microphone capture without hardware."""

    def __init__(self) -> None:
        self.queue: queue.Queue[Any] = queue.Queue(maxsize=200)
        self.telemetry = CaptureTelemetry()
        self.is_running = False
        self.start_count = 0
        self.stop_count = 0

    def start(self) -> None:
        self.is_running = True
        self.start_count += 1

    def stop(self) -> None:
        self.is_running = False
        self.stop_count += 1


class TestVoicePipelineLifecycle(unittest.TestCase):
    """Verify VoicePipeline lifecycle transitions, start, stop, restart, and duplicate prevention."""

    def setUp(self) -> None:
        self.mock_capture = MockCaptureStub()
        self.mock_vad = MockVAD(probabilities=[0.1])
        self.mock_stt = MockSTT(response_text="system muted")
        self.config = VoicePipelineConfig(
            stt_queue_size=5,
            drain_on_shutdown=False,
            stt_worker_join_timeout_s=1.0,
        )
        self.segmenter = AudioSegmenter(
            capture=self.mock_capture,  # type: ignore
            vad=self.mock_vad,
            config=self.config.vad,
        )
        self.pipeline = VoicePipeline(
            config=self.config,
            capture=self.mock_capture,  # type: ignore
            segmenter=self.segmenter,
            stt=self.mock_stt,
        )

    def tearDown(self) -> None:
        if self.pipeline.is_running:
            self.pipeline.stop()

    def test_initial_state_is_stopped(self) -> None:
        """Verify pipeline status is STOPPED on creation."""
        self.assertEqual(self.pipeline.status, PipelineStatus.STOPPED)
        self.assertFalse(self.pipeline.is_running)

    def test_start_and_stop_lifecycle(self) -> None:
        """Verify clean transition from STOPPED -> RUNNING -> STOPPED."""
        self.pipeline.start()
        self.assertEqual(self.pipeline.status, PipelineStatus.RUNNING)
        self.assertTrue(self.pipeline.is_running)
        self.assertTrue(self.mock_capture.is_running)
        self.assertTrue(self.segmenter.is_running)
        self.assertIsNotNone(self.pipeline._stt_worker_thread)
        self.assertTrue(self.pipeline._stt_worker_thread.is_alive())

        self.pipeline.stop()
        self.assertEqual(self.pipeline.status, PipelineStatus.STOPPED)
        self.assertFalse(self.pipeline.is_running)
        self.assertFalse(self.mock_capture.is_running)
        self.assertFalse(self.segmenter.is_running)
        self.assertIsNone(self.pipeline._stt_worker_thread)

    def test_duplicate_start_prevention(self) -> None:
        """Verify calling start() twice does not spawn duplicate threads or raise."""
        self.pipeline.start()
        thread_1 = self.pipeline._stt_worker_thread
        self.assertEqual(self.mock_capture.start_count, 1)

        # Duplicate start
        self.pipeline.start()
        self.assertEqual(self.pipeline.status, PipelineStatus.RUNNING)
        # Thread must remain the same
        self.assertEqual(self.pipeline._stt_worker_thread, thread_1)
        self.assertEqual(self.mock_capture.start_count, 1)

    def test_restart_behavior(self) -> None:
        """Verify restart() successfully cycles from RUNNING -> STOPPED -> RUNNING."""
        self.pipeline.start()
        self.assertTrue(self.pipeline.is_running)

        self.pipeline.restart()
        self.assertTrue(self.pipeline.is_running)
        self.assertEqual(self.pipeline.status, PipelineStatus.RUNNING)
        self.assertEqual(self.mock_capture.start_count, 2)
        self.assertEqual(self.mock_capture.stop_count, 1)


class TestSequentialSTTExecution(unittest.TestCase):
    """Verify sequential STT execution, queue ordering, and thread safety."""

    def setUp(self) -> None:
        self.mock_capture = MockCaptureStub()
        self.mock_vad = MockVAD()
        self.execution_log: list[str] = []
        self.thread_names: list[str] = []

        class LoggingMockSTT(BaseSTT):
            def __init__(self, log_list: list[str], thread_list: list[str]) -> None:
                self.log_list = log_list
                self.thread_list = thread_list

            def transcribe(self, segment: AudioSegment) -> STTResult:
                self.thread_list.append(threading.current_thread().name)
                time.sleep(0.02)  # Simulate small inference duration
                self.log_list.append(segment.segment_id)
                return STTResult(
                    segment_id=segment.segment_id,
                    raw_text=f"Text for {segment.segment_id}",
                    cleaned_text=f"text for {segment.segment_id}",
                    language="en",
                    language_probability=1.0,
                    inference_duration_ms=20.0,
                    device_used="mock",
                    compute_type_used="mock",
                    active_speech_duration=segment.active_speech_duration,
                    start_timestamp=segment.start_timestamp,
                    end_timestamp=segment.end_timestamp,
                )

            def close(self) -> None:
                pass

        self.stt = LoggingMockSTT(self.execution_log, self.thread_names)
        self.config = VoicePipelineConfig(
            stt_queue_size=10,
            drain_on_shutdown=True,
            shutdown_drain_timeout_s=2.0,
        )
        self.segmenter = AudioSegmenter(
            capture=self.mock_capture,  # type: ignore
            vad=self.mock_vad,
            config=self.config.vad,
        )
        self.pipeline = VoicePipeline(
            config=self.config,
            capture=self.mock_capture,  # type: ignore
            segmenter=self.segmenter,
            stt=self.stt,
        )

    def tearDown(self) -> None:
        if self.pipeline.is_running:
            self.pipeline.stop()

    def test_sequential_execution_order_and_thread_isolation(self) -> None:
        """Verify multiple segments are processed in exact FIFO order on VictorSTTWorker thread."""
        self.pipeline.start()

        # Enqueue 3 segments in order
        for i in range(1, 4):
            seg = AudioSegment(
                segment_id=f"seg_{i:03d}",
                audio_pcm=np.zeros(512, dtype=np.int16),
                sample_rate=16000,
                duration_seconds=0.032,
                start_timestamp=float(i),
                end_timestamp=float(i) + 0.032,
                active_speech_duration=0.032,
            )
            self.pipeline._on_segment_finalized(seg)

        # Wait for drain
        time.sleep(0.15)
        self.pipeline.stop()

        # Verify FIFO order
        self.assertEqual(self.execution_log, ["seg_001", "seg_002", "seg_003"])
        # Verify thread isolation: All transcriptions must run on VictorSTTWorker
        self.assertTrue(all(t == "VictorSTTWorker" for t in self.thread_names))

        # Verify transcripts available in result queue
        transcripts = self.pipeline.get_transcripts()
        self.assertEqual(len(transcripts), 3)
        self.assertEqual(transcripts[0].segment_id, "seg_001")
        self.assertEqual(transcripts[1].segment_id, "seg_002")
        self.assertEqual(transcripts[2].segment_id, "seg_003")


class TestQueueBoundsAndOverflowPolicies(unittest.TestCase):
    """Verify bounded queue behavior and drop-oldest vs drop-newest policies."""

    def test_drop_newest_on_overflow(self) -> None:
        """Verify default policy (drop_oldest=False) drops newest segment when queue is full."""
        config = VoicePipelineConfig(stt_queue_size=2, drop_oldest_on_overflow=False)
        pipeline = VoicePipeline(config=config, stt=MockSTT())

        seg1 = AudioSegment(segment_id="s1", audio_pcm=np.zeros(512, dtype=np.int16))
        seg2 = AudioSegment(segment_id="s2", audio_pcm=np.zeros(512, dtype=np.int16))
        seg3 = AudioSegment(segment_id="s3", audio_pcm=np.zeros(512, dtype=np.int16))

        # Enqueue 3 segments into queue of size 2 without starting worker
        pipeline._on_segment_finalized(seg1)
        pipeline._on_segment_finalized(seg2)
        pipeline._on_segment_finalized(seg3)  # Overflows!

        self.assertEqual(pipeline.telemetry.segments_received, 3)
        self.assertEqual(pipeline.telemetry.stt_queue_overflow_drops, 1)

        # Queue should contain s1 and s2 (s3 was dropped)
        item1 = pipeline._stt_queue.get_nowait()
        item2 = pipeline._stt_queue.get_nowait()
        self.assertEqual(item1.segment_id, "s1")
        self.assertEqual(item2.segment_id, "s2")

    def test_drop_oldest_on_overflow(self) -> None:
        """Verify policy (drop_oldest=True) drops oldest segment to admit newest."""
        config = VoicePipelineConfig(stt_queue_size=2, drop_oldest_on_overflow=True)
        pipeline = VoicePipeline(config=config, stt=MockSTT())

        seg1 = AudioSegment(segment_id="s1", audio_pcm=np.zeros(512, dtype=np.int16))
        seg2 = AudioSegment(segment_id="s2", audio_pcm=np.zeros(512, dtype=np.int16))
        seg3 = AudioSegment(segment_id="s3", audio_pcm=np.zeros(512, dtype=np.int16))

        pipeline._on_segment_finalized(seg1)
        pipeline._on_segment_finalized(seg2)
        pipeline._on_segment_finalized(seg3)  # Overflows, drops s1, enqueues s3!

        self.assertEqual(pipeline.telemetry.segments_received, 3)
        self.assertEqual(pipeline.telemetry.stt_queue_overflow_drops, 1)

        # Queue should contain s2 and s3 (s1 was dropped)
        item1 = pipeline._stt_queue.get_nowait()
        item2 = pipeline._stt_queue.get_nowait()
        self.assertEqual(item1.segment_id, "s2")
        self.assertEqual(item2.segment_id, "s3")


class TestWorkerResilienceAndErrorHandling(unittest.TestCase):
    """Verify pipeline resilience when STT inference raises exceptions."""

    def test_stt_exception_does_not_kill_worker(self) -> None:
        """Verify an inference error increments error telemetry and pipeline continues."""
        errors_reported: list[Exception] = []

        class FaultySTT(BaseSTT):
            def __init__(self) -> None:
                self.call_count = 0

            def transcribe(self, segment: AudioSegment) -> STTResult:
                self.call_count += 1
                if self.call_count == 1:
                    raise RuntimeError("Simulated transient CUDA OOM")
                return STTResult(
                    segment_id=segment.segment_id,
                    raw_text="recovered command",
                    cleaned_text="recovered command",
                    language="en",
                    language_probability=1.0,
                    inference_duration_ms=10.0,
                    device_used="cpu",
                    compute_type_used="int8",
                )

            def close(self) -> None:
                pass

        config = VoicePipelineConfig(stt_queue_size=5, drain_on_shutdown=True)
        pipeline = VoicePipeline(
            config=config,
            capture=MockCaptureStub(),  # type: ignore
            stt=FaultySTT(),
            on_error=lambda err: errors_reported.append(err),
        )

        pipeline.start()

        # Enqueue failing segment then working segment
        seg_fail = AudioSegment(segment_id="s_fail", audio_pcm=np.zeros(512, dtype=np.int16))
        seg_ok = AudioSegment(segment_id="s_ok", audio_pcm=np.zeros(512, dtype=np.int16))

        pipeline._on_segment_finalized(seg_fail)
        pipeline._on_segment_finalized(seg_ok)

        time.sleep(0.15)
        pipeline.stop()

        self.assertEqual(len(errors_reported), 1)
        self.assertIn("Simulated transient CUDA OOM", str(errors_reported[0]))
        self.assertEqual(pipeline.telemetry.transcription_errors, 1)
        self.assertEqual(pipeline.telemetry.segments_transcribed, 1)

        # Successful segment was transcribed
        res = pipeline.get_transcript()
        self.assertIsNotNone(res)
        self.assertEqual(res.segment_id, "s_ok")  # type: ignore


class TestDataIntegrityAndValidation(unittest.TestCase):
    """Verify AudioSegment contract enforcement, array immutability, and metadata retention."""

    def test_numpy_array_immutability_enforced(self) -> None:
        """Verify AudioSegment enforces writeable=False on underlying numpy array."""
        raw_pcm = np.zeros(512, dtype=np.int16)
        seg = AudioSegment(segment_id="s_immut", audio_pcm=raw_pcm)

        self.assertFalse(seg.audio_pcm.flags.writeable)
        with self.assertRaises(ValueError):
            seg.audio_pcm[0] = 99

    def test_reject_invalid_sample_rate(self) -> None:
        """Verify segment with non-16000 sample rate is rejected at pipeline boundary."""
        pipeline = VoicePipeline(stt=MockSTT())
        invalid_seg = AudioSegment(
            segment_id="s_44k",
            audio_pcm=np.zeros(512, dtype=np.int16),
            sample_rate=44100,  # Invalid
        )
        pipeline._on_segment_finalized(invalid_seg)
        self.assertEqual(pipeline._stt_queue.qsize(), 0)

    def test_metadata_carried_through_to_transcript(self) -> None:
        """Verify timestamps, duration, and segment_id are preserved in STTResult."""
        results: list[STTResult] = []
        pipeline = VoicePipeline(
            capture=MockCaptureStub(),  # type: ignore
            stt=MockSTT(response_text="turn volume down"),
            on_transcript=lambda res: results.append(res),
        )
        pipeline.start()

        seg = AudioSegment(
            segment_id="seg_meta_check",
            audio_pcm=np.zeros(512, dtype=np.int16),
            start_timestamp=105.5,
            end_timestamp=107.8,
            active_speech_duration=1.85,
        )
        pipeline._on_segment_finalized(seg)

        time.sleep(0.1)
        pipeline.stop()

        self.assertEqual(len(results), 1)
        res = results[0]
        self.assertEqual(res.segment_id, "seg_meta_check")
        self.assertEqual(res.start_timestamp, 105.5)
        self.assertEqual(res.end_timestamp, 107.8)
        self.assertEqual(res.active_speech_duration, 1.85)
        self.assertEqual(res.raw_text, "turn volume down")


class TestPipelineEdgeCasesAndShutdown(unittest.TestCase):
    """Verify shutdown drainage, stop-during-processing, and duplicate model prevention."""

    def test_stop_during_idle(self) -> None:
        """Verify pipeline stops cleanly when completely idle."""
        mock_capture = MockCaptureStub()
        mock_vad = MockVAD()
        mock_stt = MockSTT()
        pipeline = VoicePipeline(capture=mock_capture, stt=mock_stt)  # type: ignore
        pipeline.start()
        self.assertEqual(pipeline.status, PipelineStatus.RUNNING)
        pipeline.stop()
        self.assertEqual(pipeline.status, PipelineStatus.STOPPED)

    def test_stop_while_processing(self) -> None:
        """Verify stopping while worker is executing joins cleanly within timeout."""
        class SlowSTT(BaseSTT):
            def transcribe(self, segment: AudioSegment) -> STTResult:
                time.sleep(0.1)
                return STTResult(
                    segment_id=segment.segment_id,
                    raw_text="slow",
                    cleaned_text="slow",
                    language="en",
                    language_probability=1.0,
                    inference_duration_ms=100.0,
                    device_used="mock",
                    compute_type_used="mock",
                )

            def close(self) -> None:
                pass

        config = VoicePipelineConfig(drain_on_shutdown=False, stt_worker_join_timeout_s=1.0)
        pipeline = VoicePipeline(
            config=config,
            capture=MockCaptureStub(),  # type: ignore
            stt=SlowSTT(),
        )
        pipeline.start()

        seg = AudioSegment(segment_id="slow_seg", audio_pcm=np.zeros(512, dtype=np.int16))
        pipeline._on_segment_finalized(seg)

        # Stop immediately while processing
        t0 = time.perf_counter()
        pipeline.stop()
        dur = time.perf_counter() - t0

        self.assertEqual(pipeline.status, PipelineStatus.STOPPED)
        self.assertLess(dur, 1.5)

    def test_shutdown_drain_policy(self) -> None:
        """Verify drain_on_shutdown=True processes remaining queued segments."""
        processed: list[str] = []

        class TrackingSTT(BaseSTT):
            def transcribe(self, segment: AudioSegment) -> STTResult:
                processed.append(segment.segment_id)
                return STTResult(
                    segment_id=segment.segment_id,
                    raw_text="drained",
                    cleaned_text="drained",
                    language="en",
                    language_probability=1.0,
                    inference_duration_ms=5.0,
                    device_used="mock",
                    compute_type_used="mock",
                )

            def close(self) -> None:
                pass

        config = VoicePipelineConfig(
            stt_queue_size=5,
            drain_on_shutdown=True,
            shutdown_drain_timeout_s=2.0,
        )
        pipeline = VoicePipeline(
            config=config,
            capture=MockCaptureStub(),  # type: ignore
            stt=TrackingSTT(),
        )
        pipeline.start()

        pipeline._on_segment_finalized(AudioSegment(segment_id="d1", audio_pcm=np.zeros(512, dtype=np.int16)))
        pipeline._on_segment_finalized(AudioSegment(segment_id="d2", audio_pcm=np.zeros(512, dtype=np.int16)))

        pipeline.stop()
        self.assertEqual(processed, ["d1", "d2"])

    def test_no_duplicate_model_initialization(self) -> None:
        """Verify model initialization occurs once and is reused across pipeline restarts."""
        mock_stt = MockSTT()
        pipeline = VoicePipeline(
            capture=MockCaptureStub(),  # type: ignore
            stt=mock_stt,
        )

        pipeline.start()
        stt_ref_1 = pipeline.stt
        pipeline.stop()

        pipeline.start()
        stt_ref_2 = pipeline.stt
        pipeline.stop()

        self.assertIs(stt_ref_1, mock_stt)
        self.assertIs(stt_ref_2, mock_stt)


class TestAudioDisconnectRecovery(unittest.TestCase):
    """Verify bounded async VoicePipeline restart on audio capture stream disconnect."""

    def test_reconnects_on_stream_disconnect_without_deadlock(self) -> None:
        class _RecoverableCapture(MockCaptureStub):
            def __init__(self) -> None:
                super().__init__()
                self.start_count = 0
                self.has_stream_error = False
                self.last_stream_error: str | None = None

            def start(self) -> None:
                self.start_count += 1
                self.has_stream_error = False
                self.last_stream_error = None
                self.is_running = True

        cap = _RecoverableCapture()
        cfg = VoicePipelineConfig(
            drain_on_shutdown=False,
            reconnect_backoff_s=0.02,
            max_reconnect_attempts=2,
        )
        pipeline = VoicePipeline(config=cfg, capture=cap, stt=MockSTT())  # type: ignore[arg-type]
        pipeline.start()
        try:
            self.assertEqual(cap.start_count, 1)
            cap.last_stream_error = "Simulated Bluetooth headset unplug"
            cap.has_stream_error = True

            deadline = time.perf_counter() + 2.0
            while pipeline.telemetry.device_reconnect_successes < 1 and time.perf_counter() < deadline:
                time.sleep(0.02)

            self.assertGreaterEqual(pipeline.telemetry.device_reconnect_attempts, 1)
            self.assertEqual(pipeline.telemetry.device_reconnect_successes, 1)
            self.assertEqual(pipeline.status, PipelineStatus.RUNNING)
            self.assertEqual(cap.start_count, 2)
        finally:
            pipeline.stop()

    def test_exhausted_reconnect_attempts_enter_error_state(self) -> None:
        class _FailingAfterFirstCapture(MockCaptureStub):
            def __init__(self) -> None:
                super().__init__()
                self.start_count = 0
                self.has_stream_error = False
                self.last_stream_error = "Hardware removed"

            def start(self) -> None:
                self.start_count += 1
                if self.start_count > 1:
                    raise RuntimeError("No audio input device available")
                self.is_running = True

        errors: list[Exception] = []
        cap = _FailingAfterFirstCapture()
        cfg = VoicePipelineConfig(
            drain_on_shutdown=False,
            reconnect_backoff_s=0.02,
            max_reconnect_attempts=2,
        )
        pipeline = VoicePipeline(
            config=cfg,
            capture=cap,  # type: ignore[arg-type]
            stt=MockSTT(),
            on_error=errors.append,
        )
        pipeline.start()
        try:
            cap.has_stream_error = True
            deadline = time.perf_counter() + 2.0
            while pipeline.status != PipelineStatus.ERROR and time.perf_counter() < deadline:
                time.sleep(0.02)

            self.assertEqual(pipeline.status, PipelineStatus.ERROR)
            self.assertEqual(pipeline.telemetry.device_reconnect_attempts, 2)
            self.assertEqual(pipeline.telemetry.device_reconnect_successes, 0)
            self.assertTrue(errors)
        finally:
            pipeline.stop()


if __name__ == "__main__":
    unittest.main()
