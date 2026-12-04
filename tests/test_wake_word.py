"""Offline unit and integration tests for VICTOR Wake-Word Detection.

Tests frame conservation, openWakeWord-compatible ONNX preprocessing shapes/dtypes,
detector reset, no-wake STT blocking, wake-triggered same-utterance command delivery,
cooldown, activation timeout, and stop/restart state reset without live microphone access.
"""

from __future__ import annotations

import os
import queue
import time
import unittest
from typing import Any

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
        STTResult,
        VADConfig,
        VoicePipelineConfig,
        WakeWordConfig,
        WakeWordEvent,
    )
    from core.audio.pipeline import VoicePipeline
    from core.audio.segmenter import AudioSegmenter
    from core.audio.stt import MockSTT
    from core.audio.vad import MockVAD
    from core.audio.wake import AudioFrameAssembler, MockWakeWord, OnnxWakeWord
else:
    def setUpModule() -> None:
        raise unittest.SkipTest("Audio dependencies (numpy) not installed in this Python environment.")


class _FakeCapture:
    """Thread-safe queue-backed capture stub for offline pipeline testing."""

    def __init__(self, queue_size: int = 200) -> None:
        self.queue: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
        self.telemetry = CaptureTelemetry()
        self.is_running = False
        self.start_calls = 0
        self.stop_calls = 0

    def start(self) -> None:
        self.is_running = True
        self.start_calls += 1

    def stop(self) -> None:
        self.is_running = False
        self.stop_calls += 1


class _RecordingSTT(MockSTT):
    """MockSTT that records every AudioSegment it receives."""

    def __init__(self, response_text: str = "open browser") -> None:
        super().__init__(response_text=response_text)
        self.received_segments: list[AudioSegment] = []

    def transcribe(self, segment: AudioSegment) -> STTResult:
        self.received_segments.append(segment)
        return super().transcribe(segment)


class TestAudioFrameAssembler(unittest.TestCase):
    """Verify 512 -> 1280 sample framing without sample loss, duplication, or reordering."""

    def test_exact_sample_conservation_and_order(self) -> None:
        assembler = AudioFrameAssembler(target_frame_size=1280, sample_rate=16000)
        total_chunks = 10  # 10 * 512 = 5120 = 4 * 1280 exact
        source = np.arange(total_chunks * 512, dtype=np.int16)

        emitted_blocks: list[np.ndarray] = []
        for i in range(total_chunks):
            chunk = source[i * 512 : (i + 1) * 512]
            emitted_blocks.extend(assembler.process_chunk(chunk))

        self.assertEqual(len(emitted_blocks), 4)
        self.assertEqual(assembler.remainder_samples, 0)
        self.assertEqual(assembler.total_input_samples, 5120)
        self.assertEqual(assembler.total_output_samples, 5120)
        reconstructed = np.concatenate(emitted_blocks)
        np.testing.assert_array_equal(reconstructed, source)

    def test_remainder_carried_and_reset(self) -> None:
        assembler = AudioFrameAssembler(target_frame_size=1280, sample_rate=16000)
        c1 = np.ones(512, dtype=np.int16)
        c2 = np.full(512, 2, dtype=np.int16)
        self.assertEqual(len(assembler.process_chunk(c1)), 0)
        self.assertEqual(assembler.remainder_samples, 512)
        self.assertEqual(len(assembler.process_chunk(c2)), 0)
        self.assertEqual(assembler.remainder_samples, 1024)

        assembler.reset()
        self.assertEqual(assembler.remainder_samples, 0)
        self.assertEqual(assembler.total_input_samples, 0)
        self.assertEqual(assembler.total_output_samples, 0)


class TestOnnxWakeWordPreprocessing(unittest.TestCase):
    """Verify real ONNX preprocessing shapes, dtypes, and reset behavior."""

    def setUp(self) -> None:
        model_path = os.path.abspath(os.path.join("models", "hey_victor.onnx"))
        if not os.path.isfile(model_path):
            self.skipTest(f"Wake model not present: {model_path}")
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed in this environment")
        self.detector = OnnxWakeWord(WakeWordConfig(enabled=True, model_path=model_path))

    def tearDown(self) -> None:
        if hasattr(self, "detector"):
            self.detector.close()

    def test_preprocessing_shapes_dtypes_and_reset(self) -> None:
        # 1) Melspectrogram keeps int16 values unnormalized when cast to float32
        pcm = np.array([1000, -1000] * 640, dtype=np.int16)
        mel = self.detector._compute_melspectrogram(pcm)
        self.assertEqual(mel.dtype, np.float32)
        self.assertEqual(mel.ndim, 2)
        self.assertEqual(mel.shape[1], 32)

        # 2) Embedding model consumes [76, 32] -> (96,) float32
        mel_win = np.ones((76, 32), dtype=np.float32)
        emb = self.detector._compute_embedding(mel_win)
        self.assertEqual(emb.dtype, np.float32)
        self.assertEqual(emb.shape, (96,))

        # 3) Stream 512-sample chunks through full pipeline and verify warmup + valid score
        rng = np.random.default_rng(7)
        scores = []
        for _ in range(20):
            chunk = rng.integers(-500, 500, size=512, dtype=np.int16)
            score = self.detector.process_chunk(chunk)
            self.assertIsInstance(score, float)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            scores.append(score)

        # Warmup suppresses first 5 1280-sample blocks (first 12 512-sample chunks)
        self.assertEqual(scores[0], 0.0)
        self.assertEqual(self.detector.assembler.total_blocks_produced, 8)

        # 4) Reset clears rolling state deterministically
        self.detector.reset()
        self.assertEqual(self.detector.assembler.remainder_samples, 0)
        self.assertEqual(self.detector.assembler.total_input_samples, 0)
        self.assertEqual(len(self.detector._raw_data_buffer), 0)
        self.assertEqual(self.detector._blocks_scored, 0)
        self.assertEqual(self.detector._consecutive_hits, 0)
        self.assertEqual(self.detector._feature_buffer.shape, self.detector._baseline_features.shape)

    def test_consecutive_hits_debounce_and_reset(self) -> None:
        class _StubSession:
            def __init__(self, scores: list[float]) -> None:
                self._scores = list(scores)
                self._idx = 0

            def run(self, _outputs: Any, _inputs: Any) -> list[np.ndarray]:
                val = self._scores[self._idx]
                self._idx += 1
                return [np.array([[val]], dtype=np.float32)]

        det = OnnxWakeWord(
            WakeWordConfig(
                enabled=True,
                model_path=self.detector.model_path,
                threshold=0.50,
                consecutive_hits=2,
                warmup_frames=0,
            )
        )
        try:
            # Isolated single spike -> suppressed (0.0); next 2 consecutive hits -> triggers on 2nd
            det._classifier_session = _StubSession([0.85, 0.10, 0.72, 0.91])  # type: ignore[assignment]
            block = np.zeros(1280, dtype=np.int16)
            self.assertEqual(det.process_chunk(block), 0.0)
            self.assertEqual(det._consecutive_hits, 1)
            self.assertEqual(det.process_chunk(block), 0.0)
            self.assertEqual(det._consecutive_hits, 0)
            self.assertEqual(det.process_chunk(block), 0.0)
            self.assertEqual(det._consecutive_hits, 1)
            self.assertAlmostEqual(det.process_chunk(block), 0.91, places=5)
            det.reset()
            self.assertEqual(det._consecutive_hits, 0)
        finally:
            det.close()


class TestVoicePipelineWakeIntegration(unittest.TestCase):
    """Verify wake-word gating, single-reader frame routing, and lifecycle resets."""

    def _make_vad_sequence(self, n_speech: int = 10, n_silence: int = 22) -> list[float]:
        # 3 onset frames (>=0.50) + active speech + 22 silence frames (<0.35) to endpoint
        return [0.9] * n_speech + [0.05] * n_silence

    def test_wake_disabled_by_default(self) -> None:
        cfg = VoicePipelineConfig()
        self.assertFalse(cfg.wake.enabled)

    def test_no_wake_blocks_stt(self) -> None:
        vad_probs = self._make_vad_sequence(n_speech=10, n_silence=22)
        capture = _FakeCapture()
        vad = MockVAD(probabilities=vad_probs)
        stt = _RecordingSTT()
        wake = MockWakeWord(default_score=0.10)

        cfg = VoicePipelineConfig(
            wake=WakeWordConfig(enabled=True, threshold=0.50),
            vad=VADConfig(min_speech_duration_s=0.20),
            drain_on_shutdown=False,
        )
        segmenter = AudioSegmenter(capture=capture, vad=vad, config=cfg.vad)  # type: ignore
        pipeline = VoicePipeline(
            config=cfg, capture=capture, segmenter=segmenter, stt=stt, wake_detector=wake  # type: ignore
        )

        pipeline.start()
        try:
            # Segmenter worker must NOT run concurrently on capture.queue when wake mode is active
            self.assertIsNone(segmenter._worker_thread)

            for i in range(len(vad_probs)):
                capture.queue.put(np.full(512, i + 1, dtype=np.int16))

            deadline = time.perf_counter() + 2.0
            while pipeline.telemetry.segments_blocked_no_wake < 1 and time.perf_counter() < deadline:
                time.sleep(0.02)

            self.assertEqual(pipeline.telemetry.segments_blocked_no_wake, 1)
            self.assertEqual(pipeline.telemetry.wake_detections, 0)
            self.assertEqual(len(stt.received_segments), 0)
        finally:
            pipeline.close()

    def test_same_utterance_wake_preserves_command_audio(self) -> None:
        # Simulate "Hey Victor, open browser" in one continuous utterance (14 speech frames + 22 silence)
        vad_probs = self._make_vad_sequence(n_speech=14, n_silence=22)
        # Wake triggers on frame 6 (mid-utterance, after onset already started at frame 0..2)
        wake_scores = [0.05] * 6 + [0.92] + [0.05] * 30

        capture = _FakeCapture()
        vad = MockVAD(probabilities=vad_probs)
        stt = _RecordingSTT(response_text="hey victor open browser")
        wake = MockWakeWord(scores=wake_scores, default_score=0.05)
        wake_events: list[WakeWordEvent] = []

        cfg = VoicePipelineConfig(
            wake=WakeWordConfig(enabled=True, threshold=0.50, cooldown_s=1.5, activation_timeout_s=5.0),
            vad=VADConfig(min_speech_duration_s=0.20),
            drain_on_shutdown=False,
        )
        segmenter = AudioSegmenter(capture=capture, vad=vad, config=cfg.vad)  # type: ignore
        pipeline = VoicePipeline(
            config=cfg,
            capture=capture,
            segmenter=segmenter,
            stt=stt,
            wake_detector=wake,
            on_wake=wake_events.append,
        )

        pipeline.start()
        try:
            for i in range(len(vad_probs)):
                capture.queue.put(np.full(512, i + 10, dtype=np.int16))

            result = pipeline.get_transcript(timeout=2.0)
            self.assertIsNotNone(result)
            self.assertEqual(len(wake_events), 1)
            self.assertAlmostEqual(wake_events[0].score, 0.92, places=3)
            self.assertEqual(len(stt.received_segments), 1)

            # Verify pre-trigger frames AND post-trigger command frames are preserved in the segment
            seg_pcm = stt.received_segments[0].audio_pcm
            unique_vals = set(np.unique(seg_pcm).tolist())
            self.assertIn(10, unique_vals)  # frame 0 (before wake trigger at frame 6)
            self.assertIn(20, unique_vals)  # frame 10 (command audio after wake trigger)
        finally:
            pipeline.close()

    def test_activation_timeout_and_stop_restart_reset(self) -> None:
        capture = _FakeCapture()
        vad = MockVAD(probabilities=[0.05])
        stt = _RecordingSTT()
        wake = MockWakeWord(scores=[0.90], default_score=0.05)

        cfg = VoicePipelineConfig(
            wake=WakeWordConfig(enabled=True, threshold=0.50, cooldown_s=1.5, activation_timeout_s=0.10),
            drain_on_shutdown=False,
        )
        segmenter = AudioSegmenter(capture=capture, vad=vad, config=cfg.vad)  # type: ignore
        pipeline = VoicePipeline(
            config=cfg, capture=capture, segmenter=segmenter, stt=stt, wake_detector=wake  # type: ignore
        )

        pipeline.start()
        try:
            capture.queue.put(np.zeros(512, dtype=np.int16))
            deadline = time.perf_counter() + 1.5
            while pipeline.telemetry.wake_timeouts < 1 and time.perf_counter() < deadline:
                time.sleep(0.02)

            self.assertEqual(pipeline.telemetry.wake_detections, 1)
            self.assertEqual(pipeline.telemetry.wake_timeouts, 1)
            self.assertFalse(pipeline._wake_activated)

            pipeline.restart()
            self.assertFalse(pipeline._wake_activated)
            self.assertEqual(pipeline._wake_cooldown_until_mono, 0.0)
            self.assertGreaterEqual(wake.reset_count, 2)
        finally:
            pipeline.close()

    def test_in_progress_segment_finishing_after_timeout_is_accepted(self) -> None:
        """Case 1: Wake triggers during a speech segment that ends after activation_timeout_s."""
        vad_probs = self._make_vad_sequence(n_speech=10, n_silence=22)
        wake_scores = [0.05] * 4 + [0.95] + [0.05] * 30

        capture = _FakeCapture()
        vad = MockVAD(probabilities=vad_probs)
        stt = _RecordingSTT(response_text="long command")
        wake = MockWakeWord(scores=wake_scores, default_score=0.05)

        # Short activation timeout (0.08s) so the segment finishes AFTER timeout expires
        cfg = VoicePipelineConfig(
            wake=WakeWordConfig(enabled=True, threshold=0.50, cooldown_s=1.5, activation_timeout_s=0.08),
            vad=VADConfig(min_speech_duration_s=0.20),
            drain_on_shutdown=False,
        )
        segmenter = AudioSegmenter(capture=capture, vad=vad, config=cfg.vad)  # type: ignore
        pipeline = VoicePipeline(
            config=cfg, capture=capture, segmenter=segmenter, stt=stt, wake_detector=wake  # type: ignore
        )

        pipeline.start()
        try:
            # Feed speech onset + wake trigger (frames 0..8)
            for i in range(9):
                capture.queue.put(np.full(512, i + 1, dtype=np.int16))

            deadline = time.perf_counter() + 1.0
            while pipeline.telemetry.wake_detections < 1 and time.perf_counter() < deadline:
                time.sleep(0.01)
            self.assertEqual(pipeline.telemetry.wake_detections, 1)

            # Wait longer than activation_timeout_s (0.08s) while utterance is still in progress
            time.sleep(0.15)

            # Finish the utterance and endpoint it after timeout has passed
            for i in range(9, len(vad_probs)):
                capture.queue.put(np.full(512, i + 1, dtype=np.int16))

            result = pipeline.get_transcript(timeout=2.0)
            self.assertIsNotNone(result)
            self.assertEqual(len(stt.received_segments), 1)
            self.assertEqual(pipeline.telemetry.segments_blocked_no_wake, 0)
            # Single-command activation consumed & cooldown armed
            self.assertFalse(pipeline._wake_activated)
            self.assertGreater(pipeline._wake_cooldown_until_mono, time.perf_counter())
        finally:
            pipeline.close()

    def test_separate_segment_beginning_after_expiry_is_blocked(self) -> None:
        """Case 2: A separate speech segment starting after activation window expires is blocked."""
        vad_probs = [0.05, 0.05] + self._make_vad_sequence(n_speech=10, n_silence=22)
        wake_scores = [0.95] + [0.05] * 40

        capture = _FakeCapture()
        vad = MockVAD(probabilities=vad_probs)
        stt = _RecordingSTT(response_text="should be blocked")
        wake = MockWakeWord(scores=wake_scores, default_score=0.05)

        cfg = VoicePipelineConfig(
            wake=WakeWordConfig(enabled=True, threshold=0.50, cooldown_s=1.5, activation_timeout_s=0.08),
            vad=VADConfig(min_speech_duration_s=0.20),
            drain_on_shutdown=False,
        )
        segmenter = AudioSegmenter(capture=capture, vad=vad, config=cfg.vad)  # type: ignore
        pipeline = VoicePipeline(
            config=cfg, capture=capture, segmenter=segmenter, stt=stt, wake_detector=wake  # type: ignore
        )

        pipeline.start()
        try:
            # Trigger wake during silence (SILENCE_TRACKING)
            capture.queue.put(np.zeros(512, dtype=np.int16))
            capture.queue.put(np.zeros(512, dtype=np.int16))

            deadline = time.perf_counter() + 1.0
            while pipeline.telemetry.wake_timeouts < 1 and time.perf_counter() < deadline:
                time.sleep(0.01)
            self.assertEqual(pipeline.telemetry.wake_timeouts, 1)

            # Now feed a new speech segment that starts AFTER the activation window expired
            for i in range(2, len(vad_probs)):
                capture.queue.put(np.full(512, i + 1, dtype=np.int16))

            deadline = time.perf_counter() + 2.0
            while pipeline.telemetry.segments_blocked_no_wake < 1 and time.perf_counter() < deadline:
                time.sleep(0.02)

            self.assertEqual(pipeline.telemetry.segments_blocked_no_wake, 1)
            self.assertEqual(len(stt.received_segments), 0)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
