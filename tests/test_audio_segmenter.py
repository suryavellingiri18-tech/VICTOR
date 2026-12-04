"""Unit tests for VICTOR Audio Capture and VAD Segmenter Subsystems.

Phase 1.4A: Production Audio Capture & VAD Segmenter Verification.
Tests contracts, state machine transitions, pre-roll retention, hangover padding,
silence endpointing, transient suppression, max-duration safeguard, and hardware capture.
"""

from __future__ import annotations

import os
import unittest

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None  # type: ignore

if HAS_NUMPY:
    from core.audio.capture import MicrophoneCapture
    from core.audio.contracts import (
        AudioCaptureConfig,
        AudioContract,
        AudioSegment,
        CaptureTelemetry,
        VADConfig,
        VADState,
    )
    from core.audio.segmenter import AudioSegmenter
    from core.audio.vad import MockVAD, SileroVAD
else:
    def setUpModule():
        raise unittest.SkipTest("Audio dependencies (numpy) not installed in this Python environment.")


class TestAudioContracts(unittest.TestCase):
    """Verify audio contracts and configuration objects."""

    def test_audio_contract_constants(self) -> None:
        """Verify immutable audio specifications."""
        self.assertEqual(AudioContract.SAMPLE_RATE, 16000)
        self.assertEqual(AudioContract.CHANNELS, 1)
        self.assertEqual(AudioContract.SAMPLE_WIDTH_BYTES, 2)
        self.assertEqual(AudioContract.FRAME_SAMPLES, 512)
        self.assertEqual(AudioContract.FRAME_DURATION_MS, 32.0)
        self.assertEqual(AudioContract.FRAME_BYTES, 1024)

    def test_audio_segment_immutability(self) -> None:
        """Verify AudioSegment is a frozen dataclass."""
        audio_data = np.zeros(512, dtype=np.int16)
        segment = AudioSegment(
            segment_id="test_seg_01",
            audio_pcm=audio_data,
            sample_rate=16000,
            duration_seconds=0.032,
            start_timestamp=100.0,
            end_timestamp=100.032,
            vad_confidence_avg=0.85,
            active_speech_duration=0.032,
            num_samples=512,
        )
        self.assertEqual(segment.segment_id, "test_seg_01")
        self.assertEqual(segment.num_samples, 512)
        with self.assertRaises((AttributeError, TypeError)):
            # Frozen dataclass should reject attribute mutation
            segment.segment_id = "mutated"  # type: ignore

    def test_telemetry_calculations(self) -> None:
        """Verify telemetry counter updates and average latency math."""
        telemetry = CaptureTelemetry()
        self.assertEqual(telemetry.average_vad_latency_ms, 0.0)

        telemetry.vad_inference_count = 10
        telemetry.vad_total_time_ms = 1.5
        self.assertAlmostEqual(telemetry.average_vad_latency_ms, 0.15)

        as_dict = telemetry.to_dict()
        self.assertEqual(as_dict["vad_inference_count"], 10)
        self.assertEqual(as_dict["average_vad_latency_ms"], 0.15)

    def test_default_vad_configuration_matches_architecture(self) -> None:
        """Verify VADConfig defaults adhere to audited architectural findings."""
        config = VADConfig()
        self.assertEqual(config.onset_threshold, 0.50)
        self.assertEqual(config.drop_threshold, 0.35)
        self.assertEqual(config.onset_confirmation_frames, 3)  # 96 ms
        self.assertEqual(config.pre_speech_frames, 10)          # 320 ms (~300 ms)
        self.assertEqual(config.hangover_frames, 14)            # 448 ms (~450 ms)
        self.assertEqual(config.silence_timeout_frames, 21)     # 672 ms (~650 ms)
        self.assertEqual(config.min_speech_duration_s, 0.20)    # 200 ms
        self.assertEqual(config.max_utterance_duration_s, 15.0) # 15 seconds


class TestVADEngines(unittest.TestCase):
    """Verify MockVAD and SileroVAD behavior."""

    def test_mock_vad_behavior(self) -> None:
        """Verify MockVAD returns configured probabilities sequentially."""
        vad = MockVAD(probabilities=[0.1, 0.6, 0.9])
        frame = np.zeros(512, dtype=np.int16)
        self.assertEqual(vad.process_frame(frame), 0.1)
        self.assertEqual(vad.process_frame(frame), 0.6)
        self.assertEqual(vad.process_frame(frame), 0.9)
        self.assertEqual(vad.process_frame(frame), 0.9)  # Repeats last

        vad.reset()
        self.assertEqual(vad.reset_count, 1)

    def test_silero_vad_real_inference(self) -> None:
        """Verify real Silero VAD v5 ONNX model inference if available."""
        model_path = os.path.join("models", "silero_vad.onnx")
        if not os.path.isfile(model_path):
            model_path = os.path.join("scratch", "audio_benchmark", "silero_vad.onnx")
        if not os.path.isfile(model_path):
            self.skipTest(f"Silero model not found at {model_path}")

        try:
            vad = SileroVAD(model_path=model_path)
        except ImportError:
            self.skipTest("onnxruntime not installed in this environment")

        frame = np.zeros(512, dtype=np.int16)
        prob = vad.process_frame(frame)
        self.assertIsInstance(prob, float)
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        vad.reset()
        vad.close()


class TestMicrophoneCaptureQueue(unittest.TestCase):
    """Verify queue behavior, telemetry, and non-blocking callback of MicrophoneCapture."""

    def test_queue_overflow_tracking(self) -> None:
        """Verify that when queue fills, drops are explicitly tracked in telemetry."""
        config = AudioCaptureConfig(queue_size=5)
        capture = MicrophoneCapture(config=config)

        # Simulate callback pushing 7 frames into queue of size 5
        fake_data = np.zeros((512, 1), dtype=np.int16)
        for _ in range(7):
            capture._audio_callback(fake_data, 512, None, None)

        self.assertEqual(capture.telemetry.frames_captured, 7)
        self.assertEqual(capture.telemetry.samples_captured, 7 * 512)
        self.assertEqual(capture.telemetry.queue_full_drops, 2)
        self.assertEqual(capture.queue.qsize(), 5)


class TestAudioSegmenterStateMachine(unittest.TestCase):
    """Verify the VAD state machine under controlled synthetic frame sequences."""

    def setUp(self) -> None:
        self.config = VADConfig(
            onset_threshold=0.50,
            drop_threshold=0.35,
            onset_confirmation_frames=3,
            pre_speech_frames=5,       # 5 frames pre-roll
            hangover_frames=4,         # 4 frames hangover padding
            silence_timeout_frames=8,  # 8 frames silence endpoint
            min_speech_duration_s=0.15,# 150 ms (at least ~5 speech frames)
            max_utterance_duration_s=5.0,
        )

    def test_speech_onset_and_pre_roll_retention(self) -> None:
        """Verify pre-speech frames are prepended upon confirmed speech onset."""
        # 4 frames of silence (0.05), followed by 3 frames of speech (0.80)
        probs = [0.05, 0.05, 0.05, 0.05, 0.80, 0.85, 0.90]
        vad = MockVAD(probabilities=probs)
        segmenter = AudioSegmenter(vad=vad, config=self.config)

        frame = np.ones(512, dtype=np.int16)
        for p in probs:
            segmenter.process_frame(frame)

        # After 3 frames of speech, state should transition to IN_SPEECH
        self.assertEqual(segmenter.state, VADState.IN_SPEECH)
        # Pre-roll (4 frames) should be prepended into accumulated frames
        # Plus the frame that confirmed onset = at least 4 frames
        self.assertGreaterEqual(len(segmenter._accumulated_frames), 4)

    def test_complete_utterance_and_hangover_trimming(self) -> None:
        """Verify full lifecycle: onset -> in_speech -> endpointing -> finalized with hangover."""
        # Pre-roll silence: 4 frames (0.05)
        # Speech onset: 3 frames (0.80)
        # Sustained speech: 5 frames (0.75)
        # Silence endpointing: 8 frames (0.05)
        # Total frames = 4 + 3 + 5 + 8 = 20 frames
        probs = [0.05] * 4 + [0.80] * 3 + [0.75] * 5 + [0.05] * 8
        vad = MockVAD(probabilities=probs)
        segmenter = AudioSegmenter(vad=vad, config=self.config)

        frames = [np.full(512, i, dtype=np.int16) for i in range(len(probs))]
        segments = segmenter.process_offline_frames(frames)

        self.assertEqual(len(segments), 1)
        seg = segments[0]
        self.assertIsInstance(seg, AudioSegment)
        self.assertGreater(seg.duration_seconds, 0.0)
        self.assertGreater(seg.active_speech_duration, 0.15)
        self.assertEqual(segmenter.state, VADState.SILENCE_TRACKING)
        self.assertEqual(segmenter.telemetry.segments_emitted, 1)

        # Check hangover trimming:
        # Pre-buffer was bounded to 5 frames, so initial 2 frames were rolled out.
        # Total accumulated before trim = 18 frames (5 pre-roll/onset + 5 speech + 8 silence).
        # We had 8 silence frames during endpointing.
        # Hangover is configured to 4 frames.
        # Excess silence = 8 - 4 = 4 frames trimmed.
        # Kept frames = 18 - 4 = 14 frames (7168 samples).
        expected_samples = 14 * 512
        self.assertEqual(seg.num_samples, expected_samples)

    def test_transient_noise_rejection(self) -> None:
        """Verify short transient sounds (< min_speech_duration_s) are discarded."""
        # 3 frames onset + only 1 frame speech = 4 speech frames * 32ms = 128ms < 150ms
        probs = [0.80] * 3 + [0.80] * 1 + [0.05] * 8
        vad = MockVAD(probabilities=probs)
        segmenter = AudioSegmenter(vad=vad, config=self.config)

        frames = [np.zeros(512, dtype=np.int16) for _ in range(len(probs))]
        segments = segmenter.process_offline_frames(frames)

        # Should be dropped because active speech < 150 ms
        self.assertEqual(len(segments), 0)
        self.assertEqual(segmenter.telemetry.segments_dropped_too_short, 1)
        self.assertEqual(segmenter.state, VADState.SILENCE_TRACKING)

    def test_speech_resumed_during_endpointing(self) -> None:
        """Verify user speaking again during endpointing cancels silence timer."""
        # 3 onset frames + 4 speech frames
        # 3 silence frames (triggers ENDPOINTING)
        # 1 speech frame (resumes to IN_SPEECH)
        probs = [0.80] * 3 + [0.70] * 4 + [0.05] * 3 + [0.85] * 1
        vad = MockVAD(probabilities=probs)
        segmenter = AudioSegmenter(vad=vad, config=self.config)

        frame = np.zeros(512, dtype=np.int16)
        for i, p in enumerate(probs):
            segmenter.process_frame(frame)
            if i == 9:  # after 3 silence frames
                self.assertEqual(segmenter.state, VADState.ENDPOINTING)

        # After last speech frame, state should be back to IN_SPEECH
        self.assertEqual(segmenter.state, VADState.IN_SPEECH)

    def test_max_utterance_duration_cutoff(self) -> None:
        """Verify segment is forced to finalize if it exceeds max_utterance_duration_s."""
        # Set max duration to 0.25s (~8 frames)
        custom_config = VADConfig(
            onset_threshold=0.50,
            drop_threshold=0.35,
            onset_confirmation_frames=2,
            pre_speech_frames=2,
            min_speech_duration_s=0.10,
            max_utterance_duration_s=0.25,  # ~8 frames cutoff
        )
        # Continuous speech
        probs = [0.90] * 15
        vad = MockVAD(probabilities=probs)
        segmenter = AudioSegmenter(vad=vad, config=custom_config)

        frames = [np.zeros(512, dtype=np.int16) for _ in range(len(probs))]
        segments = segmenter.process_offline_frames(frames)

        self.assertGreaterEqual(len(segments), 1)
        self.assertEqual(segmenter.telemetry.segments_emitted, 1)


class TestRealCorpusReplay(unittest.TestCase):
    """Replay an actual verified human recording through AudioSegmenter + SileroVAD."""

    def test_replay_cmd_01_open_browser(self) -> None:
        import wave
        wav_path = os.path.join("tests", "fixtures", "cmd_01_open_browser.wav")
        if not os.path.isfile(wav_path):
            wav_path = os.path.join(
                "scratch", "stt_benchmark", "corpus", "human_recordings", "cmd_01_open_browser.wav"
            )
        if not os.path.isfile(wav_path):
            self.skipTest(f"Corpus file not found at {wav_path}")

        try:
            vad = SileroVAD()
        except Exception as exc:
            self.skipTest(f"Cannot initialize SileroVAD: {exc}")

        with wave.open(wav_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            audio = np.frombuffer(raw, dtype=np.int16)

        # 512-sample chunks
        chunks = [audio[i : i + 512] for i in range(0, len(audio) - 512 + 1, 512)]
        # Append 25 frames of silence to trigger endpointing
        chunks.extend([np.zeros(512, dtype=np.int16) for _ in range(25)])

        segmenter = AudioSegmenter(vad=vad)
        segments = segmenter.process_offline_frames(chunks)

        self.assertEqual(len(segments), 1)
        seg = segments[0]
        self.assertGreater(seg.duration_seconds, 1.0)
        self.assertGreater(seg.active_speech_duration, 0.5)
        self.assertGreater(seg.vad_confidence_avg, 0.5)
        segmenter.stop()


if __name__ == "__main__":
    unittest.main()
