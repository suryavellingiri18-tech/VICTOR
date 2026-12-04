"""Unit tests for VICTOR Speech-to-Text (STT) Subsystem.

Phase 1.4B: Production STT Integration.
Tests AudioSegment validation, PCM conversion, silent segment suppression,
STTResult immutability, timestamp preservation, MockSTT, FasterWhisperSTT loading,
CPU fallback, and real recorded corpus transcription.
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
    from core.audio.contracts import AudioContract, AudioSegment, STTConfig, STTResult
    from core.audio.stt import BaseSTT, FasterWhisperSTT, MockSTT
else:
    def setUpModule():
        raise unittest.SkipTest("Audio dependencies (numpy) not installed in this Python environment.")


class TestSTTContracts(unittest.TestCase):
    """Verify STT configuration defaults and STTResult contract immutability."""

    def test_stt_config_defaults(self) -> None:
        """Verify STTConfig defaults match audited architectural decisions (ADR-V02)."""
        config = STTConfig()
        self.assertEqual(config.model_size_or_path, "base.en")
        self.assertEqual(config.device, "cuda")
        self.assertEqual(config.compute_type, "float16")
        self.assertEqual(config.language, "en")
        self.assertEqual(config.beam_size, 1)
        self.assertEqual(config.temperature, 0.0)
        self.assertTrue(config.fallback_to_cpu)
        self.assertTrue(config.local_files_only)
        self.assertIn("Hey Victor", config.initial_prompt)

    def test_stt_result_immutability(self) -> None:
        """Verify STTResult is a frozen dataclass with all required fields."""
        result = STTResult(
            segment_id="seg_test_123",
            raw_text="Open the browser.",
            cleaned_text="Open the browser.",
            language="en",
            language_probability=0.985,
            inference_duration_ms=115.4,
            device_used="cuda",
            compute_type_used="float16",
            vram_used_mb=747.0,
            active_speech_duration=1.2,
            start_timestamp=10.0,
            end_timestamp=11.2,
        )
        self.assertEqual(result.segment_id, "seg_test_123")
        self.assertEqual(result.raw_text, "Open the browser.")
        self.assertEqual(result.device_used, "cuda")
        with self.assertRaises((AttributeError, TypeError)):
            result.raw_text = "mutated"  # type: ignore


class TestMockSTTEngine(unittest.TestCase):
    """Verify MockSTT behavior and contract validation without Faster-Whisper."""

    def setUp(self) -> None:
        self.mock_stt = MockSTT(response_text="test command executed")

    def test_transcribe_valid_segment(self) -> None:
        """Verify MockSTT transcribes an AudioSegment and preserves metadata."""
        audio = np.zeros(16000, dtype=np.int16)
        segment = AudioSegment(
            segment_id="seg_mock_001",
            audio_pcm=audio,
            sample_rate=16000,
            duration_seconds=1.0,
            start_timestamp=5.0,
            end_timestamp=6.0,
            active_speech_duration=0.8,
            num_samples=16000,
        )
        res = self.mock_stt.transcribe(segment)
        self.assertEqual(res.segment_id, "seg_mock_001")
        self.assertEqual(res.raw_text, "test command executed")
        self.assertEqual(res.start_timestamp, 5.0)
        self.assertEqual(res.end_timestamp, 6.0)
        self.assertEqual(res.active_speech_duration, 0.8)
        self.assertEqual(res.device_used, "mock")

    def test_reject_non_audiosegment(self) -> None:
        """Verify TypeError is raised when input is not an AudioSegment."""
        with self.assertRaises(TypeError):
            self.mock_stt.transcribe("invalid_string_not_segment")  # type: ignore

    def test_reject_empty_pcm(self) -> None:
        """Verify ValueError is raised when AudioSegment contains empty pcm."""
        segment = AudioSegment(
            segment_id="seg_empty",
            audio_pcm=np.array([], dtype=np.int16),
            num_samples=0,
        )
        with self.assertRaises(ValueError):
            self.mock_stt.transcribe(segment)

    def test_close_behavior(self) -> None:
        """Verify MockSTT rejects calls after being closed."""
        self.mock_stt.close()
        self.assertTrue(self.mock_stt.is_closed)
        segment = AudioSegment(
            segment_id="seg_closed",
            audio_pcm=np.zeros(512, dtype=np.int16),
        )
        with self.assertRaises(RuntimeError):
            self.mock_stt.transcribe(segment)


class TestFasterWhisperValidation(unittest.TestCase):
    """Verify AudioSegment validation and PCM conversion in FasterWhisperSTT."""

    def test_missing_model_directory_raises(self) -> None:
        """Verify FileNotFoundError is raised if configured model directory does not exist."""
        config = STTConfig(models_dir="nonexistent/directory/path/stt")
        with self.assertRaises(FileNotFoundError):
            FasterWhisperSTT(config=config)

    def test_pcm_conversion_int16_to_float32(self) -> None:
        """Verify signed PCM16 is scaled accurately to [-1.0, 1.0] float32."""
        # Test helper method directly without initializing heavy model
        stt = FasterWhisperSTT.__new__(FasterWhisperSTT)
        pcm_int16 = np.array([-32768, 0, 16384, 32767], dtype=np.int16)
        segment = AudioSegment(segment_id="seg_conv", audio_pcm=pcm_int16)

        float_audio = stt._convert_pcm_to_float32(segment)
        self.assertEqual(float_audio.dtype, np.float32)
        self.assertAlmostEqual(float_audio[0], -1.0, places=3)
        self.assertAlmostEqual(float_audio[1], 0.0, places=3)
        self.assertAlmostEqual(float_audio[2], 0.5, places=3)
        self.assertAlmostEqual(float_audio[3], 1.0, places=2)

    def test_pcm_conversion_float32_clipping(self) -> None:
        """Verify float32 audio outside [-1.0, 1.0] is clipped safely."""
        stt = FasterWhisperSTT.__new__(FasterWhisperSTT)
        float_in = np.array([-2.5, -0.5, 0.5, 3.0], dtype=np.float32)
        segment = AudioSegment(segment_id="seg_clip", audio_pcm=float_in)

        float_out = stt._convert_pcm_to_float32(segment)
        self.assertEqual(float_out.dtype, np.float32)
        self.assertEqual(float_out[0], -1.0)
        self.assertEqual(float_out[3], 1.0)


class TestRealFasterWhisperInference(unittest.TestCase):
    """Verify real Faster-Whisper inference using local pre-downloaded model."""

    @classmethod
    def setUpClass(cls) -> None:
        try:
            import faster_whisper
            cls.has_faster_whisper = True
        except ImportError:
            cls.has_faster_whisper = False

        cls.model_available = any(
            os.path.isdir(d) and any("base.en" in e for e in os.listdir(d))
            for d in (os.path.join("models"), os.path.join("scratch", "stt_benchmark", "models"))
        )

    def setUp(self) -> None:
        if not self.has_faster_whisper:
            self.skipTest("faster-whisper not installed in this environment.")
        if not self.model_available:
            self.skipTest("Pre-downloaded base.en model not found in models/ or scratch/stt_benchmark/models.")

    def test_silent_audio_suppression(self) -> None:
        """Verify that pure silence returns empty text without hallucinating loop tokens."""
        stt = FasterWhisperSTT()
        silent_audio = np.zeros(16000, dtype=np.int16)
        segment = AudioSegment(
            segment_id="seg_silent",
            audio_pcm=silent_audio,
            duration_seconds=1.0,
        )
        res = stt.transcribe(segment)
        self.assertEqual(res.raw_text, "")
        self.assertEqual(res.cleaned_text, "")
        self.assertEqual(res.inference_duration_ms, 0.0)
        stt.close()

    def test_real_recorded_wav_transcription(self) -> None:
        """Verify transcription of an existing recorded WAV sample (cmd_01_open_browser.wav)."""
        import wave

        wav_path = os.path.join("tests", "fixtures", "cmd_01_open_browser.wav")
        if not os.path.isfile(wav_path):
            wav_path = os.path.join(
                "scratch", "stt_benchmark", "corpus", "human_recordings", "cmd_01_open_browser.wav"
            )
        if not os.path.isfile(wav_path):
            self.skipTest(f"Corpus recording not found at {wav_path}")

        with wave.open(wav_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            audio_int16 = np.frombuffer(raw, dtype=np.int16)

        stt = FasterWhisperSTT()

        segment = AudioSegment(
            segment_id="seg_test_real_01",
            audio_pcm=audio_int16,
            duration_seconds=len(audio_int16) / 16000.0,
            start_timestamp=100.0,
            end_timestamp=100.0 + (len(audio_int16) / 16000.0),
            active_speech_duration=1.2,
        )

        result = stt.transcribe(segment)

        # Assert result integrity
        self.assertEqual(result.segment_id, "seg_test_real_01")
        self.assertIn("open", result.cleaned_text.lower())
        self.assertIn("browser", result.cleaned_text.lower())
        self.assertEqual(result.language, "en")
        self.assertGreater(result.inference_duration_ms, 0.0)
        self.assertIn(result.device_used, ("cuda", "cpu"))
        self.assertIn(result.compute_type_used, ("float16", "int8"))
        self.assertEqual(result.start_timestamp, 100.0)

        stt.close()


if __name__ == "__main__":
    unittest.main()
