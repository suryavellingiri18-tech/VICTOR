"""Stage 6A tests for KokoroOnnxTTS, sentence chunking, CPU execution, and TTS factory fallback."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import types
import threading
import time
import unittest
from unittest import mock

import numpy as np

from core.assistant import sanitize_for_tts
from core.audio import (
    BaseTTS,
    KokoroOnnxTTS,
    TTSConfig,
    create_tts_engine,
    infer_kokoro_lang,
    split_sentences,
)
from core.main import build_arg_parser


class _FakeSynth:
    def __init__(self, sample_rate: int = 24000, samples_per_chunk: int = 1200) -> None:
        self.sample_rate = sample_rate
        self.samples_per_chunk = samples_per_chunk
        self.calls: list[dict[str, object]] = []

    def create(self, text: str, voice: str, speed: float, lang: str) -> tuple[np.ndarray, int]:
        self.calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
        samples = np.ones((self.samples_per_chunk,), dtype=np.float32) * 0.5
        return samples, self.sample_rate


class _FakeOutputStream:
    def __init__(self, *, samplerate: int, channels: int, dtype: str, on_write=None) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.on_write = on_write
        self.started = False
        self.stopped = False
        self.aborted = False
        self.closed = False
        self.blocks: list[np.ndarray] = []

    def start(self) -> None:
        self.started = True

    def write(self, block: np.ndarray) -> None:
        self.blocks.append(block.copy())
        if self.on_write is not None:
            self.on_write(block)

    def stop(self) -> None:
        self.stopped = True

    def abort(self) -> None:
        self.aborted = True

    def close(self) -> None:
        self.closed = True


class _FakeSoundDevice:
    def __init__(self, on_write=None) -> None:
        self.on_write = on_write
        self.streams: list[_FakeOutputStream] = []
        self.stop_calls = 0

    def OutputStream(self, *, samplerate: int, channels: int, dtype: str) -> _FakeOutputStream:
        stream = _FakeOutputStream(
            samplerate=samplerate,
            channels=channels,
            dtype=dtype,
            on_write=self.on_write,
        )
        self.streams.append(stream)
        return stream

    def stop(self) -> None:
        self.stop_calls += 1


class _FakeSapi:
    def __init__(self, config: TTSConfig | None = None) -> None:
        self.config = config or TTSConfig()
        self.stopped = False
        self.closed = False

    @property
    def is_speaking(self) -> bool:
        return False

    def speak(self, text: str) -> float:
        return 1.0

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class KokoroTTSTests(unittest.TestCase):
    def test_infer_kokoro_lang(self) -> None:
        self.assertEqual(infer_kokoro_lang("bm_george"), "en-gb")
        self.assertEqual(infer_kokoro_lang("bf_emma"), "en-gb")
        self.assertEqual(infer_kokoro_lang("am_michael"), "en-us")
        self.assertEqual(infer_kokoro_lang("af_sarah"), "en-us")
        self.assertEqual(infer_kokoro_lang(""), "en-us")

    def test_split_sentences_preserves_decimals_and_abbreviations(self) -> None:
        self.assertEqual(split_sentences("   "), [])
        chunks = split_sentences("Version 3.5 is ready! Mr. Stark, systems are nominal?\nNext line here.")
        self.assertEqual(
            chunks,
            [
                "Version 3.5 is ready!",
                "Mr. Stark, systems are nominal?",
                "Next line here.",
            ],
        )

    def test_kokoro_lookahead_sentence_playback_and_volume(self) -> None:
        synth = _FakeSynth(sample_rate=24000, samples_per_chunk=1800)
        sd = _FakeSoundDevice()
        tts = KokoroOnnxTTS(
            config=TTSConfig(volume=50),
            voice="bm_george",
            speed=1.1,
            synthesizer=synth,
            sd_module=sd,
            frame_ms=25,
        )
        self.assertIsInstance(tts, BaseTTS)
        self.assertEqual(tts.lang, "en-gb")
        self.assertFalse(tts.is_speaking)

        elapsed_ms = tts.speak("First sentence. Second sentence! Third line.")
        self.assertGreaterEqual(elapsed_ms, 0.0)
        self.assertFalse(tts.is_speaking)
        self.assertEqual(
            [c["text"] for c in synth.calls],
            ["First sentence.", "Second sentence!", "Third line."],
        )
        self.assertTrue(all(c["voice"] == "bm_george" for c in synth.calls))
        self.assertTrue(all(c["lang"] == "en-gb" for c in synth.calls))
        self.assertEqual(len(sd.streams), 3)
        for stream in sd.streams:
            self.assertTrue(stream.started)
            self.assertTrue(stream.stopped)
            self.assertTrue(stream.closed)
            total_frames = sum(b.shape[0] for b in stream.blocks)
            self.assertEqual(total_frames, 1800)
            # 0.5 sample scaled by volume=50 -> 0.25
            self.assertTrue(np.allclose(stream.blocks[0], 0.25))

        tts.close()
        self.assertEqual(tts.speak("Should not play after close."), 0.0)

    def test_kokoro_mid_speech_stop_aborts_immediately_and_skips_remaining(self) -> None:
        synth = _FakeSynth(sample_rate=24000, samples_per_chunk=6000)
        first_chunk_played = threading.Event()

        def _on_write(_block: np.ndarray) -> None:
            first_chunk_played.set()
            time.sleep(0.02)

        sd = _FakeSoundDevice(on_write=_on_write)
        tts = KokoroOnnxTTS(
            voice="am_michael",
            synthesizer=synth,
            sd_module=sd,
            frame_ms=25,
        )

        speak_thread = threading.Thread(
            target=tts.speak,
            args=("Sentence one takes a bit. Sentence two. Sentence three. Sentence four.",),
            daemon=True,
        )
        speak_thread.start()
        self.assertTrue(first_chunk_played.wait(timeout=2.0))
        tts.stop()
        speak_thread.join(timeout=2.0)

        self.assertFalse(speak_thread.is_alive())
        self.assertFalse(tts.is_speaking)
        self.assertGreaterEqual(sd.stop_calls, 1)
        self.assertTrue(any(s.aborted for s in sd.streams))
        self.assertLess(len(sd.streams), 4)

    def test_kokoro_enforces_cpu_execution_provider(self) -> None:
        recorded_providers: list[list[str]] = []

        class _FakeSession:
            pass

        def _fake_session_factory(path: str, providers: list[str] | None = None) -> _FakeSession:
            recorded_providers.append(list(providers or []))
            return _FakeSession()

        with tempfile.TemporaryDirectory() as tmp:
            m_path = Path(tmp) / "kokoro-v1.0.int8.onnx"
            v_path = Path(tmp) / "voices-v1.0.bin"
            m_path.write_bytes(b"onnx-bytes")
            v_path.write_bytes(b"voices-bytes")

            fake_synth = _FakeSynth()
            from_sess_calls: list[tuple[object, str]] = []

            class _FakeKokoroCls:
                @staticmethod
                def from_session(session: object, voices_path: str) -> _FakeSynth:
                    from_sess_calls.append((session, voices_path))
                    return fake_synth

            fake_kokoro_mod = types.SimpleNamespace(Kokoro=_FakeKokoroCls)
            with mock.patch.dict(sys.modules, {"kokoro_onnx": fake_kokoro_mod}):
                tts = KokoroOnnxTTS(
                    models_dir=tmp,
                    session_factory=_fake_session_factory,
                    sd_module=_FakeSoundDevice(),
                )
                self.assertEqual(recorded_providers, [["CPUExecutionProvider"]])
                self.assertEqual(len(from_sess_calls), 1)
                self.assertEqual(from_sess_calls[0][1], str(v_path))
                self.assertEqual(tts.model_path, m_path)
                self.assertEqual(tts.voices_path, v_path)

    def test_create_tts_engine_selection_and_safe_fallback(self) -> None:
        class _DummyKokoro:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs
                self.voice = kwargs.get("voice") or "bm_george"
                self.speed = kwargs.get("speed") or 1.05

        engine_auto = create_tts_engine(
            engine="auto",
            config=TTSConfig(voice_name=""),
            voice="bm_lewis",
            kokoro_cls=_DummyKokoro,
            sapi_cls=_FakeSapi,
        )
        self.assertIsInstance(engine_auto, _DummyKokoro)
        self.assertEqual(engine_auto.voice, "bm_lewis")

        engine_sapi = create_tts_engine(
            engine="sapi",
            config=TTSConfig(voice_name="Microsoft David Desktop"),
            voice="bm_george",
            kokoro_cls=_DummyKokoro,
            sapi_cls=_FakeSapi,
        )
        self.assertIsInstance(engine_sapi, _FakeSapi)
        self.assertEqual(engine_sapi.config.voice_name, "Microsoft David Desktop")

        def _failing_kokoro(**_kwargs):
            raise FileNotFoundError("Missing kokoro model")

        engine_fallback = create_tts_engine(
            engine="auto",
            config=TTSConfig(voice_name="Microsoft Zira Desktop"),
            voice="af_sarah",
            kokoro_cls=_failing_kokoro,
            sapi_cls=_FakeSapi,
        )
        self.assertIsInstance(engine_fallback, _FakeSapi)
        # Fallback must preserve SAPI voice_name rather than overwriting with Kokoro voice
        self.assertEqual(engine_fallback.config.voice_name, "Microsoft Zira Desktop")

        with mock.patch.dict(os.environ, {"VICTOR_TTS_ENGINE": "sapi"}, clear=False):
            env_sapi = create_tts_engine(kokoro_cls=_DummyKokoro, sapi_cls=_FakeSapi)
            self.assertIsInstance(env_sapi, _FakeSapi)

    def test_sanitize_for_tts_and_cli_flags(self) -> None:
        cleaned = sanitize_for_tts("**All systems nominal!** See `core/main.py` — 99.4% ready.")
        chunks = split_sentences(cleaned)
        self.assertTrue(len(chunks) >= 1)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("`", cleaned)

        parser = build_arg_parser()
        args = parser.parse_args(["--voice", "--tts-engine", "kokoro", "--tts-voice", "bm_lewis"])
        self.assertTrue(args.voice)
        self.assertEqual(args.tts_engine, "kokoro")
        self.assertEqual(args.tts_voice, "bm_lewis")


if __name__ == "__main__":
    unittest.main()
