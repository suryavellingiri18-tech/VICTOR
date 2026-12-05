"""Offline unit and integration tests for Stage 2B VictorAssistant & Local TTS.

Verifies end-to-end STTResult -> IntentRouter -> ReflexDispatcher -> MockTTS flow,
half-duplex echo/self-trigger suppression across --wake and --no-wake frame paths,
WindowsSapiTTS Base64 worker protocol, and --voice CLI graceful Ctrl+C shutdown.
"""

from __future__ import annotations

import base64
import io
import queue
import threading
import time
import unittest
from typing import Any

import numpy as np

from core.assistant import TurnMetrics, VictorAssistant, sanitize_for_tts
from core.audio.contracts import (
    AudioSegment,
    CaptureTelemetry,
    STTResult,
    TTSConfig,
    VADConfig,
    VoicePipelineConfig,
    WakeWordConfig,
)
from core.audio.pipeline import VoicePipeline
from core.audio.segmenter import AudioSegmenter
from core.audio.stt import BaseSTT, MockSTT
from core.audio.tts import MockTTS, WindowsSapiTTS
from core.audio.vad import MockVAD
from core.audio.wake import MockWakeWord
from core.main import build_arg_parser, run_voice_cli
from core.reflex import MockWindowBackend, ReflexDispatcher, WindowControlHandler


class _FakeCapture:
    def __init__(self, queue_size: int = 200) -> None:
        self.queue: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
        self.telemetry = CaptureTelemetry()
        self.is_running = False

    def start(self) -> None:
        self.is_running = True

    def stop(self) -> None:
        self.is_running = False


class _ScriptedSTT(BaseSTT):
    """STT mock emitting a predetermined sequence of transcripts."""

    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self._idx = 0
        self.calls = 0
        self.closed = False

    def transcribe(self, segment: AudioSegment) -> STTResult:
        self.calls += 1
        text = self._texts[self._idx] if self._idx < len(self._texts) else ""
        if self._idx < len(self._texts):
            self._idx += 1
        return STTResult(
            segment_id=segment.segment_id,
            raw_text=text,
            cleaned_text=text,
            language="en",
            language_probability=0.99,
            inference_duration_ms=12.5,
            device_used="cpu",
            compute_type_used="int8",
        )

    def close(self) -> None:
        self.closed = True


class _FakePopenProc:
    """Simulated PowerShell System.Speech worker subprocess."""

    def __init__(self) -> None:
        self.stdin_writes: list[str] = []
        self.terminated = False
        self.killed = False
        self._rc: int | None = None
        self._line_queue: queue.Queue[str] = queue.Queue()
        self._line_queue.put("READY\n")

        self.stdin = self
        self.stdout = self
        self.stderr = io.StringIO("")

    def write(self, data: str) -> int:
        self.stdin_writes.append(data)
        if data.startswith("SPEAK "):
            self._line_queue.put("DONE\n")
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> str:
        return self._line_queue.get(timeout=2.0)

    def poll(self) -> int | None:
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        self._rc = 0
        self._line_queue.put("")

    def wait(self, timeout: float | None = None) -> int:
        return 0 if self._rc is None else self._rc

    def kill(self) -> None:
        self.killed = True
        self._rc = -9


class TestWindowsSapiTTSProtocol(unittest.TestCase):
    """Verify Base64 worker IPC and interruptible stop() without OS audio hardware."""

    def test_speak_encodes_base64_and_stop_terminates_worker(self) -> None:
        procs: list[_FakePopenProc] = []

        def fake_popen(*_args: Any, **_kwargs: Any) -> _FakePopenProc:
            p = _FakePopenProc()
            procs.append(p)
            return p

        tts = WindowsSapiTTS(config=TTSConfig(rate=2, volume=80), popen_factory=fake_popen)
        dur = tts.speak('Hello "Victor" $100')
        self.assertGreaterEqual(dur, 0.0)
        self.assertFalse(tts.is_speaking)
        self.assertEqual(len(procs), 1)

        sent = procs[0].stdin_writes[0]
        self.assertTrue(sent.startswith("SPEAK "))
        decoded = base64.b64decode(sent[len("SPEAK ") :].strip()).decode("utf-8")
        self.assertEqual(decoded, 'Hello "Victor" $100')

        tts.close()
        self.assertTrue(procs[0].terminated)


class TestVictorAssistantEndToEnd(unittest.TestCase):
    """Verify STTResult -> IntentRouter -> ReflexDispatcher -> MockTTS integration."""

    def setUp(self) -> None:
        self.capture = _FakeCapture()
        self.vad = MockVAD(probabilities=[0.1])
        self.stt = MockSTT()
        self.pipeline = VoicePipeline(
            config=VoicePipelineConfig(drain_on_shutdown=False),
            capture=self.capture,  # type: ignore[arg-type]
            segmenter=AudioSegmenter(capture=self.capture, vad=self.vad),  # type: ignore[arg-type]
            stt=self.stt,
        )
        self.window_backend = MockWindowBackend()
        self.dispatcher = ReflexDispatcher(
            window_handler=WindowControlHandler(backend=self.window_backend)
        )
        self.tts = MockTTS()
        self.assistant = VictorAssistant(
            pipeline=self.pipeline,
            dispatcher=self.dispatcher,
            tts=self.tts,
            tts_config=TTSConfig(post_tts_cooldown_s=0.05),
        )

    def test_voiced_turns_math_window_snap_and_close_confirmation(self) -> None:
        turns = [
            ("seg_1", "what is 20 percent of 150"),
            ("seg_2", "snap chrome left"),
            ("seg_3", "close notepad"),
            ("seg_4", "yes"),
        ]
        for seg_id, text in turns:
            self.assistant._handle_transcript(
                STTResult(
                    segment_id=seg_id,
                    raw_text=text,
                    cleaned_text=text,
                    language="en",
                    language_probability=0.98,
                    inference_duration_ms=25.0,
                    device_used="cpu",
                    compute_type_used="int8",
                )
            )

        self.assertEqual(
            self.tts.spoken_texts,
            [
                "The result is 30.",
                "Snapped Google Chrome to the left.",
                "Confirm closing Notepad? Reply 'yes' or 'no'.",
                "Closed Notepad.",
            ],
        )
        self.assertEqual(self.window_backend.snapped.get(101), "left")
        self.assertNotIn(103, self.window_backend.windows)
        self.assertEqual(len(self.assistant.turn_history), 4)
        self.assertIsInstance(self.assistant.last_turn, TurnMetrics)
        self.assertGreaterEqual(self.assistant.last_turn.total_ms, 25.0)  # type: ignore[union-attr]

    def test_empty_transcript_ignored_without_tts(self) -> None:
        self.assistant._handle_transcript(
            STTResult(
                segment_id="seg_empty",
                raw_text="   ",
                cleaned_text="   ",
                language="en",
                language_probability=1.0,
                inference_duration_ms=0.0,
                device_used="cpu",
                compute_type_used="int8",
            )
        )
        self.assertEqual(self.tts.spoken_texts, [])
        self.assertEqual(len(self.assistant.turn_history), 0)


class TestHalfDuplexEchoGuard(unittest.TestCase):
    """Verify mic frames are suppressed during TTS and cooldown in both --wake and --no-wake."""

    def test_wake_mode_suppresses_frames_during_tts_and_resumes(self) -> None:
        # Frame sequence:
        # 1) Real user speech (6 speech + 22 silence) -> STT returns "what is 5 plus 5"
        # 2) While MockTTS is speaking, inject 10 echo frames -> must be suppressed
        # 3) After cooldown, real user speech (6 speech + 22 silence) -> STT returns "what is 2 plus 2"
        vad_probs = [0.9] * 6 + [0.05] * 22 + [0.9] * 6 + [0.05] * 22
        wake_scores = [0.95] + [0.05] * 27 + [0.95] + [0.05] * 40

        capture = _FakeCapture()
        vad = MockVAD(probabilities=vad_probs)
        stt = _ScriptedSTT(["what is 5 plus 5", "what is 2 plus 2"])
        wake = MockWakeWord(scores=wake_scores, default_score=0.05)

        cfg = VoicePipelineConfig(
            wake=WakeWordConfig(enabled=True, threshold=0.50, cooldown_s=0.05, activation_timeout_s=5.0),
            tts=TTSConfig(post_tts_cooldown_s=0.08),
            vad=VADConfig(min_speech_duration_s=0.10),
            drain_on_shutdown=False,
        )
        pipeline = VoicePipeline(
            config=cfg,
            capture=capture,  # type: ignore[arg-type]
            segmenter=AudioSegmenter(capture=capture, vad=vad, config=cfg.vad),  # type: ignore[arg-type]
            stt=stt,
            wake_detector=wake,
        )

        echo_injected = threading.Event()

        def on_speak_start(_text: str) -> None:
            if not echo_injected.is_set():
                echo_injected.set()
                # Inject frames while TTS is actively speaking (must be dropped before wake/VAD)
                for _ in range(10):
                    capture.queue.put(np.full(512, 77, dtype=np.int16))

        tts = MockTTS(speak_delay_s=0.12, on_speak_start=on_speak_start)
        assistant = VictorAssistant(pipeline=pipeline, tts=tts, tts_config=cfg.tts)

        assistant.start()
        try:
            # 1) First real utterance
            for _ in range(28):
                capture.queue.put(np.zeros(512, dtype=np.int16))

            deadline = time.perf_counter() + 2.0
            while len(assistant.turn_history) < 1 and time.perf_counter() < deadline:
                time.sleep(0.02)

            self.assertEqual(len(assistant.turn_history), 1)
            self.assertGreater(pipeline.telemetry.frames_suppressed_tts, 0)

            # Wait for 80ms post-TTS cooldown + 50ms wake cooldown to clear
            time.sleep(0.15)

            # 2) Second real utterance after cooldown clears
            for _ in range(28):
                capture.queue.put(np.zeros(512, dtype=np.int16))

            deadline = time.perf_counter() + 2.0
            while len(assistant.turn_history) < 2 and time.perf_counter() < deadline:
                time.sleep(0.02)

            self.assertEqual(stt.calls, 2)
            self.assertEqual(tts.spoken_texts, ["The result is 10.", "The result is 4."])
        finally:
            assistant.close()

    def test_no_wake_mode_suppresses_frames_during_tts(self) -> None:
        vad_probs = [0.9] * 6 + [0.05] * 22
        capture = _FakeCapture()
        vad = MockVAD(probabilities=vad_probs)
        stt = _ScriptedSTT(["what is 3 plus 4"])
        cfg = VoicePipelineConfig(
            wake=WakeWordConfig(enabled=False),
            tts=TTSConfig(post_tts_cooldown_s=0.05),
            vad=VADConfig(min_speech_duration_s=0.10),
            drain_on_shutdown=False,
        )
        pipeline = VoicePipeline(
            config=cfg,
            capture=capture,  # type: ignore[arg-type]
            segmenter=AudioSegmenter(capture=capture, vad=vad, config=cfg.vad),  # type: ignore[arg-type]
            stt=stt,
        )
        tts = MockTTS()
        assistant = VictorAssistant(pipeline=pipeline, tts=tts, tts_config=cfg.tts)

        assistant.start()
        try:
            pipeline.set_input_suppressed(True)
            for _ in range(8):
                capture.queue.put(np.zeros(512, dtype=np.int16))
            time.sleep(0.10)
            self.assertGreaterEqual(pipeline.telemetry.frames_suppressed_tts, 8)
            self.assertEqual(stt.calls, 0)

            pipeline.set_input_suppressed(False, cooldown_s=0.02)
            time.sleep(0.05)
            for _ in range(len(vad_probs)):
                capture.queue.put(np.zeros(512, dtype=np.int16))

            deadline = time.perf_counter() + 2.0
            while len(assistant.turn_history) < 1 and time.perf_counter() < deadline:
                time.sleep(0.02)

            self.assertEqual(tts.spoken_texts, ["The result is 7."])
        finally:
            assistant.close()


class TestVoiceCLIMode(unittest.TestCase):
    """Verify --voice CLI argument parsing and Ctrl+C graceful teardown."""

    def test_cli_flags_parsing(self) -> None:
        parser = build_arg_parser()
        args_default_voice = parser.parse_args(["--voice"])
        self.assertTrue(args_default_voice.voice)
        self.assertTrue(args_default_voice.wake_enabled)

        args_no_wake = parser.parse_args(["--voice", "--no-wake", "--threshold", "0.6"])
        self.assertTrue(args_no_wake.voice)
        self.assertFalse(args_no_wake.wake_enabled)
        self.assertAlmostEqual(args_no_wake.threshold, 0.6)

    def test_run_voice_cli_clean_shutdown_on_interrupt(self) -> None:
        class _DummyAssistant:
            def __init__(self) -> None:
                self.started = False
                self.closed = False
                self.on_turn = None

            def start(self) -> None:
                self.started = True

            def close(self) -> None:
                self.closed = True

        dummy = _DummyAssistant()
        outputs: list[str] = []

        orig_sleep = time.sleep
        call_count = 0

        def interrupting_sleep(_sec: float) -> None:
            nonlocal call_count
            call_count += 1
            if call_count >= 1:
                raise KeyboardInterrupt()

        time.sleep = interrupting_sleep  # type: ignore[assignment]
        try:
            rc = run_voice_cli(wake_enabled=False, output_fn=outputs.append, assistant=dummy)
        finally:
            time.sleep = orig_sleep  # type: ignore[assignment]

        self.assertEqual(rc, 0)
        self.assertTrue(dummy.started)
        self.assertTrue(dummy.closed)
        self.assertTrue(any("DIRECT VAD (--no-wake)" in line for line in outputs))

    def test_run_voice_cli_esc_stops_tts_without_exiting(self) -> None:
        class _DummyTTS:
            def __init__(self) -> None:
                self.stop_calls = 0

            def stop(self) -> None:
                self.stop_calls += 1

        class _DummyAssistant:
            def __init__(self) -> None:
                self.tts = _DummyTTS()
                self.on_turn = None
                self.closed = False

            def start(self) -> None:
                pass

            def close(self) -> None:
                self.closed = True

        dummy = _DummyAssistant()
        outputs: list[str] = []
        polls = iter([True, False])
        sleep_calls = [0]

        def fake_sleep(_sec: float) -> None:
            sleep_calls[0] += 1
            if sleep_calls[0] >= 2:
                raise KeyboardInterrupt()

        rc = run_voice_cli(
            wake_enabled=False,
            output_fn=outputs.append,
            assistant=dummy,
            stop_key_checker=lambda: next(polls, False),
            sleep_fn=fake_sleep,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(dummy.tts.stop_calls, 1)
        self.assertTrue(dummy.closed)
        self.assertTrue(any("Playback stopped (Esc)" in line for line in outputs))


class TestTTSSanitizer(unittest.TestCase):
    """Verify markdown/code sanitization for TTS preserves raw terminal text."""

    def test_sanitize_for_tts_strips_markdown_and_code_blocks(self) -> None:
        raw = (
            "## Answer\n"
            "- **Fast**: call `compute_value()`.\n"
            "See [docs](https://example.com) and __important__ details.\n"
            "```python\nprint('hello')\n```\n"
        )
        sanitized = sanitize_for_tts(raw)
        self.assertNotIn("**", sanitized)
        self.assertNotIn("__", sanitized)
        self.assertNotIn("`", sanitized)
        self.assertNotIn("##", sanitized)
        self.assertNotIn("print('hello')", sanitized)
        self.assertIn("I've printed the code in the terminal.", sanitized)
        self.assertIn("Fast: call compute_value().", sanitized)

    def test_assistant_speaks_sanitized_text_keeps_raw_metrics(self) -> None:
        from core.llm import HybridLLMBrain, LLMConfig, MockLLM

        capture = _FakeCapture()
        pipeline = VoicePipeline(
            config=VoicePipelineConfig(drain_on_shutdown=False),
            capture=capture,  # type: ignore[arg-type]
            segmenter=AudioSegmenter(capture=capture, vad=MockVAD([0.1])),  # type: ignore[arg-type]
            stt=MockSTT(),
        )
        raw_reply = "Here is **example**:\n```python\nx = 1\n```"
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("cloud",)),
            providers={"cloud": MockLLM(provider_name="cloud", responses=[raw_reply])},
        )
        tts = MockTTS()
        assistant = VictorAssistant(
            pipeline=pipeline,
            llm=brain,
            tts=tts,
            tts_config=TTSConfig(post_tts_cooldown_s=0.01),
        )
        assistant._handle_transcript(
            STTResult(
                segment_id="seg_md",
                raw_text="explain python hello world",
                cleaned_text="explain python hello world",
                language="en",
                language_probability=0.99,
                inference_duration_ms=10.0,
                device_used="cpu",
                compute_type_used="int8",
            )
        )
        self.assertEqual(assistant.last_turn.response_text, raw_reply)  # type: ignore[union-attr]
        self.assertEqual(tts.spoken_texts, ["Here is example: I've printed the code in the terminal."])

    def test_sanitize_preserves_markdown_for_event_bus_and_memory_store(self) -> None:
        from core.events import EventBus, EventType
        from core.llm import HybridLLMBrain, LLMConfig, MockLLM
        from core.memory import MemoryStore

        capture = _FakeCapture()
        pipeline = VoicePipeline(
            config=VoicePipelineConfig(drain_on_shutdown=False),
            capture=capture,  # type: ignore[arg-type]
            segmenter=AudioSegmenter(capture=capture, vad=MockVAD([0.1])),  # type: ignore[arg-type]
            stt=MockSTT(),
        )
        raw_reply = "1. **Run** `pytest`\n~~~bash\npytest -q\n~~~"
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("cloud",)),
            providers={"cloud": MockLLM(provider_name="cloud", responses=[raw_reply])},
        )
        tts = MockTTS()
        bus = EventBus()
        emitted: list[str] = []
        bus.subscribe(lambda ev: emitted.append(str(ev.payload.get("text", ""))) if ev.type == EventType.ASSISTANT_RESPONSE else None)
        store = MemoryStore(":memory:")
        try:
            assistant = VictorAssistant(
                pipeline=pipeline,
                llm=brain,
                tts=tts,
                tts_config=TTSConfig(post_tts_cooldown_s=0.01),
                event_bus=bus,
                memory_store=store,
            )
            assistant.process_text("how do I run tests", source="hud", speak=True)
            self.assertEqual(emitted, [raw_reply])
            self.assertEqual(store.list_turns()[0]["assistant_text"], raw_reply)
            self.assertEqual(tts.spoken_texts, ["Run pytest I've printed the code in the terminal."])
        finally:
            store.close()

    def test_reflex_continuity_and_ephemeral_live_context_snapshot(self) -> None:
        from core.events import EventBus, EventType
        from core.llm import HybridLLMBrain, LLMConfig, MockLLM
        from core.memory import MemoryStore
        from core.reflex import ReflexDispatcher

        capture = _FakeCapture()
        pipeline = VoicePipeline(
            config=VoicePipelineConfig(drain_on_shutdown=False),
            capture=capture,  # type: ignore[arg-type]
            segmenter=AudioSegmenter(capture=capture, vad=MockVAD([0.1])),  # type: ignore[arg-type]
            stt=MockSTT(),
        )
        mock_llm = MockLLM(provider_name="ollama", responses=["You're listening in Spotify."])
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama",), max_history_turns=4),
            providers={"ollama": mock_llm},
        )
        reader = lambda: {
            "active": True,
            "title": "Beggin'",
            "artist": "Måneskin",
            "playback_status": "playing",
            "source_app": "Spotify.exe",
        }
        store = MemoryStore(":memory:")
        bus = EventBus()
        dispatcher = ReflexDispatcher(llm=brain, voice_mode=False, memory_store=store, media_reader=reader)
        try:
            assistant = VictorAssistant(
                pipeline=pipeline,
                dispatcher=dispatcher,
                llm=brain,
                tts=MockTTS(),
                tts_config=TTSConfig(post_tts_cooldown_s=0.01),
                event_bus=bus,
                memory_store=store,
            )
            bus.emit(
                EventType.TELEMETRY_UPDATED,
                {
                    "has_battery": True,
                    "battery_pct": 73,
                    "battery_plugged_in": True,
                    "volume_pct": 30,
                    "media": reader(),
                },
            )

            # Turn 1: deterministic REFLEX turn
            m1 = assistant.process_text("what's playing", source="hud", speak=False)
            self.assertIsNotNone(m1)
            self.assertEqual(m1.response_text, "Currently playing 'Beggin'' by Måneskin in Spotify.")
            self.assertEqual(len(brain.history), 2)

            # Turn 2: follow-up routed to LLM sees REFLEX turn + bounded [Live Context]
            m2 = assistant.process_text("which app did I just check", source="hud", speak=False)
            self.assertIsNotNone(m2)
            self.assertEqual(m2.response_text, "You're listening in Spotify.")
            llm_msgs = mock_llm.received_messages[0]
            sys_prompt = llm_msgs[0].content
            self.assertIn("[Live Context]", sys_prompt)
            live_section = sys_prompt.split("[Live Context]\n", 1)[1]
            self.assertLessEqual(len(live_section), 250)
            self.assertIn("Spotify", live_section)
            self.assertIn("Battery: 73% (Plugged)", live_section)
            self.assertIn("Volume: 30%", live_section)
            self.assertEqual(llm_msgs[1].content, "what's playing")
            self.assertEqual(llm_msgs[2].content, "Currently playing 'Beggin'' by Måneskin in Spotify.")
            self.assertFalse(any("[Live Context]" in msg.content for msg in brain.history))
            self.assertFalse(any("[Live Context]" in t["assistant_text"] for t in store.list_turns()))
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
