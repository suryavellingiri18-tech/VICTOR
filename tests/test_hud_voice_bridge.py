"""Stage 6B tests for HUD Click-to-Talk Voice (`listen_once`, `cancel_listen`, `set_voice_output`)."""

from __future__ import annotations

import base64
import json
import os
import queue
import socket
import struct
import threading
import time
import unittest
from typing import Any

import numpy as np

from core.audio import HudVoiceSession, MockTTS, compute_rms_level
from core.audio.contracts import AudioSegment, STTResult, VADConfig
from core.audio.stt import BaseSTT
from core.audio.vad import BaseVAD
from core.events import AssistantState, EventBus, EventType, VictorEvent
from core.events.ws_bridge import read_ws_frame
from core.main import _HudBridgeController, _dispatch_text_turn_to_bus, run_hud_cli
from core.reflex import MockSystemActionBackend, ReflexDispatcher, SystemReflexHandler
from core.router import IntentRouter


def _encode_masked_client_frame(opcode: int, payload: bytes = b"") -> bytes:
    mask_key = b"\x37\x91\x45\x2b"
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length <= 0xFFFF:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    header.extend(mask_key)
    masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
    return bytes(header) + masked


def _ws_connect(
    host: str,
    port: int,
    *,
    token: str | None = None,
    origin: str = "http://127.0.0.1:5173",
) -> tuple[socket.socket, bytearray]:
    sock = socket.create_connection((host, port), timeout=3.0)
    raw_key = base64.b64encode(os.urandom(16)).decode("ascii")
    req = (
        f"GET / HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Origin: {origin}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {raw_key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    ).encode("ascii")
    sock.sendall(req)

    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(1024)
        if not chunk:
            break
        buf.extend(chunk)
    sep = buf.find(b"\r\n\r\n")
    leftover = bytearray(buf[sep + 4 :]) if sep != -1 else bytearray()
    sock.settimeout(0.25)
    if token is not None:
        sock.sendall(
            _encode_masked_client_frame(
                0x1, json.dumps({"cmd": "auth", "token": token}).encode("utf-8")
            )
        )
    return sock, leftover
    leftover = bytearray(buf[sep + 4 :]) if sep != -1 else bytearray()
    sock.settimeout(0.25)
    return sock, leftover


def _read_ws_with_timeout(
    sock: socket.socket,
    rx_buf: bytearray,
    timeout_s: float = 3.0,
) -> dict[str, Any] | None:
    stop_ev = threading.Event()
    timer = threading.Timer(timeout_s, stop_ev.set)
    timer.daemon = True
    timer.start()
    try:
        frame = read_ws_frame(sock, stop_ev, rx_buf=rx_buf)
        if frame is None:
            return None
        return json.loads(frame[2].decode("utf-8"))
    finally:
        timer.cancel()


class _ThresholdVAD(BaseVAD):
    """Deterministic threshold VAD for offline unit tests."""

    def __init__(self, threshold: float = 0.05) -> None:
        self.threshold = threshold
        self.reset_calls = 0

    def process_frame(self, frame_pcm: Any) -> float:
        rms, _ = compute_rms_level(frame_pcm, gain=1.0)
        return 0.92 if rms >= self.threshold else 0.05

    def reset(self) -> None:
        self.reset_calls += 1

    def close(self) -> None:
        pass


class _FakeCapture:
    """In-memory frame-feeding MicrophoneCapture replacement."""

    def __init__(self, frames: list[np.ndarray], *, delay_s: float = 0.0) -> None:
        self.frames = frames
        self.delay_s = delay_s
        self.queue: queue.Queue[np.ndarray] = queue.Queue()
        self.started = False
        self.stopped = False
        self.has_stream_error = False
        self.last_stream_error = None
        self._stop_ev = threading.Event()
        self._feeder: threading.Thread | None = None

    def start(self) -> None:
        self.started = True
        self._stop_ev.clear()

        def _feed() -> None:
            for fr in self.frames:
                if self._stop_ev.is_set():
                    break
                self.queue.put(fr)
                if self.delay_s > 0:
                    time.sleep(self.delay_s)

        self._feeder = threading.Thread(target=_feed, daemon=True)
        self._feeder.start()

    def stop(self) -> None:
        self.stopped = True
        self._stop_ev.set()


class _FakeSTT(BaseSTT):
    def __init__(self, transcript: str = "what is 2 + 2") -> None:
        self.transcript = transcript
        self.segments: list[AudioSegment] = []
        self.closed = False

    def transcribe(self, segment: AudioSegment) -> STTResult:
        self.segments.append(segment)
        return STTResult(
            segment_id=segment.segment_id,
            raw_text=self.transcript,
            cleaned_text=self.transcript,
            language="en",
            language_probability=0.98,
            inference_duration_ms=12.0,
            device_used="cpu",
            compute_type_used="int8",
            active_speech_duration=segment.duration_seconds,
        )

    def close(self) -> None:
        self.closed = True


class _NoopSampler:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def emit_once(self) -> None:
        pass


def _speech_and_silence_frames() -> list[np.ndarray]:
    speech_frame = np.full((512,), 6500, dtype=np.int16)
    silence_frame = np.zeros((512,), dtype=np.int16)
    return ([speech_frame] * 6) + ([silence_frame] * 10)


class TestHudVoiceBridge(unittest.TestCase):
    def test_compute_rms_level(self) -> None:
        self.assertEqual(compute_rms_level(np.zeros((512,), dtype=np.int16)), (0.0, 0.0))
        loud = np.full((512,), 16384, dtype=np.int16)
        rms, peak = compute_rms_level(loud)
        self.assertEqual(rms, 1.0)
        self.assertAlmostEqual(peak, 0.5, places=3)

    def test_listen_once_streams_audio_level_dispatches_turn_and_speaks_tts(self) -> None:
        bus = EventBus()
        sys_backend = MockSystemActionBackend(initial_volume=50)
        dispatcher = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=sys_backend),
        )
        router = IntentRouter()
        dispatch_lock = threading.Lock()
        stt = _FakeSTT("what is 2 + 2")
        tts = MockTTS()
        captures: list[_FakeCapture] = []

        def _make_capture() -> _FakeCapture:
            cap = _FakeCapture(_speech_and_silence_frames(), delay_s=0.015)
            captures.append(cap)
            return cap

        vad_cfg = VADConfig(
            pre_speech_frames=2,
            onset_confirmation_frames=2,
            hangover_frames=2,
            silence_timeout_frames=3,
            min_speech_duration_s=0.05,
        )

        session: HudVoiceSession | None = None

        def _turn(text: str) -> str:
            assert session is not None
            _, res = _dispatch_text_turn_to_bus(
                text,
                router=router,
                dispatcher=dispatcher,
                dispatch_lock=dispatch_lock,
                bus=bus,
                source="hud_voice",
                idle_on_complete=not session.voice_output_enabled,
            )
            return res.response_text

        session = HudVoiceSession(
            bus=bus,
            on_turn_text=_turn,
            stt=stt,
            tts=tts,
            capture_factory=_make_capture,
            vad_factory=lambda: _ThresholdVAD(),
            vad_config=vad_cfg,
            level_interval_s=0.01,
        )

        ctrl = _HudBridgeController(
            bus=bus,
            ws_port=0,
            on_ask=lambda txt: _turn(txt),
            on_stop_tts=session.stop_tts,
            on_listen_once=session.start_listen_once,
            on_cancel_listen=session.cancel_listen,
            on_set_voice_output=session.set_voice_output,
            on_emit_voice_state=session.emit_voice_state,
            telemetry_sampler=_NoopSampler(),  # type: ignore[arg-type]
        )

        # Opt-in: starting controller must NOT open microphone hardware
        ctrl.start()
        self.assertEqual(len(captures), 0)

        sock: socket.socket | None = None
        try:
            sock, buf = _ws_connect(ctrl.bridge.host, ctrl.bridge.port, token=ctrl.bridge.ws_token)
            snap = _read_ws_with_timeout(sock, buf)
            self.assertIsNotNone(snap)

            sock.sendall(
                _encode_masked_client_frame(
                    0x1, json.dumps({"cmd": "listen_once"}).encode("utf-8")
                )
            )

            events: list[dict[str, Any]] = []
            deadline = time.perf_counter() + 4.0
            while time.perf_counter() < deadline:
                ev = _read_ws_with_timeout(sock, buf, timeout_s=0.4)
                if ev is None:
                    continue
                events.append(ev)
                if any(
                    x["type"] == "STATE_CHANGED"
                    and x["payload"].get("state") == "IDLE"
                    and x["payload"].get("reason") == "turn_complete"
                    for x in events
                ):
                    break

            event_types = [e["type"] for e in events]
            self.assertIn("audio_level", event_types)
            self.assertIn("USER_TRANSCRIPT", event_types)
            self.assertIn("ASSISTANT_RESPONSE", event_types)
            self.assertIn("VOICE_STATE", event_types)
            self.assertTrue(
                any(
                    e["type"] == "audio_level" and float(e["payload"].get("rms", 0.0)) > 0.0
                    for e in events
                )
            )
            self.assertTrue(
                any(
                    e["type"] == "STATE_CHANGED" and e["payload"].get("state") == "LISTENING"
                    for e in events
                )
            )
            self.assertTrue(
                any(
                    e["type"] == "STATE_CHANGED" and e["payload"].get("state") == "SPEAKING"
                    for e in events
                )
            )
            self.assertEqual(len(stt.segments), 1)
            self.assertEqual(len(tts.spoken_texts), 1)
            self.assertIn("4", tts.spoken_texts[0])
            self.assertTrue(captures[0].started)
            self.assertTrue(captures[0].stopped)
        finally:
            if sock is not None:
                sock.close()
            session.close()
            ctrl.stop()

    def test_cancel_listen_discards_utterance_and_returns_idle(self) -> None:
        bus = EventBus()
        stt = _FakeSTT("should never run")
        tts = MockTTS()
        silence_stream = [np.zeros((512,), dtype=np.int16)] * 60
        capture = _FakeCapture(silence_stream, delay_s=0.02)

        session = HudVoiceSession(
            bus=bus,
            on_turn_text=lambda _t: "never",
            stt=stt,
            tts=tts,
            capture_factory=lambda: capture,
            vad_factory=lambda: _ThresholdVAD(),
            silence_timeout_s=5.0,
        )
        ctrl = _HudBridgeController(
            bus=bus,
            ws_port=0,
            on_ask=None,
            on_stop_tts=session.stop_tts,
            on_listen_once=session.start_listen_once,
            on_cancel_listen=session.cancel_listen,
            on_set_voice_output=session.set_voice_output,
            on_emit_voice_state=session.emit_voice_state,
            telemetry_sampler=_NoopSampler(),  # type: ignore[arg-type]
        )
        ctrl.start()
        sock: socket.socket | None = None
        try:
            sock, buf = _ws_connect(ctrl.bridge.host, ctrl.bridge.port, token=ctrl.bridge.ws_token)
            _read_ws_with_timeout(sock, buf)

            sock.sendall(
                _encode_masked_client_frame(0x1, json.dumps({"cmd": "listen_once"}).encode("utf-8"))
            )
            deadline = time.perf_counter() + 2.0
            while not capture.started and time.perf_counter() < deadline:
                time.sleep(0.01)
            self.assertTrue(capture.started)

            sock.sendall(
                _encode_masked_client_frame(0x1, json.dumps({"cmd": "cancel_listen"}).encode("utf-8"))
            )
            events: list[dict[str, Any]] = []
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline:
                ev = _read_ws_with_timeout(sock, buf, timeout_s=0.4)
                if ev is None:
                    continue
                events.append(ev)
                if any(
                    x["type"] == "STATE_CHANGED" and x["payload"].get("reason") == "listen_cancelled"
                    for x in events
                ):
                    break

            self.assertTrue(
                any(
                    x["type"] == "STATE_CHANGED" and x["payload"].get("reason") == "listen_cancelled"
                    for x in events
                )
            )
            self.assertEqual(len(stt.segments), 0)
            self.assertEqual(len(tts.spoken_texts), 0)
            self.assertTrue(capture.stopped)
        finally:
            if sock is not None:
                sock.close()
            session.close()
            ctrl.stop()

    def test_set_voice_output_toggles_speaking_and_interrupts_active_tts(self) -> None:
        bus = EventBus()
        tts = MockTTS(speak_delay_s=0.35)
        stt = _FakeSTT("hello")
        session = HudVoiceSession(
            bus=bus,
            on_turn_text=lambda txt: f"Reply to {txt}",
            stt=stt,
            tts=tts,
            capture_factory=lambda: _FakeCapture(_speech_and_silence_frames()),
            vad_factory=lambda: _ThresholdVAD(),
            voice_output_enabled=True,
        )
        ctrl = _HudBridgeController(
            bus=bus,
            ws_port=0,
            on_ask=None,
            on_stop_tts=session.stop_tts,
            on_listen_once=session.start_listen_once,
            on_cancel_listen=session.cancel_listen,
            on_set_voice_output=session.set_voice_output,
            on_emit_voice_state=session.emit_voice_state,
            telemetry_sampler=_NoopSampler(),  # type: ignore[arg-type]
        )
        ctrl.start()
        sock: socket.socket | None = None
        try:
            sock, buf = _ws_connect(ctrl.bridge.host, ctrl.bridge.port, token=ctrl.bridge.ws_token)
            _read_ws_with_timeout(sock, buf)

            # Start speaking in background, then mute voice output via WS
            speak_th = threading.Thread(
                target=session.speak_reply,
                args=("This should be interrupted when muted.",),
                daemon=True,
            )
            speak_th.start()
            deadline = time.perf_counter() + 2.0
            while not tts.is_speaking and time.perf_counter() < deadline:
                time.sleep(0.01)
            self.assertTrue(tts.is_speaking)

            sock.sendall(
                _encode_masked_client_frame(
                    0x1, json.dumps({"cmd": "set_voice_output", "enabled": False}).encode("utf-8")
                )
            )
            events: list[dict[str, Any]] = []
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                ev = _read_ws_with_timeout(sock, buf, timeout_s=0.3)
                if ev is None:
                    continue
                events.append(ev)
                if any(
                    x["type"] == "VOICE_STATE" and x["payload"].get("voice_output") is False
                    for x in events
                ):
                    break

            speak_th.join(timeout=1.5)
            self.assertFalse(session.voice_output_enabled)
            self.assertGreaterEqual(tts.stop_calls, 1)

            # Subsequent reply when muted does not invoke tts.speak
            prior_count = len(tts.spoken_texts)
            session.speak_reply("Should stay silent while muted.")
            self.assertEqual(len(tts.spoken_texts), prior_count)

            # Re-enable voice output
            sock.sendall(
                _encode_masked_client_frame(
                    0x1, json.dumps({"cmd": "set_voice_output", "enabled": True}).encode("utf-8")
                )
            )
            events.clear()
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                ev = _read_ws_with_timeout(sock, buf, timeout_s=0.3)
                if ev is None:
                    continue
                events.append(ev)
                if any(
                    x["type"] == "VOICE_STATE" and x["payload"].get("voice_output") is True
                    for x in events
                ):
                    break
            self.assertTrue(session.voice_output_enabled)
        finally:
            if sock is not None:
                sock.close()
            session.close()
            ctrl.stop()

    def test_run_hud_cli_closes_voice_session_cleanly(self) -> None:
        bus = EventBus()
        seen: list[VictorEvent] = []
        bus.subscribe(seen.append)

        class _FakeVoiceSession:
            def __init__(self) -> None:
                self.voice_output_enabled = True
                self.emitted = False
                self.closed = False

            def emit_voice_state(self) -> None:
                self.emitted = True
                bus.emit(EventType.VOICE_STATE, {"voice_output": True, "listening": False})

            def start_listen_once(self) -> bool:
                return True

            def cancel_listen(self) -> None:
                pass

            def set_voice_output(self, enabled: bool) -> bool:
                self.voice_output_enabled = enabled
                return enabled

            def stop_tts(self) -> None:
                pass

            def speak_reply(self, _text: str) -> None:
                pass

            def close(self) -> None:
                self.closed = True

        fake_vs = _FakeVoiceSession()
        dispatcher = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
        )

        def _stop_immediately(_dt: float) -> None:
            raise KeyboardInterrupt()

        rc = run_hud_cli(
            output_fn=lambda _msg: None,
            ws_port=0,
            dispatcher=dispatcher,
            event_bus=bus,
            telemetry_sampler=_NoopSampler(),
            sleep_fn=_stop_immediately,
            voice_session=fake_vs,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(fake_vs.emitted)
        self.assertTrue(fake_vs.closed)
        self.assertTrue(any(ev.type == EventType.VOICE_STATE for ev in seen))

    def test_hud_voice_session_and_run_hud_cli_background_prewarm(self) -> None:
        bus = EventBus()
        tts_created = [0]
        capture_created = [0]
        tts_done = threading.Event()
        llm_done = threading.Event()

        def _make_tts() -> MockTTS:
            tts_created[0] += 1
            return MockTTS()

        def _make_capture() -> _FakeCapture:
            capture_created[0] += 1
            return _FakeCapture([])

        session = HudVoiceSession(
            bus=bus,
            on_turn_text=lambda t: t,
            tts_factory=_make_tts,
            capture_factory=_make_capture,
            voice_output_enabled=True,
        )
        self.assertTrue(session.prewarm())
        self.assertEqual(tts_created[0], 1)
        self.assertEqual(capture_created[0], 0)
        session.close()

        class _PrewarmVoiceSession:
            voice_output_enabled = True

            def emit_voice_state(self) -> None:
                pass

            def prewarm(self) -> bool:
                tts_done.set()
                return True

            def start_listen_once(self) -> bool:
                return True

            def cancel_listen(self) -> None:
                pass

            def set_voice_output(self, enabled: bool) -> bool:
                return enabled

            def stop_tts(self) -> None:
                pass

            def speak_reply(self, _text: str) -> None:
                pass

            def close(self) -> None:
                pass

        class _PrewarmLLM:
            def prewarm(self) -> bool:
                llm_done.set()
                return True

        dispatcher = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
            llm=_PrewarmLLM(),  # type: ignore[arg-type]
        )

        def _wait_prewarm_then_stop(_dt: float) -> None:
            if tts_done.wait(timeout=1.5) and llm_done.wait(timeout=1.5):
                raise KeyboardInterrupt()
            raise KeyboardInterrupt()

        rc = run_hud_cli(
            output_fn=lambda _msg: None,
            ws_port=0,
            dispatcher=dispatcher,
            event_bus=bus,
            telemetry_sampler=_NoopSampler(),
            sleep_fn=_wait_prewarm_then_stop,
            voice_session=_PrewarmVoiceSession(),
            prewarm=True,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(tts_done.is_set())
        self.assertTrue(llm_done.is_set())


if __name__ == "__main__":
    unittest.main()
