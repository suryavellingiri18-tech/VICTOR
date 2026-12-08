"""Offline unit and loopback WebSocket integration tests for Stage 4A-1.

Tests EventBus thread safety, subscriber fault isolation, bounded snapshots,
RFC 6455 localhost WebSocket handshake/broadcast/ping-pong/64KB frame limit,
inbound stop_tts control dispatch, and VictorAssistant/--text --bridge event flows.
"""

from __future__ import annotations

import base64
from datetime import datetime
import json
import os
import queue
import socket
import struct
import threading
import time
from typing import Any
import unittest

from core.assistant import VictorAssistant
from core.audio.contracts import CaptureTelemetry, STTResult, TTSConfig, VoicePipelineConfig
from core.audio.pipeline import VoicePipeline
from core.audio.segmenter import AudioSegmenter
from core.audio.stt import MockSTT
from core.audio.tts import MockTTS
from core.audio.vad import MockVAD
from core.events import (
    AssistantState,
    EventBus,
    EventType,
    MAX_CLIENT_FRAME_BYTES,
    VictorEvent,
    WebSocketEventBridge,
    compute_ws_accept_key,
    read_ws_frame,
)
from core.llm import HybridLLMBrain, LLMConfig, LLMToolCall, MockLLM
from core.main import build_arg_parser, run_text_cli
from core.reflex import MockSystemActionBackend, MockWindowBackend, ReflexDispatcher, SystemReflexHandler, WindowControlHandler


def _encode_masked_client_frame(opcode: int, payload: bytes = b"") -> bytes:
    """Build a valid RFC 6455 masked client-to-server WebSocket frame."""
    mask_key = b"\x12\x34\x56\x78"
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
    origin: str | None = "http://127.0.0.1:5173",
    token: str | None = None,
) -> tuple[socket.socket, str, bytearray]:
    """Open a raw TCP socket, perform RFC 6455 upgrade handshake, and keep leftover bytes."""
    sock = socket.create_connection((host, port), timeout=3.0)
    raw_key = base64.b64encode(os.urandom(16)).decode("ascii")
    origin_hdr = f"Origin: {origin}\r\n" if origin is not None else ""
    req = (
        f"GET / HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"{origin_hdr}"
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
    sep_idx = buf.find(b"\r\n\r\n")
    if sep_idx == -1:
        head = buf.decode("ascii", errors="replace")
        leftover = bytearray()
    else:
        head = buf[:sep_idx].decode("ascii", errors="replace")
        leftover = bytearray(buf[sep_idx + 4 :])
    sock.settimeout(0.25)
    if token is not None and "101 Switching Protocols" in head:
        sock.sendall(_encode_masked_client_frame(0x1, json.dumps({"cmd": "auth", "token": token}).encode("utf-8")))
    return sock, head, leftover


def _read_ws_with_timeout(
    sock: socket.socket,
    rx_buf: bytearray,
    timeout_s: float = 3.0,
) -> tuple[bool, int, bytes] | None:
    stop_ev = threading.Event()
    timer = threading.Timer(timeout_s, stop_ev.set)
    timer.daemon = True
    timer.start()
    try:
        return read_ws_frame(sock, stop_ev, rx_buf=rx_buf)
    finally:
        timer.cancel()


class _FakeCapture:
    def __init__(self) -> None:
        self.queue: queue.Queue[Any] = queue.Queue(maxsize=20)
        self.telemetry = CaptureTelemetry()
        self.is_running = False

    def start(self) -> None:
        self.is_running = True

    def stop(self) -> None:
        self.is_running = False


class TestEventBus(unittest.TestCase):
    """Verify EventBus monotonic sequencing, snapshots, fault isolation, and thread safety."""

    def test_monotonic_sequence_timestamps_and_snapshot_cap(self) -> None:
        bus = EventBus(history_size=4)
        self.assertEqual(bus.current_state, AssistantState.IDLE)

        ev1 = bus.emit(EventType.SYSTEM_NOTICE, {"message": "boot"})
        ev2 = bus.set_state(AssistantState.LISTENING, reason="mic_ready")
        ev3 = bus.emit(EventType.USER_TRANSCRIPT, {"text": "hello"})
        ev4 = bus.emit(EventType.TOOL_CALLED, {"tool_name": "get_time", "ok": True})
        ev5 = bus.emit(EventType.ASSISTANT_RESPONSE, {"text": "Hi!"})

        seqs = [ev1.seq, ev2.seq, ev3.seq, ev4.seq, ev5.seq]
        self.assertEqual(seqs, [1, 2, 3, 4, 5])
        datetime.fromisoformat(ev5.timestamp)
        self.assertEqual(bus.current_state, AssistantState.LISTENING)

        parsed = json.loads(ev3.to_json())
        self.assertEqual(parsed["type"], "USER_TRANSCRIPT")
        self.assertEqual(parsed["version"], "1.0")
        self.assertEqual(parsed["payload"]["text"], "hello")

        snap = bus.get_snapshot(limit=3)
        self.assertEqual(snap["state"], "LISTENING")
        self.assertEqual(snap["seq"], 5)
        self.assertEqual([e["seq"] for e in snap["events"]], [3, 4, 5])

    def test_subscriber_exception_isolation_and_unsubscribe(self) -> None:
        bus = EventBus()
        seen: list[int] = []

        def bad_listener(_ev: VictorEvent) -> None:
            raise RuntimeError("Simulated broken UI subscriber")

        def good_listener(ev: VictorEvent) -> None:
            seen.append(ev.seq)

        bus.subscribe(bad_listener)
        bus.subscribe(good_listener)
        bus.emit(EventType.SYSTEM_NOTICE, {"message": "first"})
        bus.emit(EventType.SYSTEM_NOTICE, {"message": "second"})
        self.assertEqual(seen, [1, 2])

        bus.unsubscribe(good_listener)
        bus.emit(EventType.SYSTEM_NOTICE, {"message": "third"})
        self.assertEqual(seen, [1, 2])

    def test_thread_safe_concurrent_emissions(self) -> None:
        bus = EventBus(history_size=250)
        received: list[int] = []
        rec_lock = threading.Lock()

        def listener(ev: VictorEvent) -> None:
            with rec_lock:
                received.append(ev.seq)

        bus.subscribe(listener)

        def worker(worker_id: int) -> None:
            for i in range(25):
                bus.emit(EventType.SYSTEM_NOTICE, {"worker": worker_id, "idx": i})

        threads = [threading.Thread(target=worker, args=(w,)) for w in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(bus.seq, 200)
        self.assertEqual(sorted(received), list(range(1, 201)))


class TestWebSocketEventBridgeLoopback(unittest.TestCase):
    """Verify pure-stdlib RFC 6455 WebSocket bridge on 127.0.0.1 ephemeral port."""

    def test_loopback_host_validation(self) -> None:
        bus = EventBus()
        for bad_host in ("0.0.0.0", "::", "192.168.1.50"):
            with self.assertRaises(ValueError):
                WebSocketEventBridge(bus, host=bad_host, port=0)

        for ok_host in ("127.0.0.1", "localhost", "::1"):
            bridge = WebSocketEventBridge(bus, host=ok_host, port=0)
            self.assertEqual(bridge.host, ok_host)

    def test_handshake_snapshot_broadcast_ping_pong_and_stop_tts(self) -> None:
        bus = EventBus()
        bus.emit(EventType.SYSTEM_NOTICE, {"message": "preexisting"})
        commands: list[dict[str, Any]] = []
        cmd_event = threading.Event()

        def on_cmd(cmd: dict[str, Any]) -> None:
            commands.append(cmd)
            cmd_event.set()

        bridge = WebSocketEventBridge(bus, host="127.0.0.1", port=0, on_command=on_cmd)
        bridge.start()
        bridge.start()  # Idempotent second start
        sock1 = sock2 = None
        try:
            self.assertTrue(bridge.is_running)
            self.assertGreater(bridge.port, 0)

            sock1, head1, buf1 = _ws_connect("127.0.0.1", bridge.port, token=bridge.ws_token)
            sock2, head2, buf2 = _ws_connect("127.0.0.1", bridge.port, token=bridge.ws_token)
            self.assertIn("101 Switching Protocols", head1)
            self.assertIn("101 Switching Protocols", head2)

            # Verify RFC 6455 Sec-WebSocket-Accept correctness
            self.assertEqual(
                compute_ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
                "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
            )

            # Initial SNAPSHOT frame received by both clients
            f1 = _read_ws_with_timeout(sock1, buf1)
            f2 = _read_ws_with_timeout(sock2, buf2)
            self.assertIsNotNone(f1)
            self.assertIsNotNone(f2)
            snap1 = json.loads(f1[2].decode("utf-8"))  # type: ignore[index]
            snap2 = json.loads(f2[2].decode("utf-8"))  # type: ignore[index]
            self.assertEqual(snap1["type"], "SNAPSHOT")
            self.assertEqual(snap1["payload"]["events"][0]["payload"]["message"], "preexisting")
            self.assertEqual(snap2["type"], "SNAPSHOT")

            # Live broadcast to multiple clients
            bus.emit(EventType.USER_TRANSCRIPT, {"text": "what time is it"})
            b1 = _read_ws_with_timeout(sock1, buf1)
            b2 = _read_ws_with_timeout(sock2, buf2)
            self.assertEqual(json.loads(b1[2].decode("utf-8"))["payload"]["text"], "what time is it")  # type: ignore[index]
            self.assertEqual(json.loads(b2[2].decode("utf-8"))["payload"]["text"], "what time is it")  # type: ignore[index]

            # PING -> PONG
            sock1.sendall(_encode_masked_client_frame(0x9, b"hb-1"))
            pong = _read_ws_with_timeout(sock1, buf1)
            self.assertIsNotNone(pong)
            self.assertEqual(pong[1], 0xA)  # type: ignore[index]
            self.assertEqual(pong[2], b"hb-1")  # type: ignore[index]

            # Inbound JSON control command: stop_tts
            sock1.sendall(_encode_masked_client_frame(0x1, json.dumps({"cmd": "stop_tts"}).encode("utf-8")))
            self.assertTrue(cmd_event.wait(timeout=2.0))
            self.assertEqual(commands, [{"cmd": "stop_tts"}])

            # Clean client CLOSE frame
            sock2.sendall(_encode_masked_client_frame(0x8, struct.pack("!H", 1000)))
            close_resp = _read_ws_with_timeout(sock2, buf2)
            self.assertIsNotNone(close_resp)
            self.assertEqual(close_resp[1], 0x8)  # type: ignore[index]
        finally:
            for s in (sock1, sock2):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass
            bridge.stop()
            bridge.stop()  # Idempotent second stop
            self.assertFalse(bridge.is_running)

    def test_oversized_client_frame_rejected_over_64kb(self) -> None:
        bus = EventBus()
        bridge = WebSocketEventBridge(bus, host="127.0.0.1", port=0)
        bridge.start()
        sock = None
        try:
            sock, _head, buf = _ws_connect("127.0.0.1", bridge.port, token=bridge.ws_token)
            _ = _read_ws_with_timeout(sock, buf)  # Drain snapshot

            # Send masked frame header declaring 65 KB (> 64 KB cap)
            oversized_len = MAX_CLIENT_FRAME_BYTES + 1024
            hdr = bytes([0x81, 0x80 | 127]) + struct.pack("!Q", oversized_len) + b"\x00\x00\x00\x00"
            sock.sendall(hdr)

            frame = _read_ws_with_timeout(sock, buf)
            self.assertIsNotNone(frame)
            self.assertEqual(frame[1], 0x8)  # type: ignore[index]
            self.assertEqual(struct.unpack("!H", frame[2][:2])[0], 1009)  # type: ignore[index]
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            bridge.stop()


class TestAssistantAndCLIBridgeIntegration(unittest.TestCase):
    """Verify EventBus sequences across VictorAssistant, tool calls, and --text --bridge CLI."""

    def test_assistant_emits_full_turn_tool_and_reconnect_events(self) -> None:
        bus = EventBus()
        events: list[VictorEvent] = []
        bus.subscribe(events.append)

        capture = _FakeCapture()
        pipeline = VoicePipeline(
            config=VoicePipelineConfig(drain_on_shutdown=False),
            capture=capture,  # type: ignore[arg-type]
            segmenter=AudioSegmenter(capture=capture, vad=MockVAD([0.1])),  # type: ignore[arg-type]
            stt=MockSTT(),
        )
        mock_llm = MockLLM(
            provider_name="cloud",
            model="tool-test",
            responses=[
                ("", [LLMToolCall(id="call_m1", name="evaluate_math", arguments={"expression": "6 * 7"})]),
                "Six times seven is 42.",
            ],
        )
        brain = HybridLLMBrain(config=LLMConfig(provider_order=("cloud",)), providers={"cloud": mock_llm})
        dispatcher = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
            window_handler=WindowControlHandler(backend=MockWindowBackend()),
            llm=brain,
            voice_mode=True,
        )
        tts = MockTTS()
        assistant = VictorAssistant(
            pipeline=pipeline,
            dispatcher=dispatcher,
            tts=tts,
            tts_config=TTSConfig(post_tts_cooldown_s=0.01),
            event_bus=bus,
        )

        assistant.start()
        try:
            assistant._handle_transcript(
                STTResult(
                    segment_id="seg_evt_1",
                    raw_text="can you run a quick calculation for my project budget",
                    cleaned_text="can you run a quick calculation for my project budget",
                    language="en",
                    language_probability=0.99,
                    inference_duration_ms=14.0,
                    device_used="cpu",
                    compute_type_used="int8",
                )
            )
            # Trigger reconnect notice and pipeline error callbacks
            if pipeline.on_notice is not None:
                pipeline.on_notice("Audio capture recovered on attempt 1/3.")
            if pipeline.on_error is not None:
                pipeline.on_error(RuntimeError("Simulated hardware disconnect"))
        finally:
            assistant.close()

        types_and_states = [
            (e.type, e.payload.get("state") if e.type == EventType.STATE_CHANGED else e.payload.get("tool_name"))
            for e in events
        ]
        self.assertIn((EventType.STATE_CHANGED, "LISTENING"), types_and_states)
        self.assertIn((EventType.USER_TRANSCRIPT, None), types_and_states)
        self.assertIn((EventType.STATE_CHANGED, "THINKING"), types_and_states)
        self.assertIn((EventType.TOOL_CALLED, "evaluate_math"), types_and_states)
        self.assertIn((EventType.ASSISTANT_RESPONSE, None), types_and_states)
        self.assertIn((EventType.STATE_CHANGED, "SPEAKING"), types_and_states)
        self.assertIn((EventType.SYSTEM_NOTICE, None), types_and_states)
        self.assertIn((EventType.ERROR, None), types_and_states)
        self.assertEqual(events[-1].type, EventType.STATE_CHANGED)
        self.assertEqual(events[-1].payload["state"], "IDLE")

    def test_run_text_cli_bridge_emits_live_events_and_stops_cleanly(self) -> None:
        bus = EventBus()
        captured_events: list[VictorEvent] = []
        bus.subscribe(captured_events.append)

        commands = iter(["what is 6 times 7", "quit"])
        outputs: list[str] = []
        dispatcher = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
            window_handler=WindowControlHandler(backend=MockWindowBackend()),
        )
        rc = run_text_cli(
            input_fn=lambda _prompt: next(commands),
            output_fn=outputs.append,
            dispatcher=dispatcher,
            bridge_enabled=True,
            ws_port=0,
            event_bus=bus,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(any("[WS] HUD bridge listening on ws://127.0.0.1:" in line for line in outputs))

        ev_types = [e.type for e in captured_events]
        self.assertIn(EventType.USER_TRANSCRIPT, ev_types)
        self.assertIn(EventType.ASSISTANT_RESPONSE, ev_types)
        state_seq = [e.payload["state"] for e in captured_events if e.type == EventType.STATE_CHANGED]
        self.assertEqual(state_seq, ["THINKING", "IDLE", "IDLE"])

        resp_ev = next(e for e in captured_events if e.type == EventType.ASSISTANT_RESPONSE)
        self.assertEqual(resp_ev.payload["text"], "The result is 42.")
        self.assertEqual(resp_ev.payload["route"], "REFLEX")

    def test_cli_bridge_flags_parsing(self) -> None:
        parser = build_arg_parser()
        v_args = parser.parse_args(["--voice", "--bridge", "--ws-port", "9001"])
        self.assertTrue(v_args.voice)
        self.assertTrue(v_args.bridge)
        self.assertEqual(v_args.ws_port, 9001)

        t_args = parser.parse_args(["--text", "--bridge"])
        self.assertTrue(t_args.text)
        self.assertTrue(t_args.bridge)
        self.assertIsNone(t_args.ws_port)

    def test_hud_command_continuity_live_context_and_memory_relevance(self) -> None:
        from core.assistant import bind_dispatcher_live_context
        from core.main import _dispatch_text_turn_to_bus
        from core.memory import MemoryStore
        from core.router import IntentRouter

        mock_llm = MockLLM(
            provider_name="ollama",
            responses=[
                "It is playing in Chrome.",
                "Your laptop has an RTX 3050.",
            ],
        )
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama",), max_history_turns=4),
            providers={"ollama": mock_llm},
        )
        media_snapshot = {
            "active": True,
            "title": "Homage",
            "artist": "Mild High Club",
            "playback_status": "playing",
            "source_app": "chrome.exe",
        }
        store = MemoryStore(":memory:")
        store.save_fact("laptop_gpu", "my laptop has an RTX 3050")
        bus = EventBus()
        router = IntentRouter()
        dispatch_lock = threading.Lock()
        dispatcher = ReflexDispatcher(
            llm=brain,
            voice_mode=False,
            memory_store=store,
            media_reader=lambda: media_snapshot,
        )
        bind_dispatcher_live_context(dispatcher, bus)

        try:
            bus.emit(
                EventType.TELEMETRY_UPDATED,
                {
                    "has_battery": True,
                    "battery_pct": 80,
                    "battery_plugged_in": False,
                    "volume_pct": 45,
                    "media": media_snapshot,
                },
            )

            # Turn 1: HUD REFLEX turn recorded into brain history
            r1, res1 = _dispatch_text_turn_to_bus(
                "whats playing",
                router=router,
                dispatcher=dispatcher,
                dispatch_lock=dispatch_lock,
                bus=bus,
                source="hud",
                memory_store=store,
            )
            self.assertEqual(r1.intent, "media.now_playing")
            self.assertEqual(res1.response_text, "Currently playing 'Homage' by Mild High Club in Chrome.")
            self.assertEqual(len(brain.history), 2)

            # Turn 2: Follow-up HUD LLM turn sees prior REFLEX turn + [Live Context], but NO unrelated RTX 3050 memory
            _r2, res2 = _dispatch_text_turn_to_bus(
                "where is it playing from?",
                router=router,
                dispatcher=dispatcher,
                dispatch_lock=dispatch_lock,
                bus=bus,
                source="hud",
                memory_store=store,
            )
            self.assertEqual(res2.response_text, "It is playing in Chrome.")
            msgs_turn2 = mock_llm.received_messages[0]
            sys_turn2 = msgs_turn2[0].content
            self.assertIn("[Live Context]", sys_turn2)
            live_section = sys_turn2.split("[Live Context]\n", 1)[1].split("\n\n", 1)[0]
            self.assertLessEqual(len(live_section), 250)
            self.assertIn("Chrome", live_section)
            self.assertIn("Battery: 80%", live_section)
            self.assertIn("Volume: 45%", live_section)
            self.assertNotIn("[Local Memory]\n", sys_turn2)
            self.assertNotIn("RTX 3050", sys_turn2)
            self.assertEqual(msgs_turn2[1].content, "whats playing")
            self.assertEqual(msgs_turn2[2].content, "Currently playing 'Homage' by Mild High Club in Chrome.")

            # Turn 3: Direct GPU memory query DOES inject RTX 3050
            _r3, _res3 = _dispatch_text_turn_to_bus(
                "whats my laptop gpu",
                router=router,
                dispatcher=dispatcher,
                dispatch_lock=dispatch_lock,
                bus=bus,
                source="hud",
                memory_store=store,
            )
            sys_turn3 = mock_llm.received_messages[1][0].content
            self.assertIn("[Local Memory]", sys_turn3)
            self.assertIn("RTX 3050", sys_turn3)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
