"""Stage 7.0b Security Tests: WS Auth/Origin/Host/Masking/RateLimit, Server Confirmation & Memory Provenance."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import socket
import sqlite3
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from core.events import EventBus, EventType, WebSocketEventBridge
from core.events.ws_bridge import read_ws_frame
from core.llm.brain import HybridLLMBrain
from core.llm.contracts import LLMConfig, LLMResponse
from core.llm.live_lookup import is_source_allowed_for_live_lookup, needs_live_lookup
from core.main import _HudBridgeController
from core.memory.store import MemoryStore
from core.reflex.confirmation import PendingConfirmationStore
from core.reflex.dispatcher import ReflexDispatcher
from core.reflex.system_reflex import MockSystemActionBackend, SystemReflexHandler
from core.router.classifier import IntentRouter


def _encode_client_frame(
    opcode: int,
    payload: bytes,
    *,
    masked: bool = True,
    fin: bool = True,
    rsv: int = 0,
) -> bytes:
    length = len(payload)
    mask_bit = 0x80 if masked else 0x00
    fin_bit = 0x80 if fin else 0x00
    rsv_bits = (rsv & 0x07) << 4
    header = bytearray([fin_bit | rsv_bits | (opcode & 0x0F)])
    if length < 126:
        header.append(mask_bit | length)
    elif length < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))
    if not masked:
        return bytes(header) + payload
    mask_key = os.urandom(4)
    header.extend(mask_key)
    masked_bytes = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
    return bytes(header) + masked_bytes


def _raw_upgrade(
    host: str,
    port: int,
    *,
    host_header: str | None = None,
    origin: str | None = "http://127.0.0.1:5173",
) -> tuple[socket.socket, str, bytearray]:
    sock = socket.create_connection((host, port), timeout=3.0)
    raw_key = base64.b64encode(os.urandom(16)).decode("ascii")
    hh = host_header if host_header is not None else f"{host}:{port}"
    origin_line = f"Origin: {origin}\r\n" if origin is not None else ""
    req = (
        f"GET / HTTP/1.1\r\n"
        f"Host: {hh}\r\n"
        f"{origin_line}"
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
    head = buf[:sep].decode("ascii", errors="replace") if sep != -1 else buf.decode("ascii", errors="replace")
    leftover = bytearray(buf[sep + 4 :]) if sep != -1 else bytearray()
    sock.settimeout(0.25)
    return sock, head, leftover


def _read_ws_with_timeout(
    sock: socket.socket,
    rx_buf: bytearray,
    timeout_s: float = 2.0,
) -> tuple[bool, int, bytes] | None:
    stop_ev = threading.Event()
    timer = threading.Timer(timeout_s, stop_ev.set)
    timer.daemon = True
    timer.start()
    try:
        return read_ws_frame(sock, stop_ev, rx_buf=rx_buf)
    finally:
        timer.cancel()


class _FakeSampler:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class _FakeVision:
    def set_enabled(self, _val: bool) -> None:
        pass

    def stop(self) -> None:
        pass

    def get_state_payload(self) -> dict[str, object]:
        return {"active": False, "camera_ok": False, "fps": 0.0, "show_feed": True, "error": None}


class Stage70bWebSocketSecurityTests(unittest.TestCase):
    def test_ws_rejects_missing_or_mismatched_origin_with_403(self) -> None:
        bus = EventBus()
        bridge = WebSocketEventBridge(bus, host="127.0.0.1", port=0)
        bridge.start()
        try:
            sock_missing, head_missing, _ = _raw_upgrade("127.0.0.1", bridge.port, origin=None)
            try:
                self.assertIn("403 Forbidden", head_missing)
            finally:
                sock_missing.close()

            sock_evil, head_evil, _ = _raw_upgrade(
                "127.0.0.1", bridge.port, origin="https://evil.example"
            )
            try:
                self.assertIn("403 Forbidden", head_evil)
            finally:
                sock_evil.close()
        finally:
            bridge.stop()

    def test_ws_rejects_mismatched_host_header_with_403(self) -> None:
        bus = EventBus()
        bridge = WebSocketEventBridge(bus, host="127.0.0.1", port=0)
        bridge.start()
        try:
            sock, head, _ = _raw_upgrade(
                "127.0.0.1",
                bridge.port,
                host_header="attacker.example:8765",
                origin="http://127.0.0.1:5173",
            )
            try:
                self.assertIn("403 Forbidden", head)
            finally:
                sock.close()
        finally:
            bridge.stop()

    def test_ws_requires_valid_auth_token_before_snapshot_and_rejects_wrong_or_missing_token(self) -> None:
        bus = EventBus()
        commands: list[dict[str, object]] = []
        bridge = WebSocketEventBridge(
            bus,
            host="127.0.0.1",
            port=0,
            on_command=commands.append,
            auth_token="super-secret-stage7-token",
            auth_timeout_s=0.35,
        )
        bridge.start()
        try:
            # 1. Wrong token -> close frame 4001, zero SNAPSHOT frames
            sock_bad, head_bad, rx_bad = _raw_upgrade("127.0.0.1", bridge.port)
            try:
                self.assertIn("101 Switching Protocols", head_bad)
                sock_bad.sendall(
                    _encode_client_frame(0x1, json.dumps({"cmd": "auth", "token": "wrong"}).encode("utf-8"))
                )
                frame = _read_ws_with_timeout(sock_bad, rx_bad, timeout_s=1.5)
                self.assertIsNotNone(frame)
                self.assertEqual(frame[1], 0x8)  # CLOSE, not SNAPSHOT text frame
                self.assertEqual(struct.unpack("!H", frame[2][:2])[0], 4001)
            finally:
                sock_bad.close()

            # 2. Non-auth command before auth -> rejected without dispatching stop_tts
            sock_pre, _head_pre, rx_pre = _raw_upgrade("127.0.0.1", bridge.port)
            try:
                sock_pre.sendall(
                    _encode_client_frame(0x1, json.dumps({"cmd": "stop_tts"}).encode("utf-8"))
                )
                frame = _read_ws_with_timeout(sock_pre, rx_pre, timeout_s=1.5)
                self.assertIsNotNone(frame)
                self.assertEqual(frame[1], 0x8)
                self.assertEqual(commands, [])
            finally:
                sock_pre.close()

            # 3. Missing auth hits short auth_timeout_s and disconnects without SNAPSHOT
            sock_idle, _head_idle, rx_idle = _raw_upgrade("127.0.0.1", bridge.port)
            try:
                frame = _read_ws_with_timeout(sock_idle, rx_idle, timeout_s=1.5)
                self.assertIsNotNone(frame)
                self.assertEqual(frame[1], 0x8)
            finally:
                sock_idle.close()

            # 4. Valid auth succeeds and immediately delivers SNAPSHOT
            sock_ok, _head_ok, rx_ok = _raw_upgrade("127.0.0.1", bridge.port)
            try:
                sock_ok.sendall(
                    _encode_client_frame(
                        0x1, json.dumps({"cmd": "auth", "token": "super-secret-stage7-token"}).encode("utf-8")
                    )
                )
                snap_frame = _read_ws_with_timeout(sock_ok, rx_ok, timeout_s=1.5)
                self.assertIsNotNone(snap_frame)
                self.assertEqual(snap_frame[1], 0x1)
                snap = json.loads(snap_frame[2].decode("utf-8"))
                self.assertEqual(snap["type"], "SNAPSHOT")
            finally:
                sock_ok.close()
        finally:
            bridge.stop()

    def test_ws_rejects_unmasked_client_frame_per_rfc6455(self) -> None:
        bus = EventBus()
        commands: list[dict[str, object]] = []
        bridge = WebSocketEventBridge(
            bus,
            host="127.0.0.1",
            port=0,
            on_command=commands.append,
            auth_token="mask-test-token",
        )
        bridge.start()
        sock = None
        try:
            sock, _head, rx = _raw_upgrade("127.0.0.1", bridge.port)
            sock.sendall(
                _encode_client_frame(0x1, json.dumps({"cmd": "auth", "token": "mask-test-token"}).encode("utf-8"))
            )
            snap = _read_ws_with_timeout(sock, rx, timeout_s=1.5)
            self.assertIsNotNone(snap)

            # Now send UNMASKED client text frame (RFC 6455 violation)
            sock.sendall(
                _encode_client_frame(0x1, json.dumps({"cmd": "stop_tts"}).encode("utf-8"), masked=False)
            )
            frame = _read_ws_with_timeout(sock, rx, timeout_s=1.5)
            self.assertIsNotNone(frame)
            self.assertEqual(frame[1], 0x8)  # CLOSE 1002 protocol error
            self.assertEqual(commands, [])
        finally:
            if sock is not None:
                sock.close()
            bridge.stop()

    def test_ws_schema_validation_and_rate_limit(self) -> None:
        bus = EventBus()
        commands: list[dict[str, object]] = []
        bridge = WebSocketEventBridge(
            bus,
            host="127.0.0.1",
            port=0,
            on_command=commands.append,
            auth_token="rate-limit-token",
        )
        bridge.start()
        sock = None
        try:
            sock, _head, rx = _raw_upgrade("127.0.0.1", bridge.port)
            sock.sendall(
                _encode_client_frame(0x1, json.dumps({"cmd": "auth", "token": "rate-limit-token"}).encode("utf-8"))
            )
            _ = _read_ws_with_timeout(sock, rx, timeout_s=1.5)

            # Burst 35 ping-like valid commands (>30 per 5s cap)
            for _ in range(35):
                sock.sendall(_encode_client_frame(0x1, json.dumps({"cmd": "stop_tts"}).encode("utf-8")))

            seen_error = False
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not seen_error:
                f = _read_ws_with_timeout(sock, rx, timeout_s=0.4)
                if f is None or f[1] != 0x1:
                    continue
                ev = json.loads(f[2].decode("utf-8"))
                if ev["type"] == "ERROR" and "rate limit" in ev["payload"].get("message", "").lower():
                    seen_error = True
            self.assertTrue(seen_error)
            self.assertLessEqual(len(commands), 30)
        finally:
            if sock is not None:
                sock.close()
            bridge.stop()

    def test_authenticated_client_survives_past_auth_timeout_with_real_clock(self) -> None:
        bus = EventBus()
        commands: list[dict[str, object]] = []
        bridge = WebSocketEventBridge(
            bus,
            host="127.0.0.1",
            port=0,
            on_command=commands.append,
            auth_token="long-lived-session-token",
            auth_timeout_s=0.15,
            idle_timeout_s=5.0,
        )
        bridge.start()
        sock = None
        try:
            sock, head, rx = _raw_upgrade("127.0.0.1", bridge.port)
            self.assertIn("101 Switching Protocols", head)
            sock.sendall(
                _encode_client_frame(
                    0x1,
                    json.dumps({"cmd": "auth", "token": "long-lived-session-token"}).encode("utf-8"),
                )
            )
            snap = _read_ws_with_timeout(sock, rx, timeout_s=1.5)
            self.assertIsNotNone(snap)
            self.assertEqual(json.loads(snap[2].decode("utf-8"))["type"], "SNAPSHOT")

            # Wait strictly > 2x auth_timeout_s on the real clock without mocking clock_fn
            time.sleep(0.35)

            bus.emit(EventType.USER_TRANSCRIPT, {"text": "still connected past auth_timeout"})
            ev_frame = _read_ws_with_timeout(sock, rx, timeout_s=1.5)
            self.assertIsNotNone(ev_frame)
            self.assertEqual(ev_frame[1], 0x1)
            ev_obj = json.loads(ev_frame[2].decode("utf-8"))
            self.assertEqual(ev_obj["type"], "USER_TRANSCRIPT")
            self.assertEqual(ev_obj["payload"]["text"], "still connected past auth_timeout")

            sock.sendall(_encode_client_frame(0x1, json.dumps({"cmd": "stop_tts"}).encode("utf-8")))
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and not commands:
                time.sleep(0.01)
            self.assertEqual(commands, [{"cmd": "stop_tts"}])
        finally:
            if sock is not None:
                sock.close()
            bridge.stop()

    def test_post_auth_idle_timeout_keepalive_and_disconnect(self) -> None:
        bus = EventBus()
        bridge = WebSocketEventBridge(
            bus,
            host="127.0.0.1",
            port=0,
            auth_token="idle-token",
            auth_timeout_s=0.5,
            idle_timeout_s=0.30,
        )
        bridge.start()
        sock_keepalive = sock_idle = None
        try:
            # 1. Keepalive client replies PONG to server PING and survives past idle_timeout_s
            sock_keepalive, _h1, rx1 = _raw_upgrade("127.0.0.1", bridge.port)
            sock_keepalive.sendall(
                _encode_client_frame(0x1, json.dumps({"cmd": "auth", "token": "idle-token"}).encode("utf-8"))
            )
            _ = _read_ws_with_timeout(sock_keepalive, rx1, timeout_s=1.5)  # SNAPSHOT

            ping_frame = _read_ws_with_timeout(sock_keepalive, rx1, timeout_s=1.0)
            self.assertIsNotNone(ping_frame)
            self.assertEqual(ping_frame[1], 0x9)  # Server keepalive PING
            sock_keepalive.sendall(_encode_client_frame(0xA, ping_frame[2]))

            time.sleep(0.20)
            bus.emit(EventType.USER_TRANSCRIPT, {"text": "alive after pong"})
            live_ev = _read_ws_with_timeout(sock_keepalive, rx1, timeout_s=1.0)
            self.assertIsNotNone(live_ev)
            self.assertEqual(live_ev[1], 0x1)

            # 2. Completely silent client is closed cleanly at idle_timeout_s
            sock_idle, _h2, rx2 = _raw_upgrade("127.0.0.1", bridge.port)
            sock_idle.sendall(
                _encode_client_frame(0x1, json.dumps({"cmd": "auth", "token": "idle-token"}).encode("utf-8"))
            )
            _ = _read_ws_with_timeout(sock_idle, rx2, timeout_s=1.5)  # SNAPSHOT

            seen_close = False
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and not seen_close:
                f = _read_ws_with_timeout(sock_idle, rx2, timeout_s=0.5)
                if f is None:
                    break
                if f[1] == 0x8:
                    seen_close = True
            self.assertTrue(seen_close)
        finally:
            for s in (sock_keepalive, sock_idle):
                if s is not None:
                    s.close()
            bridge.stop()

    def test_slowloris_http_header_timeout_closes_incomplete_upgrade(self) -> None:
        bus = EventBus()
        bridge = WebSocketEventBridge(
            bus,
            host="127.0.0.1",
            port=0,
            header_timeout_s=0.20,
        )
        bridge.start()
        sock = None
        try:
            sock = socket.create_connection(("127.0.0.1", bridge.port), timeout=2.0)
            sock.sendall(f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{bridge.port}\r\n".encode("ascii"))
            sock.settimeout(1.5)
            chunks = bytearray()
            while True:
                data = sock.recv(1024)
                if not data:
                    break
                chunks.extend(data)
            self.assertIn(b"408 Request Timeout", bytes(chunks))
        finally:
            if sock is not None:
                sock.close()
            bridge.stop()

    def test_duplicate_host_missing_version_and_invalid_key_rejected_with_400(self) -> None:
        bus = EventBus()
        bridge = WebSocketEventBridge(bus, host="127.0.0.1", port=0)
        bridge.start()
        try:
            valid_key = base64.b64encode(os.urandom(16)).decode("ascii")
            cases = [
                # Duplicate Host header
                (
                    f"GET / HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{bridge.port}\r\n"
                    f"Host: localhost:{bridge.port}\r\n"
                    f"Origin: http://127.0.0.1:5173\r\n"
                    f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {valid_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
                ),
                # Missing Sec-WebSocket-Version
                (
                    f"GET / HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{bridge.port}\r\n"
                    f"Origin: http://127.0.0.1:5173\r\n"
                    f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {valid_key}\r\n\r\n"
                ),
                # Wrong Sec-WebSocket-Version
                (
                    f"GET / HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{bridge.port}\r\n"
                    f"Origin: http://127.0.0.1:5173\r\n"
                    f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {valid_key}\r\nSec-WebSocket-Version: 12\r\n\r\n"
                ),
                # Invalid non-16-byte Sec-WebSocket-Key
                (
                    f"GET / HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{bridge.port}\r\n"
                    f"Origin: http://127.0.0.1:5173\r\n"
                    f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {base64.b64encode(b'short').decode('ascii')}\r\nSec-WebSocket-Version: 13\r\n\r\n"
                ),
            ]
            for req in cases:
                sock = socket.create_connection(("127.0.0.1", bridge.port), timeout=2.0)
                try:
                    sock.sendall(req.encode("ascii"))
                    resp = sock.recv(1024).decode("ascii", errors="replace")
                    self.assertIn("400 Bad Request", resp)
                finally:
                    sock.close()
        finally:
            bridge.stop()

    def test_1002_socket_close_on_rsv_reserved_opcode_and_mid_fragment_text_frame(self) -> None:
        bus = EventBus()
        commands: list[dict[str, object]] = []
        bridge = WebSocketEventBridge(
            bus,
            host="127.0.0.1",
            port=0,
            on_command=commands.append,
            auth_token="proto-1002-token",
        )
        bridge.start()
        try:
            bad_sequences = [
                # Non-zero RSV1 bit on valid TEXT opcode
                [_encode_client_frame(0x1, json.dumps({"cmd": "stop_tts"}).encode("utf-8"), rsv=0x4)],
                # Reserved non-control opcode 0x3
                [_encode_client_frame(0x3, b"reserved")],
                # Mid-fragment: start un-finished TEXT fragment then send non-continuation TEXT frame
                [
                    _encode_client_frame(0x1, b'{"cmd":', fin=False),
                    _encode_client_frame(0x1, json.dumps({"cmd": "stop_tts"}).encode("utf-8"), fin=True),
                ],
            ]
            for frames in bad_sequences:
                sock, _head, rx = _raw_upgrade("127.0.0.1", bridge.port)
                try:
                    sock.sendall(
                        _encode_client_frame(
                            0x1, json.dumps({"cmd": "auth", "token": "proto-1002-token"}).encode("utf-8")
                        )
                    )
                    snap = _read_ws_with_timeout(sock, rx, timeout_s=1.5)
                    self.assertIsNotNone(snap)

                    for raw_frame in frames:
                        sock.sendall(raw_frame)

                    close_frame = _read_ws_with_timeout(sock, rx, timeout_s=1.5)
                    self.assertIsNotNone(close_frame)
                    self.assertEqual(close_frame[1], 0x8)
                    self.assertEqual(struct.unpack("!H", close_frame[2][:2])[0], 1002)

                    # Verify server also closes the TCP socket cleanly after sending 1002
                    eof_frame = _read_ws_with_timeout(sock, rx, timeout_s=1.0)
                    self.assertIsNone(eof_frame)
                finally:
                    sock.close()
            self.assertEqual(commands, [])
        finally:
            bridge.stop()

    def test_preauth_and_client_caps_are_enforced_independently(self) -> None:
        bus = EventBus()
        bridge = WebSocketEventBridge(
            bus,
            host="127.0.0.1",
            port=0,
            auth_token="cap-token",
            max_preauth=2,
            max_clients=2,
            header_timeout_s=2.0,
            auth_timeout_s=2.0,
        )
        bridge.start()
        sockets: list[socket.socket] = []
        try:
            # 1. Hold 2 pre-auth sockets open -> 3rd gets 503 Service Unavailable
            for _ in range(2):
                s = socket.create_connection(("127.0.0.1", bridge.port), timeout=2.0)
                s.sendall(f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{bridge.port}\r\n".encode("ascii"))
                sockets.append(s)

            # Give accept thread a moment to enter both pre-auth handlers
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and bridge._preauth_count < 2:
                time.sleep(0.01)

            s_pre_overflow = socket.create_connection(("127.0.0.1", bridge.port), timeout=2.0)
            sockets.append(s_pre_overflow)
            resp_503 = s_pre_overflow.recv(1024).decode("ascii", errors="replace")
            self.assertIn("503 Service Unavailable", resp_503)

            # Close those 2 stalled pre-auth sockets cleanly so new upgrades can pass pre-auth slot
            for s in sockets[:2]:
                s.close()
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and bridge._preauth_count > 0:
                time.sleep(0.01)

            # 2. Authenticate 2 full clients -> 3rd authenticated connection exceeds max_clients=2
            for _ in range(2):
                sc, _hd, rx = _raw_upgrade("127.0.0.1", bridge.port)
                sockets.append(sc)
                sc.sendall(
                    _encode_client_frame(0x1, json.dumps({"cmd": "auth", "token": "cap-token"}).encode("utf-8"))
                )
                snap = _read_ws_with_timeout(sc, rx, timeout_s=1.5)
                self.assertIsNotNone(snap)
                self.assertEqual(json.loads(snap[2].decode("utf-8"))["type"], "SNAPSHOT")

            sc3, _hd3, rx3 = _raw_upgrade("127.0.0.1", bridge.port)
            sockets.append(sc3)
            sc3.sendall(
                _encode_client_frame(0x1, json.dumps({"cmd": "auth", "token": "cap-token"}).encode("utf-8"))
            )
            rej_frame = _read_ws_with_timeout(sc3, rx3, timeout_s=1.5)
            self.assertIsNotNone(rej_frame)
            self.assertEqual(rej_frame[1], 0x8)
            self.assertEqual(struct.unpack("!H", rej_frame[2][:2])[0], 1013)
        finally:
            for s in sockets:
                try:
                    s.close()
                except OSError:
                    pass
            bridge.stop()


class Stage70bConfirmationAndErgonomicsTests(unittest.TestCase):
    def _build_controller(
        self,
        *,
        clock_fn=None,
        ttl_s: float = 30.0,
        output_lines: list[str] | None = None,
    ) -> tuple[_HudBridgeController, MemoryStore, MockSystemActionBackend, ReflexDispatcher, EventBus]:
        bus = EventBus()
        store = MemoryStore(":memory:")
        sys_backend = MockSystemActionBackend()
        sys_handler = SystemReflexHandler(action_backend=sys_backend)
        conf_store = PendingConfirmationStore(ttl_s=ttl_s, clock_fn=clock_fn)
        dispatcher = ReflexDispatcher(
            system_handler=sys_handler,
            memory_store=store,
            confirmation_ttl_s=ttl_s,
            confirmation_store=conf_store,
        )
        lines = output_lines if output_lines is not None else []
        ctrl = _HudBridgeController(
            bus=bus,
            ws_port=0,
            on_ask=lambda _text: None,
            on_system_intent=lambda intent, args: dispatcher.system_handler.handle(intent, args),
            output_fn=lines.append,
            telemetry_sampler=_FakeSampler(),
            vision_engine=_FakeVision(),
            memory_store=store,
            confirmation_store=dispatcher.confirmation_store,
        )
        dispatcher.on_store_confirm = ctrl.execute_confirmed_pending
        return ctrl, store, sys_backend, dispatcher, bus

    def test_standalone_hud_prints_ready_to_open_token_url_when_auto_generated(self) -> None:
        lines_auto: list[str] = []
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VICTOR_WS_TOKEN", None)
            ctrl, store, _backend, _disp, _bus = self._build_controller(output_lines=lines_auto)
            try:
                ctrl.start()
                self.assertTrue(ctrl.bridge.auto_generated_token)
                joined = "\n".join(lines_auto)
                self.assertIn(f"http://127.0.0.1:5173/?port={ctrl.bridge.port}#token={ctrl.bridge.ws_token}", joined)
            finally:
                ctrl.stop()
                store.close()

        lines_env: list[str] = []
        with patch.dict(os.environ, {"VICTOR_WS_TOKEN": "launcher-provided-token"}):
            ctrl2, store2, _backend2, _disp2, _bus2 = self._build_controller(output_lines=lines_env)
            try:
                ctrl2.start()
                self.assertFalse(ctrl2.bridge.auto_generated_token)
                self.assertEqual(ctrl2.bridge.ws_token, "launcher-provided-token")
                joined2 = "\n".join(lines_env)
                self.assertNotIn("#token=", joined2)
            finally:
                ctrl2.stop()
                store2.close()

    def test_memory_clear_and_task_delete_require_server_confirmation(self) -> None:
        ctrl, store, _backend, _disp, bus = self._build_controller()
        confirm_events: list[dict[str, object]] = []
        bus.subscribe(
            lambda ev: confirm_events.append(dict(ev.payload)) if ev.type == EventType.CONFIRM_REQUIRED else None
        )
        try:
            ctrl.start()
            store.save_fact("city", "Chennai")
            task_id = int(store.add_task("Prepare Stage 7")["id"])

            ctrl.handle_command({"cmd": "memory_clear"})
            ctrl.handle_command({"cmd": "task_delete", "id": task_id})

            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline and len(confirm_events) < 2:
                time.sleep(0.02)

            self.assertEqual(len(confirm_events), 2)
            # Still intact before confirm_action
            self.assertEqual(len(store.list_facts()), 1)
            self.assertEqual(len(store.list_tasks()), 1)

            for ev in confirm_events:
                ctrl.handle_command({"cmd": "confirm_action", "action_id": ev["action_id"]})

            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline and (store.list_facts() or store.list_tasks()):
                time.sleep(0.02)

            self.assertEqual(store.list_facts(), [])
            self.assertEqual(store.list_tasks(), [])
        finally:
            ctrl.stop()
            store.close()

    def test_pending_confirmation_expires_after_30s_ttl(self) -> None:
        now = [100.0]
        ctrl, store, sys_backend, _disp, bus = self._build_controller(
            clock_fn=lambda: now[0],
            ttl_s=30.0,
        )
        confirm_events: list[dict[str, object]] = []
        errors: list[dict[str, object]] = []

        def _on_ev(ev) -> None:
            if ev.type == EventType.CONFIRM_REQUIRED:
                confirm_events.append(dict(ev.payload))
            elif ev.type == EventType.ERROR:
                errors.append(dict(ev.payload))

        bus.subscribe(_on_ev)
        try:
            ctrl.start()
            ctrl.handle_command({"cmd": "quick_action", "action": "lock", "confirmed": True})
            self.assertEqual(len(confirm_events), 1)
            self.assertEqual(sys_backend.lock_calls, 0)

            now[0] = 131.0  # > 30s TTL elapsed
            ctrl.handle_command({"cmd": "confirm_action", "action_id": confirm_events[0]["action_id"]})

            self.assertEqual(sys_backend.lock_calls, 0)
            self.assertTrue(any("expired" in str(e.get("message", "")).lower() for e in errors))
        finally:
            ctrl.stop()
            store.close()

    def test_voice_confirm_yes_executes_hud_issued_pending_confirmation(self) -> None:
        ctrl, store, sys_backend, dispatcher, bus = self._build_controller()
        confirm_events: list[dict[str, object]] = []
        bus.subscribe(
            lambda ev: confirm_events.append(dict(ev.payload)) if ev.type == EventType.CONFIRM_REQUIRED else None
        )
        try:
            ctrl.start()
            # Trigger lock from HUD side -> waits on server store
            ctrl.handle_command({"cmd": "quick_action", "action": "lock"})
            self.assertEqual(len(confirm_events), 1)
            self.assertEqual(sys_backend.lock_calls, 0)
            self.assertTrue(dispatcher.has_pending_confirmation)

            # Confirm via spoken "yes" through IntentRouter + ReflexDispatcher
            route = IntentRouter().classify("yes")
            res = dispatcher.dispatch(route)
            self.assertTrue(res.handled)
            self.assertEqual(sys_backend.lock_calls, 1)
            self.assertFalse(dispatcher.has_pending_confirmation)
        finally:
            ctrl.stop()
            store.close()


class Stage70bMemoryProvenanceAndLookupTests(unittest.TestCase):
    def test_sqlite_v1_migration_adds_source_column_and_enables_wal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy_v1.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE schema_version (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                INSERT INTO schema_version(version, applied_at) VALUES (1, '2026-01-01T00:00:00Z');
                CREATE TABLE facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL UNIQUE,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    due_hint TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                );
                CREATE TABLE turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    route TEXT NOT NULL,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    tools_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                INSERT INTO turns (user_text, assistant_text, route, latency_ms, tools_json, created_at)
                VALUES ('hello', 'hi there', 'CONVERSATION', 12.0, '[]', '2026-01-01T00:00:00Z');
                """
            )
            conn.commit()
            conn.close()

            store = MemoryStore(db_path)
            try:
                version = int(store._conn.execute("SELECT MAX(version) FROM schema_version;").fetchone()[0])
                journal = store.get_journal_mode().lower()
                self.assertGreaterEqual(version, 2)
                self.assertEqual(journal, "wal")

                turns = store.list_turns(limit=10)
                self.assertEqual(len(turns), 1)
                self.assertEqual(turns[0]["source"], "user")

                store.log_turn(
                    user_text="who is cm of tn",
                    assistant_text="C. Joseph Vijay",
                    route="CONVERSATION",
                    source="web",
                )
                turns2 = store.list_turns(limit=10)
                self.assertEqual(turns2[0]["source"], "web")

                with self.assertRaises(ValueError):
                    store.log_turn(
                        user_text="x",
                        assistant_text="y",
                        route="CONVERSATION",
                        source="invalid_origin",
                    )
            finally:
                store.close()

    def test_memory_resume_with_web_turn_taints_llm_session(self) -> None:
        store = MemoryStore(":memory:")
        captured_calls: list[dict[str, object]] = []

        class _FakeLLMBackend:
            name = "ollama"

            def is_available(self) -> bool:
                return True

            def generate(self, messages, **kwargs) -> LLMResponse:
                captured_calls.append({"messages": messages, "kwargs": kwargs})
                return LLMResponse(text="ok", model="fake", provider="ollama", latency_ms=1.0)

        brain = HybridLLMBrain(
            config=LLMConfig(live_lookup_enabled=True),
            providers={"ollama": _FakeLLMBackend()},
        )
        dispatcher = ReflexDispatcher(llm=brain, memory_store=store)
        try:
            store.log_turn(
                user_text="who is cm of tn",
                assistant_text="C. Joseph Vijay",
                route="CONVERSATION",
                source="web",
            )
            self.assertFalse(brain._history_tainted)

            route = IntentRouter().classify("continue what we were doing")
            res = dispatcher.dispatch(route)
            self.assertTrue(res.handled)
            self.assertTrue(brain._history_tainted)
            self.assertTrue(res.data.get("web_tainted"))

            # Subsequent tool-capable prompt must still have tools stripped due to web taint
            brain.ask(
                "open notepad",
                tools=[{"type": "function", "function": {"name": "open_app"}}],
            )
            self.assertEqual(len(captured_calls), 1)
            self.assertFalse(captured_calls[0]["kwargs"].get("tools"))
        finally:
            store.close()

    def test_non_user_query_sources_blocked_from_live_lookup(self) -> None:
        self.assertTrue(is_source_allowed_for_live_lookup("user"))
        self.assertTrue(is_source_allowed_for_live_lookup("hud"))
        self.assertTrue(is_source_allowed_for_live_lookup("voice"))
        self.assertFalse(is_source_allowed_for_live_lookup("mail"))
        self.assertFalse(is_source_allowed_for_live_lookup("call"))
        self.assertFalse(is_source_allowed_for_live_lookup("local_rag"))

        self.assertTrue(needs_live_lookup("who is the chief minister of tamil nadu", source="user"))
        self.assertFalse(needs_live_lookup("who is the chief minister of tamil nadu", source="mail"))
        self.assertFalse(needs_live_lookup("who is the chief minister of tamil nadu", source="call"))
        self.assertFalse(needs_live_lookup("who is the chief minister of tamil nadu", source="local_rag"))


if __name__ == "__main__":
    unittest.main()
