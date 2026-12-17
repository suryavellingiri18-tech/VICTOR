"""Stage 8F (Gate 3 Remediation & Verification) stdlib unit tests."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from core.events import EventBus, EventType, WebSocketEventBridge
from core.events.contracts import validate_inbound_ws_command
from core.events.ws_bridge import _OP_CLOSE, read_ws_frame
from core.llm.brain import HybridLLMBrain, LLMConfig, LLMResponse
from core.main import _HudBridgeController, build_arg_parser, run_hud_cli
from core.reflex.confirmation import PendingConfirmationStore
from core.reflex.system_reflex import Win32SystemActionBackend


class _StaticSampler:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def emit_once(self) -> None:
        pass


class _StubVisionEngine:
    def get_state_payload(self) -> dict[str, object]:
        return {"enabled": False, "feed_visible": False}

    def set_enabled(self, _enabled: bool) -> dict[str, object]:
        return self.get_state_payload()

    def stop(self) -> None:
        pass


class _StubVoiceSession:
    voice_output_enabled = False

    def stop_tts(self) -> None:
        pass

    def start_listen_once(self) -> None:
        pass

    def cancel_listen(self) -> None:
        pass

    def set_voice_output(self, enabled: bool) -> None:
        self.voice_output_enabled = bool(enabled)

    def emit_voice_state(self) -> None:
        pass

    def close(self) -> None:
        pass


class _StubDispatcher:
    def __init__(self) -> None:
        self.confirmation_store = PendingConfirmationStore()
        self.on_tool_call = None
        self.on_store_confirm = None
        self.on_confirm_required = None
        self.on_vision_control = None
        self.on_vision_feed = None
        self.on_vision_status = None
        self.memory_store = None


class Stage8FGate3HardeningTests(unittest.TestCase):
    def test_h1_ws_token_popped_from_env_and_stripped_from_child_process(self) -> None:
        secret = "stage8f-ephemeral-secret-token"
        with patch.dict(os.environ, {"VICTOR_WS_TOKEN": secret}, clear=False):
            bus = EventBus()
            bridge = WebSocketEventBridge(bus, host="127.0.0.1", port=0)
            self.assertEqual(bridge.ws_token, secret)
            self.assertNotIn("VICTOR_WS_TOKEN", os.environ)

        with tempfile.TemporaryDirectory() as tmpdir:
            probe_out = Path(tmpdir) / "child_env.txt"
            spawned: list[subprocess.Popen[Any]] = []

            def tracking_popen(cmd, **kwargs):  # type: ignore[no-untyped-def]
                proc = subprocess.Popen(cmd, **kwargs)
                spawned.append(proc)
                return proc

            class _ProbeBackend(Win32SystemActionBackend):
                def _resolve_command(self, _canonical: str):  # type: ignore[override]
                    script = (
                        "import os, pathlib; "
                        f"pathlib.Path({str(probe_out)!r}).write_text("
                        "os.environ.get('VICTOR_WS_TOKEN', 'ABSENT'), encoding='utf-8')"
                    )
                    return [sys.executable, "-c", script]

            class _FakeUser32:
                def keybd_event(self, *_args: int) -> None:
                    pass

            backend = _ProbeBackend(user32=_FakeUser32(), popen_fn=tracking_popen)
            with patch.dict(os.environ, {"VICTOR_WS_TOKEN": "must-not-inherit"}, clear=False):
                ok, _msg = backend.open_app("notepad")
                self.assertTrue(ok)
                self.assertEqual(len(spawned), 1)
                rc = spawned[0].wait(timeout=5.0)
                self.assertEqual(rc, 0)
            self.assertEqual(probe_out.read_text(encoding="utf-8"), "ABSENT")

    def test_h2_stdin_watchdog_flag_and_eof_clean_shutdown(self) -> None:
        args = build_arg_parser().parse_args(["--hud", "--stdin-watchdog"])
        self.assertTrue(args.hud)
        self.assertTrue(args.stdin_watchdog)

        read_fd, write_fd = os.pipe()
        completed: list[int] = []
        bus = EventBus()
        dispatcher = _StubDispatcher()
        with os.fdopen(read_fd, "rb", closefd=True) as fake_stdin:
            with patch("sys.stdin", fake_stdin):
                def _close_writer_soon() -> None:
                    time.sleep(0.15)
                    os.close(write_fd)

                closer = threading.Thread(target=_close_writer_soon, daemon=True)
                closer.start()
                rc = run_hud_cli(
                    output_fn=lambda _msg: None,
                    ws_port=0,
                    dispatcher=dispatcher,
                    event_bus=bus,
                    telemetry_sampler=_StaticSampler(),
                    vision_engine=_StubVisionEngine(),
                    voice_session=_StubVoiceSession(),
                    prewarm=False,
                    cloud_only=True,
                    stdin_watchdog=True,
                )
                completed.append(rc)
                closer.join(timeout=2.0)

        self.assertEqual(completed, [0])

    def test_h4_setup_status_reports_real_local_only_and_v2_privacy(self) -> None:
        def _collect_setup_status(*, cloud_only: bool, ollama_reachable: bool) -> dict[str, object]:
            fake_report = {
                "app_name": "VICTOR",
                "version": "0.8.0-alpha",
                "ollama": {
                    "base_url": "http://localhost:11434",
                    "configured_model": "llama3.2:3b",
                    "reachable": ollama_reachable,
                    "model_present": ollama_reachable,
                    "keep_alive": "30m",
                },
                "cookbook": {"fit_status": "fit"},
                "mail": {"oauth_configured": False, "messages": 0},
                "rag": {"documents": 3},
                "env": {"keys": {}},
            }
            bus = EventBus()
            events = []
            bus.subscribe(events.append)
            ctrl = _HudBridgeController(
                bus=bus,
                ws_port=0,
                on_ask=lambda _t: None,
                telemetry_sampler=_StaticSampler(),
                vision_engine=_StubVisionEngine(),
                cloud_only=cloud_only,
            )
            try:
                with patch("core.main.run_doctor_check", return_value=fake_report):
                    ctrl.handle_command({"cmd": "get_setup_status"})
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline and not any(
                        e.type == EventType.SETUP_STATUS for e in events
                    ):
                        time.sleep(0.02)
                return next(e.payload for e in events if e.type == EventType.SETUP_STATUS)
            finally:
                ctrl.stop()

        cloud_payload = _collect_setup_status(cloud_only=True, ollama_reachable=True)
        self.assertTrue(cloud_payload["cloud_only"])
        self.assertFalse(cloud_payload["local_only"])
        self.assertTrue(cloud_payload["private_boundaries_local_only"])

        local_payload = _collect_setup_status(cloud_only=False, ollama_reachable=True)
        self.assertFalse(local_payload["cloud_only"])
        self.assertTrue(local_payload["local_only"])

        down_payload = _collect_setup_status(cloud_only=False, ollama_reachable=False)
        self.assertFalse(down_payload["local_only"])

        # V2: local_only=True must keep Ollama only even when cloud_only=True
        class _SpyProvider:
            def __init__(self, name: str) -> None:
                self.name = name
                self.calls = 0

            def is_available(self) -> bool:
                return True

            def generate(self, *_args: object, **_kwargs: object) -> LLMResponse:
                self.calls += 1
                return LLMResponse(
                    provider=self.name,
                    model="llama3.2:3b",
                    text=f"{self.name}:response",
                    latency_ms=2.0,
                )

        ollama_spy = _SpyProvider("ollama")
        cloud_spy = _SpyProvider("cloud")
        brain = HybridLLMBrain(
            config=LLMConfig(
                provider_order=("ollama", "cloud"),
                cloud_api_key="gsk_test_only",
                cloud_base_url="https://api.groq.com/openai/v1",
                cloud_model="llama-3.3-70b-versatile",
            ),
            providers={"ollama": ollama_spy, "cloud": cloud_spy},
            cloud_only=True,
        )
        resp = brain.ask("Check private mail summary", local_only=True, query_source="mail")
        self.assertEqual(resp.provider, "ollama")
        self.assertEqual(resp.text, "ollama:response")
        self.assertEqual(ollama_spy.calls, 1)
        self.assertEqual(cloud_spy.calls, 0)

    def test_v3_confirmation_entropy_ttl_replay_and_auth_bounds(self) -> None:
        now = [100.0]
        store = PendingConfirmationStore(ttl_s=2.0, clock_fn=lambda: now[0])
        p1 = store.issue(action="open_app", target_key="app:powershell", summary="Open PowerShell")
        p2 = store.issue(action="lock", target_key="system:lock", summary="Lock screen")
        self.assertGreaterEqual(len(p1.action_id), 12)
        self.assertNotEqual(p1.action_id, p2.action_id)

        approved = store.approve_by_action_id(p1.action_id)
        self.assertIsNotNone(approved)
        # Replay attempt with same action_id must return None
        self.assertIsNone(store.approve_by_action_id(p1.action_id))

        # Expire p2 past TTL
        now[0] += 3.0
        self.assertIsNone(store.approve_by_action_id(p2.action_id))

        # auth token type & length bounds
        ok_empty, _req, _err = validate_inbound_ws_command({"cmd": "auth", "token": ""})
        ok_int, _req2, _err2 = validate_inbound_ws_command({"cmd": "auth", "token": 12345})
        ok_long, _req3, _err3 = validate_inbound_ws_command({"cmd": "auth", "token": "a" * 257})
        ok_exact, req4, _err4 = validate_inbound_ws_command({"cmd": "auth", "token": "a" * 256})
        self.assertFalse(ok_empty)
        self.assertFalse(ok_int)
        self.assertFalse(ok_long)
        self.assertTrue(ok_exact)
        self.assertEqual(len(req4["token"]), 256)  # type: ignore[index]

    def test_l6_l9_ws_utf8_auth_comparison_and_duplicate_origin_rejection(self) -> None:
        raw_dup_origin = (
            b"GET / HTTP/1.1\r\n"
            b"Host: 127.0.0.1:8765\r\n"
            b"Origin: http://tauri.localhost\r\n"
            b"Origin: https://evil.example\r\n\r\n"
        )
        s_srv, s_cli = socket.socketpair()
        try:
            s_cli.sendall(raw_dup_origin)
            with self.assertRaises(ValueError):
                WebSocketEventBridge._read_http_headers(s_srv)
        finally:
            s_srv.close()
            s_cli.close()

        bus = EventBus()
        bridge = WebSocketEventBridge(bus, host="127.0.0.1", port=0, auth_token="ascii-secret-123")
        bridge.start()
        try:
            with socket.create_connection(("127.0.0.1", bridge.port), timeout=2.0) as sock:
                ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
                req = (
                    f"GET / HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{bridge.port}\r\n"
                    f"Origin: http://tauri.localhost\r\n"
                    f"Upgrade: websocket\r\n"
                    f"Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {ws_key}\r\n"
                    f"Sec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii")
                sock.sendall(req)
                resp = sock.recv(1024)
                self.assertIn(b"101 Switching Protocols", resp)

                mask_key = b"\x11\x22\x33\x44"
                bad_auth = json.dumps({"cmd": "auth", "token": "\u2603non-ascii-\u00e9"}).encode("utf-8")
                masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(bad_auth))
                header = bytearray([0x81])
                header.append(0x80 | len(masked))
                header.extend(mask_key)
                sock.sendall(bytes(header) + masked)

                sock.settimeout(2.0)
                stop = threading.Event()
                frame = read_ws_frame(sock, stop, require_masked=False)
                self.assertIsNotNone(frame)
                _fin, opcode, payload = frame  # type: ignore[misc]
                self.assertEqual(opcode, _OP_CLOSE)
                self.assertEqual(struct.unpack("!H", payload[:2])[0], 4001)
        finally:
            bridge.stop()

    def test_l1_l2_l4_tauri_manifest_job_object_and_csp(self) -> None:
        tauri_dir = Path(__file__).resolve().parents[1] / "ui" / "hud" / "src-tauri"
        conf = json.loads((tauri_dir / "tauri.conf.json").read_text(encoding="utf-8"))
        csp = conf["app"]["security"]["csp"]
        for directive in (
            "object-src 'none'",
            "base-uri 'self'",
            "frame-src 'none'",
            "child-src 'none'",
            "form-action 'none'",
        ):
            self.assertIn(directive, csp)

        lib_rs = (tauri_dir / "src" / "lib.rs").read_text(encoding="utf-8")
        self.assertIn("JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE", lib_rs)
        self.assertIn("size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() == 144", lib_rs)
        self.assertIn("--stdin-watchdog", lib_rs)
        self.assertIn('env_remove("PYTHONPATH")', lib_rs)
        self.assertIn('if window.label() != "main"', lib_rs)
        self.assertIn('if window.label() != "activity-strip"', lib_rs)
        self.assertNotIn('matches!(window.label(), "main" | "activity-strip")', lib_rs)


if __name__ == "__main__":
    unittest.main()
