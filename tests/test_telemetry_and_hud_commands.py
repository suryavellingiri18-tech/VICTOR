"""Offline unit and loopback integration tests for Stage 4A-2 Telemetry & HUD Commands.

Tests SystemTelemetrySampler (mocked Win32 kernel32 structures, nvidia-smi
CSV & missing fallback, CoreAudio volume reader) without touching live OS APIs,
plus bidirectional WebSocket HUD commands (`ask`, `set_volume`, `--hud` mode).
"""

from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import json
import os
import socket
import struct
import threading
import time
from typing import Any
import unittest

from core.events import (
    AssistantState,
    EventBus,
    EventType,
    SystemTelemetrySampler,
    VictorEvent,
    read_ws_frame,
)
from core.events.telemetry import _MEMORYSTATUSEX, _SYSTEM_POWER_STATUS
from core.main import _HudBridgeController, _dispatch_text_turn_to_bus, build_arg_parser, run_hud_cli
from core.reflex import MockSystemActionBackend, MockWindowBackend, ReflexDispatcher, SystemReflexHandler, WindowControlHandler
from core.router import IntentRouter


def _encode_masked_client_frame(opcode: int, payload: bytes = b"") -> bytes:
    mask_key = b"\x21\x43\x65\x87"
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


class TestSystemTelemetrySampler(unittest.TestCase):
    """Verify real Win32 / nvidia-smi / CoreAudio metric sampling via mocks."""

    def test_samples_win32_structures_gpu_and_volume(self) -> None:
        cpu_ticks = iter([
            (1000, 1000, 0),
            (1750, 1750, 250),  # total_delta=1000 (750 kernel + 250 user), idle_delta=750 -> busy=25%
        ])
        run_kwargs: list[dict[str, Any]] = []

        class _FakeKernel32:
            def GetSystemTimes(self, idle_p: Any, kernel_p: Any, user_p: Any) -> int:
                idle_v, kern_v, usr_v = next(cpu_ticks)
                for ptr, val in ((idle_p, idle_v), (kernel_p, kern_v), (user_p, usr_v)):
                    ft = ctypes.cast(ptr, ctypes.POINTER(wintypes.FILETIME)).contents
                    ft.dwLowDateTime = val & 0xFFFFFFFF
                    ft.dwHighDateTime = (val >> 32) & 0xFFFFFFFF
                return 1

            def GlobalMemoryStatusEx(self, mem_p: Any) -> int:
                mem = ctypes.cast(mem_p, ctypes.POINTER(_MEMORYSTATUSEX)).contents
                mem.ullTotalPhys = 16 * (1024**3)
                mem.ullAvailPhys = 4 * (1024**3)  # 12 GB used = 75.0%
                mem.dwMemoryLoad = 75
                return 1

            def GetSystemPowerStatus(self, pwr_p: Any) -> int:
                pwr = ctypes.cast(pwr_p, ctypes.POINTER(_SYSTEM_POWER_STATUS)).contents
                pwr.ACLineStatus = 1
                pwr.BatteryFlag = 8  # Charging
                pwr.BatteryLifePercent = 82
                pwr.BatteryLifeTime = 5400
                return 1

        class _FakeProc:
            returncode = 0
            stdout = "37.5, 2048, 8192\n"

        def fake_run(_cmd: list[str], **kwargs: Any) -> _FakeProc:
            run_kwargs.append(kwargs)
            return _FakeProc()

        bus = EventBus()
        sampler = SystemTelemetrySampler(
            bus,
            interval_s=0.5,
            kernel32=_FakeKernel32(),
            run_fn=fake_run,
            volume_reader=lambda: 55,
        )

        # First sample primes CPU delta baseline -> cpu_pct=None, rest populated
        ev1 = sampler.emit_once()
        self.assertEqual(ev1.type, EventType.TELEMETRY_UPDATED)
        self.assertEqual(ev1.type.value, "telemetry_updated")
        self.assertIsNone(ev1.payload["cpu_pct"])
        self.assertEqual(ev1.payload["ram_pct"], 75.0)
        self.assertEqual(ev1.payload["ram_used_gb"], 12.0)
        self.assertEqual(ev1.payload["ram_total_gb"], 16.0)
        self.assertEqual(ev1.payload["gpu_pct"], 37.5)
        self.assertEqual(ev1.payload["vram_used_mb"], 2048.0)
        self.assertEqual(ev1.payload["vram_total_mb"], 8192.0)
        self.assertTrue(ev1.payload["has_battery"])
        self.assertEqual(ev1.payload["battery_pct"], 82)
        self.assertTrue(ev1.payload["battery_charging"])
        self.assertTrue(ev1.payload["battery_plugged_in"])
        self.assertEqual(ev1.payload["battery_seconds_remaining"], 5400)
        self.assertEqual(ev1.payload["volume_pct"], 55)
        self.assertIn("creationflags", run_kwargs[0])

        # Second sample computes exact CPU %
        ev2 = sampler.emit_once()
        self.assertEqual(ev2.payload["cpu_pct"], 25.0)

    def test_graceful_none_when_gpu_battery_and_audio_unavailable(self) -> None:
        class _DesktopKernel32:
            def GetSystemTimes(self, *_args: Any) -> int:
                return 0

            def GlobalMemoryStatusEx(self, *_args: Any) -> int:
                return 0

            def GetSystemPowerStatus(self, pwr_p: Any) -> int:
                pwr = ctypes.cast(pwr_p, ctypes.POINTER(_SYSTEM_POWER_STATUS)).contents
                pwr.ACLineStatus = 1
                pwr.BatteryFlag = 128  # No system battery
                pwr.BatteryLifePercent = 255
                pwr.BatteryLifeTime = 0xFFFFFFFF
                return 1

        def missing_nvidia(*_a: Any, **_kw: Any) -> Any:
            raise FileNotFoundError("nvidia-smi not installed")

        def failing_vol() -> int | None:
            raise OSError("No render device")

        bus = EventBus()
        sampler = SystemTelemetrySampler(
            bus,
            kernel32=_DesktopKernel32(),
            run_fn=missing_nvidia,
            volume_reader=failing_vol,
        )
        snap = sampler.sample()
        self.assertIsNone(snap["cpu_pct"])
        self.assertIsNone(snap["ram_pct"])
        self.assertIsNone(snap["gpu_pct"])
        self.assertFalse(snap["has_battery"])
        self.assertIsNone(snap["battery_pct"])
        self.assertIsNone(snap["volume_pct"])

    def test_sampler_start_and_stop_lifecycle(self) -> None:
        bus = EventBus()
        seen: list[VictorEvent] = []
        bus.subscribe(seen.append)

        class _NoopKernel32:
            def GetSystemTimes(self, *_a: Any) -> int:
                return 0

            def GlobalMemoryStatusEx(self, *_a: Any) -> int:
                return 0

            def GetSystemPowerStatus(self, *_a: Any) -> int:
                return 0

        sampler = SystemTelemetrySampler(
            bus,
            interval_s=0.25,
            kernel32=_NoopKernel32(),
            run_fn=lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError()),
            volume_reader=lambda: 60,
        )
        sampler.start()
        try:
            deadline = time.perf_counter() + 1.5
            while not seen and time.perf_counter() < deadline:
                time.sleep(0.02)
            self.assertTrue(sampler.is_running)
            self.assertGreaterEqual(len(seen), 1)
            self.assertEqual(seen[0].payload["volume_pct"], 60)
        finally:
            sampler.stop()
            self.assertFalse(sampler.is_running)

    def test_network_connectivity_probe_via_iphlpapi(self) -> None:
        class _NoopKernel32:
            def GetSystemTimes(self, *_a: Any) -> int:
                return 0

            def GlobalMemoryStatusEx(self, *_a: Any) -> int:
                return 0

            def GetSystemPowerStatus(self, *_a: Any) -> int:
                return 0

        def _make_iphlpapi(*, hr_best: int, if_idx: int, if_type: int, oper_status: int) -> Any:
            class _FakeIphlpapi:
                def GetBestInterface(self, _dest: int, idx_ptr: Any) -> int:
                    out = ctypes.cast(idx_ptr, ctypes.POINTER(wintypes.DWORD)).contents
                    out.value = if_idx
                    return hr_best

                def GetIfEntry(self, buf: Any) -> int:
                    raw = ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte * 1024)).contents
                    raw[516:520] = struct.pack("<I", if_type)
                    raw[544:548] = struct.pack("<I", oper_status)
                    return 0

            return _FakeIphlpapi()

        bus = EventBus()
        wifi_sampler = SystemTelemetrySampler(
            bus,
            kernel32=_NoopKernel32(),
            iphlpapi=_make_iphlpapi(hr_best=0, if_idx=5, if_type=71, oper_status=5),
            run_fn=lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError()),
            volume_reader=lambda: None,
        )
        wifi_snap = wifi_sampler.sample()
        self.assertTrue(wifi_snap["network_connected"])
        self.assertEqual(wifi_snap["network_type"], "Wi-Fi")

        eth_sampler = SystemTelemetrySampler(
            bus,
            kernel32=_NoopKernel32(),
            iphlpapi=_make_iphlpapi(hr_best=0, if_idx=2, if_type=6, oper_status=5),
            run_fn=lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError()),
            volume_reader=lambda: None,
        )
        eth_snap = eth_sampler.sample()
        self.assertTrue(eth_snap["network_connected"])
        self.assertEqual(eth_snap["network_type"], "Ethernet")

        off_sampler = SystemTelemetrySampler(
            bus,
            kernel32=_NoopKernel32(),
            iphlpapi=_make_iphlpapi(hr_best=1231, if_idx=0, if_type=71, oper_status=1),
            run_fn=lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError()),
            volume_reader=lambda: None,
        )
        off_snap = off_sampler.sample()
        self.assertFalse(off_snap["network_connected"])
        self.assertEqual(off_snap["network_type"], "Offline")


class TestHudBridgeBidirectionalCommands(unittest.TestCase):
    """Verify inbound HUD WebSocket commands (set_volume, ask) and --hud CLI mode."""

    def test_inbound_ask_and_set_volume_over_loopback_ws(self) -> None:
        bus = EventBus()
        sys_backend = MockSystemActionBackend(initial_volume=50)
        sys_handler = SystemReflexHandler(action_backend=sys_backend)
        dispatcher = ReflexDispatcher(
            system_handler=sys_handler,
            window_handler=WindowControlHandler(backend=MockWindowBackend()),
        )
        router = IntentRouter()
        dispatch_lock = threading.Lock()

        class _VolumeOnlySampler:
            def __init__(self) -> None:
                self.started = False
                self.stopped = False

            def start(self) -> None:
                self.started = True

            def stop(self) -> None:
                self.stopped = True

            def emit_once(self) -> VictorEvent:
                _ok, vol, _msg = sys_backend.get_volume()
                return bus.emit(EventType.TELEMETRY_UPDATED, {"volume_pct": vol})

        sampler = _VolumeOnlySampler()

        def on_ask(query_text: str) -> None:
            _dispatch_text_turn_to_bus(
                query_text,
                router=router,
                dispatcher=dispatcher,
                dispatch_lock=dispatch_lock,
                bus=bus,
                source="hud",
            )

        def on_set_volume(level: int) -> tuple[bool, str]:
            with dispatch_lock:
                res = sys_handler.handle("audio.volume", {"action": "set", "level": level})
            return res.handled, res.response_text

        ctrl = _HudBridgeController(
            bus=bus,
            ws_port=0,
            on_ask=on_ask,
            on_set_volume=on_set_volume,
            telemetry_sampler=sampler,
        )
        ctrl.start()
        sock = None
        try:
            self.assertTrue(sampler.started)
            sock, buf = _ws_connect("127.0.0.1", ctrl.bridge.port, token=ctrl.bridge.ws_token)
            snap = _read_ws_with_timeout(sock, buf)
            self.assertEqual(snap["type"], "SNAPSHOT")  # type: ignore[index]

            # 1. Bidirectional set_volume command updates CoreAudio/Mock backend and emits telemetry_updated
            sock.sendall(
                _encode_masked_client_frame(
                    0x1, json.dumps({"cmd": "set_volume", "level": 42}).encode("utf-8")
                )
            )
            vol_ev = _read_ws_with_timeout(sock, buf)
            self.assertIsNotNone(vol_ev)
            self.assertEqual(vol_ev["type"], "telemetry_updated")  # type: ignore[index]
            self.assertEqual(vol_ev["payload"]["volume_pct"], 42)  # type: ignore[index]
            self.assertEqual(sys_backend.current_volume, 42)

            # 2. Bidirectional ask command executes reflex and streams transcript + response
            sock.sendall(
                _encode_masked_client_frame(
                    0x1, json.dumps({"cmd": "ask", "text": "what is 15 plus 27"}).encode("utf-8")
                )
            )
            received: list[dict[str, Any]] = []
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline:
                msg = _read_ws_with_timeout(sock, buf, timeout_s=1.0)
                if msg is None:
                    break
                received.append(msg)
                if msg["type"] == "STATE_CHANGED" and msg["payload"].get("state") == "IDLE":
                    break

            ev_types = [m["type"] for m in received]
            self.assertIn("USER_TRANSCRIPT", ev_types)
            self.assertIn("ASSISTANT_RESPONSE", ev_types)
            resp_msg = next(m for m in received if m["type"] == "ASSISTANT_RESPONSE")
            self.assertEqual(resp_msg["payload"]["text"], "The result is 42.")
            self.assertEqual(resp_msg["payload"]["route"], "REFLEX")
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            ctrl.stop()
            self.assertTrue(sampler.stopped)
            self.assertFalse(ctrl.bridge.is_running)

    def test_hud_cli_flag_and_run_hud_cli_shutdown(self) -> None:
        args = build_arg_parser().parse_args(["--hud", "--ws-port", "8877"])
        self.assertTrue(args.hud)
        self.assertEqual(args.ws_port, 8877)

        bus = EventBus()
        outputs: list[str] = []
        sleeps = [0]

        class _NoopSampler:
            def __init__(self) -> None:
                self.started = False
                self.stopped = False

            def start(self) -> None:
                self.started = True

            def stop(self) -> None:
                self.stopped = True

            def emit_once(self) -> VictorEvent:
                return bus.emit(EventType.TELEMETRY_UPDATED, {})

        sampler = _NoopSampler()

        def interrupting_sleep(_dt: float) -> None:
            sleeps[0] += 1
            if sleeps[0] >= 1:
                raise KeyboardInterrupt()

        dispatcher = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
            window_handler=WindowControlHandler(backend=MockWindowBackend()),
        )
        rc = run_hud_cli(
            output_fn=outputs.append,
            ws_port=0,
            dispatcher=dispatcher,
            event_bus=bus,
            telemetry_sampler=sampler,
            sleep_fn=interrupting_sleep,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(sampler.started)
        self.assertTrue(sampler.stopped)
        self.assertEqual(bus.current_state, AssistantState.IDLE)
        self.assertTrue(any("Headless HUD Mode" in line for line in outputs))

    def test_inbound_p2_commands_open_app_media_mute_and_lock(self) -> None:
        bus = EventBus()
        sys_backend = MockSystemActionBackend(initial_volume=60)
        sys_handler = SystemReflexHandler(action_backend=sys_backend)
        dispatch_lock = threading.Lock()

        class _StaticSampler:
            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def emit_once(self) -> VictorEvent:
                _ok, vol, _msg = sys_backend.get_volume()
                return bus.emit(EventType.TELEMETRY_UPDATED, {"volume_pct": vol})

        def on_system_intent(intent: str, args: dict[str, Any]) -> Any:
            with dispatch_lock:
                return sys_handler.handle(intent, args)

        ctrl = _HudBridgeController(
            bus=bus,
            ws_port=0,
            on_ask=None,
            on_system_intent=on_system_intent,
            telemetry_sampler=_StaticSampler(),
        )
        ctrl.start()
        sock = None
        try:
            sock, buf = _ws_connect("127.0.0.1", ctrl.bridge.port, token=ctrl.bridge.ws_token)
            snap = _read_ws_with_timeout(sock, buf)
            self.assertEqual(snap["type"], "SNAPSHOT")  # type: ignore[index]

            def _drain_until(predicate: Any, timeout_s: float = 2.0) -> list[dict[str, Any]]:
                items: list[dict[str, Any]] = []
                deadline = time.perf_counter() + timeout_s
                while time.perf_counter() < deadline:
                    ev = _read_ws_with_timeout(sock, buf, timeout_s=0.5)
                    if ev is None:
                        continue
                    items.append(ev)
                    if predicate(items):
                        break
                return items

            # 1. open_app allowlisted command
            sock.sendall(
                _encode_masked_client_frame(
                    0x1, json.dumps({"cmd": "open_app", "app": "notepad"}).encode("utf-8")
                )
            )
            evs = _drain_until(lambda xs: any(x["type"] == "SYSTEM_NOTICE" for x in xs))
            self.assertIn("notepad", sys_backend.opened_apps)
            self.assertTrue(any(x["type"] == "TOOL_CALLED" and x["payload"]["ok"] for x in evs))

            # 2. media_control command
            sock.sendall(
                _encode_masked_client_frame(
                    0x1, json.dumps({"cmd": "media_control", "action": "next"}).encode("utf-8")
                )
            )
            evs = _drain_until(lambda xs: any(x["type"] == "SYSTEM_NOTICE" for x in xs))
            self.assertIn("next", sys_backend.media_actions)
            self.assertTrue(any(x["type"] == "TOOL_CALLED" and x["payload"]["tool_name"] == "media_control" for x in evs))

            # 3. set_mute command updates backend mute & emits telemetry_updated
            sock.sendall(
                _encode_masked_client_frame(
                    0x1, json.dumps({"cmd": "set_mute", "mute": True}).encode("utf-8")
                )
            )
            evs = _drain_until(lambda xs: any(x["type"] == "telemetry_updated" for x in xs))
            self.assertTrue(sys_backend.is_muted)
            self.assertTrue(any(x["type"] == "telemetry_updated" for x in evs))

            # 4. quick_action lock (even with confirmed=true) issues confirm_required without locking;
            # confirm_action with server action_id executes lock.
            sock.sendall(
                _encode_masked_client_frame(
                    0x1, json.dumps({"cmd": "quick_action", "action": "lock", "confirmed": True}).encode("utf-8")
                )
            )
            evs = _drain_until(lambda xs: any(x["type"] == "confirm_required" for x in xs))
            confirm_ev = next(x for x in evs if x["type"] == "confirm_required")
            action_id = confirm_ev["payload"]["action_id"]
            self.assertEqual(confirm_ev["payload"]["action"], "lock")
            self.assertEqual(sys_backend.lock_calls, 0)

            sock.sendall(
                _encode_masked_client_frame(
                    0x1, json.dumps({"cmd": "confirm_action", "action_id": action_id}).encode("utf-8")
                )
            )
            evs = _drain_until(lambda xs: any(x["type"] == "SYSTEM_NOTICE" for x in xs))
            self.assertEqual(sys_backend.lock_calls, 1)
            self.assertTrue(any(x["type"] == "TOOL_CALLED" and x["payload"]["tool_name"] == "lock_workstation" for x in evs))
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            ctrl.stop()


if __name__ == "__main__":
    unittest.main()
