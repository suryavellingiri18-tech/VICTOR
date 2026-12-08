"""Offline unit & loopback WebSocket tests for Stage 4B Opt-In Vision & Gestures.

All tests run cleanly without physical webcam hardware by driving
GestureClassifier and VisionGestureEngine with deterministic 21-landmark
topologies and mocked capture/detector backends.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import threading
import time
from typing import Any
import unittest

from core.events import EventBus, EventType, read_ws_frame
from core.main import _HudBridgeController, build_arg_parser
from core.reflex import MockSystemActionBackend, SystemReflexHandler
from core.vision import ALLOWED_GESTURE_INTENTS, GestureClassifier, VisionGestureEngine


def _base_hand(
    *,
    palm_y: float = 0.55,
    palm_x: float = 0.50,
    index_ext: bool = True,
    mid_ext: bool = True,
    ring_ext: bool = True,
    pinky_ext: bool = True,
    thumb_out: bool = True,
    pinch: bool = False,
    index_x_offset: float = 0.0,
) -> list[list[float]]:
    """Construct a valid 21-point normalized hand landmark topology."""
    pts = [[palm_x, palm_y + 0.14] for _ in range(21)]
    pts[0] = [palm_x, palm_y + 0.14]  # wrist
    pts[9] = [palm_x, palm_y]         # middle MCP -> palm_len = 0.14

    # Index finger (#5..#8)
    pts[5] = [palm_x - 0.04, palm_y]
    pts[6] = [palm_x - 0.04 + index_x_offset, palm_y - 0.09]
    pts[7] = [palm_x - 0.04 + index_x_offset, palm_y - 0.14]
    pts[8] = (
        [palm_x - 0.04 + index_x_offset, palm_y - 0.20]
        if index_ext
        else [palm_x - 0.04, palm_y + 0.01]
    )

    # Middle finger (#9..#12)
    pts[10] = [palm_x, palm_y - 0.10]
    pts[11] = [palm_x, palm_y - 0.15]
    pts[12] = [palm_x, palm_y - 0.22] if mid_ext else [palm_x, palm_y + 0.02]

    # Ring finger (#13..#16)
    pts[13] = [palm_x + 0.04, palm_y + 0.01]
    pts[14] = [palm_x + 0.04, palm_y - 0.09]
    pts[15] = [palm_x + 0.04, palm_y - 0.14]
    pts[16] = [palm_x + 0.04, palm_y - 0.20] if ring_ext else [palm_x + 0.04, palm_y + 0.03]

    # Pinky (#17..#20)
    pts[17] = [palm_x + 0.07, palm_y + 0.03]
    pts[18] = [palm_x + 0.08, palm_y - 0.06]
    pts[19] = [palm_x + 0.08, palm_y - 0.11]
    pts[20] = [palm_x + 0.08, palm_y - 0.16] if pinky_ext else [palm_x + 0.07, palm_y + 0.05]

    # Thumb (#1..#4)
    pts[1] = [palm_x - 0.05, palm_y + 0.10]
    pts[2] = [palm_x - 0.08, palm_y + 0.05]
    pts[3] = [palm_x - 0.10, palm_y + 0.01]
    if pinch:
        pts[8] = [palm_x - 0.04, palm_y - 0.14]
        pts[4] = [palm_x - 0.045, palm_y - 0.145]
    elif thumb_out:
        pts[4] = [palm_x - 0.13, palm_y - 0.03]
    else:
        pts[4] = [palm_x - 0.02, palm_y + 0.02]

    return pts


class _MockCapture:
    def __init__(self, *, opened: bool = True) -> None:
        self.opened = opened
        self.released = False
        self.props: dict[Any, Any] = {}

    def isOpened(self) -> bool:
        return self.opened and not self.released

    def set(self, prop: Any, val: Any) -> bool:
        self.props[prop] = val
        return True

    def read(self) -> tuple[bool, Any]:
        if not self.isOpened():
            return False, None
        return True, [[0]]

    def release(self) -> None:
        self.released = True


class _MockDetector:
    def __init__(self, landmarks: list[list[float]] | None = None) -> None:
        self.landmarks = landmarks
        self.closed = False

    def detect_rgb(self, _rgb: Any, _ts_ms: int) -> tuple[list[list[float]] | None, float]:
        if self.landmarks is None:
            return None, 0.0
        return self.landmarks, 0.94

    def close(self) -> None:
        self.closed = True


class _StaticSampler:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def emit_once(self) -> None:
        self.bus.emit(EventType.TELEMETRY_UPDATED, {"volume_pct": 50})


def _encode_client_frame(payload: bytes) -> bytes:
    mask_key = b"\x11\x22\x33\x44"
    header = bytearray([0x81])
    n = len(payload)
    if n < 126:
        header.append(0x80 | n)
    else:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", n))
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
            _encode_client_frame(json.dumps({"cmd": "auth", "token": token}).encode("utf-8"))
        )
    return sock, leftover


class TestGestureClassifier(unittest.TestCase):
    def test_safety_allowlist_excludes_destructive_intents(self) -> None:
        for forbidden in ("system.lock", "system.power", "window.close"):
            self.assertNotIn(forbidden, ALLOWED_GESTURE_INTENTS)

    def test_pinch_engage_deadzone_and_throttle(self) -> None:
        clf = GestureClassifier(pinch_engage_s=0.15, pinch_throttle_s=0.10, pinch_deadzone_pct=2)
        hand = _base_hand(palm_y=0.50, pinch=True)

        # Initial contact does not jump volume until pinch_engage_s passes
        r0 = clf.update(hand, now=1.00)
        self.assertEqual(r0.gesture, "pinch_hold")
        self.assertIsNone(r0.action)

        # Engaged after hold duration
        r1 = clf.update(hand, now=1.20)
        self.assertEqual(r1.gesture, "pinch")
        self.assertIsNotNone(r1.action)
        self.assertEqual(r1.action[0], "audio.volume")

        # Same position within deadzone emits no duplicate volume call
        r2 = clf.update(hand, now=1.35)
        self.assertIsNone(r2.action)

        # Vertical lift outside deadzone updates volume after throttle
        higher = _base_hand(palm_y=0.35, pinch=True)
        r3 = clf.update(higher, now=1.50)
        self.assertIsNotNone(r3.action)
        self.assertGreater(r3.action[1]["level"], r1.action[1]["level"])

    def test_open_palm_stops_tts_when_speaking_else_toggles_media(self) -> None:
        clf = GestureClassifier(palm_hold_s=0.50, palm_cooldown_s=1.2)
        palm = _base_hand(index_ext=True, mid_ext=True, ring_ext=True, pinky_ext=True, thumb_out=True)

        self.assertIsNone(clf.update(palm, now=2.0, is_speaking=True).action)
        res = clf.update(palm, now=2.55, is_speaking=True)
        self.assertEqual(res.gesture, "palm_hold")
        self.assertEqual(res.action, ("tts.stop", {}))

        # Blocked during cooldown
        self.assertIsNone(clf.update(palm, now=3.1, is_speaking=False).action)

        # After cooldown while idle -> play/pause
        self.assertIsNone(clf.update(palm, now=4.0, is_speaking=False).action)
        res2 = clf.update(palm, now=4.55, is_speaking=False)
        self.assertEqual(res2.action, ("audio.media", {"action": "play_pause"}))

    def test_closed_fist_toggles_mute_with_cooldown(self) -> None:
        clf = GestureClassifier(fist_hold_s=0.60, fist_cooldown_s=1.2, initial_muted=False)
        fist = _base_hand(index_ext=False, mid_ext=False, ring_ext=False, pinky_ext=False, thumb_out=False)

        self.assertIsNone(clf.update(fist, now=1.0).action)
        r1 = clf.update(fist, now=1.65)
        self.assertEqual(r1.gesture, "fist_hold")
        self.assertEqual(r1.action, ("audio.mute", {"mute": True}))

        # Cooldown blocks immediate re-toggle
        self.assertIsNone(clf.update(fist, now=2.1).action)

        # Second fist hold unmutes
        self.assertIsNone(clf.update(fist, now=3.1).action)
        r2 = clf.update(fist, now=3.75)
        self.assertEqual(r2.action, ("audio.mute", {"mute": False}))

    def test_index_swipe_left_and_right(self) -> None:
        clf = GestureClassifier(swipe_window_s=0.35, swipe_min_dx=0.15, swipe_cooldown_s=1.0)
        p0 = _base_hand(index_ext=True, mid_ext=False, ring_ext=False, pinky_ext=False, index_x_offset=0.0)
        p1 = _base_hand(index_ext=True, mid_ext=False, ring_ext=False, pinky_ext=False, index_x_offset=0.22)

        self.assertIsNone(clf.update(p0, now=5.0).action)
        r_right = clf.update(p1, now=5.12)
        self.assertEqual(r_right.gesture, "swipe_next")
        self.assertEqual(r_right.action, ("audio.media", {"action": "next"}))

        # After cooldown, swipe left
        self.assertIsNone(clf.update(p1, now=6.3).action)
        r_left = clf.update(p0, now=6.42)
        self.assertEqual(r_left.gesture, "swipe_prev")
        self.assertEqual(r_left.action, ("audio.media", {"action": "prev"}))


class TestVisionPrivacyAndBridge(unittest.TestCase):
    def test_cli_vision_flag_defaults_off_opt_in(self) -> None:
        parser = build_arg_parser()
        args_default = parser.parse_args(["--hud"])
        self.assertFalse(args_default.vision)
        args_opt_in = parser.parse_args(["--hud", "--vision"])
        self.assertTrue(args_opt_in.vision)

    def test_strict_opt_in_never_opens_camera_at_init_and_releases_on_stop(self) -> None:
        bus = EventBus()
        opened_captures: list[_MockCapture] = []
        created_detectors: list[_MockDetector] = []
        hand = _base_hand(pinch=True)

        def cap_factory(_idx: int) -> _MockCapture:
            cap = _MockCapture(opened=True)
            opened_captures.append(cap)
            return cap

        def det_factory() -> _MockDetector:
            det = _MockDetector(landmarks=hand)
            created_detectors.append(det)
            return det

        engine = VisionGestureEngine(
            bus,
            capture_factory=cap_factory,
            detector_factory=det_factory,
            target_fps=25.0,
            emit_hz=20.0,
        )
        # Camera stays strictly closed on init
        self.assertFalse(engine.is_active)
        self.assertEqual(len(opened_captures), 0)

        # Toggle ON opens camera & streams landmarks without recording into snapshot history
        state_on = engine.set_enabled(True)
        self.assertTrue(state_on["active"])
        self.assertEqual(len(opened_captures), 1)
        time.sleep(0.12)

        # Toggle OFF releases webcam & closes detector immediately
        state_off = engine.set_enabled(False)
        self.assertFalse(state_off["active"])
        self.assertTrue(opened_captures[0].released)
        self.assertTrue(created_detectors[0].closed)

        # Snapshot buffer must never fill up with HAND_LANDMARKS
        snap = bus.get_snapshot(limit=20)
        snap_types = [ev["type"] for ev in snap["events"]]
        self.assertNotIn("HAND_LANDMARKS", snap_types)
        self.assertIn("VISION_STATE", snap_types)

    def test_missing_camera_falls_back_gracefully_with_vision_state(self) -> None:
        bus = EventBus()
        events: list[str] = []
        bus.subscribe(lambda ev: events.append(ev.type.value))

        engine = VisionGestureEngine(
            bus,
            capture_factory=lambda _idx: _MockCapture(opened=False),
            detector_factory=lambda: _MockDetector(),
        )
        res = engine.set_enabled(True)
        self.assertFalse(res["active"])
        self.assertFalse(res["camera_ok"])
        self.assertIn("No webcam", res["error"])
        self.assertIn("VISION_STATE", events)
        self.assertIn("ERROR", events)

    def test_ws_set_vision_roundtrip_and_shutdown_cleanup(self) -> None:
        bus = EventBus()
        backend = MockSystemActionBackend(initial_volume=40)
        sys_handler = SystemReflexHandler(action_backend=backend)
        caps: list[_MockCapture] = []
        hand = _base_hand(pinch=True)

        engine = VisionGestureEngine(
            bus,
            capture_factory=lambda _i: (caps.append(_MockCapture(opened=True)) or caps[-1]),
            detector_factory=lambda: _MockDetector(landmarks=hand),
            target_fps=25.0,
            emit_hz=20.0,
        )
        def set_vol(lvl: int) -> tuple[bool, str]:
            r = sys_handler.handle("audio.volume", {"action": "set", "level": lvl})
            return r.handled, r.response_text

        ctrl = _HudBridgeController(
            bus=bus,
            ws_port=0,
            on_ask=None,
            on_set_volume=set_vol,
            on_system_intent=lambda i, a: sys_handler.handle(i, a),
            telemetry_sampler=_StaticSampler(bus),
            vision_engine=engine,
            vision_enabled=False,
        )
        # Re-bind vision action callback as _HudBridgeController passes into default engine
        engine._on_action = ctrl._handle_gesture_action

        ctrl.start()
        sock: socket.socket | None = None
        try:
            self.assertEqual(len(caps), 0)  # camera still OFF after start without --vision
            sock, rx = _ws_connect(ctrl.bridge.host, ctrl.bridge.port, token=ctrl.bridge.ws_token)

            # Drain initial SNAPSHOT
            stop_ev = threading.Event()
            read_ws_frame(sock, stop_ev, rx_buf=rx)

            # Opt-in via WebSocket command
            sock.sendall(_encode_client_frame(json.dumps({"cmd": "set_vision", "enabled": True}).encode("utf-8")))

            seen_active = False
            seen_landmarks = False
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not (seen_active and seen_landmarks):
                frame = read_ws_frame(sock, stop_ev, rx_buf=rx)
                if not frame or frame[1] != 0x1:
                    continue
                ev = json.loads(frame[2].decode("utf-8"))
                if ev["type"] == "VISION_STATE" and ev["payload"].get("active") is True:
                    seen_active = True
                elif ev["type"] == "HAND_LANDMARKS" and ev["payload"].get("detected") is True:
                    self.assertEqual(len(ev["payload"]["landmarks"]), 21)
                    seen_landmarks = True

            self.assertTrue(seen_active)
            self.assertTrue(seen_landmarks)

            # Turn OFF via WebSocket command
            sock.sendall(_encode_client_frame(json.dumps({"cmd": "set_vision", "enabled": False}).encode("utf-8")))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not caps[0].released:
                time.sleep(0.03)
            self.assertTrue(caps[0].released)
        finally:
            if sock is not None:
                sock.close()
            ctrl.stop()

    def test_vision_feed_toggle_encodes_only_when_enabled(self) -> None:
        class _FakeEncoded:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def tobytes(self) -> bytes:
                return self._data

        class _FakeCv2:
            COLOR_BGR2RGB = 4
            IMWRITE_JPEG_QUALITY = 1

            def __init__(self) -> None:
                self.encode_calls = 0

            def flip(self, frame: Any, _code: int) -> Any:
                return frame

            def cvtColor(self, frame: Any, _code: int) -> Any:
                return frame

            def resize(self, frame: Any, _size: tuple[int, int]) -> Any:
                return frame

            def imencode(self, _ext: str, _frame: Any, _params: list[int]) -> tuple[bool, Any]:
                self.encode_calls += 1
                return True, _FakeEncoded(b"\xff\xd8\xffdemo")

        bus = EventBus()
        fake_cv2 = _FakeCv2()
        emitted_frames: list[Any] = []
        bus.subscribe(
            lambda ev: emitted_frames.append(ev.payload.get("frame_b64"))
            if ev.type == EventType.HAND_LANDMARKS and ev.payload.get("detected")
            else None
        )

        engine = VisionGestureEngine(
            bus,
            show_feed=True,
            cv2_module=fake_cv2,
            capture_factory=lambda _i: _MockCapture(opened=True),
            detector_factory=lambda: _MockDetector(landmarks=_base_hand(pinch=True)),
            target_fps=25.0,
            emit_hz=20.0,
        )
        engine.set_enabled(True)
        time.sleep(0.15)
        self.assertGreater(fake_cv2.encode_calls, 0)
        self.assertTrue(any(isinstance(f, str) and len(f) > 0 for f in emitted_frames))

        # Disable feed: zero JPEG encoding occurs while landmarks continue
        st = engine.set_show_feed(False)
        self.assertFalse(st["show_feed"])
        calls_after_off = fake_cv2.encode_calls
        emitted_frames.clear()
        time.sleep(0.15)
        self.assertEqual(fake_cv2.encode_calls, calls_after_off)
        self.assertTrue(all(f is None for f in emitted_frames))
        engine.stop()


if __name__ == "__main__":
    unittest.main()
