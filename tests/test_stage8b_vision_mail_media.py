"""Stage 8B Tests: 2D Vision Canvas, Pinch Hysteresis, Instant Media Reflex & Mail Auto-Sync."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import threading
import time
from typing import Any
import unittest

from core import __phase__
from core.assistant import bind_dispatcher_live_context
from core.events import EventBus, EventType
from core.llm.brain import HybridLLMBrain
from core.llm.contracts import LLMConfig, LLMResponse
from core.mail.client import GMAIL_READONLY_SCOPE, ReadOnlyGmailClient
from core.mail.store import MailStore
from core.main import _HudBridgeController
from core.policy import AuditLogger, PolicyEngine, PolicyProfile
from core.reflex import MockSystemActionBackend, ReflexDispatcher, SystemReflexHandler
from core.reflex.confirmation import PendingConfirmationStore
from core.router import IntentRouter, RouteType
from core.vision import ALLOWED_GESTURE_INTENTS, GestureClassifier, VisionGestureEngine
from tests.test_vision_gestures import _MockCapture, _MockDetector, _StaticSampler, _base_hand


class _SlowCapture:
    def __init__(self, delay_s: float = 0.25) -> None:
        self.delay_s = delay_s
        self.released = False
        self.opened = True

    def isOpened(self) -> bool:
        return self.opened and not self.released

    def set(self, _prop: Any, _val: Any) -> bool:
        return True

    def read(self) -> tuple[bool, Any]:
        time.sleep(self.delay_s)
        if not self.isOpened():
            return False, None
        return True, [[0]]

    def release(self) -> None:
        self.released = True


class _DetectorWithHandedness:
    def __init__(self, landmarks: list[list[float]], handedness: str = "Right") -> None:
        self.landmarks = landmarks
        self.handedness = handedness
        self.closed = False

    def detect_rgb(self, _rgb: Any, _ts_ms: int) -> tuple[list[list[float]] | None, float, str]:
        return self.landmarks, 0.96, self.handedness

    def close(self) -> None:
        self.closed = True


class _HttpResp:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _HttpResp:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False


class _RecordingProvider:
    def __init__(self, name: str, reply: str = "Local summary ready.") -> None:
        self.provider_name = name
        self.model_name = f"mock-{name}"
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        messages: Any,
        *,
        temperature: float = 0.4,
        max_tokens: int = 220,
        tools: Any = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "tools": tools,
            }
        )
        return LLMResponse(
            text=self.reply,
            provider=self.provider_name,
            model=self.model_name,
            latency_ms=2.0,
        )


class Stage8BVisionMailMediaTests(unittest.TestCase):
    def test_phase_metadata_updated_to_8b(self) -> None:
        self.assertTrue(__phase__.startswith(("8B", "8C")))

    def test_vision_defaults_to_lightweight_landmarks_without_jpeg_feed(self) -> None:
        bus = EventBus()
        events: list[Any] = []
        bus.subscribe(lambda ev: events.append(ev) if ev.type == EventType.HAND_LANDMARKS else None)

        pinch_hand = _base_hand(pinch=True)
        engine = VisionGestureEngine(
            bus,
            capture_factory=lambda _i: _MockCapture(opened=True),
            detector_factory=lambda: _DetectorWithHandedness(pinch_hand, handedness="Right"),
            target_fps=25.0,
            emit_hz=20.0,
        )
        self.assertFalse(engine.get_state_payload()["show_feed"])

        state_on = engine.set_enabled(True)
        self.assertTrue(state_on["active"])
        time.sleep(0.14)
        engine.stop()

        detected = [e.payload for e in events if e.payload.get("detected")]
        self.assertTrue(detected)
        sample = detected[-1]
        self.assertEqual(len(sample["landmarks"]), 21)
        self.assertEqual(sample["handedness"], "Right")
        self.assertIsInstance(sample["pinch_distance"], float)
        self.assertIsNone(sample["frame_b64"])

    def test_non_blocking_vision_stop_emits_immediately_even_if_camera_blocks(self) -> None:
        bus = EventBus()
        vision_states: list[dict[str, Any]] = []
        bus.subscribe(
            lambda ev: vision_states.append(dict(ev.payload))
            if ev.type == EventType.VISION_STATE
            else None
        )

        slow_cap = _SlowCapture(delay_s=0.35)
        engine = VisionGestureEngine(
            bus,
            capture_factory=lambda _i: slow_cap,
            detector_factory=lambda: _MockDetector(landmarks=_base_hand()),
            target_fps=20.0,
            emit_hz=20.0,
        )
        ctrl = _HudBridgeController(
            bus=bus,
            ws_port=0,
            on_ask=None,
            telemetry_sampler=_StaticSampler(bus),
            vision_engine=engine,
            vision_enabled=False,
        )
        engine._on_action = ctrl._handle_gesture_action

        ctrl.handle_command({"cmd": "set_vision", "enabled": True})
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and not engine.is_active:
            time.sleep(0.02)
        self.assertTrue(engine.is_active)

        vision_states.clear()
        t0 = time.perf_counter()
        ctrl.handle_command({"cmd": "set_vision", "enabled": False})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertLess(elapsed_ms, 80.0)
        self.assertTrue(vision_states)
        self.assertFalse(vision_states[-1]["active"])

        # Worker still finishes releasing hardware capture cleanly
        rel_deadline = time.monotonic() + 1.5
        while time.monotonic() < rel_deadline and not slow_cap.released:
            time.sleep(0.02)
        self.assertTrue(slow_cap.released)
        ctrl.stop()

    def test_pinch_hysteresis_and_900ms_cooldown_block_jitter_media_spam(self) -> None:
        clf = GestureClassifier(
            pinch_engage_threshold=0.36,
            pinch_release_threshold=0.54,
            pinch_engage_s=0.10,
            pinch_throttle_s=0.05,
            pinch_deadzone_pct=2,
            media_cooldown_s=0.95,
            palm_hold_s=0.20,
            palm_cooldown_s=0.30,
        )
        self.assertLess(clf.pinch_engage_threshold, clf.pinch_release_threshold)

        # Engage pinch (pinch_dist < 0.36)
        pinch_pts = _base_hand(palm_y=0.50, pinch=True)
        clf.update(pinch_pts, now=1.00)
        engaged = clf.update(pinch_pts, now=1.12)
        self.assertEqual(engaged.gesture, "pinch")

        # Jittering between engage (0.36) and release (0.54): thumb gap = 0.44 * palm_len (0.14) = 0.0616
        jitter_pts = _base_hand(palm_y=0.50, pinch=True)
        jitter_pts[4] = [jitter_pts[8][0] - 0.0616, jitter_pts[8][1]]
        still_pinch = clf.update(jitter_pts, now=1.18)
        self.assertEqual(still_pinch.gesture, "pinch")
        self.assertNotEqual(still_pinch.action[0] if still_pinch.action else None, "audio.media")

        # Release cleanly and send 4 jitter open-palm frames within < 900ms -> ZERO media toggles
        palm = _base_hand(index_ext=True, mid_ext=True, ring_ext=True, pinky_ext=True, thumb_out=True)
        media_hits = 0
        for dt in (1.25, 1.50, 1.75, 1.95):
            r = clf.update(palm, now=dt)
            if r.action and r.action[0] == "audio.media":
                media_hits += 1
        self.assertEqual(media_hits, 0)

        # Standalone swipe/palm triggers within < 900ms fire at most once
        clf2 = GestureClassifier(media_cooldown_s=0.95, swipe_window_s=0.35, swipe_min_dx=0.15, swipe_cooldown_s=0.30)
        p0 = _base_hand(index_ext=True, mid_ext=False, ring_ext=False, pinky_ext=False, index_x_offset=0.0)
        p1 = _base_hand(index_ext=True, mid_ext=False, ring_ext=False, pinky_ext=False, index_x_offset=0.24)
        triggers: list[Any] = []
        clf2.update(p0, now=5.00)
        r_a = clf2.update(p1, now=5.08)
        if r_a.action and r_a.action[0] == "audio.media":
            triggers.append(r_a.action)
        clf2.update(p1, now=5.40)
        r_b = clf2.update(p0, now=5.48)
        if r_b.action and r_b.action[0] == "audio.media":
            triggers.append(r_b.action)
        self.assertEqual(len(triggers), 1)

    def test_open_palm_cancels_listen_and_pending_confirm_without_bypassing_confirm(self) -> None:
        self.assertIn("listen.cancel", ALLOWED_GESTURE_INTENTS)
        self.assertIn("action.cancel", ALLOWED_GESTURE_INTENTS)
        for forbidden in ("confirm.yes", "system.lock", "system.power", "window.close"):
            self.assertNotIn(forbidden, ALLOWED_GESTURE_INTENTS)

        clf = GestureClassifier(palm_hold_s=0.40, palm_cooldown_s=0.80)
        palm = _base_hand(index_ext=True, mid_ext=True, ring_ext=True, pinky_ext=True, thumb_out=True)

        self.assertIsNone(clf.update(palm, now=1.0, is_listening=True).action)
        res_listen = clf.update(palm, now=1.45, is_listening=True)
        self.assertEqual(res_listen.action, ("listen.cancel", {}))

        self.assertIsNone(clf.update(palm, now=2.5, has_pending_confirm=True).action)
        res_cancel = clf.update(palm, now=2.95, has_pending_confirm=True)
        self.assertEqual(res_cancel.action, ("action.cancel", {}))

        # Integration check: controller cancels pending confirmation on gesture action.cancel
        with tempfile.TemporaryDirectory() as tmp:
            audit_path = Path(tmp) / "audit.log"
            bus = EventBus()
            cancel_calls: list[str] = []
            ctrl = _HudBridgeController(
                bus=bus,
                ws_port=0,
                on_ask=None,
                on_cancel_listen=lambda: cancel_calls.append("listen"),
                telemetry_sampler=_StaticSampler(bus),
                policy_engine=PolicyEngine(PolicyProfile(audit_log_path=audit_path)),
                audit_logger=AuditLogger(audit_path),
                confirmation_store=PendingConfirmationStore(),
            )
            ctrl.handle_command({"cmd": "open_app", "app": "powershell"})
            self.assertEqual(len(ctrl.confirmation_store.list_pending()), 1)
            self.assertTrue(ctrl._has_pending_confirmation())

            ctrl._handle_gesture_action("action.cancel", {})
            self.assertEqual(len(ctrl.confirmation_store.list_pending()), 0)
            self.assertFalse(ctrl._has_pending_confirmation())

            ctrl._handle_gesture_action("listen.cancel", {})
            self.assertEqual(cancel_calls, ["listen"])
            ctrl.stop()

    def test_instant_whats_playing_reflex_and_telemetry_cache_speed(self) -> None:
        router = IntentRouter()
        for q in (
            "what's playing",
            "what\u2019s playing",
            "what song is playing?",
            "current track",
            "who sings this",
            "who's singing this?",
        ):
            r = router.classify(q)
            self.assertEqual(r.route, RouteType.REFLEX, msg=q)
            self.assertEqual(r.intent, "media.now_playing", msg=q)

        class _BombLLM:
            def ask(self, *_args: Any, **_kwargs: Any) -> Any:
                raise AssertionError("LLM must not be called for media.now_playing")

        bus = EventBus()
        disp = ReflexDispatcher(llm=_BombLLM())
        bind_dispatcher_live_context(disp, bus)
        bus.emit(
            EventType.TELEMETRY_UPDATED,
            {
                "volume_pct": 50,
                "media": {
                    "active": True,
                    "title": "Starboy",
                    "artist": "The Weeknd",
                    "playback_status": "playing",
                    "source_app": "Spotify.exe",
                },
            },
        )
        t0 = time.perf_counter()
        res = disp.dispatch(router.classify("who sings this"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(res.handled)
        self.assertEqual(res.intent, "media.now_playing")
        self.assertIn("Starboy", res.response_text)
        self.assertIn("The Weeknd", res.response_text)
        self.assertLess(elapsed_ms, 10.0)

    def test_mail_auto_sync_when_configured_and_clear_guidance_when_unconfigured(self) -> None:
        router = IntentRouter()
        route_check = router.classify("check my recent emails")
        self.assertEqual(route_check.intent, "mail.summary")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mail_store = MailStore(root / "victor_mail.db")
            try:
                unconf_client = ReadOnlyGmailClient(
                    store=mail_store,
                    credentials_path=root / "missing_creds.json",
                    token_path=root / "missing_token.json",
                )
                disp_unconf = ReflexDispatcher(mail_store=mail_store, mail_client=unconf_client)
                res_unconf = disp_unconf.dispatch(route_check)
                self.assertTrue(res_unconf.handled)
                self.assertFalse(res_unconf.data.get("oauth_configured"))
                self.assertTrue(res_unconf.data.get("local_only"))
                self.assertIn("oauth=UNCONFIGURED", res_unconf.response_text)
                self.assertIn("--doctor", res_unconf.response_text)
                self.assertIn("gmail.readonly", res_unconf.response_text)

                # Configured OAuth + empty cache -> auto-syncs & routes through Ollama local_only=True
                tok_file = root / "token.json"
                tok_file.write_text(
                    json.dumps({"access_token": "ya29.readonly-tok", "scope": GMAIL_READONLY_SCOPE}),
                    encoding="utf-8",
                )
                body_b64 = base64.urlsafe_b64encode(b"Stage 8B deploy verified.").decode("ascii")

                def fake_urlopen(req: Any, timeout: float = 5.0) -> _HttpResp:
                    if "messages?" in req.full_url:
                        return _HttpResp({"messages": [{"id": "m-8b"}]})
                    return _HttpResp(
                        {
                            "id": "m-8b",
                            "threadId": "th-8b",
                            "snippet": "Stage 8B deploy verified.",
                            "labelIds": ["INBOX"],
                            "payload": {
                                "mimeType": "text/plain",
                                "headers": [
                                    {"name": "From", "value": "CI <ci@example.com>"},
                                    {"name": "Subject", "value": "HUD Build Clean"},
                                    {"name": "Date", "value": "Wed, 09 Dec 2026 12:00:00 +0000"},
                                ],
                                "body": {"data": body_b64},
                            },
                        }
                    )

                ollama = _RecordingProvider("ollama", reply="Recent mail: HUD Build Clean from CI.")
                cloud = _RecordingProvider("cloud")
                brain = HybridLLMBrain(
                    config=LLMConfig(provider_order=("cloud", "ollama"), complexity_escalation=True),
                    providers={"ollama": ollama, "cloud": cloud},
                )
                conf_client = ReadOnlyGmailClient(
                    store=mail_store,
                    token_path=tok_file,
                    urlopen_fn=fake_urlopen,
                )
                disp_conf = ReflexDispatcher(
                    llm=brain,
                    mail_store=mail_store,
                    mail_client=conf_client,
                )
                res_conf = disp_conf.dispatch(route_check)
                self.assertTrue(res_conf.handled)
                self.assertEqual(mail_store.count_messages(), 1)
                self.assertEqual(len(ollama.calls), 1)
                self.assertEqual(len(cloud.calls), 0)
                self.assertIsNone(ollama.calls[0]["tools"])
                self.assertIn("HUD Build Clean", res_conf.response_text)
            finally:
                mail_store.close()


class Stage8B1VisionAndNaturalReflexTests(unittest.TestCase):
    def test_vision_monotonic_timestamps_across_restarts_and_real_fps(self) -> None:
        bus = EventBus()
        vision_states: list[dict[str, Any]] = []
        hand_events: list[dict[str, Any]] = []
        bus.subscribe(
            lambda ev: (
                vision_states.append(dict(ev.payload))
                if ev.type == EventType.VISION_STATE
                else hand_events.append(dict(ev.payload))
                if ev.type == EventType.HAND_LANDMARKS
                else None
            )
        )

        ts_seen: list[int] = []
        hand = _base_hand(pinch=True)

        class _RecordingDetector:
            def detect_rgb(self, _rgb: Any, ts_ms: int) -> tuple[list[list[float]] | None, float, str]:
                ts_seen.append(int(ts_ms))
                return hand, 0.92, "Left"

            def close(self) -> None:
                pass

        shared_det = _RecordingDetector()
        engine = VisionGestureEngine(
            bus,
            capture_factory=lambda _i: _MockCapture(opened=True),
            detector_factory=lambda: shared_det,
            target_fps=25.0,
            emit_hz=20.0,
        )

        # First session
        st1 = engine.set_enabled(True)
        self.assertTrue(st1["active"])
        time.sleep(0.18)
        engine.stop()
        first_count = len(ts_seen)
        self.assertGreaterEqual(first_count, 2)

        # Restart session: timestamps MUST stay strictly monotonically increasing
        st2 = engine.set_enabled(True)
        self.assertTrue(st2["active"])
        time.sleep(0.18)
        engine.stop()

        self.assertGreater(len(ts_seen), first_count + 1)
        self.assertTrue(
            all(b > a for a, b in zip(ts_seen, ts_seen[1:])),
            f"Non-monotonic timestamps observed: {ts_seen}",
        )
        measured_fps = [float(s.get("fps") or 0.0) for s in vision_states]
        self.assertTrue(any(fps > 1.5 for fps in measured_fps), f"Expected >1.5 fps, got {measured_fps}")
        detected_ev = [e for e in hand_events if e.get("detected")]
        self.assertTrue(detected_ev)
        self.assertEqual(len(detected_ev[-1]["landmarks"]), 21)

    def test_vision_prepare_rgb_downscales_and_keeps_contiguous_uint8(self) -> None:
        import cv2
        import numpy as np
        from core.vision.gesture_engine import _prepare_rgb_frame

        oversized_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
        mirrored, rgb = _prepare_rgb_frame(oversized_bgr, cv2, max_width=640)
        self.assertEqual(mirrored.shape, (360, 640, 3))
        self.assertEqual(rgb.shape, (360, 640, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(rgb.flags["C_CONTIGUOUS"])

    def test_vision_worker_exposes_persistent_detector_error_without_silent_crash(self) -> None:
        bus = EventBus()
        errors: list[dict[str, Any]] = []
        bus.subscribe(lambda ev: errors.append(dict(ev.payload)) if ev.type == EventType.ERROR else None)

        class _ExplodingDetector:
            def detect_rgb(self, _rgb: Any, _ts_ms: int) -> tuple[list[list[float]] | None, float, str]:
                raise RuntimeError("mock delegate error")

            def close(self) -> None:
                pass

        engine = VisionGestureEngine(
            bus,
            capture_factory=lambda _i: _MockCapture(opened=True),
            detector_factory=lambda: _ExplodingDetector(),
            target_fps=25.0,
            emit_hz=20.0,
        )
        engine.set_enabled(True)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and engine.is_active:
            time.sleep(0.02)

        st = engine.get_state_payload()
        self.assertFalse(st["active"])
        self.assertFalse(st["camera_ok"])
        self.assertIn("mock delegate error", str(st["error"] or ""))
        self.assertTrue(any("mock delegate error" in str(e.get("message", "")) for e in errors))

    def test_natural_language_reflex_coverage_and_dispatch(self) -> None:
        router = IntentRouter()
        cases = [
            ("pause that", "audio.media", {"action": "play_pause"}),
            ("stop it", "audio.media", {"action": "play_pause"}),
            ("resume that", "audio.media", {"action": "play_pause"}),
            ("play it", "audio.media", {"action": "play_pause"}),
            ("continue playing", "audio.media", {"action": "play_pause"}),
            ("unpause that", "audio.media", {"action": "play_pause"}),
            ("skip this", "audio.media", {"action": "next"}),
            ("next one", "audio.media", {"action": "next"}),
            ("go back a song", "audio.media", {"action": "prev"}),
            ("replay this", "audio.media", {"action": "prev"}),
            ("restart the track", "audio.media", {"action": "prev"}),
            ("what's playing", "media.now_playing", {}),
            ("who sings this", "media.now_playing", {}),
            ("name of this song", "media.now_playing", {}),
            ("what track is this", "media.now_playing", {}),
            ("what artist is playing", "media.now_playing", {}),
            ("mute that", "audio.mute", {"mute": True}),
            ("mute it", "audio.mute", {"mute": True}),
            ("unmute that", "audio.mute", {"mute": False}),
            ("unmute it", "audio.mute", {"mute": False}),
            ("turn it up", "audio.volume", {"action": "up"}),
            ("turn it down", "audio.volume", {"action": "down"}),
            ("louder", "audio.volume", {"action": "up"}),
            ("quieter", "audio.volume", {"action": "down"}),
            ("raise volume", "audio.volume", {"action": "up"}),
            ("lower volume", "audio.volume", {"action": "down"}),
            ("set volume to 45", "audio.volume", {"action": "set", "level": 45}),
            ("volume 30", "audio.volume", {"action": "set", "level": 30}),
            ("what time is it", "system.time", {}),
            ("what's the date", "system.date", {}),
            ("battery level", "system.info", {"metric": "battery"}),
            ("how much battery", "system.info", {"metric": "battery"}),
            ("cpu usage", "system.info", {"metric": "cpu"}),
            ("ram usage", "system.info", {"metric": "ram"}),
            ("gpu usage", "system.info", {"metric": "gpu"}),
            ("turn on hand tracking", "vision.control", {"enabled": True}),
            ("turn off hand tracking", "vision.control", {"enabled": False}),
            ("enable gestures", "vision.control", {"enabled": True}),
            ("disable gestures", "vision.control", {"enabled": False}),
            ("start vision", "vision.control", {"enabled": True}),
            ("stop vision", "vision.control", {"enabled": False}),
            ("close camera", "vision.control", {"enabled": False}),
        ]

        for phrase, expected_intent, expected_args in cases:
            with self.subTest(phrase=phrase):
                res = router.classify(phrase)
                self.assertEqual(res.route, RouteType.REFLEX)
                self.assertEqual(res.intent, expected_intent)
                for k, v in expected_args.items():
                    self.assertEqual(res.args.get(k), v)

        # Bare confirmation stop/cancel remain untouched
        self.assertEqual(router.classify("stop").intent, "confirm.no")
        self.assertEqual(router.classify("cancel").intent, "confirm.no")

        # Deterministic dispatch for system.info and vision.control without LLM
        vision_calls: list[bool] = []
        handler = SystemReflexHandler(
            action_backend=MockSystemActionBackend(),
            telemetry_fn=lambda: {
                "cpu_pct": 14.5,
                "ram_pct": 48.0,
                "ram_used_gb": 15.4,
                "ram_total_gb": 32.0,
                "gpu_pct": 9.0,
                "vram_used_mb": 1024,
                "vram_total_mb": 8192,
                "has_battery": True,
                "battery_pct": 87,
                "battery_plugged_in": True,
                "battery_charging": True,
            },
        )
        disp = ReflexDispatcher(
            system_handler=handler,
            on_vision_control=lambda en: (vision_calls.append(en) or True, "Hand tracking turned off." if not en else "Hand tracking enabled."),
        )
        bat = disp.dispatch(router.classify("how much battery"))
        self.assertTrue(bat.handled)
        self.assertIn("87%", bat.response_text)
        cpu = disp.dispatch(router.classify("cpu usage"))
        self.assertIn("14.5%", cpu.response_text)
        ram = disp.dispatch(router.classify("ram usage"))
        self.assertIn("48.0%", ram.response_text)
        gpu = disp.dispatch(router.classify("gpu usage"))
        self.assertIn("9.0%", gpu.response_text)

        vis_off = disp.dispatch(router.classify("turn off hand tracking"))
        self.assertTrue(vis_off.handled)
        self.assertEqual(vision_calls, [False])

    def test_brain_general_conversation_injects_no_hallucinated_action_rule(self) -> None:
        ollama = _RecordingProvider("ollama", reply="Here is a clean joke.")
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama",)),
            providers={"ollama": ollama},
        )
        res = brain.ask("tell me a short joke")
        self.assertEqual(res.text, "Here is a clean joke.")
        self.assertEqual(len(ollama.calls), 1)
        self.assertIsNone(ollama.calls[0]["tools"])
        sys_msg = ollama.calls[0]["messages"][0].content
        self.assertIn("Strict Action Honesty Rule", sys_msg)
        self.assertIn("NEVER claim you performed a local device action", sys_msg)


class Stage8B2ColdStartAndGuardrailTests(unittest.TestCase):
    def test_empty_rag_detection_auto_index_and_batch_locking(self) -> None:
        from email.message import Message
        from core.llm.contracts import LLMToolCall
        from core.llm.tools import AllowlistedToolExecutor
        from core.rag import LocalRAGIndexer, LocalRAGRetriever

        router = IntentRouter()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_dir = root / "empty_docs"
            empty_dir.mkdir()
            db_empty = root / "rag_empty.db"
            prof_empty = PolicyProfile(allowed_dirs=(empty_dir,), audit_log_path=root / "audit.log")
            eng_empty = PolicyEngine(prof_empty)
            idx_empty = LocalRAGIndexer(db_empty, policy_engine=eng_empty)
            ret_empty = LocalRAGRetriever(db_empty, indexer=idx_empty, policy_engine=eng_empty)
            try:
                disp = ReflexDispatcher(policy_engine=eng_empty, rag_retriever=ret_empty)
                res_empty = disp.dispatch(router.classify("search my documents for budget"))
                self.assertTrue(res_empty.handled)
                self.assertEqual(res_empty.data["indexed_count"], 0)
                self.assertIn("Local document index is empty (0 files indexed)", res_empty.response_text)
                self.assertIn("--index-rag", res_empty.response_text)
                self.assertNotIn("matching snippets", res_empty.response_text)

                exe = AllowlistedToolExecutor(
                    math_evaluator=None,
                    system_handler=SystemReflexHandler(),
                    window_handler=None,
                    policy_engine=eng_empty,
                    audit_logger=AuditLogger(prof_empty.audit_log_path),
                    rag_retriever=ret_empty,
                )
                tool_empty = exe(LLMToolCall(id="rag1", name="search_local_docs", arguments={"query": "budget"}))
                self.assertTrue(tool_empty["ok"])
                self.assertEqual(tool_empty["indexed_count"], 0)
                self.assertIn("Local document index is empty (0 files indexed)", tool_empty["message"])
            finally:
                idx_empty.close()

            # Populated folder with empty DB -> bounded auto-index triggers on rag.search + stays local_only
            docs_dir = root / "docs"
            docs_dir.mkdir()
            for i in range(5):
                (docs_dir / f"note_{i}.txt").write_text(
                    f"Quarter {i} budget milestone target alpha_{i}.",
                    encoding="utf-8",
                )
            db_pop = root / "rag_pop.db"
            prof_pop = PolicyProfile(allowed_dirs=(docs_dir,), audit_log_path=root / "audit2.log")
            eng_pop = PolicyEngine(prof_pop)
            idx_pop = LocalRAGIndexer(db_pop, policy_engine=eng_pop)
            ret_pop = LocalRAGRetriever(db_pop, indexer=idx_pop, policy_engine=eng_pop)
            try:
                ollama = _RecordingProvider("ollama", reply="Quarter 2 milestone target is alpha_2.")
                cloud = _RecordingProvider("cloud")
                brain = HybridLLMBrain(
                    config=LLMConfig(provider_order=("cloud", "ollama")),
                    providers={"ollama": ollama, "cloud": cloud},
                )
                disp_pop = ReflexDispatcher(policy_engine=eng_pop, rag_retriever=ret_pop, llm=brain)
                res_auto = disp_pop.dispatch(router.classify("search my documents for alpha_2"))
                self.assertTrue(res_auto.handled)
                self.assertGreaterEqual(ret_pop.count_documents(), 5)
                self.assertEqual(len(ollama.calls), 1)
                self.assertEqual(len(cloud.calls), 0)
                self.assertIn("alpha_2", res_auto.response_text)

                # Explicit rag.index routes cleanly and respects batched commits with lock release
                for phrase in ("index my documents", "index local files", "refresh document index"):
                    r = router.classify(phrase)
                    self.assertEqual(r.route, RouteType.REFLEX)
                    self.assertEqual(r.intent, "rag.index")
                res_idx = disp_pop.dispatch(router.classify("index my documents"))
                self.assertTrue(res_idx.handled)
                self.assertEqual(res_idx.data["total_documents"], 5)

                # Verify batched commit calls _flush_batch multiple times when batch_size=2
                flushed_batches: list[int] = []
                orig_flush = idx_pop._flush_batch

                def spy_flush(batch: list[Any]) -> int:
                    flushed_batches.append(len(batch))
                    return orig_flush(batch)

                (docs_dir / "extra.md").write_text("extra batch doc", encoding="utf-8")
                idx_pop._flush_batch = spy_flush  # type: ignore[method-assign]
                with idx_pop._lock:
                    idx_pop._require_conn().execute("DELETE FROM documents;")
                    idx_pop._require_conn().execute("DELETE FROM docs_fts;")
                    idx_pop._require_conn().commit()
                idx_pop.index_directories(batch_size=2)
                self.assertEqual(sum(flushed_batches), 6)
                self.assertEqual(flushed_batches, [2, 2, 2])
            finally:
                idx_pop.close()

    def test_mail_oauth_token_expiry_refresh_and_http_401_retry(self) -> None:
        from email.message import Message
        import io
        import urllib.error

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = MailStore(root / "mail.db")
            creds_file = root / "creds.json"
            creds_file.write_text(
                json.dumps({"installed": {"client_id": "cid-1", "client_secret": "csec-1"}}),
                encoding="utf-8",
            )
            tok_file = root / "token.json"
            now_holder = [1_700_000_000.0]

            # 1) Expiring within 60s -> proactive refresh before Gmail GET
            tok_file.write_text(
                json.dumps(
                    {
                        "access_token": "ya29.expiring-soon",
                        "refresh_token": "1//refresh-abc",
                        "expires_at": now_holder[0] + 30.0,
                        "scope": GMAIL_READONLY_SCOPE,
                    }
                ),
                encoding="utf-8",
            )
            seen_auth_headers: list[str] = []
            refresh_calls: list[str] = []

            def fake_urlopen_proactive(req: Any, timeout: float = 5.0) -> _HttpResp:
                if "oauth2.googleapis.com/token" in req.full_url:
                    refresh_calls.append(req.full_url)
                    return _HttpResp(
                        {
                            "access_token": "ya29.fresh-token-1",
                            "expires_in": 3600,
                            "scope": GMAIL_READONLY_SCOPE,
                        }
                    )
                seen_auth_headers.append(req.headers.get("Authorization", ""))
                return _HttpResp({"messages": []})

            client1 = ReadOnlyGmailClient(
                store=store,
                credentials_path=creds_file,
                token_path=tok_file,
                urlopen_fn=fake_urlopen_proactive,
                now_fn=lambda: now_holder[0],
            )
            ids1, err1 = client1.fetch_message_ids()
            self.assertIsNone(err1)
            self.assertEqual(ids1, [])
            self.assertEqual(len(refresh_calls), 1)
            self.assertEqual(seen_auth_headers, ["Bearer ya29.fresh-token-1"])

            # 2) Valid timestamp locally, but server rejects with HTTP 401 -> 1x refresh & 1x retry
            tok_file.write_text(
                json.dumps(
                    {
                        "access_token": "ya29.revoked-early",
                        "refresh_token": "1//refresh-xyz",
                        "expires_at": now_holder[0] + 1800.0,
                        "scope": GMAIL_READONLY_SCOPE,
                    }
                ),
                encoding="utf-8",
            )
            auth2: list[str] = []
            refresh2: list[str] = []

            def fake_urlopen_401(req: Any, timeout: float = 5.0) -> _HttpResp:
                if "oauth2.googleapis.com/token" in req.full_url:
                    refresh2.append(req.full_url)
                    return _HttpResp(
                        {
                            "access_token": "ya29.retried-token-2",
                            "expires_in": 3600,
                            "scope": GMAIL_READONLY_SCOPE,
                        }
                    )
                hdr = req.headers.get("Authorization", "")
                auth2.append(hdr)
                if hdr == "Bearer ya29.revoked-early":
                    raise urllib.error.HTTPError(
                        req.full_url,
                        401,
                        "Unauthorized",
                        Message(),
                        io.BytesIO(b"{}"),
                    )
                return _HttpResp({"messages": [{"id": "m-401-ok"}]})

            client2 = ReadOnlyGmailClient(
                store=store,
                credentials_path=creds_file,
                token_path=tok_file,
                urlopen_fn=fake_urlopen_401,
                now_fn=lambda: now_holder[0],
            )
            ids2, err2 = client2.fetch_message_ids()
            self.assertIsNone(err2)
            self.assertEqual(ids2, ["m-401-ok"])
            self.assertEqual(len(refresh2), 1)
            self.assertEqual(auth2, ["Bearer ya29.revoked-early", "Bearer ya29.retried-token-2"])
            store.close()

    def test_weather_unconfigured_fast_system_status_and_app_policy_clarity(self) -> None:
        from core.llm.contracts import LLMToolCall
        from core.llm.tools import AllowlistedToolExecutor

        router = IntentRouter()
        llm_calls = 0

        class _NeverCallBrain:
            def ask(self, *_args: Any, **_kwargs: Any) -> Any:
                nonlocal llm_calls
                llm_calls += 1
                raise AssertionError("Weather unconfigured / system status should not hit LLM")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prof = PolicyProfile(allowed_dirs=(root,), audit_log_path=root / "audit.log")
            eng = PolicyEngine(prof)
            disp = ReflexDispatcher(
                llm=_NeverCallBrain(),
                policy_engine=eng,
                on_vision_status=lambda: {"active": False, "fps": 0.0, "error": None},
            )

            # Weather unconfigured prompts cleanly without hitting LLM
            for w_q in ("what's the weather", "weather forecast"):
                r_w = router.classify(w_q)
                self.assertEqual(r_w.route, RouteType.REFLEX)
                self.assertEqual(r_w.intent, "weather.check")
                res_w = disp.dispatch(r_w)
                self.assertTrue(res_w.handled)
                self.assertIn("Set city", res_w.response_text)
                self.assertIn("Weather tile", res_w.response_text)
            # Preserves conversation route on "show me the weather"
            self.assertEqual(router.classify("show me the weather").route, RouteType.CONVERSATION)

            # Fast < 10ms system.status / system.doctor / health check without LLM
            for s_q, exp_intent in (
                ("system status", "system.status"),
                ("run doctor", "system.doctor"),
                ("health check", "system.status"),
            ):
                r_s = router.classify(s_q)
                self.assertEqual(r_s.intent, exp_intent)
                t0 = time.perf_counter()
                res_s = disp.dispatch(r_s)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertTrue(res_s.handled)
                self.assertIn("Policy:", res_s.response_text)
                self.assertIn("RAG:", res_s.response_text)
                self.assertIn("Mail:", res_s.response_text)
                self.assertIn("Vision:", res_s.response_text)
                self.assertIn("GPU:", res_s.response_text)
                self.assertLess(elapsed_ms, 25.0)
            self.assertEqual(llm_calls, 0)

            # Unknown app-open lists allowed apps cleanly on both reflex and tool executor
            res_app = disp.dispatch(router.classify("open spotify"))
            self.assertFalse(res_app.handled)
            self.assertIn("not allowlisted", res_app.response_text)
            self.assertIn("chrome", res_app.response_text)
            self.assertIn("notepad", res_app.response_text)

            exe = AllowlistedToolExecutor(
                math_evaluator=None,
                system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
                window_handler=None,
                policy_engine=eng,
                audit_logger=AuditLogger(prof.audit_log_path),
            )
            tool_app = exe(LLMToolCall(id="app1", name="open_app", arguments={"app": "spotify"}))
            self.assertFalse(tool_app["ok"])
            self.assertTrue(tool_app["policy_blocked"])
            self.assertIn("not allowlisted", tool_app["error"])
            self.assertIn("Allowed apps:", tool_app["error"])

    def test_verify_action_claim_and_unhandled_imperative_guard(self) -> None:
        # 1) Unverified false action completion claims when zero tools succeeded get replaced
        lying_ollama = _RecordingProvider("ollama", reply="The music has been paused.")
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama",)),
            providers={"ollama": lying_ollama},
        )
        res = brain.ask("please help pause the playlist vibe")
        self.assertEqual(res.text, "I didn't run that action, so I can't say it's done.")

        # Legitimate refusal / denial wording is preserved cleanly
        refusal_ollama = _RecordingProvider("ollama", reply="I didn't pause playback because no control ran.")
        brain_refuse = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama",)),
            providers={"ollama": refusal_ollama},
        )
        res_refuse = brain_refuse.ask("did you pause playback")
        self.assertIn("didn't pause playback", res_refuse.text)

        # 2) Unmatched imperative hardware/OS/email-write commands fail closed in IntentRouter
        router = IntentRouter()
        for cmd in (
            "turn off bluetooth",
            "set brightness to 40",
            "restart the pc",
            "send an email to alex saying hello",
        ):
            r = router.classify(cmd)
            self.assertEqual(r.route, RouteType.AMBIGUOUS, msg=f"Expected AMBIGUOUS for {cmd!r}")
            self.assertEqual(r.intent, "ambiguous.unhandled_action")


if __name__ == "__main__":
    unittest.main()
