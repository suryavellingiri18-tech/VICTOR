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
        self.assertTrue(__phase__.startswith("8B"))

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


if __name__ == "__main__":
    unittest.main()
