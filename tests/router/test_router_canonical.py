"""Layer 1: Reviewed canonical router & pending-confirmation tests (pure I/O-free)."""

from __future__ import annotations

import unittest
from typing import Any

from core.reflex import MockSystemActionBackend, MockWindowBackend, ReflexDispatcher, SystemReflexHandler, WindowControlHandler
from core.reflex.confirmation import PendingConfirmationStore
from core.router import IntentRouter, RouteType
from tests.router.fixtures_canonical import CANONICAL_ROUTER_CASES


class _ExplodingLLM:
    def ask(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Mock LLM must never be invoked for deterministic REFLEX / AMBIGUOUS intents")


class TestRouterCanonical(unittest.TestCase):
    def setUp(self) -> None:
        self.router = IntentRouter()

    def test_canonical_matrix_exact_routes_and_args(self) -> None:
        self.assertGreaterEqual(len(CANONICAL_ROUTER_CASES), 150)
        for utterance, expected_route, expected_intent, expected_args in CANONICAL_ROUTER_CASES:
            with self.subTest(utterance=utterance):
                res = self.router.classify(utterance)
                self.assertEqual(res.route.value, expected_route)
                self.assertEqual(res.intent, expected_intent)
                for key, val in expected_args.items():
                    self.assertEqual(res.args.get(key), val)

    def test_reflex_dispatch_never_invokes_llm_and_distinguishes_mic_vs_speaker_mute(self) -> None:
        backend = MockSystemActionBackend()
        disp = ReflexDispatcher(
            system_handler=SystemReflexHandler(
                action_backend=backend,
                telemetry_fn=lambda: {
                    "cpu_pct": 12.0,
                    "ram_pct": 40.0,
                    "ram_used_gb": 12.8,
                    "ram_total_gb": 32.0,
                    "gpu_pct": 5.0,
                    "vram_used_mb": 512,
                    "vram_total_mb": 8192,
                    "has_battery": True,
                    "battery_pct": 80,
                    "battery_plugged_in": True,
                    "disk_free_gb": 120.5,
                    "disk_total_gb": 500.0,
                    "disk_pct": 75.9,
                    "uptime_seconds": 7320,
                    "network_connected": True,
                    "network_type": "Wi-Fi",
                    "local_ip": "192.168.1.42",
                },
            ),
            window_handler=WindowControlHandler(backend=MockWindowBackend()),
            llm=_ExplodingLLM(),
            on_vision_control=lambda en: (True, f"vision={en}"),
            on_vision_feed=lambda sf: (True, f"feed={sf}"),
        )

        # Greeting, system info, doctor, feed, shuffle/repeat
        self.assertTrue(disp.dispatch(self.router.classify("hi")).handled)
        self.assertIn("120.5 GB", disp.dispatch(self.router.classify("disk space")).response_text)
        self.assertIn("2h 2m", disp.dispatch(self.router.classify("uptime")).response_text)
        self.assertIn("Wi-Fi", disp.dispatch(self.router.classify("wifi status")).response_text)
        self.assertIn("192.168.1.42", disp.dispatch(self.router.classify("what's my ip")).response_text)
        doc_res = disp.dispatch(self.router.classify("run doctor"))
        self.assertEqual(doc_res.intent, "system.doctor")
        self.assertTrue(doc_res.handled)
        self.assertEqual(disp.dispatch(self.router.classify("show camera feed")).response_text, "feed=True")
        self.assertEqual(disp.dispatch(self.router.classify("hide camera feed")).response_text, "feed=False")
        self.assertTrue(disp.dispatch(self.router.classify("shuffle")).handled)
        self.assertTrue(disp.dispatch(self.router.classify("repeat")).handled)

        # Mic mute leaves speaker state untouched; speaker mute leaves mic state untouched
        disp.dispatch(self.router.classify("mute the mic"))
        self.assertTrue(backend.is_mic_muted)
        self.assertFalse(backend.is_muted)
        disp.dispatch(self.router.classify("mute"))
        self.assertTrue(backend.is_muted)
        disp.dispatch(self.router.classify("unmute the mic"))
        self.assertFalse(backend.is_mic_muted)
        self.assertTrue(backend.is_muted)

    def test_confirmation_commands_without_and_with_pending_lock_fixture(self) -> None:
        backend = MockSystemActionBackend()
        store = PendingConfirmationStore(ttl_s=30.0)
        disp = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=backend),
            confirmation_store=store,
            llm=_ExplodingLLM(),
        )

        # 1) No pending confirmation -> yes / confirm 1 reject cleanly; cancel / no / never mind do NOT mutate backend
        for cmd in ("yes", "yes lock it", "confirm 1"):
            res = disp.dispatch(self.router.classify(cmd))
            self.assertFalse(res.handled, msg=f"Unexpected handled=True with empty store for {cmd!r}")
        for cmd in ("no", "cancel", "never mind"):
            res = disp.dispatch(self.router.classify(cmd))
            self.assertEqual(res.intent, "confirm.no")
        self.assertEqual(backend.lock_calls, 0)

        # 2) Pending lock -> yes / yes lock it / confirm 1 executes lock once confirmed
        lock_req = disp.dispatch(self.router.classify("lock pc"))
        self.assertTrue(lock_req.handled)
        self.assertTrue(lock_req.requires_confirmation)
        self.assertEqual(backend.lock_calls, 0)
        yes_res = disp.dispatch(self.router.classify("yes lock it"))
        self.assertTrue(yes_res.handled)
        self.assertEqual(backend.lock_calls, 1)

        # 3) Pending lock -> cancel / never mind aborts cleanly without locking
        disp.dispatch(self.router.classify("lock screen"))
        self.assertTrue(disp.has_pending_confirmation)
        cancel_res = disp.dispatch(self.router.classify("never mind"))
        self.assertTrue(cancel_res.handled)
        self.assertEqual(backend.lock_calls, 1)

        # 4) Pending lock + numbered confirm 1 executes lock
        disp.dispatch(self.router.classify("lock"))
        sel_res = disp.dispatch(self.router.classify("confirm 1"))
        self.assertTrue(sel_res.handled)
        self.assertEqual(backend.lock_calls, 2)


if __name__ == "__main__":
    unittest.main()
