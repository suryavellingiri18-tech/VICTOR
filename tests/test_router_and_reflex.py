"""Unit and integration tests for VICTOR Stage 2A Router and Reflex Engine.

Tests 4-route classification across 45 realistic/STT utterances, strict AST
math safety & bounds, system reflexes, mocked Win32 window controls including
window.list and close confirmation gates, and the --text CLI loop.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
import unittest

from core.main import run_text_cli
from core.reflex import (
    MockSystemActionBackend,
    MockWindowBackend,
    ReflexDispatcher,
    SafeMathEvaluator,
    SystemReflexHandler,
    Win32SystemActionBackend,
    Win32WindowBackend,
    WindowControlHandler,
    WindowInfo,
)
from core.router import IntentRouter, RouteResult, RouteType
from core.router.classifier import normalize_number_words


class TestRoutingCorpus(unittest.TestCase):
    """Verify routing and reflex dispatch over tests/routing_cases.json."""

    @classmethod
    def setUpClass(cls) -> None:
        cases_path = os.path.join(os.path.dirname(__file__), "routing_cases.json")
        with open(cases_path, "r", encoding="utf-8") as fh:
            cls.cases = json.load(fh)
        cls.assertGreaterEqual(cls, len(cls.cases), 30)  # type: ignore[arg-type]

    def setUp(self) -> None:
        self.router = IntentRouter()
        self.window_backend = MockWindowBackend()
        self.dispatcher = ReflexDispatcher(
            window_handler=WindowControlHandler(backend=self.window_backend),
            system_handler=SystemReflexHandler(
                now_fn=lambda: datetime(2026, 12, 4, 20, 45, 0)
            ),
        )

    def test_all_routing_cases(self) -> None:
        for case in self.cases:
            with self.subTest(utterance=case["input"]):
                self.dispatcher.clear_pending_confirmation()
                route_res = self.router.classify(case["input"])
                self.assertIsInstance(route_res, RouteResult)
                self.assertEqual(route_res.route.value, case["route"])
                self.assertEqual(route_res.intent, case["intent"])

                if "expected_args" in case:
                    for key, val in case["expected_args"].items():
                        self.assertEqual(route_res.args.get(key), val)

                reflex_res = self.dispatcher.dispatch(route_res)
                self.assertEqual(reflex_res.handled, case["expected_handled"])

                if "expected_value" in case:
                    self.assertAlmostEqual(float(reflex_res.data["value"]), float(case["expected_value"]), places=6)

                if case.get("requires_confirmation"):
                    self.assertTrue(reflex_res.requires_confirmation)
                    self.assertTrue(self.dispatcher.has_pending_confirmation)


class TestSafeMathEvaluatorSecurity(unittest.TestCase):
    """Verify SafeMathEvaluator rejects arbitrary Python execution and resource bombs."""

    def setUp(self) -> None:
        self.evaluator = SafeMathEvaluator()

    def test_rejects_malicious_payloads(self) -> None:
        payloads = [
            "__import__('os').system('calc')",
            "().__class__.__bases__[0].__subclasses__()",
            "open('README.md').read()",
            "lambda: 1",
            "[x for x in range(10)]",
            "print(1)",
            "a = 5",
            "True + 1",
            "'hello'",
            "sqrt(16, extra=1)",
            "math.sqrt(16)",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    self.evaluator.evaluate(payload)

    def test_rejects_resource_and_domain_errors(self) -> None:
        bad_exprs = [
            "9**9**9",
            "2 ** 101",
            "pow(2, 150)",
            "1 / 0",
            "10 % 0",
            "sqrt(-9)",
            "round(1.23, 99)",
            "1" * 300,
            "-(" * 20 + "1" + ")" * 20,
            " + ".join(["1"] * 40),
        ]
        for expr in bad_exprs:
            with self.subTest(expr=expr[:32]):
                with self.assertRaises(ValueError):
                    self.evaluator.evaluate(expr)


class TestWindowControlAndConfirmations(unittest.TestCase):
    """Verify window.list, window actions, ambiguity handling, and close confirmation."""

    def setUp(self) -> None:
        self.router = IntentRouter()
        self.backend = MockWindowBackend(
            windows=[
                WindowInfo(hwnd=1, title="Google Chrome - Docs"),
                WindowInfo(hwnd=2, title="Google Chrome - Music"),
                WindowInfo(hwnd=3, title="Untitled - Notepad"),
                WindowInfo(hwnd=4, title="Visual Studio Code"),
            ]
        )
        self.now = 100.0
        self.dispatcher = ReflexDispatcher(
            window_handler=WindowControlHandler(backend=self.backend),
            confirmation_ttl_s=30.0,
            clock_fn=lambda: self.now,
        )

    def test_window_list_returns_all_titles(self) -> None:
        res = self.dispatcher.dispatch(self.router.classify("list windows"))
        self.assertTrue(res.handled)
        self.assertEqual(res.intent, "window.list")
        self.assertEqual(res.data["count"], 4)
        self.assertIn("Google Chrome - Docs", res.response_text)
        self.assertIn("Visual Studio Code", res.response_text)

    def test_ambiguous_multiple_windows_does_not_act(self) -> None:
        res = self.dispatcher.dispatch(self.router.classify("focus chrome"))
        self.assertFalse(res.handled)
        self.assertIn("Multiple windows match", res.response_text)
        self.assertIsNone(self.backend.focused_hwnd)

    def test_close_requires_confirmation_then_executes_on_yes(self) -> None:
        res1 = self.dispatcher.dispatch(self.router.classify("close notepad"))
        self.assertTrue(res1.handled)
        self.assertTrue(res1.requires_confirmation)
        self.assertIn(3, self.backend.windows)

        res2 = self.dispatcher.dispatch(self.router.classify("yes"))
        self.assertTrue(res2.handled)
        self.assertNotIn(3, self.backend.windows)
        self.assertFalse(self.dispatcher.has_pending_confirmation)

    def test_close_cancelled_on_no_or_new_command(self) -> None:
        self.dispatcher.dispatch(self.router.classify("close notepad"))
        self.assertTrue(self.dispatcher.has_pending_confirmation)

        cancel_res = self.dispatcher.dispatch(self.router.classify("no"))
        self.assertTrue(cancel_res.handled)
        self.assertIn(3, self.backend.windows)
        self.assertFalse(self.dispatcher.has_pending_confirmation)

        # New unrelated reflex also clears pending confirmation
        self.dispatcher.dispatch(self.router.classify("close notepad"))
        self.assertTrue(self.dispatcher.has_pending_confirmation)
        self.dispatcher.dispatch(self.router.classify("what time is it"))
        self.assertFalse(self.dispatcher.has_pending_confirmation)
        self.assertIn(3, self.backend.windows)


class TestInteractiveTextCLI(unittest.TestCase):
    """Verify core.main --text REPL without touching live audio or OS windows."""

    def test_text_cli_flow(self) -> None:
        commands = iter([
            "what is 20 percent of 150",
            "list windows",
            "tell me a story",
            "quit",
        ])
        outputs: list[str] = []
        dispatcher = ReflexDispatcher(
            window_handler=WindowControlHandler(backend=MockWindowBackend())
        )
        rc = run_text_cli(
            input_fn=lambda _prompt: next(commands),
            output_fn=outputs.append,
            dispatcher=dispatcher,
        )
        self.assertEqual(rc, 0)
        joined = "\n".join(outputs)
        self.assertIn("The result is 30.", joined)
        self.assertIn("Open windows (4):", joined)
        self.assertIn("[CONVERSATION | conversation.general", joined)


class TestStage3BSystemAndUXPolish(unittest.TestCase):
    """Verify Win32/Mock system backends, cloaked window filtering, short titles, and math % polish."""

    def test_double_percent_and_modulo_non_regression(self) -> None:
        ev = SafeMathEvaluator()
        self.assertEqual(ev.evaluate("20% of 150%"), 30)
        self.assertEqual(ev.evaluate("what is 20 percent of 150%"), 30)
        self.assertEqual(ev.evaluate("20% of 150% + 10"), 40)
        self.assertEqual(ev.evaluate("10 % 3"), 1)
        self.assertEqual(ev.evaluate("20% of 150 % 7"), 2)

    def test_short_window_confirmation_preserves_full_data_title(self) -> None:
        long_title = "Very Long Tab Title With Many Words - Workspace - Google Chrome"
        backend = MockWindowBackend(windows=[WindowInfo(hwnd=11, title=long_title)])
        handler = WindowControlHandler(backend=backend)
        res = handler.handle("window.snap", {"target": "chrome", "direction": "left"})
        self.assertTrue(res.handled)
        self.assertEqual(res.response_text, "Snapped Google Chrome to the left.")
        self.assertEqual(res.data["title"], long_title)

    def test_win32_window_backend_filters_cloaked_and_overlays(self) -> None:
        fake_windows = {
            1: ("Program Manager", False),
            2: ("Windows Input Experience", False),
            3: ("NVIDIA GeForce Overlay", False),
            4: ("Hidden Cloaked Settings", True),
            5: ("Visual Studio Code", False),
        }

        class _FakeUser32:
            def IsWindowVisible(self, _hwnd: int) -> int:
                return 1

            def GetWindowTextLengthW(self, hwnd: int) -> int:
                return len(fake_windows[hwnd][0])

            def GetWindowTextW(self, hwnd: int, buf: Any, _maxlen: int) -> int:
                title = fake_windows[hwnd][0]
                buf.value = title
                return len(title)

            def IsIconic(self, _hwnd: int) -> int:
                return 0

            def IsZoomed(self, _hwnd: int) -> int:
                return 0

            def EnumWindows(self, cb: Any, lparam: int) -> int:
                for hwnd in fake_windows:
                    cb(hwnd, lparam)
                return 1

        class _FakeDwmapi:
            def DwmGetWindowAttribute(self, hwnd: int, attr: int, ptr: Any, _size: int) -> int:
                import ctypes

                if attr == Win32WindowBackend.DWMWA_CLOAKED and fake_windows[hwnd][1]:
                    ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = 1
                return 0

        backend = Win32WindowBackend(user32=_FakeUser32(), dwmapi=_FakeDwmapi())
        listed = backend.list_windows()
        self.assertEqual([w.title for w in listed], ["Visual Studio Code"])

    def test_mock_system_backend_allowlist_and_volume(self) -> None:
        mock_backend = MockSystemActionBackend()
        handler = SystemReflexHandler(action_backend=mock_backend)

        ok_res = handler.handle("app.open", {"app": "visual studio code"})
        self.assertTrue(ok_res.handled)
        self.assertEqual(mock_backend.opened_apps, ["vscode"])

        bad_res = handler.handle("app.open", {"app": "powershell -enc abc"})
        self.assertFalse(bad_res.handled)
        self.assertIn("not in the allowlisted", bad_res.response_text)

        up_res = handler.handle("audio.volume", {"action": "up"})
        self.assertTrue(up_res.handled)
        set_res = handler.handle("audio.volume", {"action": "set", "level": 55})
        self.assertTrue(set_res.handled)
        self.assertEqual(set_res.response_text, "Set volume to 55%.")
        clamp_res = handler.handle("audio.volume", {"action": "set", "level": 120})
        self.assertTrue(clamp_res.handled)
        self.assertEqual(clamp_res.response_text, "Set volume to 100%.")
        mute_res = handler.handle("audio.mute", {"mute": True})
        self.assertTrue(mute_res.handled)
        self.assertEqual(mute_res.response_text, "Muted audio.")

    def test_win32_system_backend_keybd_coreaudio_and_popen_allowlist(self) -> None:
        vk_events: list[tuple[int, int]] = []
        spawned: list[tuple[Any, bool]] = []
        scalars: list[float] = []
        mutes: list[bool] = []

        class _FakeUser32:
            def keybd_event(self, vk: int, _scan: int, flags: int, _extra: int) -> None:
                vk_events.append((vk, flags))

        class _FakeAudioEndpoint:
            def set_master_volume_scalar(self, scalar: float) -> None:
                scalars.append(scalar)

            def set_mute(self, mute: bool) -> None:
                mutes.append(mute)

        class _FailingAudioEndpoint:
            def set_master_volume_scalar(self, _scalar: float) -> None:
                raise OSError("No audio device")

            def set_mute(self, _mute: bool) -> None:
                raise OSError("No audio device")

        def fake_popen(cmd: Any, *, shell: bool = True) -> object:
            spawned.append((cmd, shell))
            return object()

        def fake_which(exe: str) -> str | None:
            if exe in ("notepad.exe", "explorer.exe"):
                return f"C:\\Windows\\System32\\{exe}"
            return None

        backend = Win32SystemActionBackend(
            user32=_FakeUser32(),
            audio_endpoint=_FakeAudioEndpoint(),
            popen_fn=fake_popen,
            which_fn=fake_which,
            exists_fn=lambda _p: False,
            volume_steps=2,
        )

        self.assertTrue(backend.adjust_volume("up")[0])
        self.assertTrue(backend.adjust_volume("down")[0])
        ok_mute, msg_mute = backend.set_mute(True)
        ok_unmute, msg_unmute = backend.set_mute(False)
        ok_set, msg_set = backend.adjust_volume("set", 55)
        self.assertTrue(ok_mute)
        self.assertEqual(msg_mute, "Muted audio.")
        self.assertTrue(ok_unmute)
        self.assertEqual(msg_unmute, "Unmuted audio.")
        self.assertTrue(ok_set)
        self.assertEqual(msg_set, "Set volume to 55%.")
        self.assertAlmostEqual(scalars[0], 0.55, places=4)
        self.assertEqual(mutes, [True, False])

        # Fallback to VK_VOLUME_MUTE when CoreAudio endpoint raises OSError
        failing_backend = Win32SystemActionBackend(
            user32=_FakeUser32(),
            audio_endpoint=_FailingAudioEndpoint(),
        )
        ok_fb_mute, msg_fb_mute = failing_backend.set_mute(True)
        self.assertTrue(ok_fb_mute)
        self.assertEqual(msg_fb_mute, "Toggled audio mute.")
        self.assertFalse(failing_backend.adjust_volume("set", 40)[0])

        expected_vks = [
            (Win32SystemActionBackend.VK_VOLUME_UP, 0),
            (Win32SystemActionBackend.VK_VOLUME_UP, Win32SystemActionBackend.KEYEVENTF_KEYUP),
            (Win32SystemActionBackend.VK_VOLUME_UP, 0),
            (Win32SystemActionBackend.VK_VOLUME_UP, Win32SystemActionBackend.KEYEVENTF_KEYUP),
            (Win32SystemActionBackend.VK_VOLUME_DOWN, 0),
            (Win32SystemActionBackend.VK_VOLUME_DOWN, Win32SystemActionBackend.KEYEVENTF_KEYUP),
            (Win32SystemActionBackend.VK_VOLUME_DOWN, 0),
            (Win32SystemActionBackend.VK_VOLUME_DOWN, Win32SystemActionBackend.KEYEVENTF_KEYUP),
            (Win32SystemActionBackend.VK_VOLUME_MUTE, 0),
            (Win32SystemActionBackend.VK_VOLUME_MUTE, Win32SystemActionBackend.KEYEVENTF_KEYUP),
        ]
        self.assertEqual(vk_events, expected_vks)

        ok_notepad, _ = backend.open_app("notepad")
        ok_settings, _ = backend.open_app("settings")
        ok_evil, msg_evil = backend.open_app("evil_unknown_tool")
        self.assertTrue(ok_notepad)
        self.assertTrue(ok_settings)
        self.assertFalse(ok_evil)
        self.assertIn("not in the allowlisted", msg_evil)
        self.assertEqual(
            spawned,
            [
                (["C:\\Windows\\System32\\notepad.exe"], False),
                (["C:\\Windows\\System32\\explorer.exe", "ms-settings:"], False),
            ],
        )


class TestStage3CHardening(unittest.TestCase):
    """Verify Stage 3C number-word normalization, relative/get volume, disambiguation, and Win32 focus."""

    def test_number_word_normalization_without_prose_corruption(self) -> None:
        self.assertEqual(normalize_number_words("set volume to fifty five"), "set volume to 55")
        self.assertEqual(normalize_number_words("twenty-five times four"), "25 times 4")
        self.assertEqual(normalize_number_words("one hundred twenty"), "120")
        self.assertEqual(normalize_number_words("zero"), "0")
        self.assertEqual(normalize_number_words("which one should I pick"), "which one should I pick")
        self.assertEqual(normalize_number_words("someone called today"), "someone called today")

    def test_relative_delta_and_get_volume_clamping(self) -> None:
        class _StatefulEndpoint:
            def __init__(self, scalar: float) -> None:
                self.scalar = scalar

            def get_master_volume_scalar(self) -> float:
                return self.scalar

            def set_master_volume_scalar(self, scalar: float) -> None:
                self.scalar = scalar

            def set_mute(self, _mute: bool) -> None:
                pass

        class _NoopUser32:
            def keybd_event(self, *_a: Any) -> None:
                pass

        win_backend = Win32SystemActionBackend(
            user32=_NoopUser32(),
            audio_endpoint=_StatefulEndpoint(0.50),
        )
        ok_get, vol, msg_get = win_backend.get_volume()
        self.assertTrue(ok_get)
        self.assertEqual(vol, 50)
        self.assertEqual(msg_get, "Current volume is 50%.")

        ok_up, msg_up = win_backend.adjust_volume("up", delta=20)
        self.assertTrue(ok_up)
        self.assertEqual(msg_up, "Set volume to 70%.")

        ok_down, msg_down = win_backend.adjust_volume("down", delta=85)
        self.assertTrue(ok_down)
        self.assertEqual(msg_down, "Set volume to 0%.")

        mock_backend = MockSystemActionBackend(initial_volume=90)
        self.assertEqual(mock_backend.adjust_volume("up", delta=25), (True, "Set volume to 100%."))
        self.assertEqual(mock_backend.get_volume(), (True, 100, "Current volume is 100%."))

    def test_pending_window_disambiguation_and_close_gate(self) -> None:
        now = [100.0]
        backend = MockWindowBackend(
            windows=[
                WindowInfo(hwnd=11, title="Google Chrome - Docs"),
                WindowInfo(hwnd=12, title="Google Chrome - YouTube"),
                WindowInfo(hwnd=13, title="Untitled - Notepad"),
            ]
        )
        router = IntentRouter()
        disp = ReflexDispatcher(
            window_handler=WindowControlHandler(backend=backend),
            confirmation_ttl_s=30.0,
            clock_fn=lambda: now[0],
        )

        # Bare number when nothing is pending
        no_pending = disp.dispatch(router.classify("1"))
        self.assertFalse(no_pending.handled)

        # Ambiguous snap prompts numbered options and stores TTL disambiguation
        res1 = disp.dispatch(router.classify("snap chrome left"))
        self.assertFalse(res1.handled)
        self.assertTrue(disp.has_pending_disambiguation)
        self.assertIn("1)", res1.response_text)

        # Out-of-range keeps disambiguation alive
        bad_pick = disp.dispatch(router.classify("9"))
        self.assertFalse(bad_pick.handled)
        self.assertTrue(disp.has_pending_disambiguation)

        # Reply "second" snaps candidate #2 cleanly
        res2 = disp.dispatch(router.classify("second"))
        self.assertTrue(res2.handled)
        self.assertEqual(backend.snapped.get(12), "left")
        self.assertFalse(disp.has_pending_disambiguation)

        # Close disambiguation preserves confirmation gate!
        c1 = disp.dispatch(router.classify("close chrome"))
        self.assertFalse(c1.handled)
        self.assertTrue(disp.has_pending_disambiguation)

        c2 = disp.dispatch(router.classify("1"))
        self.assertTrue(c2.handled)
        self.assertTrue(c2.requires_confirmation)
        self.assertTrue(disp.has_pending_confirmation)
        self.assertIn(11, backend.windows)

        c3 = disp.dispatch(router.classify("yes"))
        self.assertTrue(c3.handled)
        self.assertNotIn(11, backend.windows)

    def test_win32_focus_attachthreadinput_fallback_restores_and_detaches(self) -> None:
        calls: list[tuple[Any, ...]] = []
        set_fg_attempts = 0

        class _FakeUser32:
            def IsWindow(self, _hwnd: int) -> int:
                return 1

            def IsIconic(self, _hwnd: int) -> int:
                return 1

            def ShowWindow(self, hwnd: int, cmd: int) -> int:
                calls.append(("ShowWindow", hwnd, cmd))
                return 1

            def SetForegroundWindow(self, hwnd: int) -> int:
                nonlocal set_fg_attempts
                set_fg_attempts += 1
                calls.append(("SetForegroundWindow", hwnd, set_fg_attempts))
                return 0 if set_fg_attempts == 1 else 1

            def GetForegroundWindow(self) -> int:
                return 999

            def GetWindowThreadProcessId(self, hwnd: int, _pid: Any) -> int:
                return 200 if hwnd == 999 else 300

            def AttachThreadInput(self, id1: int, id2: int, attach: bool) -> int:
                calls.append(("AttachThreadInput", id1, id2, attach))
                return 1

            def BringWindowToTop(self, hwnd: int) -> int:
                calls.append(("BringWindowToTop", hwnd))
                return 1

            def SetFocus(self, hwnd: int) -> int:
                calls.append(("SetFocus", hwnd))
                return 1

        class _FakeKernel32:
            def GetCurrentThreadId(self) -> int:
                return 100

        backend = Win32WindowBackend(user32=_FakeUser32(), kernel32=_FakeKernel32())
        self.assertTrue(backend.focus_window(555))
        self.assertIn(("ShowWindow", 555, Win32WindowBackend.SW_RESTORE), calls)
        self.assertIn(("AttachThreadInput", 100, 200, True), calls)
        self.assertIn(("AttachThreadInput", 100, 300, True), calls)
        self.assertIn(("BringWindowToTop", 555), calls)
        self.assertIn(("AttachThreadInput", 100, 200, False), calls)
        self.assertIn(("AttachThreadInput", 100, 300, False), calls)

    def test_compound_commands_route_to_conversation_without_breaking_single_actions(self) -> None:
        router = IntentRouter()
        compound_cases = [
            "open notepad and snap it right",
            "set volume to 50 and open calculator",
            "mute audio and minimize chrome",
            "open calculator and tell me the time",
            "open notepad, then snap it right",
        ]
        for utterance in compound_cases:
            with self.subTest(utterance=utterance):
                res = router.classify(utterance)
                self.assertEqual(res.route, RouteType.CONVERSATION)
                self.assertEqual(res.intent, "conversation.general")

        # Single-action commands and math containing 'and' without a second verb still hit REFLEX
        open_res = router.classify("open notepad")
        self.assertEqual(open_res.route, RouteType.REFLEX)
        self.assertEqual(open_res.intent, "app.open")

        vol_res = router.classify("set volume to fifty five")
        self.assertEqual(vol_res.route, RouteType.REFLEX)
        self.assertEqual(vol_res.intent, "audio.volume")
        self.assertEqual(vol_res.args, {"action": "set", "level": 55})

        snap_res = router.classify("snap chrome left")
        self.assertEqual(snap_res.route, RouteType.REFLEX)
        self.assertEqual(snap_res.intent, "window.snap")

    def test_expanded_volume_and_mute_reflex_routing(self) -> None:
        router = IntentRouter()
        set_cases = [
            ("volume 50", 50),
            ("volume 50%", 50),
            ("sound 50", 50),
            ("turn volume to 50", 50),
            ("audio 35%", 35),
        ]
        for utterance, level in set_cases:
            with self.subTest(utterance=utterance):
                res = router.classify(utterance)
                self.assertEqual(res.route, RouteType.REFLEX)
                self.assertEqual(res.intent, "audio.volume")
                self.assertEqual(res.args, {"action": "set", "level": level})

        mute_cases = [
            ("volume off", True),
            ("turn off volume", True),
            ("sound off", True),
            ("mute volume", True),
            ("mute sound", True),
            ("volume on", False),
            ("turn on volume", False),
            ("unmute volume", False),
            ("unmute sound", False),
        ]
        for utterance, mute_flag in mute_cases:
            with self.subTest(utterance=utterance):
                res = router.classify(utterance)
                self.assertEqual(res.route, RouteType.REFLEX)
                self.assertEqual(res.intent, "audio.mute")
                self.assertEqual(res.args, {"mute": mute_flag})

    def test_media_control_and_confirmed_lock_workstation(self) -> None:
        backend = MockSystemActionBackend()
        handler = SystemReflexHandler(action_backend=backend)

        for action in ("play_pause", "next", "prev"):
            res = handler.handle("audio.media", {"action": action})
            self.assertTrue(res.handled)
        self.assertEqual(backend.media_actions, ["play_pause", "next", "prev"])

        bad_media = handler.handle("audio.media", {"action": "rewind"})
        self.assertFalse(bad_media.handled)

        unconfirmed_lock = handler.handle("system.lock", {"confirmed": False})
        self.assertFalse(unconfirmed_lock.handled)
        self.assertEqual(backend.lock_calls, 0)

        confirmed_lock = handler.handle("system.lock", {"confirmed": True})
        self.assertTrue(confirmed_lock.handled)
        self.assertEqual(backend.lock_calls, 1)

        # Verify Win32 backend virtual keys & LockWorkStation calls with mocked user32
        events: list[tuple[str, Any]] = []

        class _FakeUser32:
            def keybd_event(self, vk: int, scan: int, flags: int, extra: int) -> None:
                events.append(("keybd_event", (vk, flags)))

            def LockWorkStation(self) -> int:
                events.append(("LockWorkStation", True))
                return 1

        win_backend = Win32SystemActionBackend(user32=_FakeUser32())
        ok_m, _msg_m = win_backend.media_control("next")
        ok_l, _msg_l = win_backend.lock_workstation()
        self.assertTrue(ok_m)
        self.assertTrue(ok_l)
        self.assertIn(("keybd_event", (Win32SystemActionBackend.VK_MEDIA_NEXT_TRACK, 0)), events)
        self.assertIn(
            ("keybd_event", (Win32SystemActionBackend.VK_MEDIA_NEXT_TRACK, Win32SystemActionBackend.KEYEVENTF_KEYUP)),
            events,
        )
        self.assertIn(("LockWorkStation", True), events)

    def test_media_now_playing_reflex_routing_and_dispatch(self) -> None:
        router = IntentRouter()
        phrases = [
            "what's playing",
            "whats playing",
            "what song is playing?",
            "what track is this",
            "now playing",
            "current song",
            "currently playing",
        ]
        for utterance in phrases:
            with self.subTest(utterance=utterance):
                route = router.classify(utterance)
                self.assertEqual(route.route, RouteType.REFLEX)
                self.assertEqual(route.intent, "media.now_playing")

        class _MockMediaReader:
            def __init__(self, payload: dict[str, Any] | None) -> None:
                self.payload = payload

            def read(self) -> dict[str, Any] | None:
                return self.payload

        class _BombLLM:
            def ask(self, *_args: Any, **_kwargs: Any) -> Any:
                raise AssertionError("LLM must not be called for media.now_playing reflex")

        reader = _MockMediaReader(
            {
                "active": True,
                "title": "Beggin'",
                "artist": "Måneskin",
                "playback_status": "playing",
                "source_app": "Spotify.exe",
            }
        )
        disp = ReflexDispatcher(llm=_BombLLM(), media_reader=reader)
        res = disp.dispatch(router.classify("what's playing"))
        self.assertTrue(res.handled)
        self.assertEqual(res.intent, "media.now_playing")
        self.assertEqual(res.response_text, "Currently playing 'Beggin'' by Måneskin in Spotify.")

        reader.payload = {"active": True, "title": "Midnight City", "artist": "", "playback_status": "playing"}
        res_no_artist = disp.dispatch(router.classify("current song"))
        self.assertEqual(res_no_artist.response_text, "Currently playing 'Midnight City'.")

        reader.payload = {
            "active": True,
            "title": "Homage",
            "artist": "Mild High Club",
            "playback_status": "paused",
            "source_app": "chrome.exe",
        }
        res_paused = disp.dispatch(router.classify("what track is this"))
        self.assertEqual(res_paused.response_text, "Paused on 'Homage' by Mild High Club in Chrome.")

        reader.payload = {
            "active": True,
            "title": "Let It Happen",
            "artist": "Tame Impala",
            "playback_status": "playing",
            "source_app": "msedge.exe",
        }
        res_edge = disp.dispatch(router.classify("now playing"))
        self.assertEqual(res_edge.response_text, "Currently playing 'Let It Happen' by Tame Impala in Edge.")

        reader.payload = None
        res_idle = disp.dispatch(router.classify("now playing"))
        self.assertTrue(res_idle.handled)
        self.assertEqual(res_idle.response_text, "Nothing is currently playing.")

    def test_stage7_tightened_confirm_and_show_window_patterns(self) -> None:
        router = IntentRouter()
        backend = MockWindowBackend()
        disp = ReflexDispatcher(
            window_handler=WindowControlHandler(backend=backend),
            confirmation_ttl_s=30.0,
        )

        # Loose conversational fillers ("ok", "okay", "sure") must NOT confirm destructive actions
        for filler in ("ok", "okay", "sure"):
            route = router.classify(filler)
            self.assertNotEqual(route.intent, "confirm.yes", msg=f"{filler!r} must not confirm.yes")
            self.assertNotEqual(route.route, RouteType.REFLEX, msg=f"{filler!r} must not trigger REFLEX confirmation")

        for explicit in ("yes", "y", "confirm", "do it", "go ahead", "proceed"):
            route = router.classify(explicit)
            self.assertEqual(route.route, RouteType.REFLEX)
            self.assertEqual(route.intent, "confirm.yes")

        # Pending close confirmation never executes on "ok" / "sure" (Notepad hwnd=103 stays open)
        close_res = disp.dispatch(router.classify("close notepad"))
        self.assertTrue(close_res.requires_confirmation)
        self.assertTrue(disp.has_pending_confirmation)
        filler_res = disp.dispatch(router.classify("ok"))
        self.assertFalse(filler_res.handled)
        self.assertIn(103, backend.windows)

        # Re-arm and confirm explicitly with "yes"
        disp.dispatch(router.classify("close notepad"))
        self.assertTrue(disp.has_pending_confirmation)
        yes_res = disp.dispatch(router.classify("yes"))
        self.assertTrue(yes_res.handled)
        self.assertNotIn(103, backend.windows)

        # Conversational "show ..." phrases must not hijack into window.focus
        for conv_q in ("show me the weather", "show latest news", "show chrome"):
            res = router.classify(conv_q)
            self.assertNotEqual(res.intent, "window.focus", msg=f"{conv_q!r} hijacked into window.focus")
            self.assertEqual(res.route, RouteType.CONVERSATION)

        # Explicit "show <target> window" and focus verbs still match window.focus
        win_show = router.classify("show notepad window")
        self.assertEqual(win_show.route, RouteType.REFLEX)
        self.assertEqual(win_show.intent, "window.focus")
        self.assertEqual(win_show.args.get("target"), "notepad")

        win_focus = router.classify("focus chrome")
        self.assertEqual(win_focus.route, RouteType.REFLEX)
        self.assertEqual(win_focus.intent, "window.focus")
        self.assertEqual(win_focus.args.get("target"), "chrome")


if __name__ == "__main__":
    unittest.main()
