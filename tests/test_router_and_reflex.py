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
    MockWindowBackend,
    ReflexDispatcher,
    SafeMathEvaluator,
    SystemReflexHandler,
    WindowControlHandler,
    WindowInfo,
)
from core.router import IntentRouter, RouteResult, RouteType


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


if __name__ == "__main__":
    unittest.main()
