"""Layer 2: Combinatorial template tests (2,000+ positive variations + pc/laptop/computer parity)."""

from __future__ import annotations

import unittest
from typing import Any

from core.router import IntentRouter, RouteType
from tests.router.templates import generate_positive_cases


class TestRouterGenerated(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.router = IntentRouter()
        cls.cases = generate_positive_cases()

    def test_generated_positive_matrix_exceeds_2000_cases(self) -> None:
        self.assertGreaterEqual(len(self.cases), 2000)
        for phrase, expected_route, expected_intent, expected_args in self.cases:
            with self.subTest(phrase=phrase):
                res = self.router.classify(phrase)
                self.assertNotEqual(res.route, RouteType.CONVERSATION, msg=f"Fell back to LLM: {phrase!r}")
                self.assertEqual(res.route.value, expected_route, msg=f"Phrase: {phrase!r}")
                self.assertEqual(res.intent, expected_intent, msg=f"Phrase: {phrase!r}")
                for k, v in expected_args.items():
                    self.assertEqual(res.args.get(k), v, msg=f"Arg mismatch for {phrase!r}: {res.args}")

    def test_pc_laptop_computer_synonym_parity(self) -> None:
        templates = (
            ("check my {dev}'s battery", "system.info", {"metric": "battery"}),
            ("check my {dev}'s cpu usage", "system.info", {"metric": "cpu"}),
            ("check my {dev}'s ram usage", "system.info", {"metric": "ram"}),
            ("check my {dev}'s disk space", "system.info", {"metric": "disk"}),
            ("lock my {dev}", "system.lock", {}),
            ("search my {dev}'s documents for Project Orion", "rag.search", {"query": "Project Orion"}),
            ("check my {dev}'s documents", "ambiguous.rag_search", {}),
            ("index my {dev}'s files", "rag.index", {}),
        )
        for tmpl, exp_intent, exp_args in templates:
            results: list[tuple[str, str, dict[str, Any]]] = []
            for dev in ("pc", "laptop", "computer"):
                phrase = tmpl.format(dev=dev)
                res = self.router.classify(phrase)
                self.assertEqual(res.intent, exp_intent, msg=f"Mismatch for {phrase!r}")
                for k, v in exp_args.items():
                    self.assertEqual(res.args.get(k), v)
                results.append((res.route.value, res.intent, res.args))
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[1], results[2])


if __name__ == "__main__":
    unittest.main()
