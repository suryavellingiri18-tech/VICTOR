"""Layer 2b: Adversarial & negative tests (500+ sentences) verifying zero false REFLEX triggers."""

from __future__ import annotations

import unittest

from core.router import IntentRouter, RouteType
from tests.router.templates import generate_negative_cases


class TestRouterNegative(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.router = IntentRouter()
        cls.negatives = generate_negative_cases()

    def test_adversarial_conversational_and_negated_sentences_never_trigger_reflex(self) -> None:
        self.assertGreaterEqual(len(self.negatives), 500)
        for phrase in self.negatives:
            with self.subTest(phrase=phrase):
                res = self.router.classify(phrase)
                self.assertNotEqual(
                    res.route,
                    RouteType.REFLEX,
                    msg=f"False REFLEX triggered for negative input {phrase!r} -> {res.intent}",
                )


if __name__ == "__main__":
    unittest.main()
