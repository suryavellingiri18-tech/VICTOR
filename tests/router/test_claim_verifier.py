"""Layer 3: Claim-verifier guardrail tests for _verify_action_claim and HybridLLMBrain."""

from __future__ import annotations

import unittest
from typing import Any

from core.llm.brain import HybridLLMBrain, _verify_action_claim
from core.llm.contracts import LLMConfig, LLMMessage, LLMResponse, LLMToolCall


class _MockBrainProvider:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.provider_name = "ollama"
        self.model_name = "mock-ollama"
        self._responses = list(responses)
        self.calls = 0

    def generate(
        self,
        messages: Any,
        *,
        temperature: float = 0.4,
        max_tokens: int = 220,
        tools: Any = None,
    ) -> LLMResponse:
        del messages, temperature, max_tokens, tools
        resp = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return resp


class TestClaimVerifier(unittest.TestCase):
    def test_verify_action_claim_blocks_false_present_and_past_claims_when_zero_tools_succeeded(self) -> None:
        false_claims = (
            "The music is now playing again.",
            "Playback resumed.",
            "The music is back on.",
            "The song has been paused.",
            "The workstation has been locked.",
            "Volume is now 80%.",
            "The microphone is now muted.",
            "I've muted the audio for you.",
            "Done, I opened Chrome.",
            "Hand tracking is now enabled.",
        )
        for claim in false_claims:
            with self.subTest(claim=claim):
                self.assertEqual(
                    _verify_action_claim(claim, []),
                    "I didn't run that action, so I can't say it's done.",
                )
                self.assertEqual(
                    _verify_action_claim(claim, [{"ok": False, "error": "blocked"}]),
                    "I didn't run that action, so I can't say it's done.",
                )

    def test_verify_action_claim_preserves_verified_tool_claims_and_honest_denials(self) -> None:
        verified = "The music is now playing again."
        self.assertEqual(
            _verify_action_claim(verified, [{"ok": True, "tool": "media_control"}]),
            verified,
        )

        honest_denials = (
            "I didn't pause the music because no control ran.",
            "Spotify is not allowlisted, so I cannot open it.",
            "I couldn't lock the workstation without confirmation.",
        )
        for text in honest_denials:
            with self.subTest(text=text):
                self.assertEqual(_verify_action_claim(text, []), text)

    def test_hybrid_brain_ask_blocks_false_claim_and_allows_real_tool_execution(self) -> None:
        lying_brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama",)),
            providers={
                "ollama": _MockBrainProvider(
                    [
                        LLMResponse(
                            text="The music is now playing again.",
                            provider="ollama",
                            model="m",
                            latency_ms=2.0,
                        )
                    ]
                )
            },
        )
        bad_resp = lying_brain.ask("continue listening to jazz vibes")
        self.assertEqual(bad_resp.text, "I didn't run that action, so I can't say it's done.")

        tool_brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama",)),
            providers={
                "ollama": _MockBrainProvider(
                    [
                        LLMResponse(
                            text="",
                            provider="ollama",
                            model="m",
                            latency_ms=2.0,
                            tool_calls=(LLMToolCall(id="tc1", name="adjust_volume", arguments={"action": "up"}),),
                        ),
                        LLMResponse(text="Volume is now 60%.", provider="ollama", model="m", latency_ms=2.0),
                    ]
                )
            },
        )
        good_resp = tool_brain.ask(
            "turn up the volume",
            tools=[{"type": "function", "function": {"name": "adjust_volume", "parameters": {"type": "object"}}}],
            tool_executor=lambda tc: {"ok": True, "tool": tc.name, "message": "Set volume to 60%."},
        )
        self.assertEqual(good_resp.text, "Volume is now 60%.")


if __name__ == "__main__":
    unittest.main()
