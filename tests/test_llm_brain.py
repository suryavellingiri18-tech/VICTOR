"""Offline unit and integration tests for Stage 3A Hybrid Resident LLM Brain.

Tests OllamaLLM and CloudOpenAILLM request/response parsing with mocked
urllib.request.urlopen (zero live network calls), ordered failover, secret
masking, bounded rolling history, stdlib .env loading, and end-to-end
CONVERSATION routing through ReflexDispatcher and VictorAssistant (MockTTS).
"""

from __future__ import annotations

import io
import json
import os
import queue
import tempfile
import unittest
from typing import Any
import urllib.error

from core.assistant import VictorAssistant
from core.audio.contracts import CaptureTelemetry, STTResult, TTSConfig, VoicePipelineConfig
from core.audio.pipeline import VoicePipeline
from core.audio.segmenter import AudioSegmenter
from core.audio.stt import MockSTT
from core.audio.tts import MockTTS
from core.audio.vad import MockVAD
from core.llm import (
    CloudOpenAILLM,
    HybridLLMBrain,
    LLMConfig,
    LLMMessage,
    MockLLM,
    OllamaLLM,
    load_dotenv_file,
)
from core.reflex import ReflexDispatcher
from core.router import IntentRouter


class _FakeHTTPResponse:
    def __init__(self, body_dict: dict[str, Any]) -> None:
        self._bytes = json.dumps(body_dict).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        pass


class _FakeSocket:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeCapture:
    def __init__(self) -> None:
        self.queue: queue.Queue[Any] = queue.Queue(maxsize=20)
        self.telemetry = CaptureTelemetry()
        self.is_running = False

    def start(self) -> None:
        self.is_running = True

    def stop(self) -> None:
        self.is_running = False


class TestProvidersMockedHTTP(unittest.TestCase):
    """Verify OllamaLLM and CloudOpenAILLM with mocked urllib.request.urlopen."""

    def test_ollama_request_and_response_parsing(self) -> None:
        captured: dict[str, Any] = {}

        def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse({"message": {"role": "assistant", "content": "Paris is the capital of France."}})

        cfg = LLMConfig(ollama_base_url="http://localhost:11434", ollama_model="llama3.2:3b")
        client = OllamaLLM(
            config=cfg,
            urlopen_fn=fake_urlopen,
            connect_probe_fn=lambda *_a, **_kw: _FakeSocket(),
        )
        resp = client.generate([LLMMessage(role="user", content="Capital of France?")])

        self.assertEqual(resp.provider, "ollama")
        self.assertEqual(resp.model, "llama3.2:3b")
        self.assertEqual(resp.text, "Paris is the capital of France.")
        self.assertEqual(captured["url"], "http://localhost:11434/api/chat")
        self.assertFalse(captured["payload"]["stream"])
        self.assertEqual(captured["payload"]["model"], "llama3.2:3b")

    def test_ollama_fast_fail_when_unreachable(self) -> None:
        urlopen_called = False

        def fail_probe(*_a: object, **_kw: object) -> None:
            raise ConnectionRefusedError("Connection refused")

        def unexpected_urlopen(*_a: object, **_kw: object) -> None:
            nonlocal urlopen_called
            urlopen_called = True

        client = OllamaLLM(
            config=LLMConfig(ollama_connect_timeout_s=0.2),
            urlopen_fn=unexpected_urlopen,
            connect_probe_fn=fail_probe,
        )
        with self.assertRaises(RuntimeError):
            client.generate([LLMMessage(role="user", content="Hello")])
        self.assertFalse(urlopen_called)

    def test_cloud_openai_request_parsing_and_secret_masking(self) -> None:
        dummy_secret = "sk-test-secret-never-leak-12345"
        captured: dict[str, Any] = {}

        def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            captured["user_agent"] = req.get_header("User-agent")
            captured["accept"] = req.get_header("Accept")
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {"choices": [{"message": {"role": "assistant", "content": "Quantum tunneling lets particles cross barriers."}}]}
            )

        cfg = LLMConfig(
            cloud_api_key=dummy_secret,
            cloud_base_url="https://api.example.com/v1",
            cloud_model="gpt-compat-test",
        )
        # API key must never appear in repr(cfg)
        self.assertNotIn(dummy_secret, repr(cfg))

        client = CloudOpenAILLM(config=cfg, urlopen_fn=fake_urlopen)
        resp = client.generate([LLMMessage(role="user", content="Explain tunneling")])

        self.assertEqual(resp.provider, "cloud")
        self.assertEqual(captured["url"], "https://api.example.com/v1/chat/completions")
        self.assertEqual(captured["auth"], f"Bearer {dummy_secret}")
        self.assertEqual(captured["user_agent"], "VICTOR/0.3.0")
        self.assertEqual(captured["accept"], "application/json")
        self.assertEqual(resp.text, "Quantum tunneling lets particles cross barriers.")

        # Verify HTTP error never leaks the secret key
        def fail_http(_req: Any, timeout: float = 0.0) -> None:
            raise urllib.error.HTTPError(
                url="https://api.example.com/v1/chat/completions",
                code=401,
                msg="Unauthorized",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b""),
            )

        err_client = CloudOpenAILLM(config=cfg, urlopen_fn=fail_http)
        with self.assertRaises(RuntimeError) as ctx:
            err_client.generate([LLMMessage(role="user", content="Hi")])
        self.assertNotIn(dummy_secret, str(ctx.exception))


class TestHybridLLMBrainFailoverAndHistory(unittest.TestCase):
    """Verify failover ordering, offline handling, bounded history, and .env loading."""

    def test_failover_ollama_to_cloud(self) -> None:
        ollama_down = MockLLM(provider_name="ollama", error_to_raise=RuntimeError("Ollama offline"))
        cloud_ok = MockLLM(provider_name="cloud", model="cloud-fast", responses=["Here is a concise answer."])

        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama", "cloud")),
            providers={"ollama": ollama_down, "cloud": cloud_ok},
        )
        resp = brain.ask("Explain gravity briefly", voice_mode=True)

        self.assertEqual(resp.provider, "cloud")
        self.assertEqual(resp.model, "cloud-fast")
        self.assertTrue(resp.used_fallback)
        self.assertIsNone(resp.error)
        self.assertEqual(len(brain.history), 2)
        # Voice system prompt was sent first
        self.assertEqual(cloud_ok.received_messages[0][0].role, "system")
        self.assertIn("1-3 sentences", cloud_ok.received_messages[0][0].content)

    def test_both_providers_down_returns_offline_message(self) -> None:
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama", "cloud")),
            providers={
                "ollama": MockLLM(provider_name="ollama", error_to_raise=RuntimeError("conn refused")),
                "cloud": MockLLM(provider_name="cloud", error_to_raise=RuntimeError("missing key")),
            },
        )
        resp = brain.ask("Tell me a fact")
        self.assertEqual(resp.provider, "none")
        self.assertIn("offline", resp.text.lower())
        self.assertIsNotNone(resp.error)
        self.assertEqual(len(brain.history), 0)

    def test_bounded_rolling_history_and_clear(self) -> None:
        cloud_ok = MockLLM(provider_name="cloud", responses=["a1", "a2", "a3"])
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("cloud",), max_history_turns=2),
            providers={"cloud": cloud_ok},
        )
        brain.ask("q1")
        brain.ask("q2")
        brain.ask("q3")

        # max_history_turns=2 retains only the last 2 turns (4 messages: q2, a2, q3, a3)
        self.assertEqual([(m.role, m.content) for m in brain.history], [
            ("user", "q2"),
            ("assistant", "a2"),
            ("user", "q3"),
            ("assistant", "a3"),
        ])

        brain.clear_history()
        self.assertEqual(brain.history, [])

    def test_load_dotenv_file_parses_safely_without_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = os.path.join(tmp, ".env")
            # Write with UTF-8 BOM (as PowerShell Out-File / Set-Content UTF8 does)
            with open(env_path, "w", encoding="utf-8-sig") as fh:
                fh.write("VICTOR_TEST_BOM_FIRST=first_val\n")
                fh.write("# comment line\n")
                fh.write("VICTOR_TEST_KEY_A=alpha\n")
                fh.write('VICTOR_TEST_KEY_B="quoted value"\n')
                fh.write("VICTOR_TEST_EXISTING=from_file\n")

            orig_existing = os.environ.get("VICTOR_TEST_EXISTING")
            os.environ["VICTOR_TEST_EXISTING"] = "from_shell"
            try:
                load_dotenv_file(env_path, override=False)
                self.assertEqual(os.environ.get("VICTOR_TEST_BOM_FIRST"), "first_val")
                self.assertIsNone(os.environ.get("\ufeffVICTOR_TEST_BOM_FIRST"))
                self.assertEqual(os.environ.get("VICTOR_TEST_KEY_A"), "alpha")
                self.assertEqual(os.environ.get("VICTOR_TEST_KEY_B"), "quoted value")
                self.assertEqual(os.environ.get("VICTOR_TEST_EXISTING"), "from_shell")
            finally:
                for k in ("VICTOR_TEST_BOM_FIRST", "VICTOR_TEST_KEY_A", "VICTOR_TEST_KEY_B"):
                    os.environ.pop(k, None)
                if orig_existing is None:
                    os.environ.pop("VICTOR_TEST_EXISTING", None)
                else:
                    os.environ["VICTOR_TEST_EXISTING"] = orig_existing


class TestConversationWiringEndToEnd(unittest.TestCase):
    """Verify ReflexDispatcher and VictorAssistant wire CONVERSATION to HybridLLMBrain."""

    def test_dispatcher_preserves_stub_when_llm_none(self) -> None:
        router = IntentRouter()
        disp = ReflexDispatcher(llm=None)
        res = disp.dispatch(router.classify("explain photosynthesis"))
        self.assertFalse(res.handled)
        self.assertIn("Stage 3", res.response_text)

    def test_assistant_speaks_llm_response_for_conversation_turn(self) -> None:
        capture = _FakeCapture()
        pipeline = VoicePipeline(
            config=VoicePipelineConfig(drain_on_shutdown=False),
            capture=capture,  # type: ignore[arg-type]
            segmenter=AudioSegmenter(capture=capture, vad=MockVAD([0.1])),  # type: ignore[arg-type]
            stt=MockSTT(),
        )
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama", "cloud")),
            providers={
                "ollama": MockLLM(provider_name="ollama", error_to_raise=RuntimeError("down")),
                "cloud": MockLLM(
                    provider_name="cloud",
                    model="cloud-mini",
                    responses=["Plants convert sunlight into chemical energy using chlorophyll."],
                ),
            },
        )
        tts = MockTTS()
        assistant = VictorAssistant(
            pipeline=pipeline,
            llm=brain,
            tts=tts,
            tts_config=TTSConfig(post_tts_cooldown_s=0.02),
        )

        assistant._handle_transcript(
            STTResult(
                segment_id="seg_conv_1",
                raw_text="explain photosynthesis",
                cleaned_text="explain photosynthesis",
                language="en",
                language_probability=0.99,
                inference_duration_ms=18.0,
                device_used="cpu",
                compute_type_used="int8",
            )
        )

        self.assertEqual(
            tts.spoken_texts,
            ["Plants convert sunlight into chemical energy using chlorophyll."],
        )
        self.assertIsNotNone(assistant.last_turn)
        self.assertEqual(assistant.last_turn.route, "CONVERSATION")  # type: ignore[union-attr]
        self.assertEqual(assistant.last_turn.intent, "conversation.general")  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
