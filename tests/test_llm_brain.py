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
    ALLOWLISTED_TOOL_NAMES,
    ALLOWLISTED_TOOL_SCHEMAS,
    AllowlistedToolExecutor,
    CloudOpenAILLM,
    HybridLLMBrain,
    LLMConfig,
    LLMMessage,
    LLMToolCall,
    MockLLM,
    OllamaLLM,
    load_dotenv_file,
)
from core.reflex import (
    MockSystemActionBackend,
    MockWindowBackend,
    ReflexDispatcher,
    SafeMathEvaluator,
    SystemReflexHandler,
    WindowControlHandler,
    WindowInfo,
)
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


class TestAllowlistedLLMToolCalling(unittest.TestCase):
    """Verify allowlisted LLM tool schemas, provider parsing, bounded loops, and safety gates."""

    def test_destructive_window_close_excluded_from_allowlist(self) -> None:
        self.assertNotIn("close_window", ALLOWLISTED_TOOL_NAMES)
        self.assertNotIn("window.close", ALLOWLISTED_TOOL_NAMES)
        self.assertIn("snap_window", ALLOWLISTED_TOOL_NAMES)
        self.assertIn("open_app", ALLOWLISTED_TOOL_NAMES)

    def test_tool_executor_rejects_unlisted_and_executes_safe_tools(self) -> None:
        sys_backend = MockSystemActionBackend()
        win_backend = MockWindowBackend()
        executor = AllowlistedToolExecutor(
            math_evaluator=SafeMathEvaluator(),
            system_handler=SystemReflexHandler(action_backend=sys_backend),
            window_handler=WindowControlHandler(backend=win_backend),
        )

        blocked = executor(LLMToolCall(id="c1", name="close_window", arguments={"target": "notepad"}))
        self.assertFalse(blocked["ok"])
        self.assertIn("not allowlisted", blocked["error"])

        math_res = executor(LLMToolCall(id="c2", name="evaluate_math", arguments={"expression": "20% of 150%"}))
        self.assertTrue(math_res["ok"])
        self.assertEqual(math_res["value"], 30)

        snap_res = executor(LLMToolCall(id="c3", name="snap_window", arguments={"target": "chrome", "direction": "left"}))
        self.assertTrue(snap_res["ok"])
        self.assertEqual(win_backend.snapped.get(101), "left")

        app_bad = executor(LLMToolCall(id="c4", name="open_app", arguments={"app": "arbitrary_binary"}))
        self.assertFalse(app_bad["ok"])

        vol_set = executor(LLMToolCall(id="c5", name="adjust_volume", arguments={"action": "set", "level": 55}))
        self.assertTrue(vol_set["ok"])
        self.assertEqual(vol_set["message"], "Set volume to 55%.")
        self.assertEqual(sys_backend.volume_actions, [("set", 55)])

        vol_missing = executor(LLMToolCall(id="c6", name="adjust_volume", arguments={"action": "set"}))
        self.assertFalse(vol_missing["ok"])

    def test_cloud_and_ollama_tool_call_parsing_and_serialization(self) -> None:
        cloud_payloads: list[dict[str, Any]] = []

        def fake_cloud_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            cloud_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_abc",
                                        "type": "function",
                                        "function": {
                                            "name": "evaluate_math",
                                            "arguments": '{"expression": "12 * 12"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            )

        cloud = CloudOpenAILLM(
            config=LLMConfig(
                cloud_api_key="sk-test",
                cloud_base_url="https://api.example.com/v1",
                cloud_model="gpt-test",
            ),
            urlopen_fn=fake_cloud_urlopen,
        )
        c_resp = cloud.generate(
            [LLMMessage(role="user", content="12 times 12")],
            tools=ALLOWLISTED_TOOL_SCHEMAS,
        )
        self.assertEqual(c_resp.text, "")
        self.assertEqual(len(c_resp.tool_calls), 1)
        self.assertEqual(c_resp.tool_calls[0].name, "evaluate_math")
        self.assertEqual(c_resp.tool_calls[0].arguments, {"expression": "12 * 12"})
        self.assertEqual(len(cloud_payloads[0]["tools"]), len(ALLOWLISTED_TOOL_SCHEMAS))

        ollama_payloads: list[dict[str, Any]] = []

        def fake_ollama_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            ollama_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse(
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "get_time",
                                    "arguments": {},
                                }
                            }
                        ],
                    }
                }
            )

        ollama = OllamaLLM(
            config=LLMConfig(),
            urlopen_fn=fake_ollama_urlopen,
            connect_probe_fn=lambda *_a, **_kw: _FakeSocket(),
        )
        o_resp = ollama.generate(
            [LLMMessage(role="user", content="check time")],
            tools=ALLOWLISTED_TOOL_SCHEMAS,
        )
        self.assertEqual(len(o_resp.tool_calls), 1)
        self.assertEqual(o_resp.tool_calls[0].name, "get_time")
        self.assertTrue(len(ollama_payloads[0]["tools"]) > 0)

    def test_brain_executes_tools_with_max_rounds_cap_and_dispatcher(self) -> None:
        sys_backend = MockSystemActionBackend()
        win_backend = MockWindowBackend()
        mock_llm = MockLLM(
            provider_name="cloud",
            model="tool-test-model",
            responses=[
                (
                    "",
                    [
                        LLMToolCall(
                            id="call_1",
                            name="snap_window",
                            arguments={"target": "chrome", "direction": "right"},
                        )
                    ],
                ),
                (
                    "",
                    [
                        LLMToolCall(
                            id="call_2",
                            name="adjust_volume",
                            arguments={"action": "down"},
                        )
                    ],
                ),
                "I snapped Chrome to the right and lowered your volume.",
            ],
        )
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("cloud",)),
            providers={"cloud": mock_llm},
        )
        disp = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=sys_backend),
            window_handler=WindowControlHandler(backend=win_backend),
            llm=brain,
            voice_mode=True,
        )
        router = IntentRouter()
        res = disp.dispatch(router.classify("get my screen ready for a movie and turn down the sound"))

        self.assertTrue(res.handled)
        self.assertEqual(res.response_text, "I snapped Chrome to the right and lowered your volume.")
        self.assertEqual(win_backend.snapped.get(101), "right")
        self.assertEqual(sys_backend.volume_actions, [("down", None)])
        # Final third round must omit tools because max_tool_rounds=2
        self.assertIsNotNone(mock_llm.received_tools[0])
        self.assertIsNotNone(mock_llm.received_tools[1])
        self.assertIsNone(mock_llm.received_tools[2])
        # Rolling history stays clean with user/assistant text only
        self.assertEqual(len(brain.history), 2)
        self.assertEqual(brain.history[1].content, "I snapped Chrome to the right and lowered your volume.")

    def test_brain_synthesizes_fallback_when_tool_rounds_exhausted(self) -> None:
        sys_backend = MockSystemActionBackend()
        looping_llm = MockLLM(
            provider_name="cloud",
            responses=[
                ("", [LLMToolCall(id="c1", name="open_app", arguments={"app": "notepad"})]),
                ("", [LLMToolCall(id="c2", name="open_app", arguments={"app": "calculator"})]),
                ("", [LLMToolCall(id="c3", name="open_app", arguments={"app": "chrome"})]),
            ],
        )
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("cloud",)),
            providers={"cloud": looping_llm},
        )
        executor = AllowlistedToolExecutor(
            math_evaluator=SafeMathEvaluator(),
            system_handler=SystemReflexHandler(action_backend=sys_backend),
            window_handler=WindowControlHandler(backend=MockWindowBackend()),
        )
        resp = brain.ask(
            "open tools forever",
            tools=ALLOWLISTED_TOOL_SCHEMAS,
            tool_executor=executor,
            max_tool_rounds=2,
        )
        self.assertEqual(sys_backend.opened_apps, ["notepad", "calculator"])
        self.assertIn("Opened Notepad.", resp.text)
        self.assertIn("Opened Calculator.", resp.text)
        self.assertEqual(len(resp.tool_results), 2)

    def test_launch_then_snap_window_polls_without_real_sleep(self) -> None:
        fake_now = [0.0]
        sleeps: list[float] = []
        list_calls = [0]

        class _DelayedWindowBackend(MockWindowBackend):
            def __init__(self) -> None:
                super().__init__(windows=[])

            def list_windows(self) -> list[WindowInfo]:
                list_calls[0] += 1
                if list_calls[0] >= 3 and 201 not in self.windows:
                    self.windows[201] = WindowInfo(hwnd=201, title="Untitled - Notepad")
                return list(self.windows.values())

        def fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            fake_now[0] += dt

        win_backend = _DelayedWindowBackend()
        sys_backend = MockSystemActionBackend(initial_volume=40)
        executor = AllowlistedToolExecutor(
            math_evaluator=SafeMathEvaluator(),
            system_handler=SystemReflexHandler(action_backend=sys_backend),
            window_handler=WindowControlHandler(backend=win_backend),
            app_launch_wait_s=1.5,
            poll_interval_s=0.15,
            sleep_fn=fake_sleep,
            clock_fn=lambda: fake_now[0],
        )

        # Without recent open_app, missing window returns immediately with zero polling
        missing = executor(LLMToolCall(id="w0", name="snap_window", arguments={"target": "notepad", "direction": "right"}))
        self.assertFalse(missing["ok"])
        self.assertEqual(sleeps, [])

        list_calls[0] = 0
        open_res = executor(LLMToolCall(id="o1", name="open_app", arguments={"app": "notepad"}))
        self.assertTrue(open_res["ok"])

        snap_res = executor(LLMToolCall(id="w1", name="snap_window", arguments={"target": "notepad", "direction": "right"}))
        self.assertTrue(snap_res["ok"])
        self.assertEqual(win_backend.snapped.get(201), "right")
        self.assertEqual(len(sleeps), 2)

        # Relative delta and get volume through tool executor
        delta_res = executor(LLMToolCall(id="v1", name="adjust_volume", arguments={"action": "up", "delta": 25}))
        self.assertTrue(delta_res["ok"])
        self.assertEqual(delta_res["message"], "Set volume to 65%.")
        get_res = executor(LLMToolCall(id="v2", name="adjust_volume", arguments={"action": "get"}))
        self.assertTrue(get_res["ok"])
        self.assertEqual(get_res["data"]["level"], 65)

    def test_voice_mode_uses_concise_max_tokens(self) -> None:
        mock_llm = MockLLM(provider_name="cloud", responses=["Short voice answer.", "Longer text answer."])
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("cloud",), max_tokens=220, voice_max_tokens=140),
            providers={"cloud": mock_llm},
        )
        brain.ask("voice query", voice_mode=True)
        brain.ask("text query", voice_mode=False)
        self.assertEqual(mock_llm.received_max_tokens, [140, 220])

    def test_conversational_and_coding_turns_omit_tools_while_math_keeps_tools(self) -> None:
        seen_payloads: list[dict[str, Any]] = []

        def fake_ollama_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            payload = json.loads(req.data.decode("utf-8"))
            seen_payloads.append(payload)
            return _FakeHTTPResponse({"message": {"role": "assistant", "content": "Clean reply."}})

        ollama = OllamaLLM(
            config=LLMConfig(ollama_model="llama3.2:3b"),
            urlopen_fn=fake_ollama_urlopen,
            connect_probe_fn=lambda *_a, **_kw: _FakeSocket(),
        )
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama",)),
            providers={"ollama": ollama},
        )
        executor = AllowlistedToolExecutor(
            math_evaluator=SafeMathEvaluator(),
            system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
            window_handler=WindowControlHandler(backend=MockWindowBackend()),
        )

        conversational_prompts = [
            "what is a recursion",
            "the method opposite to recursion",
            "a simple and complex program on that",
            "whats my laptop gpu and its cpu",
        ]
        for q in conversational_prompts:
            resp = brain.ask(
                q,
                voice_mode=False,
                tools=ALLOWLISTED_TOOL_SCHEMAS,
                tool_executor=executor,
            )
            self.assertEqual(resp.text, "Clean reply.")
            self.assertEqual(resp.tool_results, ())
            self.assertNotIn("tools", seen_payloads[-1], msg=f"tools unexpectedly sent for {q!r}")

        brain.ask(
            "calculate 248 * 19",
            voice_mode=False,
            tools=ALLOWLISTED_TOOL_SCHEMAS,
            tool_executor=executor,
        )
        self.assertIn("tools", seen_payloads[-1])
        self.assertEqual(len(seen_payloads[-1]["tools"]), len(ALLOWLISTED_TOOL_SCHEMAS))

    def test_leaked_tool_json_reprompts_once_and_memory_honesty_injected(self) -> None:
        mock_llm = MockLLM(
            provider_name="ollama",
            responses=[
                '{"name":"iterate","parameters":{}}',
                "Iteration uses a loop like for or while instead of recursive calls.",
            ],
        )
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama",)),
            providers={"ollama": mock_llm},
        )
        executor = AllowlistedToolExecutor(
            math_evaluator=SafeMathEvaluator(),
            system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
            window_handler=WindowControlHandler(backend=MockWindowBackend()),
        )
        resp = brain.ask(
            "a simple and complex program on that",
            voice_mode=False,
            tools=ALLOWLISTED_TOOL_SCHEMAS,
            tool_executor=executor,
            memory_context="laptop_gpu: RTX 3060",
        )
        self.assertEqual(len(mock_llm.received_messages), 2)
        self.assertEqual(mock_llm.received_tools, [None, None])
        self.assertEqual(
            resp.text,
            "Iteration uses a loop like for or while instead of recursive calls.",
        )
        sys_prompt = mock_llm.received_messages[0][0].content
        self.assertIn("[Local Memory]", sys_prompt)
        self.assertIn("never guess or invent specifications", sys_prompt)

    def test_record_turn_live_context_cap_and_anti_conflation_guard(self) -> None:
        mock_llm = MockLLM(provider_name="ollama", responses=["It is Chrome."])
        brain = HybridLLMBrain(
            config=LLMConfig(provider_order=("ollama",), max_history_turns=3),
            providers={"ollama": mock_llm},
        )
        brain.record_turn("what's playing", "Paused on 'Homage' by Mild High Club in Chrome.")
        brain.record_turn("", "ignored empty user")

        oversized_live = "Time: Sun 01:45 AM | Media (paused): 'Homage' in Chrome | " + ("X" * 300)
        resp = brain.ask(
            "which app is that in",
            voice_mode=False,
            live_context=oversized_live,
            memory_context="laptop_gpu: RTX 3060",
        )
        self.assertEqual(resp.text, "It is Chrome.")
        msgs = mock_llm.received_messages[0]
        sys_prompt = msgs[0].content
        self.assertIn("[Live Context]", sys_prompt)
        live_section = sys_prompt.split("[Live Context]\n", 1)[1].split("\n\n", 1)[0]
        self.assertLessEqual(len(live_section), 250)
        self.assertIn("only when directly relevant", sys_prompt)
        self.assertIn("Never combine", sys_prompt)
        # History sent to LLM contains the recorded REFLEX turn before the new user prompt
        self.assertEqual(msgs[1].role, "user")
        self.assertEqual(msgs[1].content, "what's playing")
        self.assertEqual(msgs[2].role, "assistant")
        self.assertEqual(msgs[2].content, "Paused on 'Homage' by Mild High Club in Chrome.")
        # Live Context is ephemeral and never persisted in brain.history
        self.assertFalse(any("[Live Context]" in m.content for m in brain.history))
        self.assertEqual(len(brain.history), 4)


if __name__ == "__main__":
    unittest.main()
