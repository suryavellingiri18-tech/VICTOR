"""Stage 8C unit tests: Tauri v2 scaffold, WS origins, --cloud-only, keep_alive & VRAM Cookbook."""

from __future__ import annotations

import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from core import __phase__, __version__
from core.events import AssistantState, EventBus, EventType
from core.events.contracts import validate_inbound_ws_command
from core.events.ws_bridge import DEFAULT_HUD_ORIGINS, WebSocketEventBridge
from core.llm.brain import HybridLLMBrain
from core.llm.contracts import LLMConfig, LLMMessage, LLMResponse
from core.llm.cookbook import estimate_model_vram_gb, evaluate_vram_fit
from core.llm.providers import BaseLLM, OllamaLLM
from core.main import _HudBridgeController, build_arg_parser, format_doctor_report, run_doctor_check


class _FakeHTTPResp:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResp:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _DummySock:
    def close(self) -> None:
        return None


class _SpyProvider(BaseLLM):
    def __init__(self, name: str, model: str) -> None:
        self.provider_name = name
        self._model = model
        self.generate_calls: int = 0
        self.prewarm_calls: int = 0

    @property
    def model_name(self) -> str:
        return self._model

    def prewarm(self) -> bool:
        self.prewarm_calls += 1
        return True

    def generate(
        self,
        messages,
        *,
        temperature: float = 0.4,
        max_tokens: int = 220,
        tools=None,
    ) -> LLMResponse:
        self.generate_calls += 1
        return LLMResponse(
            provider=self.provider_name,
            model=self._model,
            text=f"{self.provider_name}:ok",
            latency_ms=4.0,
        )


class Stage8CTauriAndCookbookTests(unittest.TestCase):
    def test_phase_and_version_updated_to_8c(self) -> None:
        self.assertEqual(__version__, "0.8.0-alpha")
        self.assertEqual(__phase__, "8C - Tauri v2 Native Windows App")

    def test_ws_bridge_allows_tauri_origins_and_rejects_untrusted(self) -> None:
        self.assertIn("http://tauri.localhost", DEFAULT_HUD_ORIGINS)
        self.assertIn("https://tauri.localhost", DEFAULT_HUD_ORIGINS)
        self.assertIn("tauri://localhost", DEFAULT_HUD_ORIGINS)

        bridge = WebSocketEventBridge(EventBus(), auth_token="a" * 64)
        self.assertTrue(bridge._is_valid_origin_header("http://tauri.localhost"))
        self.assertTrue(bridge._is_valid_origin_header("https://tauri.localhost"))
        self.assertTrue(bridge._is_valid_origin_header("tauri://localhost"))
        self.assertTrue(bridge._is_valid_origin_header("http://127.0.0.1:5173"))
        self.assertFalse(bridge._is_valid_origin_header("https://evil.example.com"))
        self.assertFalse(bridge._is_valid_origin_header("null"))

    def test_ws_command_validation_includes_setup_commands(self) -> None:
        for cmd_name in ("get_setup_status", "index_rag"):
            ok, parsed, err = validate_inbound_ws_command({"cmd": cmd_name})
            self.assertTrue(ok, err)
            self.assertEqual(parsed, {"cmd": cmd_name})

    def test_cloud_only_flag_skips_ollama_prewarm_and_keeps_local_privacy_guard(self) -> None:
        args = build_arg_parser().parse_args(["--hud", "--cloud-only"])
        self.assertTrue(args.cloud_only)

        ollama_spy = _SpyProvider("ollama", "llama3.2:3b")
        cloud_spy = _SpyProvider("cloud", "llama-3.3-70b-versatile")
        cfg = LLMConfig(
            provider_order=("ollama", "cloud"),
            cloud_api_key="gsk_test_key_123456",
            cloud_base_url="https://api.groq.com/openai/v1",
            cloud_model="llama-3.3-70b-versatile",
        )
        brain = HybridLLMBrain(
            config=cfg,
            providers={"ollama": ollama_spy, "cloud": cloud_spy},
            cloud_only=True,
        )
        self.assertFalse(brain.prewarm())
        self.assertEqual(ollama_spy.prewarm_calls, 0)

        resp = brain.ask("Explain Python decorators simply.", voice_mode=False)
        self.assertEqual(resp.provider, "cloud")
        self.assertEqual(cloud_spy.generate_calls, 1)
        self.assertEqual(ollama_spy.generate_calls, 0)

        # Hard local_only privacy boundary must still refuse cloud escalation even in cloud_only mode
        priv_resp = brain.ask("Summarize this private note.", local_only=True, query_source="local_rag")
        self.assertEqual(priv_resp.provider, "ollama")
        self.assertEqual(cloud_spy.generate_calls, 1)

    def test_ollama_keep_alive_included_in_prewarm_and_generate(self) -> None:
        captured: list[dict] = []

        def fake_urlopen(req, timeout=5.0):
            body = json.loads(req.data.decode("utf-8"))
            captured.append(body)
            return _FakeHTTPResp({"message": {"role": "assistant", "content": "Ready."}})

        cfg = LLMConfig(ollama_model="llama3.2:3b", ollama_keep_alive="45m")
        llm = OllamaLLM(
            config=cfg,
            urlopen_fn=fake_urlopen,
            connect_probe_fn=lambda addr, timeout=0.5: _DummySock(),
        )
        self.assertTrue(llm.prewarm())
        resp = llm.generate([LLMMessage(role="user", content="hi")])
        self.assertEqual(resp.text, "Ready.")
        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0]["keep_alive"], "45m")
        self.assertEqual(captured[1]["keep_alive"], "45m")

        # Blank or whitespace keep_alive normalizes cleanly to "30m"
        llm_default = OllamaLLM(
            config=LLMConfig(ollama_model="llama3.2:3b", ollama_keep_alive="   "),
            urlopen_fn=fake_urlopen,
            connect_probe_fn=lambda addr, timeout=0.5: _DummySock(),
        )
        self.assertTrue(llm_default.prewarm())
        self.assertEqual(captured[2]["keep_alive"], "30m")

    def test_vram_cookbook_flags_spill_risk_and_recommends_q4(self) -> None:
        fit = evaluate_vram_fit("llama3.2:3b", vram_total_mb=6144, ram_total_gb=16.0, keep_alive="30m")
        self.assertEqual(fit["fit_status"], "fit")
        self.assertFalse(fit["spill_risk"])

        spill = evaluate_vram_fit("llama3.1:70b", vram_total_mb=6144, ram_total_gb=16.0, keep_alive="30m")
        self.assertEqual(spill["fit_status"], "spill_risk")
        self.assertTrue(spill["spill_risk"])
        self.assertTrue(any(m["name"] == "llama3.2:3b" for m in spill["recommended_models"]))

        fp16_est = estimate_model_vram_gb("qwen2.5:7b-fp16")
        q4_est = estimate_model_vram_gb("qwen2.5:7b")
        self.assertIsNotNone(fp16_est)
        self.assertIsNotNone(q4_est)
        self.assertGreater(fp16_est, q4_est)

    def test_doctor_and_setup_status_surface_cookbook_without_secrets(self) -> None:
        class _FakeSD:
            class default:
                device = (None, None)

            @staticmethod
            def query_devices():
                return []

        class _StaticSampler:
            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def emit_once(self) -> None:
                pass

        report = run_doctor_check(
            urlopen_fn=lambda req, timeout=1.5: _FakeHTTPResp(
                {"models": [{"name": "llama3.2:3b", "size": 2_000_000_000}]}
            ),
            connect_probe_fn=lambda addr, timeout=0.8: _DummySock(),
            sd_module=_FakeSD(),
        )
        self.assertIn("cookbook", report)
        self.assertIn("keep_alive", report["ollama"])
        text = format_doctor_report(report)
        for header in ("[Cookbook]", "[Policy]", "[RAG]", "[Mail]", "[Media]", "[Self-Dev]"):
            self.assertIn(header, text)

        bus = EventBus()
        events = []
        bus.subscribe(events.append)
        ctrl = _HudBridgeController(
            bus=bus,
            ws_port=0,
            on_ask=lambda _t: None,
            telemetry_sampler=_StaticSampler(),
            cloud_only=True,
        )
        try:
            with patch("core.main.run_doctor_check", return_value=report):
                ctrl.handle_command({"cmd": "get_setup_status"})
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not any(
                    e.type == EventType.SETUP_STATUS for e in events
                ):
                    time.sleep(0.02)
            setup_events = [e for e in events if e.type == EventType.SETUP_STATUS]
            self.assertEqual(len(setup_events), 1)
            payload = setup_events[0].payload
            self.assertTrue(payload["cloud_only"])
            self.assertIn("cookbook", payload)
            self.assertEqual(payload["ollama"]["configured_model"], report["ollama"]["configured_model"])
            serialized = json.dumps(payload)
            self.assertNotIn("gsk_", serialized)
            self.assertNotIn("nvapi-", serialized)
        finally:
            ctrl.stop()

    def test_tauri_scaffold_files_and_security_invariants(self) -> None:
        tauri_dir = Path(__file__).resolve().parents[1] / "ui" / "hud" / "src-tauri"
        required = [
            tauri_dir / "Cargo.toml",
            tauri_dir / "build.rs",
            tauri_dir / "tauri.conf.json",
            tauri_dir / "capabilities" / "default.json",
            tauri_dir / "src" / "main.rs",
            tauri_dir / "src" / "lib.rs",
            tauri_dir / "icons" / "icon.ico",
            tauri_dir / "icons" / "32x32.png",
        ]
        for path in required:
            self.assertTrue(path.is_file(), f"Missing Tauri scaffold file: {path}")

        conf = json.loads((tauri_dir / "tauri.conf.json").read_text(encoding="utf-8"))
        self.assertEqual(conf["version"], "0.8.0-alpha")
        self.assertEqual(conf["bundle"]["targets"], ["nsis", "zip"])
        win_labels = {w["label"] for w in conf["app"]["windows"]}
        self.assertEqual(win_labels, {"main", "activity-strip"})

        lib_rs = (tauri_dir / "src" / "lib.rs").read_text(encoding="utf-8")
        self.assertIn("get_ws_bootstrap", lib_rs)
        self.assertIn('!matches!(window.label(), "main" | "activity-strip")', lib_rs)
        self.assertIn('cmd.env("VICTOR_WS_TOKEN", &state.ws_token)', lib_rs)
        self.assertIn("set_ignore_cursor_events", lib_rs)
        self.assertIn("cursor_position()", lib_rs)
        self.assertNotIn("println!", lib_rs)
        self.assertNotIn("eprintln!", lib_rs)
        self.assertNotIn("std::fs::write", lib_rs)


if __name__ == "__main__":
    unittest.main()
