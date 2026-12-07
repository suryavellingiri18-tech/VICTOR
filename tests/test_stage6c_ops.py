"""Stage 6C unit tests for --doctor diagnostics and session-resume reflex."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from core.main import build_arg_parser, format_doctor_report, main, run_doctor_check
from core.memory import MemoryStore
from core.reflex import MockSystemActionBackend, ReflexDispatcher, SystemReflexHandler
from core.router import IntentRouter, RouteType


class _FakeHTTPResp:
    def __init__(self, payload: dict[str, object]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResp:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class _FakeSock:
    def close(self) -> None:
        pass


class _FakeSoundDevice:
    class default:  # noqa: N801
        device = (0, 1)

    @staticmethod
    def query_devices() -> list[dict[str, object]]:
        return [
            {"name": "Microphone Array (USB)", "max_input_channels": 2, "max_output_channels": 0},
            {"name": "Speakers (Realtek)", "max_input_channels": 0, "max_output_channels": 2},
        ]


class TestStage6COps(unittest.TestCase):
    def test_doctor_is_readonly_masks_secrets_and_inspects_all_subsystems(self) -> None:
        args = build_arg_parser().parse_args(["--doctor"])
        self.assertTrue(args.doctor)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            secret = "gsk_super_secret_should_never_print_999"
            env_path.write_text(
                f"VICTOR_CLOUD_API_KEY={secret}\nVICTOR_OLLAMA_MODEL=llama3.2:3b\n",
                encoding="utf-8",
            )

            db_path = root / "victor_memory.db"
            # Missing DB must NOT be created by read-only doctor
            missing_report = run_doctor_check(
                env_file=env_path,
                memory_db_path=db_path,
                models_dir=root / "kokoro",
                hud_dir=root / "hud",
                urlopen_fn=lambda *_a, **_kw: _FakeHTTPResp({"models": [{"name": "llama3.2:3b"}]}),
                connect_probe_fn=lambda *_a, **_kw: _FakeSock(),
                sd_module=_FakeSoundDevice(),
            )
            self.assertFalse(db_path.exists())
            self.assertEqual(missing_report["env"]["keys"]["VICTOR_CLOUD_API_KEY"], "SET")
            self.assertEqual(missing_report["env"]["keys"]["VICTOR_NIM_API_KEY"], "MISSING")
            self.assertTrue(missing_report["ollama"]["reachable"])
            self.assertTrue(missing_report["ollama"]["model_present"])
            self.assertTrue(missing_report["audio"]["available"])
            self.assertEqual(missing_report["audio"]["default_input"], "Microphone Array (USB)")
            self.assertEqual(missing_report["audio"]["default_output"], "Speakers (Realtek)")

            # Now create real DB + kokoro + hud assets and verify counts
            store = MemoryStore(db_path)
            store.save_fact("city", "Pollachi")
            store.log_turn("whats playing", "Paused on Spotify.")
            store.add_task("Finish Stage 6C")
            store.close()

            kokoro_dir = root / "kokoro"
            kokoro_dir.mkdir(parents=True, exist_ok=True)
            (kokoro_dir / "kokoro-v1.0.int8.onnx").write_bytes(b"int8")
            (kokoro_dir / "voices-v1.0.bin").write_bytes(b"voices")

            hud_dir = root / "hud"
            (hud_dir / "node_modules").mkdir(parents=True, exist_ok=True)
            (hud_dir / "dist").mkdir(parents=True, exist_ok=True)
            (hud_dir / "public" / "backgrounds").mkdir(parents=True, exist_ok=True)
            (hud_dir / "package.json").write_text("{}", encoding="utf-8")
            (hud_dir / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")
            (hud_dir / "public" / "victor-logo.svg").write_text("<svg/>", encoding="utf-8")
            (hud_dir / "public" / "backgrounds" / "victor-web-obsidian.png").write_bytes(b"png")
            (hud_dir / "public" / "backgrounds" / "victor-web-porcelain.png").write_bytes(b"png")

            full_report = run_doctor_check(
                env_file=env_path,
                memory_db_path=db_path,
                models_dir=kokoro_dir,
                hud_dir=hud_dir,
                urlopen_fn=lambda *_a, **_kw: _FakeHTTPResp({"models": [{"name": "llama3.2:3b"}]}),
                connect_probe_fn=lambda *_a, **_kw: _FakeSock(),
                sd_module=_FakeSoundDevice(),
            )
            self.assertTrue(full_report["kokoro"]["model_ready"])
            self.assertEqual(full_report["memory_db"]["facts"], 1)
            self.assertEqual(full_report["memory_db"]["turns"], 1)
            self.assertEqual(full_report["memory_db"]["tasks"], 1)
            self.assertTrue(full_report["hud"]["dist_built"])
            self.assertTrue(full_report["hud"]["obsidian_bg"])
            self.assertTrue(full_report["hud"]["porcelain_bg"])

            text_report = format_doctor_report(full_report)
            self.assertNotIn(secret, text_report)
            self.assertIn("VICTOR_CLOUD_API_KEY: SET", text_report)
            self.assertIn("facts=1, turns=1, tasks=1", text_report)

        buf = io.StringIO()
        with mock.patch("core.main.run_doctor_check", return_value=full_report):
            with mock.patch("sys.stdout", buf):
                rc = main(["--doctor"])
        self.assertEqual(rc, 0)
        self.assertIn("Doctor Report", buf.getvalue())

    def test_session_resume_reflex_reads_recent_turns_from_memory_store(self) -> None:
        router = IntentRouter()
        store = MemoryStore(":memory:")
        dispatcher = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
            memory_store=store,
        )
        try:
            for phrase in (
                "continue what we were doing",
                "where did we leave off?",
                "what were we working on",
                "resume last session",
            ):
                route = router.classify(phrase)
                self.assertEqual(route.route, RouteType.REFLEX)
                self.assertEqual(route.intent, "memory.resume")

            empty_res = dispatcher.dispatch(router.classify("where did we leave off"))
            self.assertTrue(empty_res.handled)
            self.assertIn("haven't saved", empty_res.response_text.lower())

            store.log_turn("design WebSocket retry backoff", "Use jittered exponential backoff up to 15s.")
            store.log_turn("wire Kokoro TTS fallback", "Added WindowsSapiTTS fallback inside create_tts_engine.")

            res = dispatcher.dispatch(router.classify("continue what we were doing"))
            self.assertTrue(res.handled)
            self.assertEqual(res.intent, "memory.resume")
            self.assertIn("design WebSocket retry backoff", res.response_text)
            self.assertIn("wire Kokoro TTS fallback", res.response_text)
            self.assertIn("WindowsSapiTTS", res.response_text)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
