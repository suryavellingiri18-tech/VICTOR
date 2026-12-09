"""Stage 7B-3 Tests: Deterministic Photo, Video & Vector Tools + .victor Policy Hardening."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from core import __phase__
from core.llm.contracts import LLMToolCall
from core.llm.live_lookup import needs_live_lookup
from core.llm.tools import ALLOWLISTED_TOOL_NAMES, AllowlistedToolExecutor
from core.main import format_doctor_report, run_doctor_check
from core.media import (
    adjust_image,
    convert_image,
    crop_image,
    extract_audio,
    inspect_image,
    inspect_video,
    reframe_video,
    remove_background_simple,
    resize_image,
    sanitize_svg_text,
    transcribe_video_to_srt,
    trim_video,
    vectorize_image_to_svg,
)
from core.policy import TIER_BLOCKED, TIER_CONFIRM, TIER_READ_ONLY, AuditLogger, PolicyEngine, PolicyProfile
from core.reflex.confirmation import PendingConfirmationStore
from core.reflex.math_eval import SafeMathEvaluator
from core.reflex.system_reflex import MockSystemActionBackend, SystemReflexHandler
from core.reflex.window_control import MockWindowBackend, WindowControlHandler


class Stage7B3MediaAndVectorTests(unittest.TestCase):
    def test_phase_metadata_updated_to_7b3(self) -> None:
        self.assertTrue(__phase__.startswith(("7", "8")))

    def test_dot_victor_credentials_hard_blocked_even_with_policy_config_override(self) -> None:
        home_dir = Path.home()
        cred_path = home_dir / ".victor" / "mail" / "token.json"
        override_cfg = json.dumps(
            {
                "allowed_dirs": [str(home_dir)],
                "read_only_tools": ["file_read", "image_edit"],
            }
        )
        with patch.dict(os.environ, {"VICTOR_POLICY_CONFIG": override_cfg}):
            engine = PolicyEngine(PolicyProfile.from_config())
            ok, _res, reason = engine.evaluate_path(str(cred_path))
            self.assertFalse(ok)
            self.assertIn("blocked", reason.lower())

            dec_read = engine.evaluate("file_read", {"path": str(cred_path)})
            self.assertEqual(dec_read.tier, TIER_BLOCKED)
            self.assertFalse(dec_read.allowed)

            # Relative / Windows trailing dot / ADS forms touching .victor also blocked
            ok_rel, _, _ = engine.evaluate_path(str(home_dir / ".victor."))
            self.assertFalse(ok_rel)

        # Media tool policy tiers
        default_engine = PolicyEngine(PolicyProfile(allowed_dirs=(home_dir / "Documents",)))
        sample_img = str(home_dir / "Documents" / "pic.png")
        sample_out = str(home_dir / "Documents" / "out.png")
        self.assertEqual(default_engine.evaluate("media_inspect", {"input_path": sample_img}).tier, TIER_READ_ONLY)
        for confirm_tool in ("image_edit", "image_vectorize", "video_edit", "video_transcribe"):
            dec = default_engine.evaluate(
                confirm_tool,
                {"input_path": sample_img, "output_path": sample_out},
            )
            self.assertEqual(dec.tier, TIER_CONFIRM)
            self.assertIn(confirm_tool, ALLOWLISTED_TOOL_NAMES)

        self.assertFalse(needs_live_lookup("resize my photo logo.png"))

    def test_photo_engine_and_allowlisted_executor_confirm_arg_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pics_dir = root / "Pictures"
            pics_dir.mkdir(parents=True, exist_ok=True)

            # Create RGBA test image with transparent corner + blue center square
            src = pics_dir / "sample.png"
            img = Image.new("RGBA", (80, 60), (255, 255, 255, 0))
            for y in range(15, 45):
                for x in range(20, 60):
                    img.putpixel((x, y), (30, 120, 220, 255))
            img.save(src, format="PNG")

            meta = inspect_image(src)
            self.assertTrue(meta["ok"])
            self.assertEqual((meta["width"], meta["height"]), (80, 60))

            resized_out = pics_dir / "resized.png"
            res_r = resize_image(src, resized_out, width=40)
            self.assertTrue(res_r["ok"])
            self.assertEqual((res_r["width"], res_r["height"]), (40, 30))

            cropped_out = pics_dir / "cropped.png"
            res_c = crop_image(src, cropped_out, left=10, top=10, right=50, bottom=50)
            self.assertTrue(res_c["ok"])
            self.assertEqual((res_c["width"], res_c["height"]), (40, 40))

            webp_out = pics_dir / "converted.webp"
            res_w = convert_image(src, webp_out, target_format="WEBP")
            self.assertTrue(res_w["ok"])
            self.assertEqual(res_w["format"], "WEBP")

            jpg_out = pics_dir / "converted.jpg"
            res_j = convert_image(src, jpg_out, target_format="JPEG")
            self.assertTrue(res_j["ok"])
            self.assertEqual(res_j["format"], "JPEG")

            adj_out = pics_dir / "adjusted.png"
            self.assertTrue(adjust_image(src, adj_out, brightness=1.1, grayscale=True)["ok"])

            nobg_out = pics_dir / "nobg.png"
            self.assertTrue(remove_background_simple(jpg_out, nobg_out, tolerance=20)["ok"])

            # Executor: media_inspect is read_only; image_edit requires confirm + binds args_digest
            store = PendingConfirmationStore()
            audit = AuditLogger(root / "audit.log")
            executor = AllowlistedToolExecutor(
                math_evaluator=SafeMathEvaluator(),
                system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
                window_handler=WindowControlHandler(backend=MockWindowBackend()),
                policy_engine=PolicyEngine(PolicyProfile(allowed_dirs=(pics_dir,), audit_log_path=root / "audit.log")),
                audit_logger=audit,
                confirmation_store=store,
            )

            insp = executor(LLMToolCall(id="mi1", name="media_inspect", arguments={"input_path": str(src)}))
            self.assertTrue(insp["ok"])
            self.assertEqual(insp["width"], 80)

            edit_out = pics_dir / "exec_resized.png"
            edit_args = {
                "operation": "resize",
                "input_path": str(src),
                "output_path": str(edit_out),
                "width": 32,
            }
            denied = executor(LLMToolCall(id="ie1", name="image_edit", arguments=edit_args))
            self.assertFalse(denied["ok"])
            self.assertTrue(denied["requires_confirmation"])
            self.assertFalse(edit_out.exists())

            # Mutated width after approval must NOT match args_digest
            pending = store.list_pending()[0]
            self.assertIsNotNone(store.approve_by_action_id(pending.action_id))
            tampered_args = dict(edit_args, width=999)
            rejected = executor(LLMToolCall(id="ie2", name="image_edit", arguments=tampered_args))
            self.assertFalse(rejected["ok"])
            self.assertTrue(rejected["requires_confirmation"])
            self.assertFalse(edit_out.exists())

            # Approve new pending for original args -> executes cleanly
            pending2 = store.list_pending()[0]
            store.approve_by_action_id(pending2.action_id)
            approved_res = executor(LLMToolCall(id="ie3", name="image_edit", arguments=edit_args))
            self.assertTrue(approved_res["ok"])
            self.assertEqual(approved_res["width"], 32)
            self.assertTrue(edit_out.is_file())

    def test_vector_svg_sanitizer_and_vectorize_end_to_end(self) -> None:
        malicious_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" onload="alert(1)" viewBox="0 0 100 100">'
            "<script>fetch('https://evil.test')</script>"
            "<foreignObject><body>bad</body></foreignObject>"
            '<image href="https://evil.test/track.png" width="10" height="10" />'
            '<use xlink:href="http://evil.test/sprite.svg#x" />'
            '<a href="javascript:alert(2)"><rect x="0" y="0" width="20" height="20" onclick="hack()" fill="#123456" /></a>'
            "</svg>"
        )
        clean_svg = sanitize_svg_text(malicious_svg)
        low = clean_svg.lower()
        self.assertNotIn("<script", low)
        self.assertNotIn("foreignobject", low)
        self.assertNotIn("onload", low)
        self.assertNotIn("onclick", low)
        self.assertNotIn("javascript:", low)
        self.assertNotIn("https://evil.test", low)
        self.assertNotIn("http://evil.test", low)
        self.assertIn("<rect", low)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pics_dir = root / "Pictures"
            pics_dir.mkdir(parents=True, exist_ok=True)
            logo_png = pics_dir / "logo.png"
            out_svg = pics_dir / "logo.svg"

            im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
            for y in range(6, 26):
                for x in range(6, 26):
                    im.putpixel((x, y), (20, 90, 200, 255))
            im.save(logo_png, format="PNG")

            res = vectorize_image_to_svg(logo_png, out_svg, color_mode="color")
            self.assertTrue(res["ok"])
            self.assertTrue(out_svg.is_file())
            svg_text = out_svg.read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text.lower())
            self.assertIn("<rect", svg_text.lower())
            self.assertNotIn("<script", svg_text.lower())

    def test_video_shell_false_and_graceful_missing_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vids = root / "Videos"
            vids.mkdir(parents=True, exist_ok=True)
            src = vids / "clip.mp4"
            src.write_bytes(b"mock-mp4-header")

            # 1. Missing ffprobe / ffmpeg degrades cleanly without crashing
            with patch("shutil.which", return_value=None):
                missing_insp = inspect_video(src)
                self.assertFalse(missing_insp["ok"])
                self.assertFalse(missing_insp["available"])
                missing_trim = trim_video(src, vids / "out.mp4", start_s=0.0, end_s=2.0)
                self.assertFalse(missing_trim["ok"])
                self.assertFalse(missing_trim["available"])

            # 2. Invalid start_s / end_s raises ValueError before touching subprocess
            with self.assertRaises(ValueError):
                trim_video(src, vids / "bad.mp4", start_s=5.0, end_s=2.0, ffmpeg_path="ffmpeg")

            # 3. Mocked ffprobe / ffmpeg + WhisperModel verify shell=False list invocations & atomic outputs
            recorded_calls: list[tuple[list[str], bool]] = []

            class _Proc:
                def __init__(self, rc: int = 0, stdout: str = "") -> None:
                    self.returncode = rc
                    self.stdout = stdout
                    self.stderr = ""

            def fake_run(cmd, *, shell=True, capture_output=True, text=True, check=False, timeout=None):
                recorded_calls.append((list(cmd), bool(shell)))
                exe = Path(cmd[0]).name.lower()
                if "ffprobe" in exe:
                    return _Proc(
                        0,
                        json.dumps(
                            {
                                "streams": [{"codec_type": "video", "width": 1920, "height": 1080, "codec_name": "h264"}],
                                "format": {"duration": "12.5"},
                            }
                        ),
                    )
                # Touch the output path passed as final arg so atomic os.replace completes
                Path(cmd[-1]).write_bytes(b"mock-media-output")
                return _Proc(0, "")

            insp = inspect_video(src, ffprobe_path="C:/tools/ffprobe.exe", run_fn=fake_run)
            self.assertTrue(insp["ok"])
            self.assertEqual((insp["width"], insp["height"]), (1920, 1080))
            self.assertEqual(insp["codec"], "h264")

            trim_out = vids / "trimmed.mp4"
            res_trim = trim_video(src, trim_out, start_s=1.0, end_s=4.5, ffmpeg_path="C:/tools/ffmpeg.exe", run_fn=fake_run)
            self.assertTrue(res_trim["ok"])
            self.assertTrue(trim_out.is_file())

            wav_out = vids / "audio.wav"
            self.assertTrue(extract_audio(src, wav_out, ffmpeg_path="C:/tools/ffmpeg.exe", run_fn=fake_run)["ok"])
            self.assertTrue(wav_out.is_file())

            reframe_out = vids / "portrait.mp4"
            self.assertTrue(reframe_video(src, reframe_out, width=1080, height=1920, ffmpeg_path="C:/tools/ffmpeg.exe", run_fn=fake_run)["ok"])
            self.assertTrue(reframe_out.is_file())

            class _Seg:
                def __init__(self, start, end, text):
                    self.start = start
                    self.end = end
                    self.text = text

            class _FakeWhisper:
                def __init__(self, model_size, *, device="cpu", compute_type="int8"):
                    assert device == "cpu"
                    assert compute_type == "int8"

                def transcribe(self, path, beam_size=1):
                    return [_Seg(0.5, 2.25, "Hello from local transcription.")], {}

            srt_out = vids / "captions.srt"
            res_tx = transcribe_video_to_srt(
                src,
                srt_out,
                ffmpeg_path="C:/tools/ffmpeg.exe",
                run_fn=fake_run,
                whisper_model_cls=_FakeWhisper,
            )
            self.assertTrue(res_tx["ok"])
            self.assertTrue(srt_out.is_file())
            self.assertIn("00:00:00,500 --> 00:00:02,250", srt_out.read_text(encoding="utf-8"))

            self.assertTrue(len(recorded_calls) >= 5)
            for cmd_list, used_shell in recorded_calls:
                self.assertIsInstance(cmd_list, list)
                self.assertFalse(used_shell)

    def test_doctor_report_includes_media_status(self) -> None:
        class _FakeSD:
            @staticmethod
            def query_devices():
                return []

        report = run_doctor_check(
            env_file=".nonexistent-env-for-test",
            memory_db_path=":memory:",
            models_dir="__nonexistent_models__",
            hud_dir="__nonexistent_hud__",
            connect_probe_fn=lambda addr, timeout=0.8: (_ for _ in ()).throw(OSError("offline")),
            sd_module=_FakeSD(),
        )
        self.assertIn("media", report)
        self.assertTrue(report["media"]["pillow"])
        rendered = format_doctor_report(report)
        self.assertIn("[Policy]", rendered)
        self.assertIn("[RAG]", rendered)
        self.assertIn("[Mail]", rendered)
        self.assertIn("[Media]", rendered)


if __name__ == "__main__":
    unittest.main()
