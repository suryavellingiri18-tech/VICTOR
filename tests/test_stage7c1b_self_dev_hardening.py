"""Stage 7C.1b Tests (Claude Gate 2 — Self-Dev Isolation & Confirm Hardening)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from core.llm.contracts import LLMToolCall
from core.llm.tools import AllowlistedToolExecutor
from core.policy import TIER_BLOCKED, TIER_CONFIRM, AuditLogger, PolicyEngine, PolicyProfile
from core.reflex.confirmation import PendingConfirmationStore
from core.reflex.math_eval import SafeMathEvaluator
from core.reflex.system_reflex import MockSystemActionBackend, SystemReflexHandler
from core.reflex.window_control import MockWindowBackend, WindowControlHandler
from core.self_dev import IMMUTABLE_SELF_DEV_PROTECTED, SelfDevWorkspace


def _init_temp_git_repo(repo_root: Path) -> None:
    def _git(*args: str) -> None:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            shell=False,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr or proc.stdout}")

    (repo_root / "core").mkdir(parents=True, exist_ok=True)
    (repo_root / "core" / "__init__.py").write_text("", encoding="utf-8")
    (repo_root / "core" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (repo_root / "tests").mkdir(parents=True, exist_ok=True)
    (repo_root / "tests" / "test_env_check.py").write_text(
        "import os, sys, unittest\n\n"
        "class EnvIsolationTest(unittest.TestCase):\n"
        "    def test_no_secret_env_leaks(self):\n"
        "        self.assertIsNone(os.environ.get('VICTOR_CLOUD_API_KEY'))\n"
        "        self.assertIsNone(os.environ.get('VICTOR_SECRET_TOKEN'))\n"
        "        # Safe-path -P: repo root was NOT auto-injected from '' cwd\n"
        "        self.assertNotIn('', sys.path)\n",
        encoding="utf-8",
    )

    _git("init")
    _git("checkout", "-B", "main")
    _git("config", "user.name", "VictorGate2")
    _git("config", "user.email", "gate2@local.invalid")
    _git("add", ".")
    _git("commit", "-m", "init")
    _git("checkout", "-b", "self-dev/gate2")


class Stage7C1bSelfDevHardeningTests(unittest.TestCase):
    def test_blocks_root_py_script_extensions_conin_and_expanded_protected_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir(parents=True, exist_ok=True)
            _init_temp_git_repo(repo)

            ws = SelfDevWorkspace(repo_root=repo, python_executable=sys.executable)
            engine = PolicyEngine(PolicyProfile(repo_root=repo, audit_log_path=root / "audit.log"))
            executor = AllowlistedToolExecutor(
                math_evaluator=SafeMathEvaluator(),
                system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
                window_handler=WindowControlHandler(backend=MockWindowBackend()),
                policy_engine=engine,
                audit_logger=AuditLogger(root / "audit.log"),
                confirmation_store=PendingConfirmationStore(),
                self_dev_workspace=ws,
            )

            blocked_candidates = [
                # Root-level .py shadowing attacks
                "json.py",
                "unittest.py",
                "sitecustomize.py",
                "usercustomize.py",
                # Script / binary extensions (including trailing dots/spaces)
                "git.cmd",
                "git.cmd ",
                "tools/evil.bat",
                "scripts/run.ps1",
                "bin/payload.exe",
                "evil.vbs",
                "dropper.com",
                # Win32 CONIN$ / CONOUT$
                "CONIN$",
                "sub/CONOUT$.txt",
                # Expanded IMMUTABLE_SELF_DEV_PROTECTED paths
                "core/mail/client.py",
                "core/mail/store.py",
                "core/rag/indexer.py",
                "core/rag/retriever.py",
                "core/media/_io.py",
                "core/llm/live_lookup.py",
                "core/llm/providers.py",
                "core/main.py",
                "core/reflex/system_reflex.py",
                "core/policy/policy.py",
                "core/self_dev/workspace.py",
                "core/reflex/confirmation.py",
                "core/events/ws_bridge.py",
                "core/llm/tools.py",
                "core/llm/brain.py",
                "logs/audit.log",
                "data/victor_mail.db",
                "tests/test_env_check.py",
                ".env.secret",
                ".victor/mail/token.json",
                ".git/hooks/pre-commit",
            ]
            for rel_p in blocked_candidates:
                res = executor(
                    LLMToolCall(
                        id="b",
                        name="self_dev_apply_patch",
                        arguments={"rel_path": rel_p, "content": "# blocked\n"},
                    )
                )
                self.assertFalse(res["ok"], f"Failed to block {rel_p}")
                self.assertTrue(res.get("policy_blocked"), f"Expected policy_blocked on {rel_p}")
                self.assertFalse((repo / rel_p.strip()).exists() if rel_p in {"json.py", "git.cmd"} else False)

            # PolicyEngine path gate also blocks CONIN$ / CONOUT$
            for dev_name in ("CONIN$", "CONOUT$", "C:\\Users\\test\\Documents\\CONIN$.txt"):
                ok_dev, _r, _e = engine.evaluate_path(dev_name)
                self.assertFalse(ok_dev)

            for exp in (
                "core/mail/",
                "core/media/_io.py",
                "core/llm/live_lookup.py",
                "core/llm/providers.py",
                "core/main.py",
                "core/reflex/system_reflex.py",
                "core/rag/",
            ):
                self.assertIn(exp, IMMUTABLE_SELF_DEV_PROTECTED)

    def test_self_dev_run_tests_confirm_tier_scrubbed_env_and_safe_git_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir(parents=True, exist_ok=True)
            _init_temp_git_repo(repo)

            # Place rogue git.cmd inside repo_root and cwd -> MUST NOT be resolved by _resolve_safe_git()
            (repo / "git.cmd").write_text("@echo HIJACK\r\n", encoding="utf-8")
            rogue_cwd = root / "cwd_dir"
            rogue_cwd.mkdir(parents=True, exist_ok=True)
            (rogue_cwd / "git.exe").write_bytes(b"MZ")
            (rogue_cwd / "git.cmd").write_text("@echo HIJACK\r\n", encoding="utf-8")

            ws = SelfDevWorkspace(repo_root=repo, python_executable=sys.executable)
            prev_cwd = Path.cwd()
            try:
                os.chdir(rogue_cwd)
                with patch.dict(
                    os.environ,
                    {"PATH": f".{os.pathsep}{rogue_cwd}{os.pathsep}{repo}{os.pathsep}{os.environ.get('PATH', '')}"},
                ):
                    resolved_git = ws._resolve_safe_git()
                    self.assertIsNotNone(resolved_git)
                    assert resolved_git is not None
                    resolved_parent = Path(resolved_git).resolve()
                    self.assertNotEqual(resolved_parent.parent, rogue_cwd.resolve())
                    self.assertNotEqual(resolved_parent.parent, repo.resolve())
            finally:
                os.chdir(prev_cwd)

            # Verify scrubbed env omits VICTOR_CLOUD_API_KEY and VICTOR_SECRET_TOKEN while running real unittest
            with patch.dict(
                os.environ,
                {
                    "VICTOR_CLOUD_API_KEY": "gsk_must_not_inherit_secret",
                    "VICTOR_SECRET_TOKEN": "token_must_not_inherit",
                },
            ):
                store = PendingConfirmationStore()
                executor = AllowlistedToolExecutor(
                    math_evaluator=SafeMathEvaluator(),
                    system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
                    window_handler=WindowControlHandler(backend=MockWindowBackend()),
                    policy_engine=PolicyEngine(PolicyProfile(repo_root=repo, audit_log_path=root / "audit.log")),
                    audit_logger=AuditLogger(root / "audit.log"),
                    confirmation_store=store,
                    self_dev_workspace=ws,
                )
                req = executor(
                    LLMToolCall(
                        id="rt_req",
                        name="self_dev_run_tests",
                        arguments={"test_module": "tests.test_env_check"},
                    )
                )
                self.assertFalse(req["ok"])
                self.assertTrue(req["requires_confirmation"])
                store.approve_by_action_id(store.list_pending()[0].action_id)

                # Tampered test_module MUST reject prior approval
                tampered = executor(
                    LLMToolCall(
                        id="rt_tamp",
                        name="self_dev_run_tests",
                        arguments={"test_module": ""},
                    )
                )
                self.assertFalse(tampered["ok"])
                self.assertTrue(tampered["requires_confirmation"])
                store.clear()

                # Fresh exact approval runs test subprocess cleanly with scrubbed env
                executor(
                    LLMToolCall(
                        id="rt_req2",
                        name="self_dev_run_tests",
                        arguments={"test_module": "tests.test_env_check"},
                    )
                )
                store.approve_by_action_id(store.list_pending()[0].action_id)
                ran = executor(
                    LLMToolCall(
                        id="rt_run",
                        name="self_dev_run_tests",
                        arguments={"test_module": "tests.test_env_check"},
                    )
                )
                self.assertTrue(ran["ok"], ran.get("tail") or ran.get("error"))
                self.assertTrue(ran["passed"])
                self.assertEqual(ran["tests_run"], 1)

    def test_toctou_abort_and_canonical_args_digest_across_self_dev_and_media_mutators(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            docs = root / "Documents"
            repo.mkdir(parents=True, exist_ok=True)
            docs.mkdir(parents=True, exist_ok=True)
            _init_temp_git_repo(repo)

            # Create test PNG and dummy MP4 for media confirm + args_digest checks
            png_in = docs / "sample.png"
            Image.new("RGBA", (32, 32), (10, 80, 200, 255)).save(png_in, format="PNG")
            mp4_in = docs / "clip.mp4"
            mp4_in.write_bytes(b"ftypmp42")

            ws = SelfDevWorkspace(repo_root=repo, python_executable=sys.executable)
            store = PendingConfirmationStore()
            executor = AllowlistedToolExecutor(
                math_evaluator=SafeMathEvaluator(),
                system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
                window_handler=WindowControlHandler(backend=MockWindowBackend()),
                policy_engine=PolicyEngine(
                    PolicyProfile(allowed_dirs=(docs,), repo_root=repo, audit_log_path=root / "audit.log")
                ),
                audit_logger=AuditLogger(root / "audit.log"),
                confirmation_store=store,
                self_dev_workspace=ws,
            )

            # 1. Verify TOCTOU re-check before os.replace aborts if branch flips off self-dev/* mid-call
            orig_get_status = ws.get_status
            calls = {"n": 0}

            def flip_after_first():
                calls["n"] += 1
                if calls["n"] >= 2:
                    return {"ok": True, "branch": "main", "on_self_dev_branch": False}
                return orig_get_status()

            with patch.object(ws, "get_status", side_effect=flip_after_first):
                toctou_res = ws.apply_patch("core/mod.py", "X = 999\n")
            self.assertFalse(toctou_res["ok"])
            self.assertTrue(toctou_res["policy_blocked"])
            self.assertEqual((repo / "core" / "mod.py").read_text(encoding="utf-8"), "X = 1\n")

            # 2. Verify args_digest tamper rejection on self_dev + media mutators
            cases = [
                (
                    "self_dev_apply_patch",
                    {"rel_path": "core/mod.py", "content": "X = 2\n"},
                    {"rel_path": "core/mod.py", "content": "X = 999\n"},
                ),
                (
                    "self_dev_run_tests",
                    {"test_module": "tests.test_env_check"},
                    {"test_module": "tests.other_mod"},
                ),
                (
                    "image_edit",
                    {"operation": "resize", "input_path": str(png_in), "output_path": str(docs / "out.png"), "width": 16},
                    {"operation": "resize", "input_path": str(png_in), "output_path": str(docs / "out.png"), "width": 64},
                ),
                (
                    "image_vectorize",
                    {"input_path": str(png_in), "output_path": str(docs / "out.svg"), "color_mode": "color"},
                    {"input_path": str(png_in), "output_path": str(docs / "out.svg"), "color_mode": "bw"},
                ),
                (
                    "video_edit",
                    {"operation": "trim", "input_path": str(mp4_in), "output_path": str(docs / "cut.mp4"), "start_s": 0.0, "end_s": 2.0},
                    {"operation": "trim", "input_path": str(mp4_in), "output_path": str(docs / "cut.mp4"), "start_s": 0.0, "end_s": 9.0},
                ),
                (
                    "video_transcribe",
                    {"input_path": str(mp4_in), "output_path": str(docs / "cap.srt"), "model_size": "tiny"},
                    {"input_path": str(mp4_in), "output_path": str(docs / "cap.srt"), "model_size": "base"},
                ),
            ]
            for tool_name, approved_args, tampered_args in cases:
                store.clear()
                issue_res = executor(LLMToolCall(id="iss", name=tool_name, arguments=approved_args))
                self.assertFalse(issue_res["ok"], tool_name)
                self.assertTrue(issue_res["requires_confirmation"], tool_name)
                pending = store.list_pending()[0]
                self.assertTrue(pending.args_digest, f"Missing args_digest on {tool_name}")
                self.assertIsNotNone(store.approve_by_action_id(pending.action_id))

                rejected = executor(LLMToolCall(id="tamp", name=tool_name, arguments=tampered_args))
                self.assertFalse(rejected["ok"], f"Tampered args accepted for {tool_name}")
                self.assertTrue(rejected["requires_confirmation"], f"Tampered call did not re-prompt for {tool_name}")


if __name__ == "__main__":
    unittest.main()
