"""Stage 7C Tests: Branch-Isolated Self-Dev Skill & Self-Modification Guardrails."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from core import __phase__
from core.llm.contracts import LLMToolCall
from core.llm.tools import ALLOWLISTED_TOOL_NAMES, AllowlistedToolExecutor
from core.main import format_doctor_report, run_doctor_check
from core.policy import TIER_BLOCKED, TIER_CONFIRM, TIER_READ_ONLY, AuditLogger, PolicyEngine, PolicyProfile
from core.reflex.confirmation import PendingConfirmationStore
from core.reflex.math_eval import SafeMathEvaluator
from core.reflex.system_reflex import MockSystemActionBackend, SystemReflexHandler
from core.reflex.window_control import MockWindowBackend, WindowControlHandler
from core.self_dev import IMMUTABLE_SELF_DEV_PROTECTED, SelfDevWorkspace


def _init_temp_git_repo(repo_root: Path) -> None:
    """Create a clean temporary git repository initialized on 'main'."""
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
    (repo_root / "core" / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo_root / "tests").mkdir(parents=True, exist_ok=True)
    (repo_root / "tests" / "test_helper.py").write_text(
        "import unittest\nfrom core.helper import VALUE\n\n"
        "class T(unittest.TestCase):\n"
        "    def test_val(self):\n"
        "        self.assertGreaterEqual(VALUE, 1)\n",
        encoding="utf-8",
    )

    _git("init")
    _git("checkout", "-B", "main")
    _git("config", "user.name", "VictorTest")
    _git("config", "user.email", "victor-test@local.invalid")
    _git("add", ".")
    _git("commit", "-m", "init")


class Stage7CSelfDevTests(unittest.TestCase):
    def test_phase_metadata_and_policy_floor(self) -> None:
        self.assertTrue(__phase__.startswith(("7C", "8")))
        for tname in ("self_dev_status", "self_dev_prepare_branch", "self_dev_apply_patch", "self_dev_run_tests"):
            self.assertIn(tname, ALLOWLISTED_TOOL_NAMES)

        # Even if VICTOR_POLICY_CONFIG tries moving mutators to read_only, confirm floor holds
        override_cfg = json.dumps(
            {
                "read_only_tools": [
                    "self_dev_prepare_branch",
                    "self_dev_apply_patch",
                    "self_dev_run_tests",
                    "self_dev_status",
                ],
            }
        )
        with patch.dict(os.environ, {"VICTOR_POLICY_CONFIG": override_cfg}):
            engine = PolicyEngine(PolicyProfile.from_config())
            self.assertEqual(engine.evaluate("self_dev_status", {}).tier, TIER_READ_ONLY)
            self.assertEqual(engine.evaluate("self_dev_run_tests", {"test_module": "tests.test_math_eval"}).tier, TIER_CONFIRM)
            self.assertEqual(engine.evaluate("self_dev_prepare_branch", {"slug": "clean-fix"}).tier, TIER_CONFIRM)
            self.assertEqual(
                engine.evaluate("self_dev_apply_patch", {"rel_path": "core/new_helper.py", "content": "x = 1\n"}).tier,
                TIER_CONFIRM,
            )
            self.assertEqual(
                engine.evaluate("self_dev_run_tests", {"test_module": "os; rm -rf"}).tier,
                TIER_BLOCKED,
            )

    def test_self_dev_rejects_main_and_detached_and_enforces_guardrails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "temp_repo"
            repo.mkdir(parents=True, exist_ok=True)
            _init_temp_git_repo(repo)

            ws = SelfDevWorkspace(repo_root=repo, python_executable=sys.executable)
            audit = AuditLogger(root / "audit.log")
            store = PendingConfirmationStore()
            profile = PolicyProfile(repo_root=repo, audit_log_path=root / "audit.log")
            executor = AllowlistedToolExecutor(
                math_evaluator=SafeMathEvaluator(),
                system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
                window_handler=WindowControlHandler(backend=MockWindowBackend()),
                policy_engine=PolicyEngine(profile),
                audit_logger=audit,
                confirmation_store=store,
                self_dev_workspace=ws,
            )

            # 1. Status starts on main, non-isolated
            st = executor(LLMToolCall(id="sd0", name="self_dev_status", arguments={}))
            self.assertTrue(st["ok"])
            self.assertEqual(st["branch"], "main")
            self.assertFalse(st["on_self_dev_branch"])

            # 2. Approved patch MUST fail on 'main' branch
            patch_args = {"rel_path": "core/helper.py", "content": "VALUE = 42\n"}
            first_try = executor(LLMToolCall(id="sd1", name="self_dev_apply_patch", arguments=patch_args))
            self.assertFalse(first_try["ok"])
            self.assertTrue(first_try["requires_confirmation"])
            store.approve_by_action_id(store.list_pending()[0].action_id)
            blocked_main = executor(LLMToolCall(id="sd2", name="self_dev_apply_patch", arguments=patch_args))
            self.assertFalse(blocked_main["ok"])
            self.assertTrue(blocked_main["policy_blocked"])
            self.assertIn("self-dev/", blocked_main["error"])
            self.assertEqual((repo / "core" / "helper.py").read_text(encoding="utf-8"), "VALUE = 1\n")

            # 3. Detached HEAD also blocks apply_patch
            subprocess.run(["git", "checkout", "--detach", "HEAD"], cwd=str(repo), shell=False, capture_output=True, check=True)
            res_detached = ws.apply_patch("core/helper.py", "VALUE = 99\n")
            self.assertFalse(res_detached["ok"])
            self.assertTrue(res_detached["policy_blocked"])
            subprocess.run(["git", "checkout", "main"], cwd=str(repo), shell=False, capture_output=True, check=True)

            # 4. Prepare isolated branch via confirmation workflow -> self-dev/sample-fix
            br_ask = executor(LLMToolCall(id="br1", name="self_dev_prepare_branch", arguments={"slug": "sample-fix"}))
            self.assertFalse(br_ask["ok"])
            self.assertTrue(br_ask["requires_confirmation"])
            store.approve_by_action_id(store.list_pending()[0].action_id)
            br_done = executor(LLMToolCall(id="br2", name="self_dev_prepare_branch", arguments={"slug": "sample-fix"}))
            self.assertTrue(br_done["ok"])
            self.assertEqual(br_done["branch"], "self-dev/sample-fix")

            # 5. args_digest binds exact patch content: altered content rejects prior approval
            p_ask = executor(LLMToolCall(id="p1", name="self_dev_apply_patch", arguments=patch_args))
            self.assertFalse(p_ask["ok"])
            self.assertTrue(p_ask["requires_confirmation"])
            store.approve_by_action_id(store.list_pending()[0].action_id)
            tampered_args = {"rel_path": "core/helper.py", "content": "VALUE = 999  # sk-secret1234567890abcdef\n"}
            tampered_res = executor(LLMToolCall(id="p2", name="self_dev_apply_patch", arguments=tampered_args))
            self.assertFalse(tampered_res["ok"])
            self.assertTrue(tampered_res["requires_confirmation"])
            # Clear pending tampered prompt cleanly and approve exact original patch
            store.clear()
            # Issue + approve clean patch
            executor(LLMToolCall(id="p3", name="self_dev_apply_patch", arguments=patch_args))
            store.approve_by_action_id(store.list_pending()[0].action_id)
            p_done = executor(LLMToolCall(id="p4", name="self_dev_apply_patch", arguments=patch_args))
            self.assertTrue(p_done["ok"])
            self.assertEqual(p_done["branch"], "self-dev/sample-fix")
            self.assertIn("+VALUE = 42", p_done["diff_preview"])
            self.assertEqual((repo / "core" / "helper.py").read_text(encoding="utf-8"), "VALUE = 42\n")

            # 6. Run unit tests cleanly inside isolated temp repo (confirm-gated)
            t_req = executor(LLMToolCall(id="rt0", name="self_dev_run_tests", arguments={"test_module": "tests.test_helper"}))
            self.assertFalse(t_req["ok"])
            self.assertTrue(t_req["requires_confirmation"])
            store.approve_by_action_id(store.list_pending()[0].action_id)
            t_res = executor(LLMToolCall(id="rt1", name="self_dev_run_tests", arguments={"test_module": "tests.test_helper"}))
            self.assertTrue(t_res["ok"])
            self.assertTrue(t_res["passed"])

            # 7. Immutable guardrails block protected directories and security files (even on self-dev/* branch)
            protected_targets = [
                ".env",
                ".env.local",
                ".victor/mail/token.json",
                ".git/config",
                "core/policy/policy.py",
                "core/self_dev/workspace.py",
                "core/reflex/confirmation.py",
                "core/events/ws_bridge.py",
                "core/llm/tools.py",
                "core/llm/brain.py",
                "logs/audit.log",
                "data/victor_memory.db",
                "tests/test_helper.py",
                "core/policy./policy.py",
                "..\\outside.py",
            ]
            for bad_rel in protected_targets:
                blocked = executor(
                    LLMToolCall(
                        id="blk",
                        name="self_dev_apply_patch",
                        arguments={"rel_path": bad_rel, "content": "# blocked\n"},
                    )
                )
                self.assertFalse(blocked["ok"], f"Protected target was not blocked: {bad_rel}")
                self.assertTrue(blocked.get("policy_blocked"), f"Expected policy_blocked for {bad_rel}")

            # 8. Verify IMMUTABLE_SELF_DEV_PROTECTED advertises the core guardrails cleanly
            for expected_guard in ("core/self_dev/", "core/llm/tools.py", "core/llm/brain.py", "core/policy/"):
                self.assertIn(expected_guard, IMMUTABLE_SELF_DEV_PROTECTED)

            # 9. Verify AuditLogger recorded pre-exec + post-exec entries with content_bytes/content_sha256 and zero raw content
            entries = audit.read_recent(50)
            patch_entries = [
                e
                for e in entries
                if e["tool_name"] == "self_dev_apply_patch"
                and e["decision"] == "confirmed"
                and e["success"] is True
            ]
            self.assertEqual(len(patch_entries), 3)
            completed_entries = [
                e
                for e in patch_entries
                if not str(e.get("reason", "")).startswith("Confirmed execution intent:")
            ]
            self.assertEqual(len(completed_entries), 1)
            summary_args = completed_entries[0]["args_summary"]
            expected_sha = hashlib.sha256(b"VALUE = 42\n").hexdigest()
            self.assertEqual(summary_args.get("content_bytes"), len(b"VALUE = 42\n"))
            self.assertEqual(summary_args.get("content_sha256"), expected_sha)
            self.assertNotIn("content", summary_args)
            self.assertNotIn("sk-secret1234567890abcdef", (root / "audit.log").read_text(encoding="utf-8"))

    def test_doctor_report_includes_self_dev_status(self) -> None:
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
        self.assertIn("self_dev", report)
        self.assertIn("branch", report["self_dev"])
        rendered = format_doctor_report(report)
        for header in ("[Policy]", "[RAG]", "[Mail]", "[Media]", "[Self-Dev]"):
            self.assertIn(header, rendered)


if __name__ == "__main__":
    unittest.main()
