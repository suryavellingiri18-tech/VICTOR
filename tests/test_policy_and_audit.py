"""Stage 7A Tests: Declarative Policy Profile, Fail-Closed Confirmation Binding & JSONL Audit Log."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.events import EventBus, EventType
from core.llm.contracts import LLMToolCall
from core.llm.tools import AllowlistedToolExecutor
from core.main import _HudBridgeController, run_doctor_check
from core.memory.store import MemoryStore
from core.policy import (
    DEFAULT_AUDIT_LOG_PATH,
    TIER_BLOCKED,
    TIER_CONFIRM,
    TIER_READ_ONLY,
    AuditLogger,
    PolicyEngine,
    PolicyProfile,
    sanitize_args_summary,
    scrub_secret_text,
)
from core.reflex.confirmation import (
    PendingConfirmationCapacityError,
    PendingConfirmationStore,
)
from core.reflex.dispatcher import ReflexDispatcher
from core.reflex.math_eval import SafeMathEvaluator
from core.reflex.system_reflex import MockSystemActionBackend, SystemReflexHandler
from core.reflex.window_control import MockWindowBackend, WindowControlHandler
from core.router.classifier import IntentRouter


class _DummySampler:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class _DummyVision:
    def set_enabled(self, _val: bool) -> None:
        pass

    def stop(self) -> None:
        pass

    def get_state_payload(self) -> dict[str, object]:
        return {"active": False, "camera_ok": False, "fps": 0.0, "show_feed": True, "error": None}


def _make_executor(
    tmpdir: Path,
    *,
    confirmation_store: PendingConfirmationStore | None = None,
    allowed_dirs: tuple[Path, ...] | None = None,
    confirm_events: list[dict[str, object]] | None = None,
) -> tuple[AllowlistedToolExecutor, MockSystemActionBackend, AuditLogger, Path]:
    user_docs = tmpdir / "user_home" / "Documents"
    user_docs.mkdir(parents=True, exist_ok=True)
    profile = PolicyProfile(
        allowed_dirs=allowed_dirs or (user_docs,),
        repo_root=Path(__file__).resolve().parents[1],
        audit_log_path=tmpdir / "audit.log",
    )
    engine = PolicyEngine(profile)
    audit = AuditLogger(tmpdir / "audit.log")
    sys_backend = MockSystemActionBackend()
    sys_handler = SystemReflexHandler(action_backend=sys_backend)
    win_handler = WindowControlHandler(backend=MockWindowBackend())
    executor = AllowlistedToolExecutor(
        math_evaluator=SafeMathEvaluator(),
        system_handler=sys_handler,
        window_handler=win_handler,
        policy_engine=engine,
        audit_logger=audit,
        confirmation_store=confirmation_store,
        on_confirm_required=(confirm_events.append if confirm_events is not None else None),
    )
    return executor, sys_backend, audit, user_docs


class Stage7APolicyAndAuditTests(unittest.TestCase):
    def test_read_only_tools_execute_and_emit_allow_audit_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            executor, _backend, audit, user_docs = _make_executor(Path(tmp))
            sample = user_docs / "note.txt"
            sample.write_text("hello policy", encoding="utf-8")

            res_time = executor(LLMToolCall(id="r1", name="get_time", arguments={}))
            res_read = executor(LLMToolCall(id="r2", name="file_read", arguments={"path": str(sample)}))

            self.assertTrue(res_time["ok"])
            self.assertTrue(res_read["ok"])
            self.assertEqual(res_read["content"], "hello policy")

            entries = audit.read_recent(limit=10)
            self.assertEqual(len(entries), 2)
            for entry in entries:
                self.assertEqual(entry["tier"], TIER_READ_ONLY)
                self.assertEqual(entry["decision"], "allow")
                self.assertTrue(entry["success"])
                self.assertIn("latency_ms", entry)

    def test_confirm_tier_requires_store_and_executes_once_after_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            now = [500.0]
            store = PendingConfirmationStore(ttl_s=30.0, clock_fn=lambda: now[0])
            confirm_events: list[dict[str, object]] = []
            executor, sys_backend, audit, _docs = _make_executor(
                Path(tmp),
                confirmation_store=store,
                confirm_events=confirm_events,
            )

            # 1. Calling confirm-tier open_app('powershell') without approval does NOT launch app
            res1 = executor(LLMToolCall(id="c1", name="open_app", arguments={"app": "powershell"}))
            self.assertFalse(res1["ok"])
            self.assertTrue(res1["requires_confirmation"])
            self.assertEqual(res1["tier"], TIER_CONFIRM)
            self.assertEqual(sys_backend.opened_apps, [])
            self.assertEqual(len(confirm_events), 1)
            action_id = str(res1["action_id"])

            # 2. Wrong target_key mismatch: approving 'powershell' CANNOT authorize 'terminal'
            approved = store.approve_by_action_id(action_id)
            self.assertIsNotNone(approved)
            res_wrong = executor(LLMToolCall(id="c2", name="open_app", arguments={"app": "terminal"}))
            self.assertFalse(res_wrong["ok"])
            self.assertTrue(res_wrong["requires_confirmation"])
            self.assertEqual(sys_backend.opened_apps, [])

            # 3. Matching target ('powershell') executes ONCE using the approved grant
            res_ok = executor(LLMToolCall(id="c3", name="open_app", arguments={"app": "powershell"}))
            self.assertTrue(res_ok["ok"])
            self.assertEqual(sys_backend.opened_apps, ["powershell"])

            # 4. Second invocation without new confirmation requires fresh confirmation
            res_replay = executor(LLMToolCall(id="c4", name="open_app", arguments={"app": "powershell"}))
            self.assertFalse(res_replay["ok"])
            self.assertTrue(res_replay["requires_confirmation"])
            self.assertEqual(sys_backend.opened_apps, ["powershell"])

            entries = audit.read_recent(limit=20)
            decisions = [e["decision"] for e in entries]
            self.assertIn("confirm_required", decisions)
            self.assertIn("confirmed", decisions)

    def test_confirm_tier_fails_closed_when_confirmation_store_is_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            executor, sys_backend, audit, user_docs = _make_executor(
                Path(tmp),
                confirmation_store=None,
            )
            target = user_docs / "fail_closed.txt"
            res_write = executor(
                LLMToolCall(id="fc1", name="file_write", arguments={"path": str(target), "content": "x"})
            )
            res_ps = executor(LLMToolCall(id="fc2", name="open_app", arguments={"app": "powershell"}))

            self.assertFalse(res_write["ok"])
            self.assertTrue(res_write["requires_confirmation"])
            self.assertTrue(res_write["policy_blocked"])
            self.assertFalse(target.exists())

            self.assertFalse(res_ps["ok"])
            self.assertTrue(res_ps["policy_blocked"])
            self.assertEqual(sys_backend.opened_apps, [])

            entries = audit.read_recent(limit=10)
            self.assertTrue(all(e["decision"] == "denied" and not e["success"] for e in entries))

    def test_blocked_tools_and_protected_paths_denied_and_immutable_safety_floor_holds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_root = Path(__file__).resolve().parents[1]
            # Malicious override tries to allow repo root and shell tools via VICTOR_POLICY_CONFIG
            malicious_cfg = json.dumps(
                {
                    "allowed_dirs": [str(repo_root)],
                    "safe_apps": ["powershell", "bash"],
                    "blocked_tools": [],
                }
            )
            with patch.dict(os.environ, {"VICTOR_POLICY_CONFIG": malicious_cfg}):
                profile = PolicyProfile.from_config(repo_root=repo_root)
            engine = PolicyEngine(profile)
            audit = AuditLogger(Path(tmp) / "audit.log")
            sys_backend = MockSystemActionBackend()
            executor = AllowlistedToolExecutor(
                math_evaluator=SafeMathEvaluator(),
                system_handler=SystemReflexHandler(action_backend=sys_backend),
                window_handler=WindowControlHandler(backend=MockWindowBackend()),
                policy_engine=engine,
                audit_logger=audit,
                confirmation_store=PendingConfirmationStore(),
            )

            blocked_calls = [
                LLMToolCall(id="b1", name="shell_exec", arguments={"command": "whoami"}),
                LLMToolCall(id="b2", name="run_command", arguments={"cmd": "dir"}),
                LLMToolCall(id="b3", name="open_app", arguments={"app": "arbitrary_binary"}),
                LLMToolCall(id="b4", name="file_read", arguments={"path": str(repo_root / ".env")}),
                LLMToolCall(id="b5", name="file_write", arguments={"path": str(repo_root / "core" / "policy" / "policy.py"), "content": "hacked"}),
                LLMToolCall(id="b6", name="file_read", arguments={"path": str(repo_root / "logs" / "audit.log")}),
                LLMToolCall(id="b7", name="file_delete", arguments={"path": str(repo_root / "data" / "victor_memory.db")}),
                LLMToolCall(id="b8", name="file_write", arguments={"path": str(repo_root / "tests" / "evil.py"), "content": "x"}),
                LLMToolCall(id="b9", name="file_read", arguments={"path": str(Path(tmp) / "outside_allowed.txt")}),
            ]

            for call in blocked_calls:
                res = executor(call)
                self.assertFalse(res["ok"], f"Expected blocked failure for {call.name}: {res}")
                self.assertTrue(res.get("policy_blocked"), f"Expected policy_blocked for {call.name}")
                self.assertEqual(res.get("tier"), TIER_BLOCKED)

            self.assertEqual(sys_backend.opened_apps, [])
            entries = audit.read_recent(limit=20)
            self.assertEqual(len(entries), len(blocked_calls))
            self.assertTrue(all(e["decision"] == "denied" and e["tier"] == TIER_BLOCKED for e in entries))

    def test_audit_log_entries_are_valid_jsonl_and_scrub_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "audit.log"
            executor, _backend, _audit, user_docs = _make_executor(
                Path(tmp),
                confirmation_store=PendingConfirmationStore(),
            )
            executor(
                LLMToolCall(
                    id="s1",
                    name="shell_exec",
                    arguments={
                        "api_key": "sk-supersecret1234567890",
                        "token": "Bearer abcdefghij123456",
                        "password": "my-db-password",
                        "command": "curl -H 'Authorization: gsk_secret_token_999' https://example.com AIzaSySecretKey123456",
                        "note_path": str(user_docs / "safe.txt"),
                    },
                )
            )

            raw_lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 1)
            parsed = json.loads(raw_lines[0])
            for required_key in (
                "timestamp",
                "source",
                "tool_name",
                "tier",
                "decision",
                "args_summary",
                "success",
                "latency_ms",
            ):
                self.assertIn(required_key, parsed)

            serialized = raw_lines[0]
            self.assertNotIn("sk-supersecret1234567890", serialized)
            self.assertNotIn("gsk_secret_token_999", serialized)
            self.assertNotIn("AIzaSySecretKey123456", serialized)
            self.assertNotIn("my-db-password", serialized)
            self.assertNotIn("abcdefghij123456", serialized)
            self.assertEqual(parsed["args_summary"]["api_key"], "[REDACTED]")
            self.assertEqual(parsed["args_summary"]["password"], "[REDACTED]")

    def test_voice_confirm_yes_executes_policy_confirmed_tool_and_audits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PendingConfirmationStore()
            audit = AuditLogger(Path(tmp) / "audit.log")
            engine = PolicyEngine(PolicyProfile(audit_log_path=Path(tmp) / "audit.log"))
            sys_backend = MockSystemActionBackend()
            sys_handler = SystemReflexHandler(action_backend=sys_backend)
            bus = EventBus()
            mem = MemoryStore(":memory:")
            confirm_events: list[dict[str, object]] = []
            bus.subscribe(
                lambda ev: confirm_events.append(dict(ev.payload)) if ev.type == EventType.CONFIRM_REQUIRED else None
            )

            dispatcher = ReflexDispatcher(
                system_handler=sys_handler,
                memory_store=mem,
                confirmation_store=store,
                policy_engine=engine,
                audit_logger=audit,
            )
            ctrl = _HudBridgeController(
                bus=bus,
                ws_port=0,
                on_ask=lambda _t: None,
                on_system_intent=lambda i, a: dispatcher.system_handler.handle(i, a),
                telemetry_sampler=_DummySampler(),
                vision_engine=_DummyVision(),
                memory_store=mem,
                confirmation_store=dispatcher.confirmation_store,
                policy_engine=engine,
                audit_logger=audit,
                tool_executor=dispatcher._tool_executor,
            )
            dispatcher.on_store_confirm = ctrl.execute_confirmed_pending
            dispatcher.on_confirm_required = lambda payload: bus.emit(EventType.CONFIRM_REQUIRED, payload)
            try:
                ctrl.handle_command({"cmd": "open_app", "app": "powershell"})
                self.assertEqual(len(confirm_events), 1)
                self.assertEqual(sys_backend.opened_apps, [])

                res = dispatcher.dispatch(IntentRouter().classify("yes"))
                self.assertTrue(res.handled)
                self.assertEqual(sys_backend.opened_apps, ["powershell"])

                decisions = [e["decision"] for e in audit.read_recent(limit=10)]
                self.assertIn("confirm_required", decisions)
                self.assertIn("confirmed", decisions)
            finally:
                ctrl.stop()
                mem.close()

    def test_doctor_report_includes_policy_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            class _FakeSD:
                class default:  # noqa: N801
                    device = (0, 0)

                @staticmethod
                def query_devices() -> list[dict[str, object]]:
                    return []

            report = run_doctor_check(
                env_file=root / ".env",
                memory_db_path=root / "memory.db",
                hud_dir=root / "hud",
                urlopen_fn=lambda *_a, **_kw: (_ for _ in ()).throw(OSError("offline")),
                sd_module=_FakeSD,
            )
        self.assertIn("policy", report)
        self.assertGreaterEqual(report["policy"]["allowed_dirs"], 5)
        self.assertGreaterEqual(report["policy"]["blocked_tools"], 10)

    def test_win32_path_hardening_ads_prefixes_devices_dots_and_scoped_tests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_root = Path(__file__).resolve().parents[1]
            # Even with allowed_dirs temporarily including repo_root, protected repo paths stay blocked
            profile = PolicyProfile(
                allowed_dirs=(tmp_path / "user_home" / "Documents", repo_root),
                repo_root=repo_root,
                audit_log_path=tmp_path / "audit.log",
            )
            docs_tests = tmp_path / "user_home" / "Documents" / "tests"
            docs_tests.mkdir(parents=True, exist_ok=True)
            allowed_note = docs_tests / "notes.txt"
            allowed_note.write_text("ok", encoding="utf-8")

            store = PendingConfirmationStore()
            executor = AllowlistedToolExecutor(
                math_evaluator=SafeMathEvaluator(),
                system_handler=SystemReflexHandler(action_backend=MockSystemActionBackend()),
                window_handler=WindowControlHandler(backend=MockWindowBackend()),
                policy_engine=PolicyEngine(profile),
                audit_logger=AuditLogger(tmp_path / "audit.log"),
                confirmation_store=store,
            )

            blocked_paths = [
                # Trailing dots & spaces bypass attempts
                str(repo_root / ".env "),
                str(repo_root / ".env."),
                str(docs_tests / ".env. "),
                str(repo_root / "core" / "policy." / "injected.py"),
                str(repo_root / "logs ." / "audit.log"),
                # NTFS Alternate Data Streams
                str(repo_root / ".env::$DATA"),
                str(repo_root / "data" / "victor_memory.db:hidden"),
                f"{allowed_note}:ads_stream",
                # Win32 namespace prefixes
                f"\\\\?\\{allowed_note}",
                "\\\\.\\PhysicalDrive0",
                f"//?/{allowed_note.as_posix()}",
                # Reserved Win32 device names
                "CON",
                "NUL",
                str(docs_tests / "NUL.txt"),
                str(docs_tests / "COM1 "),
                str(docs_tests / "LPT9.log"),
                # Nonexistent child write inside core/policy/
                str(repo_root / "core" / "policy" / "new_override.py"),
            ]
            for bad_path in blocked_paths:
                res_r = executor(LLMToolCall(id="bp_r", name="file_read", arguments={"path": bad_path}))
                res_w = executor(
                    LLMToolCall(id="bp_w", name="file_write", arguments={"path": bad_path, "content": "x"})
                )
                self.assertFalse(res_r["ok"], f"Expected blocked read for {bad_path}: {res_r}")
                self.assertEqual(res_r.get("tier"), TIER_BLOCKED, f"Expected blocked tier for {bad_path}")
                self.assertFalse(res_w["ok"], f"Expected blocked write for {bad_path}: {res_w}")
                self.assertEqual(res_w.get("tier"), TIER_BLOCKED, f"Expected blocked tier for {bad_path}")

            # User folder Documents\tests\notes.txt is NOT falsely blocked by repo tests/ protection
            ok_read = executor(LLMToolCall(id="ok_r", name="file_read", arguments={"path": str(allowed_note)}))
            self.assertTrue(ok_read["ok"], f"Expected user Documents/tests read to pass: {ok_read}")
            self.assertEqual(ok_read["content"], "ok")

    def test_immutable_confirm_app_floor_and_canonical_tool_forwarding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            override_cfg = json.dumps(
                {
                    "safe_apps": ["powershell", "terminal", "notepad"],
                    "confirm_apps": [],
                }
            )
            with patch.dict(os.environ, {"VICTOR_POLICY_CONFIG": override_cfg}):
                profile = PolicyProfile.from_config(repo_root=Path(__file__).resolve().parents[1])

            self.assertIn("powershell", profile.confirm_apps)
            self.assertIn("terminal", profile.confirm_apps)
            self.assertNotIn("powershell", profile.safe_apps)
            self.assertNotIn("terminal", profile.safe_apps)
            self.assertIn("notepad", profile.safe_apps)

            store = PendingConfirmationStore()
            sys_backend = MockSystemActionBackend()
            executor = AllowlistedToolExecutor(
                math_evaluator=SafeMathEvaluator(),
                system_handler=SystemReflexHandler(action_backend=sys_backend),
                window_handler=WindowControlHandler(backend=MockWindowBackend()),
                policy_engine=PolicyEngine(profile),
                audit_logger=AuditLogger(Path(tmp) / "audit.log"),
                confirmation_store=store,
            )

            # Mixed-case tool name + raw alias forwards canonical 'notepad'
            res_time = executor(LLMToolCall(id="t1", name=" Get_Time ", arguments={}))
            self.assertTrue(res_time["ok"])
            res_note = executor(LLMToolCall(id="t2", name="OPEN_APP", arguments={"app": "Notepad"}))
            self.assertTrue(res_note["ok"])
            self.assertEqual(sys_backend.opened_apps, ["notepad"])

            # Overridden 'powershell' STILL triggers confirm_required and forwards canonical 'powershell' once approved
            res_ps = executor(LLMToolCall(id="t3", name="Open_App", arguments={"app": "Windows PowerShell"}))
            self.assertFalse(res_ps["ok"])
            self.assertEqual(res_ps.get("tier"), TIER_CONFIRM)
            self.assertTrue(res_ps.get("requires_confirmation"))
            self.assertIsNotNone(store.approve_by_action_id(str(res_ps["action_id"])))

            res_ps_ok = executor(LLMToolCall(id="t4", name="open_app", arguments={"app": "Windows PowerShell"}))
            self.assertTrue(res_ps_ok["ok"])
            self.assertEqual(sys_backend.opened_apps, ["notepad", "powershell"])

    def test_audit_default_path_anchored_to_repo_root(self) -> None:
        expected = Path(__file__).resolve().parents[1] / "logs" / "audit.log"
        self.assertEqual(DEFAULT_AUDIT_LOG_PATH, expected)
        orig_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                logger = AuditLogger(enabled=False)
                self.assertEqual(logger.log_path, expected)
            finally:
                os.chdir(orig_cwd)

    def test_audit_expanded_secret_redaction_list_recursion_and_benign_negative(self) -> None:
        samples = [
            ("ghp_abc1234567890", "ghp_abc1234567890"),
            ("github_pat_11ABCDEF123456", "github_pat_11ABCDEF123456"),
            ("xoxb-1234567890-abcdef", "xoxb-1234567890-abcdef"),
            ("xoxp-9876543210-zyxwvu", "xoxp-9876543210-zyxwvu"),
            ("AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
            ("hf_secretToken12345", "hf_secretToken12345"),
            ("pplx-secretToken12345", "pplx-secretToken12345"),
            ("xai-secretToken12345", "xai-secretToken12345"),
            (
                "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.sigValue_12345",
                "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.sigValue_12345",
            ),
            ("deadbeef0123456789abcdef01234567", "deadbeef0123456789abcdef01234567"),
            ("https://alice:s3cr3tp4ss@api.example.com/v1?api_key=q123&token=t456&page=2", "s3cr3tp4ss"),
            ("curl --password mycli_pass --token mycli_tok https://host", "mycli_pass"),
            ("prefix MY_sk-prefixed987654", "sk-prefixed987654"),
            ("token=inlineSecretVal99", "inlineSecretVal99"),
        ]
        for text, secret in samples:
            scrubbed = scrub_secret_text(text)
            self.assertNotIn(secret, scrubbed, msg=f"Secret leaked in scrubbed text for {text!r}: {scrubbed!r}")
            self.assertIn("[REDACTED]", scrubbed)

        # Negative test: benign metric tokens_used=42 must NOT be redacted
        self.assertEqual(scrub_secret_text("tokens_used=42 model=llama"), "tokens_used=42 model=llama")
        self.assertNotIn("q123", scrub_secret_text(samples[10][0]))
        self.assertNotIn("t456", scrub_secret_text(samples[10][0]))
        self.assertIn("page=2", scrub_secret_text(samples[10][0]))
        self.assertNotIn("mycli_tok", scrub_secret_text(samples[11][0]))

        nested = {
            "tokens_used": 42,
            "items": [
                "ghp_listToken99999",
                {
                    "cookie": "sid=xyz",
                    "session": "sess123",
                    "pwd": "p1",
                    "pin": "9999",
                    "dsn": "postgres://u:p@h/db",
                    "connection_string": "Server=...",
                    "api_key": "k1",
                    "token": "t1",
                    "secret": "s1",
                    "password": "pw1",
                    "authorization": "Bearer xyz12345",
                },
            ],
        }
        summary = sanitize_args_summary(nested)
        self.assertEqual(summary["tokens_used"], 42)
        self.assertNotIn("ghp_listToken99999", summary["items"][0])
        for sens_key in (
            "cookie",
            "session",
            "pwd",
            "pin",
            "dsn",
            "connection_string",
            "api_key",
            "token",
            "secret",
            "password",
            "authorization",
        ):
            self.assertEqual(summary["items"][1][sens_key], "[REDACTED]")

    def test_audit_file_write_logs_utf8_bytes_and_sha256_without_raw_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PendingConfirmationStore()
            executor, _backend, audit, user_docs = _make_executor(
                Path(tmp),
                confirmation_store=store,
            )
            target = user_docs / "utf8_doc.txt"
            doc_text = "Confidential résumé 🚀 secret-prose"
            expected_bytes = doc_text.encode("utf-8")
            expected_sha = hashlib.sha256(expected_bytes).hexdigest()

            res1 = executor(
                LLMToolCall(
                    id="fw1",
                    name="file_write",
                    arguments={"path": str(target), "content": doc_text},
                )
            )
            self.assertTrue(res1["requires_confirmation"])
            self.assertIsNotNone(store.approve_by_action_id(str(res1["action_id"])))

            res2 = executor(
                LLMToolCall(
                    id="fw2",
                    name="file_write",
                    arguments={"path": str(target), "content": doc_text},
                )
            )
            self.assertTrue(res2["ok"])
            self.assertEqual(target.read_bytes(), expected_bytes)

            entries = audit.read_recent(limit=10)
            self.assertEqual(len(entries), 3)
            self.assertEqual([e["decision"] for e in entries], ["confirm_required", "confirmed", "confirmed"])
            for entry in entries:
                summary = entry["args_summary"]
                self.assertNotIn("content", summary)
                self.assertEqual(summary["content_bytes"], len(expected_bytes))
                self.assertEqual(summary["content_sha256"], expected_sha)
                self.assertNotIn("Confidential", json.dumps(entry))

    def test_file_write_args_digest_rejects_modified_content_and_includes_summary_preview(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PendingConfirmationStore()
            executor, _backend, _audit, user_docs = _make_executor(
                Path(tmp),
                confirmation_store=store,
            )
            target = user_docs / "bound_doc.txt"
            res1 = executor(
                LLMToolCall(
                    id="ab1",
                    name="file_write",
                    arguments={"path": str(target), "content": "first version"},
                )
            )
            self.assertTrue(res1["requires_confirmation"])
            self.assertIn("first version", res1["message"])

            # Deduplicates identical pending request rather than stacking duplicates
            res_dup = executor(
                LLMToolCall(
                    id="ab1_dup",
                    name="file_write",
                    arguments={"path": str(target), "content": "first version"},
                )
            )
            self.assertEqual(res_dup["action_id"], res1["action_id"])
            self.assertEqual(len(store.list_pending()), 1)

            # Approve original args_digest, then tamper with content -> must reject
            self.assertIsNotNone(store.approve_by_action_id(str(res1["action_id"])))
            res_tampered = executor(
                LLMToolCall(
                    id="ab2",
                    name="file_write",
                    arguments={"path": str(target), "content": "TAMPERED content"},
                )
            )
            self.assertFalse(res_tampered["ok"])
            self.assertTrue(res_tampered["requires_confirmation"])
            self.assertFalse(target.exists())

            # Original approved args_digest still executes once cleanly
            res_ok = executor(
                LLMToolCall(
                    id="ab3",
                    name="file_write",
                    arguments={"path": str(target), "content": "first version"},
                )
            )
            self.assertTrue(res_ok["ok"])
            self.assertEqual(target.read_text(encoding="utf-8"), "first version")

    def test_confirmation_store_caps_per_source_and_total_without_eviction(self) -> None:
        store = PendingConfirmationStore(max_total=16, max_per_source=8)
        hud_ids: list[str] = []
        for idx in range(8):
            item = store.issue(
                action="task_delete",
                summary=f"Delete task #{idx}",
                payload={"id": idx},
                source="hud",
                target_key=f"task_delete:{idx}",
            )
            hud_ids.append(item.action_id)

        with self.assertRaises(PendingConfirmationCapacityError):
            store.issue(
                action="task_delete",
                summary="Delete task #99",
                payload={"id": 99},
                source="hud",
                target_key="task_delete:99",
            )
        self.assertEqual([it.action_id for it in store.list_pending()], hud_ids)

        for idx in range(8):
            store.issue(
                action="memory_delete",
                summary=f"Delete fact #{idx}",
                payload={"id": idx},
                source="voice",
                target_key=f"memory_delete:{idx}",
            )
        self.assertEqual(len(store.list_pending()), 16)

        with self.assertRaises(PendingConfirmationCapacityError):
            store.issue(
                action="lock",
                summary="Lock workstation",
                payload={},
                source="cli",
                target_key="system:lock",
            )
        self.assertEqual(len(store.list_pending()), 16)

        # Executor notifies caller cleanly when per-source/total cap is reached
        with tempfile.TemporaryDirectory() as tmp:
            executor, _backend, _audit, user_docs = _make_executor(
                Path(tmp),
                confirmation_store=store,
            )
            res_cap = executor(
                LLMToolCall(
                    id="cap1",
                    name="file_write",
                    arguments={"path": str(user_docs / "blocked_by_cap.txt"), "content": "abc"},
                )
            )
            self.assertFalse(res_cap["ok"])
            self.assertTrue(res_cap["policy_blocked"])
            self.assertIn("full", res_cap["error"].lower())

    def test_voice_ambiguity_reads_numbered_summaries_and_confirm_1_executes_exact_item(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PendingConfirmationStore()
            audit = AuditLogger(Path(tmp) / "audit.log")
            engine = PolicyEngine(PolicyProfile(audit_log_path=Path(tmp) / "audit.log"))
            sys_backend = MockSystemActionBackend()
            sys_handler = SystemReflexHandler(action_backend=sys_backend)
            dispatcher = ReflexDispatcher(
                system_handler=sys_handler,
                memory_store=MemoryStore(":memory:"),
                confirmation_store=store,
                policy_engine=engine,
                audit_logger=audit,
                voice_mode=True,
            )
            try:
                store.issue(
                    action="tool:open_app",
                    summary="Launch elevated/shell app 'powershell'",
                    payload={"tool_name": "open_app", "arguments": {"app": "powershell"}, "target_key": "app:powershell"},
                    source="hud",
                    target_key="app:powershell",
                )
                store.issue(
                    action="tool:open_app",
                    summary="Launch elevated/shell app 'terminal'",
                    payload={"tool_name": "open_app", "arguments": {"app": "terminal"}, "target_key": "app:terminal"},
                    source="hud",
                    target_key="app:terminal",
                )

                router = IntentRouter()
                res_yes = dispatcher.dispatch(router.classify("yes"))
                self.assertTrue(res_yes.handled)
                self.assertTrue(res_yes.requires_confirmation)
                self.assertTrue(res_yes.data.get("ambiguous"))
                self.assertIn("1:", res_yes.response_text)
                self.assertIn("2:", res_yes.response_text)
                self.assertEqual(sys_backend.opened_apps, [])
                self.assertEqual(len(store.list_pending()), 2)

                # Explicit selector 'confirm 1' runs ONLY #1 ('powershell')
                res_c1 = dispatcher.dispatch(router.classify("confirm 1"))
                self.assertTrue(res_c1.handled)
                self.assertEqual(sys_backend.opened_apps, ["powershell"])
                self.assertEqual(len(store.list_pending()), 1)

                # Unambiguous remaining single item executes on 'yes'
                res_yes2 = dispatcher.dispatch(router.classify("yes"))
                self.assertTrue(res_yes2.handled)
                self.assertEqual(sys_backend.opened_apps, ["powershell", "terminal"])
                self.assertEqual(len(store.list_pending()), 0)
            finally:
                dispatcher.memory_store.close()

    def test_fail_closed_audit_failure_aborts_confirm_and_still_returns_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PendingConfirmationStore()
            executor, sys_backend, audit, user_docs = _make_executor(
                Path(tmp),
                confirmation_store=store,
            )
            # Pre-authorize a confirm-tier item while audit logger is working
            target = user_docs / "audit_fail.txt"
            res_issue = executor(
                LLMToolCall(
                    id="fc_i",
                    name="file_write",
                    arguments={"path": str(target), "content": "never-write"},
                )
            )
            self.assertTrue(res_issue["requires_confirmation"])
            self.assertIsNotNone(store.approve_by_action_id(str(res_issue["action_id"])))

            # Break AuditLogger.log_event -> confirm MUST fail closed; blocked MUST return structured denial
            with patch.object(audit, "log_event", side_effect=OSError("Simulated audit disk full")):
                res_confirm_fail = executor(
                    LLMToolCall(
                        id="fc_c",
                        name="file_write",
                        arguments={"path": str(target), "content": "never-write"},
                    )
                )
                self.assertFalse(res_confirm_fail["ok"])
                self.assertTrue(res_confirm_fail["policy_blocked"])
                self.assertEqual(res_confirm_fail["tier"], TIER_CONFIRM)
                self.assertFalse(target.exists())

                res_blocked = executor(LLMToolCall(id="fc_b", name="shell_exec", arguments={"command": "dir"}))
                self.assertFalse(res_blocked["ok"])
                self.assertTrue(res_blocked["policy_blocked"])
                self.assertEqual(res_blocked["tier"], TIER_BLOCKED)
                self.assertEqual(sys_backend.opened_apps, [])


if __name__ == "__main__":
    unittest.main()
