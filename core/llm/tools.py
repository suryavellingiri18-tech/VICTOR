"""VICTOR — Allowlisted LLM Tool Definitions & Deterministic Executor.

Stage 3B: Exposes a strictly bounded, allowlisted set of safe local reflexes
to HybridLLMBrain via OpenAI/Ollama-compatible JSON function schemas.
Destructive actions (such as window.close) and arbitrary code/shell execution
are explicitly excluded.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import TYPE_CHECKING, Any, Callable

from core.llm.contracts import LLMToolCall
from core.policy import (
    TIER_BLOCKED,
    TIER_CONFIRM,
    TIER_READ_ONLY,
    AuditLogger,
    PolicyEngine,
)

if TYPE_CHECKING:
    from core.reflex.contracts import ReflexResult


ALLOWLISTED_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the user's current local system time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_date",
            "description": "Get the user's current local calendar date.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": "Check VICTOR runtime version, health status, and OS information.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_math",
            "description": "Safely evaluate a numeric arithmetic expression (supports +, -, *, /, ^, sqrt, round, percentages).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression such as '(15 + 27) * 2' or '20% of 150'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_windows",
            "description": "List currently visible open desktop window titles.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "focus_window",
            "description": "Bring a uniquely matching open desktop window to the foreground.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Window title or app alias (e.g., 'chrome', 'vscode', 'notepad').",
                    }
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "minimize_window",
            "description": "Minimize a uniquely matching open desktop window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Window title or app alias.",
                    }
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "maximize_window",
            "description": "Maximize a uniquely matching open desktop window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Window title or app alias.",
                    }
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restore_window",
            "description": "Restore a minimized or maximized desktop window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Window title or app alias.",
                    }
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "snap_window",
            "description": "Snap a uniquely matching open desktop window to the left or right half of the screen.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Window title or app alias.",
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["left", "right"],
                        "description": "Screen half to snap to: 'left' or 'right'.",
                    },
                },
                "required": ["target", "direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": (
                "Launch an allowlisted desktop app: chrome, brave, vscode, notepad, "
                "calculator, terminal, powershell, explorer, or settings."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "app": {
                        "type": "string",
                        "description": "Allowlisted app name (e.g., 'chrome', 'calculator', 'notepad', 'vscode').",
                    }
                },
                "required": ["app"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_volume",
            "description": "Get, raise, lower, or set system audio volume (0-100%).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["up", "down", "set", "get"],
                        "description": "Volume action: 'get', 'up', 'down' (optional 'delta'), or 'set' (requires 'level').",
                    },
                    "level": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                        "description": "Target volume percentage (0-100) when action is 'set'.",
                    },
                    "delta": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Optional percentage delta (1-100) when action is 'up' or 'down'.",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mute_audio",
            "description": "Toggle system audio mute.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mute": {
                        "type": "boolean",
                        "description": "True to mute, False to unmute.",
                    }
                },
                "required": ["mute"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_list",
            "description": "List filenames inside an allowed local user folder (Documents/Desktop/Downloads/Pictures/Videos).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path inside allowed user folders.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_read",
            "description": "Read up to 4000 UTF-8 characters from a file inside allowed user folders.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path inside allowed user folders.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_write",
            "description": "Atomically write UTF-8 text to a file inside allowed user folders (requires confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Target file path inside allowed user folders.",
                    },
                    "content": {
                        "type": "string",
                        "description": "UTF-8 file contents to write.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_local_docs",
            "description": "Search locally indexed documents inside allowed user folders (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords or topic to search in local documents.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "description": "Maximum number of document snippets to return (default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "media_inspect",
            "description": "Inspect image or video dimensions, format, codec, duration, and file size inside allowed user folders.",
            "parameters": {
                "type": "object",
                "properties": {
                    "input_path": {
                        "type": "string",
                        "description": "Image or video file path inside allowed user folders.",
                    }
                },
                "required": ["input_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "image_edit",
            "description": "Edit an image deterministically (resize, crop, convert format, adjust brightness/contrast/grayscale, or remove solid background; requires confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["resize", "crop", "convert", "adjust", "remove_background"],
                    },
                    "input_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "width": {"type": "integer", "minimum": 1, "maximum": 16384},
                    "height": {"type": "integer", "minimum": 1, "maximum": 16384},
                    "keep_aspect": {"type": "boolean"},
                    "left": {"type": "integer", "minimum": 0},
                    "top": {"type": "integer", "minimum": 0},
                    "right": {"type": "integer", "minimum": 1},
                    "bottom": {"type": "integer", "minimum": 1},
                    "target_format": {"type": "string", "enum": ["PNG", "JPEG", "JPG", "WEBP"]},
                    "brightness": {"type": "number"},
                    "contrast": {"type": "number"},
                    "grayscale": {"type": "boolean"},
                    "tolerance": {"type": "integer", "minimum": 0, "maximum": 200},
                },
                "required": ["operation", "input_path", "output_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "image_vectorize",
            "description": "Vectorize a raster image into a sanitized SVG file inside allowed user folders (requires confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "input_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "color_mode": {"type": "string", "enum": ["color", "bw", "binary", "mono"]},
                },
                "required": ["input_path", "output_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "video_edit",
            "description": "Edit a video deterministically with ffmpeg (trim, extract_audio, reframe; requires confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {"type": "string", "enum": ["trim", "extract_audio", "reframe"]},
                    "input_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "start_s": {"type": "number", "minimum": 0},
                    "end_s": {"type": "number", "minimum": 0},
                    "width": {"type": "integer", "minimum": 16, "maximum": 7680},
                    "height": {"type": "integer", "minimum": 16, "maximum": 7680},
                    "sample_rate": {"type": "integer", "minimum": 8000, "maximum": 96000},
                    "mono": {"type": "boolean"},
                },
                "required": ["operation", "input_path", "output_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "video_transcribe",
            "description": "Transcribe a video audio track locally to an .srt subtitle file (requires confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "input_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "model_size": {"type": "string", "enum": ["tiny", "tiny.en", "base", "base.en", "small", "small.en"]},
                },
                "required": ["input_path", "output_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_dev_status",
            "description": "Read-only check of current git branch, dirty state, and self-dev branch isolation status.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_dev_prepare_branch",
            "description": "Create or switch cleanly to an isolated self-dev/<slug> git branch (requires confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "slug": {
                        "type": "string",
                        "description": "Lowercase [a-z0-9-]+ branch suffix (for example 'sample-fix').",
                    }
                },
                "required": ["slug"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_dev_apply_patch",
            "description": "Atomically write a repo-relative file only on an active self-dev/* branch and outside immutable guardrails (requires confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "rel_path": {
                        "type": "string",
                        "description": "Repository-relative target file path outside protected guardrails.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete UTF-8 file contents to write atomically.",
                    },
                },
                "required": ["rel_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_dev_run_tests",
            "description": "Run local stdlib unittest suite (or one dotted test module) with -s -P and scrubbed env (requires confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_module": {
                        "type": "string",
                        "description": "Optional dotted unittest module (empty runs discover -s tests).",
                    }
                },
                "required": [],
            },
        },
    },
)

ALLOWLISTED_TOOL_NAMES: frozenset[str] = frozenset(
    schema["function"]["name"] for schema in ALLOWLISTED_TOOL_SCHEMAS
)

_WINDOW_TOOL_TO_INTENT: dict[str, str] = {
    "list_windows": "window.list",
    "focus_window": "window.focus",
    "minimize_window": "window.minimize",
    "maximize_window": "window.maximize",
    "restore_window": "window.restore",
    "snap_window": "window.snap",
}


class AllowlistedToolExecutor:
    """Executes only explicitly allowlisted tools gated by PolicyEngine and AuditLogger."""

    def __init__(
        self,
        *,
        math_evaluator: Any,
        system_handler: Any,
        window_handler: Any,
        app_launch_wait_s: float = 1.5,
        poll_interval_s: float = 0.15,
        sleep_fn: Callable[[float], None] | None = None,
        clock_fn: Callable[[], float] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
        policy_engine: PolicyEngine | None = None,
        audit_logger: AuditLogger | None = None,
        confirmation_store: Any | None = None,
        on_confirm_required: Callable[[dict[str, Any]], None] | None = None,
        source: str = "llm_tool",
        file_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
        self_dev_workspace: Any | None = None,
        rag_retriever: Any | None = None,
    ) -> None:
        self.math_evaluator = math_evaluator
        self.system_handler = system_handler
        self.window_handler = window_handler
        self._app_launch_wait_s = max(0.0, float(app_launch_wait_s))
        self._poll_interval_s = max(0.01, float(poll_interval_s))
        self._sleep = sleep_fn or time.sleep
        self._clock = clock_fn or time.perf_counter
        self._recent_launch_until_mono: float = 0.0
        self.on_tool_call = on_tool_call
        self.policy_engine = policy_engine or PolicyEngine()
        self.audit_logger = audit_logger or AuditLogger(self.policy_engine.profile.audit_log_path)
        self.confirmation_store = confirmation_store
        self.on_confirm_required = on_confirm_required
        self.source = str(source or "llm_tool").strip() or "llm_tool"
        self._file_handlers = dict(file_handlers or {})
        self.self_dev_workspace = self_dev_workspace
        self.rag_retriever = rag_retriever

    @staticmethod
    def _from_reflex(tool_name: str, res: ReflexResult) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": res.handled,
            "tool": tool_name,
            "intent": res.intent,
            "message": res.response_text,
        }
        if res.data:
            out["data"] = res.data
        if res.error:
            out["error"] = res.error
        return out

    def _emit_tool_callback(self, tool_name: str, result: dict[str, Any]) -> None:
        if self.on_tool_call is None:
            return
        try:
            self.on_tool_call(
                {
                    "tool_name": str(result.get("tool") or tool_name),
                    "ok": bool(result.get("ok", False)),
                    "summary": str(result.get("message") or result.get("error") or ""),
                    "intent": str(result.get("intent") or ""),
                }
            )
        except Exception:
            pass

    def _log_audit(
        self,
        *,
        tool_name: str,
        tier: str,
        decision: str,
        args: dict[str, Any],
        success: bool,
        start_mono: float,
        reason: str = "",
        action_id: str = "",
        strict: bool = False,
    ) -> None:
        latency_ms = max(0.0, (self._clock() - start_mono) * 1000.0)
        try:
            self.audit_logger.log_event(
                source=self.source,
                tool_name=tool_name,
                tier=tier,
                decision=decision,
                args=args,
                success=success,
                latency_ms=latency_ms,
                reason=reason,
                action_id=action_id,
            )
        except Exception:
            if strict:
                raise

    def __call__(self, tool_call: LLMToolCall) -> dict[str, Any]:
        t0 = self._clock()
        name = (tool_call.name or "").strip().lower()
        args = dict(tool_call.arguments) if isinstance(tool_call.arguments, dict) else {}

        decision = self.policy_engine.evaluate(
            name,
            args,
            context={"source": self.source},
        )
        effective_args = dict(decision.resolved_args) if decision.resolved_args else args

        # 1. Blocked tier: audit denial BEFORE returning structured policy-blocked result
        if decision.tier == TIER_BLOCKED:
            self._log_audit(
                tool_name=name,
                tier=TIER_BLOCKED,
                decision="denied",
                args=args,
                success=False,
                start_mono=t0,
                reason=decision.reason,
                strict=False,
            )
            result = {
                "ok": False,
                "tool": name,
                "tier": TIER_BLOCKED,
                "policy_blocked": True,
                "message": decision.reason,
                "error": decision.reason,
            }
            self._emit_tool_callback(name, result)
            return result

        # 2. Confirm tier: fail-closed when no store attached, enforce (action, target_key, args_digest) + fail-closed audit
        audit_decision = "allow"
        approved_action_id = ""
        if decision.tier == TIER_CONFIRM:
            from core.reflex.confirmation import (
                CONTENT_BOUND_TOOLS,
                PendingConfirmationCapacityError,
                canonical_args_digest,
                summarize_action_args,
            )

            if self.confirmation_store is None:
                reason = "Confirmation required but no PendingConfirmationStore is attached (fail-closed)."
                self._log_audit(
                    tool_name=name,
                    tier=TIER_CONFIRM,
                    decision="denied",
                    args=args,
                    success=False,
                    start_mono=t0,
                    reason=reason,
                    strict=False,
                )
                result = {
                    "ok": False,
                    "tool": name,
                    "tier": TIER_CONFIRM,
                    "requires_confirmation": True,
                    "policy_blocked": True,
                    "error": reason,
                }
                self._emit_tool_callback(name, result)
                return result

            args_digest = canonical_args_digest(effective_args) if name in CONTENT_BOUND_TOOLS else ""
            approved = self.confirmation_store.consume_approved(
                action=decision.action,
                target_key=decision.target_key,
                args_digest=args_digest,
            )
            if approved is None:
                base_summary = decision.summary or f"Confirm {name}"
                preview = summarize_action_args(name, effective_args)
                full_summary = (
                    f"{base_summary} {preview}".strip()
                    if (preview and preview not in base_summary)
                    else base_summary
                )
                try:
                    pending = self.confirmation_store.issue(
                        action=decision.action,
                        summary=full_summary,
                        payload={
                            "tool_name": name,
                            "arguments": effective_args,
                            "target_key": decision.target_key,
                        },
                        source=self.source,
                        target_key=decision.target_key,
                        args_digest=args_digest,
                    )
                except PendingConfirmationCapacityError as cap_err:
                    self._log_audit(
                        tool_name=name,
                        tier=TIER_CONFIRM,
                        decision="denied",
                        args=effective_args,
                        success=False,
                        start_mono=t0,
                        reason=str(cap_err),
                        strict=False,
                    )
                    result = {
                        "ok": False,
                        "tool": name,
                        "tier": TIER_CONFIRM,
                        "requires_confirmation": False,
                        "policy_blocked": True,
                        "message": str(cap_err),
                        "error": str(cap_err),
                    }
                    self._emit_tool_callback(name, result)
                    return result

                try:
                    self._log_audit(
                        tool_name=name,
                        tier=TIER_CONFIRM,
                        decision="confirm_required",
                        args=effective_args,
                        success=False,
                        start_mono=t0,
                        reason=decision.reason,
                        action_id=pending.action_id,
                        strict=True,
                    )
                except Exception as audit_err:
                    self.confirmation_store.consume_by_action_id(pending.action_id)
                    fail_msg = f"Audit logging failed; confirm-tier request aborted (fail-closed): {audit_err}"
                    result = {
                        "ok": False,
                        "tool": name,
                        "tier": TIER_CONFIRM,
                        "policy_blocked": True,
                        "error": fail_msg,
                    }
                    self._emit_tool_callback(name, result)
                    return result

                if self.on_confirm_required is not None:
                    try:
                        self.on_confirm_required(
                            {
                                "action_id": pending.action_id,
                                "action": pending.action,
                                "summary": pending.summary,
                                "expires_in_s": int(round(self.confirmation_store.ttl_s)),
                            }
                        )
                    except Exception:
                        pass
                result = {
                    "ok": False,
                    "tool": name,
                    "tier": TIER_CONFIRM,
                    "requires_confirmation": True,
                    "action_id": pending.action_id,
                    "action": pending.action,
                    "target_key": decision.target_key,
                    "message": (
                        f"Confirmation required: {pending.summary}. "
                        "Confirm in HUD or say 'yes' to proceed."
                    ),
                    "error": decision.reason,
                }
                self._emit_tool_callback(name, result)
                return result

            # Write confirm-tier audit intent BEFORE executing handler; abort if audit logging fails
            try:
                self._log_audit(
                    tool_name=name,
                    tier=TIER_CONFIRM,
                    decision="confirmed",
                    args=effective_args,
                    success=True,
                    start_mono=t0,
                    reason=f"Confirmed execution intent: {decision.reason}",
                    action_id=approved.action_id,
                    strict=True,
                )
            except Exception as audit_err:
                fail_msg = f"Audit logging failed; confirm-tier execution aborted (fail-closed): {audit_err}"
                result = {
                    "ok": False,
                    "tool": name,
                    "tier": TIER_CONFIRM,
                    "policy_blocked": True,
                    "error": fail_msg,
                }
                self._emit_tool_callback(name, result)
                return result

            audit_decision = "confirmed"
            approved_action_id = approved.action_id

        # 3. Execute verified read_only or approved confirm-tier handler
        result = self._execute(name, effective_args)
        self._log_audit(
            tool_name=name,
            tier=decision.tier,
            decision=audit_decision if result.get("ok", False) or "error" not in result else "error",
            args=effective_args,
            success=bool(result.get("ok", False)),
            start_mono=t0,
            reason=str(result.get("error") or decision.reason),
            action_id=approved_action_id,
            strict=False,
        )
        self._emit_tool_callback(name, result)
        return result

    def _execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name in self._file_handlers:
            return self._file_handlers[name](args)

        if name in {"file_read", "file_list", "inspect_path", "file_write", "file_move", "file_delete"}:
            return self._execute_file_tool(name, args)

        if name == "search_local_docs":
            return self._execute_rag_search_tool(args)

        if name in {"media_inspect", "image_edit", "image_vectorize", "video_edit", "video_transcribe"}:
            return self._execute_media_tool(name, args)

        if name in {"self_dev_status", "self_dev_prepare_branch", "self_dev_apply_patch", "self_dev_run_tests"}:
            return self._execute_self_dev_tool(name, args)

        if name == "lock_workstation":
            return self._from_reflex(name, self.system_handler.handle("system.lock", {"confirmed": True}))

        if name not in ALLOWLISTED_TOOL_NAMES:
            return {
                "ok": False,
                "tool": name,
                "error": f"Tool '{name}' is not allowlisted.",
            }

        if name == "get_time":
            return self._from_reflex(name, self.system_handler.handle("system.time", {}))
        if name == "get_date":
            return self._from_reflex(name, self.system_handler.handle("system.date", {}))
        if name == "get_system_status":
            return self._from_reflex(name, self.system_handler.handle("system.status", {}))

        if name == "evaluate_math":
            expr = str(args.get("expression", "")).strip()
            if not expr:
                return {"ok": False, "tool": name, "error": "Missing 'expression' argument."}
            try:
                value = self.math_evaluator.evaluate(expr)
                return {
                    "ok": True,
                    "tool": name,
                    "intent": "math.evaluate",
                    "expression": expr,
                    "value": value,
                    "message": f"The result is {value}.",
                }
            except ValueError as exc:
                return {
                    "ok": False,
                    "tool": name,
                    "intent": "math.evaluate",
                    "expression": expr,
                    "error": str(exc),
                }

        if name == "open_app":
            app_name = str(args.get("app", "")).strip()
            if not app_name:
                return {"ok": False, "tool": name, "error": "Missing 'app' argument."}
            reflex_res = self.system_handler.handle("app.open", {"app": app_name})
            if reflex_res.handled and self._app_launch_wait_s > 0.0:
                self._recent_launch_until_mono = self._clock() + self._app_launch_wait_s
            return self._from_reflex(name, reflex_res)

        if name == "adjust_volume":
            action = str(args.get("action", "")).strip().lower()
            if action == "get":
                return self._from_reflex(name, self.system_handler.handle("audio.volume", {"action": "get"}))
            if action in ("up", "down"):
                raw_delta = args.get("delta")
                vol_args: dict[str, Any] = {"action": action}
                if raw_delta is not None:
                    if isinstance(raw_delta, bool):
                        return {"ok": False, "tool": name, "error": "Parameter 'delta' must be an integer 1-100."}
                    try:
                        vol_args["delta"] = max(0, min(100, int(raw_delta)))
                    except (TypeError, ValueError):
                        return {"ok": False, "tool": name, "error": "Parameter 'delta' must be an integer 1-100."}
                return self._from_reflex(name, self.system_handler.handle("audio.volume", vol_args))
            if action == "set":
                raw_level = args.get("level")
                if raw_level is None or isinstance(raw_level, bool):
                    return {
                        "ok": False,
                        "tool": name,
                        "error": "Parameter 'level' (integer 0-100) is required when action is 'set'.",
                    }
                try:
                    level = max(0, min(100, int(raw_level)))
                except (TypeError, ValueError):
                    return {
                        "ok": False,
                        "tool": name,
                        "error": "Parameter 'level' must be an integer between 0 and 100.",
                    }
                return self._from_reflex(
                    name,
                    self.system_handler.handle("audio.volume", {"action": "set", "level": level}),
                )
            return {
                "ok": False,
                "tool": name,
                "error": "Parameter 'action' must be 'get', 'up', 'down', or 'set'.",
            }

        if name == "mute_audio":
            mute = bool(args.get("mute", True))
            return self._from_reflex(name, self.system_handler.handle("audio.mute", {"mute": mute}))

        if name in _WINDOW_TOOL_TO_INTENT:
            intent = _WINDOW_TOOL_TO_INTENT[name]
            if name == "list_windows":
                return self._from_reflex(name, self.window_handler.handle(intent, {}))
            target = str(args.get("target", "")).strip()
            if not target:
                return {"ok": False, "tool": name, "error": "Missing 'target' window argument."}
            win_args: dict[str, Any] = {"target": target}
            if name == "snap_window":
                direction = str(args.get("direction", "")).strip().lower()
                if direction not in ("left", "right"):
                    return {
                        "ok": False,
                        "tool": name,
                        "error": "Parameter 'direction' must be 'left' or 'right'.",
                    }
                win_args["direction"] = direction
            win_res = self.window_handler.handle(intent, win_args)
            max_polls = max(1, int(math.ceil(self._app_launch_wait_s / self._poll_interval_s)) + 1)
            polls = 0
            while (
                not win_res.handled
                and (win_res.error or "").startswith("Window not found")
                and self._clock() < self._recent_launch_until_mono
                and polls < max_polls
            ):
                remaining = max(0.0, self._recent_launch_until_mono - self._clock())
                step = min(self._poll_interval_s, remaining)
                if step > 0.0:
                    self._sleep(step)
                polls += 1
                win_res = self.window_handler.handle(intent, win_args)
            return self._from_reflex(name, win_res)

        return {"ok": False, "tool": name, "error": f"Unhandled allowlisted tool '{name}'."}

    def _execute_rag_search_tool(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        if not query:
            return {"ok": False, "tool": "search_local_docs", "error": "Missing 'query' argument."}
        try:
            top_k = max(1, min(10, int(args.get("top_k", 5))))
        except (TypeError, ValueError):
            top_k = 5

        retriever = self.rag_retriever
        if retriever is None:
            from core.rag import LocalRAGRetriever

            retriever = LocalRAGRetriever(policy_engine=self.policy_engine)
            self.rag_retriever = retriever

        doc_count = retriever.count_documents() if hasattr(retriever, "count_documents") else 0
        if doc_count <= 0:
            try:
                from core.rag import LocalRAGIndexer

                if getattr(retriever, "_indexer", None) is not None:
                    retriever._indexer.index_directories(max_files=250, max_seconds=2.5)
                else:
                    idx = LocalRAGIndexer(db_path=retriever.db_path, policy_engine=self.policy_engine)
                    try:
                        idx.index_directories(max_files=250, max_seconds=2.5)
                    finally:
                        idx.close()
                doc_count = retriever.count_documents() if hasattr(retriever, "count_documents") else 0
            except Exception:
                doc_count = 0

        if doc_count <= 0:
            return {
                "ok": True,
                "tool": "search_local_docs",
                "tainted": True,
                "indexed_count": 0,
                "results": [],
                "message": (
                    "Local document index is empty (0 files indexed). "
                    "Say 'index my documents' or run --index-rag to build it."
                ),
            }

        results = retriever.search(query, top_k=top_k)
        return {
            "ok": True,
            "tool": "search_local_docs",
            "tainted": True,
            "indexed_count": doc_count,
            "results": results,
            "message": (
                f"Found {len(results)} snippet(s) across {doc_count} indexed document(s)."
                if results
                else f"Searched {doc_count} indexed document(s); no snippets matched '{query}'."
            ),
        }

    def _execute_file_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(
            args.get("path")
            or args.get("file_path")
            or args.get("target_path")
            or args.get("source")
            or args.get("src")
            or ""
        ).strip()
        ok_p, resolved, err = self.policy_engine.evaluate_path(raw_path)
        if not ok_p or resolved is None:
            return {"ok": False, "tool": name, "policy_blocked": True, "error": err}

        if resolved.is_symlink():
            return {"ok": False, "tool": name, "policy_blocked": True, "error": "Symlinks are blocked by policy."}

        if name == "file_list":
            if not resolved.exists():
                return {"ok": False, "tool": name, "error": f"Directory not found: {resolved}"}
            real_dir = resolved.resolve(strict=True)
            ok_real, _, err_real = self.policy_engine.evaluate_path(str(real_dir))
            if not ok_real or real_dir != resolved or not real_dir.is_dir():
                return {"ok": False, "tool": name, "policy_blocked": not ok_real, "error": err_real or f"Directory not found: {resolved}"}
            entries = sorted(p.name for p in real_dir.iterdir())[:50]
            return {"ok": True, "tool": name, "path": str(real_dir), "entries": entries, "message": f"Listed {len(entries)} item(s)."}

        if name == "inspect_path":
            exists = resolved.exists()
            return {
                "ok": True,
                "tool": name,
                "path": str(resolved),
                "exists": exists,
                "is_dir": resolved.is_dir() if exists else False,
                "size_bytes": resolved.stat().st_size if exists and resolved.is_file() else 0,
                "message": f"Inspected {resolved.name}.",
            }

        if name == "file_read":
            if not resolved.exists():
                return {"ok": False, "tool": name, "error": f"File not found: {resolved}"}
            real_file = resolved.resolve(strict=True)
            ok_real, _, err_real = self.policy_engine.evaluate_path(str(real_file))
            if not ok_real or real_file != resolved or not real_file.is_file():
                return {"ok": False, "tool": name, "policy_blocked": not ok_real, "error": err_real or f"File not found: {resolved}"}
            text = real_file.read_text(encoding="utf-8", errors="replace")[:4000]
            return {"ok": True, "tool": name, "path": str(real_file), "content": text, "message": f"Read {real_file.name}."}

        if name == "file_write":
            content = str(args.get("content") or "")
            if resolved.parent.is_symlink():
                return {"ok": False, "tool": name, "policy_blocked": True, "error": "Target parent directory cannot be a symlink."}
            resolved.parent.mkdir(parents=True, exist_ok=True)
            real_parent = resolved.parent.resolve(strict=True)
            ok_parent, _, err_parent = self.policy_engine.evaluate_path(str(real_parent))
            if not ok_parent or real_parent != resolved.parent:
                return {"ok": False, "tool": name, "policy_blocked": True, "error": err_parent or "Parent directory failed TOCTOU validation."}
            payload_bytes = content.encode("utf-8")
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=str(real_parent),
                    prefix=".victor_write_",
                    suffix=".tmp",
                    delete=False,
                ) as tmp_fh:
                    tmp_path = tmp_fh.name
                    tmp_fh.write(payload_bytes)
                    tmp_fh.flush()
                    os.fsync(tmp_fh.fileno())
                if resolved.exists() and resolved.is_symlink():
                    raise PermissionError("Refusing to replace symlink target.")
                os.replace(tmp_path, str(resolved))
                tmp_path = None
            finally:
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
            return {"ok": True, "tool": name, "path": str(resolved), "bytes": len(payload_bytes), "message": f"Wrote {resolved.name}."}

        if name == "file_delete":
            if not resolved.exists():
                return {"ok": False, "tool": name, "error": f"File not found: {resolved}"}
            real_file = resolved.resolve(strict=True)
            ok_real, _, err_real = self.policy_engine.evaluate_path(str(real_file))
            if not ok_real or real_file != resolved or not real_file.is_file():
                return {"ok": False, "tool": name, "policy_blocked": not ok_real, "error": err_real or f"File not found: {resolved}"}
            real_file.unlink()
            return {"ok": True, "tool": name, "path": str(real_file), "message": f"Deleted {real_file.name}."}

        if name == "file_move":
            raw_dest = str(args.get("destination") or args.get("dest") or "").strip()
            ok_d, dest_resolved, err_d = self.policy_engine.evaluate_path(raw_dest)
            if not ok_d or dest_resolved is None or dest_resolved.is_symlink():
                return {"ok": False, "tool": name, "policy_blocked": True, "error": err_d or "Destination blocked by policy."}
            if not resolved.exists():
                return {"ok": False, "tool": name, "error": f"Source not found: {resolved}"}
            real_src = resolved.resolve(strict=True)
            ok_real, _, err_real = self.policy_engine.evaluate_path(str(real_src))
            if not ok_real or real_src != resolved:
                return {"ok": False, "tool": name, "policy_blocked": True, "error": err_real or "Source failed TOCTOU validation."}
            dest_resolved.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(real_src), str(dest_resolved))
            return {"ok": True, "tool": name, "source": str(real_src), "destination": str(dest_resolved), "message": f"Moved to {dest_resolved.name}."}

        return {"ok": False, "tool": name, "error": f"Unsupported file tool '{name}'."}

    def _validate_tool_path(self, raw_path: str, *, must_exist: bool) -> tuple[bool, Path | None, dict[str, Any] | None]:
        ok_p, resolved, err = self.policy_engine.evaluate_path(raw_path)
        if not ok_p or resolved is None:
            return False, None, {"policy_blocked": True, "error": err}
        if resolved.is_symlink():
            return False, None, {"policy_blocked": True, "error": "Symlinks are blocked by policy."}
        if must_exist:
            if not resolved.exists():
                return False, None, {"error": f"Input file not found: {resolved}"}
            real_in = resolved.resolve(strict=True)
            ok_real, _, err_real = self.policy_engine.evaluate_path(str(real_in))
            if not ok_real or real_in != resolved or not real_in.is_file():
                return False, None, {"policy_blocked": not ok_real, "error": err_real or f"Invalid file: {resolved}"}
            return True, real_in, None
        if resolved.parent.is_symlink():
            return False, None, {"policy_blocked": True, "error": "Target parent directory cannot be a symlink."}
        resolved.parent.mkdir(parents=True, exist_ok=True)
        real_parent = resolved.parent.resolve(strict=True)
        ok_parent, _, err_parent = self.policy_engine.evaluate_path(str(real_parent))
        if not ok_parent or real_parent != resolved.parent:
            return False, None, {"policy_blocked": True, "error": err_parent or "Output directory failed TOCTOU validation."}
        return True, real_parent / resolved.name, None

    def _execute_media_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        from core.media import (
            IMAGE_EXTENSIONS,
            VIDEO_EXTENSIONS,
            adjust_image,
            convert_image,
            crop_image,
            extract_audio,
            inspect_image,
            inspect_video,
            reframe_video,
            remove_background_simple,
            resize_image,
            transcribe_video_to_srt,
            trim_video,
            vectorize_image_to_svg,
        )

        raw_in = str(args.get("input_path") or args.get("path") or args.get("source") or "").strip()
        ok_in, src_path, err_in = self._validate_tool_path(raw_in, must_exist=True)
        if not ok_in or src_path is None:
            return {"ok": False, "tool": name, **(err_in or {"error": "Invalid input_path."})}

        try:
            if name == "media_inspect":
                ext = src_path.suffix.lower()
                if ext in VIDEO_EXTENSIONS or (ext not in IMAGE_EXTENSIONS and ext in {".wav", ".mp3", ".aac"}):
                    out = inspect_video(src_path)
                else:
                    out = inspect_image(src_path)
                return {"tool": name, **out}

            raw_out = str(args.get("output_path") or args.get("destination") or args.get("dest") or "").strip()
            ok_out, dst_path, err_out = self._validate_tool_path(raw_out, must_exist=False)
            if not ok_out or dst_path is None:
                return {"ok": False, "tool": name, **(err_out or {"error": "Invalid output_path."})}

            if name == "image_edit":
                op = str(args.get("operation") or "").strip().lower()
                if op == "resize":
                    out = resize_image(
                        src_path,
                        dst_path,
                        width=args.get("width"),
                        height=args.get("height"),
                        keep_aspect=bool(args.get("keep_aspect", True)),
                    )
                elif op == "crop":
                    out = crop_image(
                        src_path,
                        dst_path,
                        left=int(args["left"]),
                        top=int(args["top"]),
                        right=int(args["right"]),
                        bottom=int(args["bottom"]),
                    )
                elif op == "convert":
                    out = convert_image(
                        src_path,
                        dst_path,
                        target_format=args.get("target_format"),
                    )
                elif op == "adjust":
                    out = adjust_image(
                        src_path,
                        dst_path,
                        brightness=float(args.get("brightness", 1.0)),
                        contrast=float(args.get("contrast", 1.0)),
                        grayscale=bool(args.get("grayscale", False)),
                    )
                elif op == "remove_background":
                    out = remove_background_simple(
                        src_path,
                        dst_path,
                        tolerance=int(args.get("tolerance", 30)),
                    )
                else:
                    return {"ok": False, "tool": name, "error": f"Unsupported image_edit operation '{op}'."}
                return {"tool": name, **out}

            if name == "image_vectorize":
                out = vectorize_image_to_svg(
                    src_path,
                    dst_path,
                    color_mode=str(args.get("color_mode") or "color"),
                )
                return {"tool": name, **out}

            if name == "video_edit":
                op = str(args.get("operation") or "").strip().lower()
                if op == "trim":
                    out = trim_video(
                        src_path,
                        dst_path,
                        start_s=args.get("start_s", 0.0),
                        end_s=args.get("end_s"),
                    )
                elif op == "extract_audio":
                    out = extract_audio(
                        src_path,
                        dst_path,
                        sample_rate=int(args.get("sample_rate", 16000)),
                        mono=bool(args.get("mono", True)),
                    )
                elif op == "reframe":
                    out = reframe_video(
                        src_path,
                        dst_path,
                        width=args.get("width"),
                        height=args.get("height"),
                    )
                else:
                    return {"ok": False, "tool": name, "error": f"Unsupported video_edit operation '{op}'."}
                return {"tool": name, **out}

            if name == "video_transcribe":
                out = transcribe_video_to_srt(
                    src_path,
                    dst_path,
                    model_size=str(args.get("model_size") or "tiny"),
                )
                return {"tool": name, **out}
        except (ValueError, KeyError, TypeError, FileNotFoundError, PermissionError) as exc:
            return {"ok": False, "tool": name, "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "tool": name, "error": str(exc)}

        return {"ok": False, "tool": name, "error": f"Unsupported media tool '{name}'."}

    def _execute_self_dev_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        from core.self_dev import SelfDevWorkspace

        ws = self.self_dev_workspace or SelfDevWorkspace(repo_root=self.policy_engine.profile.repo_root)
        if name == "self_dev_status":
            return {"tool": name, **ws.get_status()}
        if name == "self_dev_prepare_branch":
            out = ws.prepare_branch(str(args.get("slug", "")))
            return {"tool": name, **out}
        if name == "self_dev_apply_patch":
            out = ws.apply_patch(str(args.get("rel_path", "")), str(args.get("content", "")))
            return {"tool": name, **out}
        if name == "self_dev_run_tests":
            out = ws.run_tests(str(args.get("test_module", "") or ""))
            return {"tool": name, **out}
        return {"ok": False, "tool": name, "error": f"Unsupported self-dev tool '{name}'."}
