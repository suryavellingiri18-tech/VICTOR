"""VICTOR — Allowlisted LLM Tool Definitions & Deterministic Executor.

Stage 3B: Exposes a strictly bounded, allowlisted set of safe local reflexes
to HybridLLMBrain via OpenAI/Ollama-compatible JSON function schemas.
Destructive actions (such as window.close) and arbitrary code/shell execution
are explicitly excluded.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Callable

from core.llm.contracts import LLMToolCall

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
    """Executes only explicitly allowlisted tools against deterministic handlers."""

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

    def __call__(self, tool_call: LLMToolCall) -> dict[str, Any]:
        result = self._execute(tool_call)
        if self.on_tool_call is not None:
            try:
                self.on_tool_call(
                    {
                        "tool_name": str(result.get("tool") or tool_call.name),
                        "ok": bool(result.get("ok", False)),
                        "summary": str(result.get("message") or result.get("error") or ""),
                        "intent": str(result.get("intent") or ""),
                    }
                )
            except Exception:
                pass
        return result

    def _execute(self, tool_call: LLMToolCall) -> dict[str, Any]:
        name = (tool_call.name or "").strip()
        if name not in ALLOWLISTED_TOOL_NAMES:
            return {
                "ok": False,
                "tool": name,
                "error": f"Tool '{name}' is not allowlisted.",
            }

        args = tool_call.arguments if isinstance(tool_call.arguments, dict) else {}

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
