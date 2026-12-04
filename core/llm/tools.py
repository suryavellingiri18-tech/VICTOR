"""VICTOR — Allowlisted LLM Tool Definitions & Deterministic Executor.

Stage 3B: Exposes a strictly bounded, allowlisted set of safe local reflexes
to HybridLLMBrain via OpenAI/Ollama-compatible JSON function schemas.
Destructive actions (such as window.close) and arbitrary code/shell execution
are explicitly excluded.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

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
            "description": "Raise, lower, or set system audio volume (0-100%).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["up", "down", "set"],
                        "description": "Volume action: 'up', 'down', or 'set' (with 'level').",
                    },
                    "level": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                        "description": "Target volume percentage (0-100) when action is 'set'.",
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
    ) -> None:
        self.math_evaluator = math_evaluator
        self.system_handler = system_handler
        self.window_handler = window_handler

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
            return self._from_reflex(name, self.system_handler.handle("app.open", {"app": app_name}))

        if name == "adjust_volume":
            action = str(args.get("action", "")).strip().lower()
            if action in ("up", "down"):
                return self._from_reflex(name, self.system_handler.handle("audio.volume", {"action": action}))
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
                "error": "Parameter 'action' must be 'up', 'down', or 'set'.",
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
            return self._from_reflex(name, self.window_handler.handle(intent, win_args))

        return {"ok": False, "tool": name, "error": f"Unhandled allowlisted tool '{name}'."}
