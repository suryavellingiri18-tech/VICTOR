"""VICTOR — Deterministic Reflex Engine Package.

Stage 2A: Sub-millisecond math, system, and Windows window control reflexes.
"""

from __future__ import annotations

from core.reflex.contracts import ReflexResult
from core.reflex.dispatcher import ReflexDispatcher
from core.reflex.math_eval import SafeMathEvaluator, normalize_math_expression
from core.reflex.system_reflex import (
    PlaceholderSystemActionBackend,
    SystemActionBackend,
    SystemReflexHandler,
)
from core.reflex.window_control import (
    MockWindowBackend,
    Win32WindowBackend,
    WindowBackend,
    WindowControlHandler,
    WindowInfo,
    create_default_window_backend,
)

__all__ = [
    "ReflexResult",
    "ReflexDispatcher",
    "SafeMathEvaluator",
    "normalize_math_expression",
    "SystemActionBackend",
    "PlaceholderSystemActionBackend",
    "SystemReflexHandler",
    "WindowInfo",
    "WindowBackend",
    "Win32WindowBackend",
    "MockWindowBackend",
    "WindowControlHandler",
    "create_default_window_backend",
]
