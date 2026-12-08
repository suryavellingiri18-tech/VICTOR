"""VICTOR — Deterministic Reflex Engine Package.

Stage 2A: Sub-millisecond math, system, and Windows window control reflexes.
"""

from __future__ import annotations

from core.reflex.confirmation import (
    CONTENT_BOUND_TOOLS,
    PendingConfirmation,
    PendingConfirmationCapacityError,
    PendingConfirmationStore,
    canonical_args_digest,
    summarize_action_args,
)
from core.reflex.contracts import ReflexResult
from core.reflex.dispatcher import ReflexDispatcher
from core.reflex.math_eval import SafeMathEvaluator, normalize_math_expression
from core.reflex.system_reflex import (
    ALLOWLISTED_APPS,
    MockSystemActionBackend,
    PlaceholderSystemActionBackend,
    SystemActionBackend,
    SystemReflexHandler,
    Win32CoreAudioEndpoint,
    Win32SystemActionBackend,
    create_default_system_backend,
    resolve_allowlisted_app,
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
    "CONTENT_BOUND_TOOLS",
    "PendingConfirmation",
    "PendingConfirmationCapacityError",
    "PendingConfirmationStore",
    "canonical_args_digest",
    "summarize_action_args",
    "ReflexResult",
    "ReflexDispatcher",
    "SafeMathEvaluator",
    "normalize_math_expression",
    "ALLOWLISTED_APPS",
    "resolve_allowlisted_app",
    "SystemActionBackend",
    "PlaceholderSystemActionBackend",
    "MockSystemActionBackend",
    "Win32CoreAudioEndpoint",
    "Win32SystemActionBackend",
    "create_default_system_backend",
    "SystemReflexHandler",
    "WindowInfo",
    "WindowBackend",
    "Win32WindowBackend",
    "MockWindowBackend",
    "WindowControlHandler",
    "create_default_window_backend",
]
