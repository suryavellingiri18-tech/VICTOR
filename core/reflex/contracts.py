"""VICTOR — Reflex Engine Contracts.

Stage 2A: Immutable output structure for deterministic reflex execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ReflexResult:
    """Immutable result returned by ReflexDispatcher and reflex handlers."""

    handled: bool
    intent: str
    response_text: str
    data: dict[str, Any] = field(default_factory=dict)
    requires_confirmation: bool = False
    latency_ms: float = 0.0
    error: str | None = None
