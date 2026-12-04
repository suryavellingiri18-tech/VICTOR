"""VICTOR — Intent Router Contracts.

Stage 2A: Immutable data structures for the 4-route intent classifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RouteType(str, Enum):
    """Supported routing outcomes for normalized user utterances."""

    REFLEX = "REFLEX"
    CONVERSATION = "CONVERSATION"
    AMBIGUOUS = "AMBIGUOUS"
    ERROR = "ERROR"


@dataclass(frozen=True)
class RouteResult:
    """Immutable classification output emitted by IntentRouter."""

    route: RouteType
    intent: str
    args: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    normalized_text: str = ""
    raw_text: str = ""
    error: str | None = None
