"""VICTOR — 4-Route Intent Router Package.

Stage 2A: Deterministic classification of voice/text commands.
"""

from __future__ import annotations

from core.router.classifier import IntentRouter, normalize_utterance
from core.router.contracts import RouteResult, RouteType

__all__ = [
    "RouteType",
    "RouteResult",
    "IntentRouter",
    "normalize_utterance",
]
