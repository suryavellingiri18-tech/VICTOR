"""VICTOR — Deterministic 4-Route Intent Classifier.

Stage 2A: Classifies raw or messy STT text into one of four deterministic routes:
REFLEX, CONVERSATION, AMBIGUOUS, or ERROR.
"""

from __future__ import annotations

import re
from typing import Any

from core.reflex.math_eval import has_unsafe_code_tokens, normalize_math_expression
from core.router.contracts import RouteResult, RouteType

_WAKE_PREFIX_RE = re.compile(r"^(?:hey[\s,]+victor|victor)\b[\s,!:.-]*", re.IGNORECASE)
_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:uh+|um+|erm+|hmm+|ok(?:ay)?|well|so|hey)\b[\s,]*)+",
    re.IGNORECASE,
)
_POLITE_PREFIX_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+(?:please\s+)?|could\s+you\s+(?:please\s+)?|would\s+you\s+(?:please\s+)?)",
    re.IGNORECASE,
)
_TRAILING_POLITE_RE = re.compile(r"[\s,]+\bplease\b$", re.IGNORECASE)

_VOLUME_SET_RE = re.compile(
    r"^(?:"
    r"(?:set|change|adjust)\s+(?:the\s+)?volume(?:\s+to)?\s+(\d{1,3})"
    r"|(?:turn|bring|put)\s+(?:up|down)\s+(?:the\s+)?volume\s+(?:to\s+)?(\d{1,3})"
    r"|(?:turn|bring|put|raise|increase|lower|decrease)\s+(?:the\s+)?volume(?:\s+(?:up|down))?\s+(?:to\s+)?(\d{1,3})"
    r"|volume(?:\s+(?:up|down))?(?:\s+to)?\s+(\d{1,3})"
    r")\s*(?:%|percent)?$"
)

_CONFIRM_YES = frozenset({"yes", "y", "confirm", "do it", "go ahead", "proceed", "sure", "ok", "okay"})
_CONFIRM_NO = frozenset({"no", "n", "cancel", "stop", "abort", "never mind", "nevermind", "dont", "don't"})

_WINDOW_VERB_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "window.snap",
        re.compile(
            r"^(?:snap|move|tile)\s+(?:the\s+)?(.+?)\s+(?:to\s+(?:the\s+)?)?(left|right)(?:\s+side|\s+half)?$",
            re.IGNORECASE,
        ),
    ),
    (
        "window.focus",
        re.compile(
            r"^(?:focus(?:\s+on)?|switch\s+to|bring\s+up|activate|show)\s+(?:the\s+)?(.+?)(?:\s+window)?$",
            re.IGNORECASE,
        ),
    ),
    (
        "window.minimize",
        re.compile(r"^(?:minimize|minimise)\s+(?:the\s+)?(.+?)(?:\s+window)?$", re.IGNORECASE),
    ),
    (
        "window.maximize",
        re.compile(r"^(?:maximize|maximise)\s+(?:the\s+)?(.+?)(?:\s+window)?$", re.IGNORECASE),
    ),
    (
        "window.restore",
        re.compile(r"^(?:restore|unminimize|unminimise)\s+(?:the\s+)?(.+?)(?:\s+window)?$", re.IGNORECASE),
    ),
    (
        "window.close",
        re.compile(r"^close\s+(?:the\s+)?(.+?)(?:\s+window)?$", re.IGNORECASE),
    ),
]

_BARE_AMBIGUOUS_WINDOW: dict[str, str] = {
    "focus": "Which window would you like to focus?",
    "focus window": "Which window would you like to focus?",
    "switch": "Which window would you like to switch to?",
    "switch window": "Which window would you like to switch to?",
    "minimize": "Which window would you like to minimize?",
    "minimise": "Which window would you like to minimize?",
    "minimize window": "Which window would you like to minimize?",
    "maximize": "Which window would you like to maximize?",
    "maximise": "Which window would you like to maximize?",
    "maximize window": "Which window would you like to maximize?",
    "restore": "Which window would you like to restore?",
    "restore window": "Which window would you like to restore?",
    "close": "Which window would you like to close?",
    "close window": "Which window would you like to close?",
    "snap": "Which window and side (left/right) would you like to snap?",
    "snap left": "Which window would you like to snap to the left?",
    "snap right": "Which window would you like to snap to the right?",
}

_WINDOW_LIST_PHRASES = frozenset(
    {
        "list windows",
        "list open windows",
        "show windows",
        "show open windows",
        "what windows are open",
        "which windows are open",
        "open windows",
    }
)

_EXPLICIT_MATH_PREFIX_RE = re.compile(
    r"^(?:calculate|compute|evaluate|solve|math)\b[\s:]*(.*)$",
    re.IGNORECASE,
)
_SYMBOLIC_OR_SPOKEN_MATH_RE = re.compile(
    r"(?:\d\s*(?:[+\-*/%^]|\*\*|\bx\b)\s*[\d(])"
    r"|(?:\b\d+(?:\.\d+)?\s*(?:percent|%)\s+of\b)"
    r"|(?:\b(?:plus|minus|times|multiplied\s+by|divided\s+by|square\s+root\s+of|to\s+the\s+power\s+of)\b)"
    r"|(?:\b(?:sqrt|abs|round|floor|ceil|pow|min|max)\s*\()",
    re.IGNORECASE,
)


def normalize_utterance(raw_text: str) -> str:
    """Clean STT wake prefixes, fillers, polite wrappers, and trailing punctuation."""
    text = re.sub(r"\s+", " ", raw_text).strip()
    text = _WAKE_PREFIX_RE.sub("", text).strip()
    text = _LEADING_FILLER_RE.sub("", text).strip()
    text = _POLITE_PREFIX_RE.sub("", text).strip()
    text = _LEADING_FILLER_RE.sub("", text).strip()
    # Strip trailing punctuation without altering inner math decimals/parentheses
    text = text.rstrip("?.!,").strip()
    text = _TRAILING_POLITE_RE.sub("", text).strip()
    text = text.rstrip("?.!,").strip()
    return text


class IntentRouter:
    """Deterministic 4-route intent classifier (REFLEX / CONVERSATION / AMBIGUOUS / ERROR)."""

    def classify(self, raw_text: str) -> RouteResult:
        """Classify raw user/STT text into a structured RouteResult."""
        if not isinstance(raw_text, str):
            return RouteResult(
                route=RouteType.ERROR,
                intent="error.invalid_type",
                confidence=1.0,
                raw_text=str(raw_text),
                error="Input must be a string.",
            )

        if has_unsafe_code_tokens(raw_text):
            return RouteResult(
                route=RouteType.ERROR,
                intent="error.unsafe_expression",
                confidence=1.0,
                normalized_text="",
                raw_text=raw_text,
                error="Unsafe code-like expression rejected.",
            )

        normalized = normalize_utterance(raw_text)
        if not normalized:
            return RouteResult(
                route=RouteType.ERROR,
                intent="error.empty_input",
                confidence=1.0,
                normalized_text="",
                raw_text=raw_text,
                error="Empty input.",
            )

        lowered = normalized.lower()

        # 1. Explicit confirmation tokens
        if lowered in _CONFIRM_YES:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="confirm.yes",
                confidence=1.0,
                normalized_text=normalized,
                raw_text=raw_text,
            )
        if lowered in _CONFIRM_NO:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="confirm.no",
                confidence=1.0,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # 2. Bare/underspecified window or math commands -> AMBIGUOUS
        if lowered in _BARE_AMBIGUOUS_WINDOW:
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.window_target",
                args={"prompt": _BARE_AMBIGUOUS_WINDOW[lowered]},
                confidence=0.85,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # 3. Window list
        if lowered in _WINDOW_LIST_PHRASES:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="window.list",
                confidence=0.98,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # 4. System reflexes (time, date, status, audio, quick app)
        system_match = self._match_system(lowered, normalized, raw_text)
        if system_match is not None:
            return system_match

        # 5. Window management verbs (snap, focus, minimize, maximize, restore, close)
        window_match = self._match_window(normalized, raw_text)
        if window_match is not None:
            return window_match

        # 6. Math evaluation (explicit prefix or detected math expression)
        math_match = self._match_math(normalized, raw_text)
        if math_match is not None:
            return math_match

        # 7. Quick app launch ("open <app>", "launch <app>", "start <app>")
        app_match = re.match(r"^(?:open|launch|start)\s+(.+)$", normalized, re.IGNORECASE)
        if app_match:
            target_app = app_match.group(1).strip()
            if target_app.lower() in {"app", "application", "program"}:
                return RouteResult(
                    route=RouteType.AMBIGUOUS,
                    intent="ambiguous.app_target",
                    args={"prompt": "Which application would you like me to open?"},
                    confidence=0.80,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )
            return RouteResult(
                route=RouteType.REFLEX,
                intent="app.open",
                args={"app": target_app},
                confidence=0.90,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # 8. General conversation fallback (Stage 3 LLM stub)
        return RouteResult(
            route=RouteType.CONVERSATION,
            intent="conversation.general",
            args={"query": normalized},
            confidence=0.60,
            normalized_text=normalized,
            raw_text=raw_text,
        )

    def _match_system(self, lowered: str, normalized: str, raw_text: str) -> RouteResult | None:
        if lowered in {
            "time",
            "what time is it",
            "what's the time",
            "whats the time",
            "current time",
            "tell me the time",
        }:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.time",
                confidence=0.98,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {
            "date",
            "today's date",
            "todays date",
            "what is today's date",
            "what's the date",
            "whats the date",
            "current date",
            "what day is it",
        }:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.date",
                confidence=0.98,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {
            "system status",
            "status",
            "status report",
            "health check",
            "check system",
            "system health",
        }:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.status",
                confidence=0.96,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(r"(?:mute(?:\s+(?:the\s+)?(?:volume|audio|sound|mic|system))?)", lowered):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.mute",
                args={"mute": True},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(r"(?:unmute(?:\s+(?:the\s+)?(?:volume|audio|sound|mic|system))?)", lowered):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.mute",
                args={"mute": False},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        vol_set = _VOLUME_SET_RE.fullmatch(lowered)
        if vol_set:
            raw_num = next(g for g in vol_set.groups() if g is not None)
            level = max(0, min(100, int(raw_num)))
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.volume",
                args={"action": "set", "level": level},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:(?:turn|volume)\s+(?:up|louder)|(?:turn\s+up|increase|raise)\s+(?:the\s+)?volume|turn\s+(?:the\s+)?volume\s+up)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.volume",
                args={"action": "up"},
                confidence=0.93,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:(?:turn|volume)\s+(?:down|quieter|softer)|(?:turn\s+down|decrease|lower)\s+(?:the\s+)?volume|turn\s+(?:the\s+)?volume\s+down)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.volume",
                args={"action": "down"},
                confidence=0.93,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        return None

    def _match_window(self, normalized: str, raw_text: str) -> RouteResult | None:
        for intent, pattern in _WINDOW_VERB_PATTERNS:
            m = pattern.match(normalized)
            if not m:
                continue
            if intent == "window.snap":
                target = m.group(1).strip()
                direction = m.group(2).lower()
                args: dict[str, Any] = {"target": target, "direction": direction}
            else:
                target = m.group(1).strip()
                args = {"target": target}
            return RouteResult(
                route=RouteType.REFLEX,
                intent=intent,
                args=args,
                confidence=0.94,
                normalized_text=normalized,
                raw_text=raw_text,
            )
        return None

    def _match_math(self, normalized: str, raw_text: str) -> RouteResult | None:
        explicit = _EXPLICIT_MATH_PREFIX_RE.match(normalized)
        if explicit:
            rest = explicit.group(1).strip()
            if not rest:
                return RouteResult(
                    route=RouteType.AMBIGUOUS,
                    intent="ambiguous.math_expression",
                    args={"prompt": "What mathematical expression would you like me to calculate?"},
                    confidence=0.85,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )
            return RouteResult(
                route=RouteType.REFLEX,
                intent="math.evaluate",
                args={"expression": normalize_math_expression(rest)},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if _SYMBOLIC_OR_SPOKEN_MATH_RE.search(normalized):
            # Guard against English sentences containing 'plus' without numbers unless sqrt/percent matched
            candidate = normalize_math_expression(normalized)
            if re.search(r"\d", candidate):
                return RouteResult(
                    route=RouteType.REFLEX,
                    intent="math.evaluate",
                    args={"expression": candidate},
                    confidence=0.92,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )

        return None
