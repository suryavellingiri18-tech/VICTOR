"""VICTOR — Deterministic 4-Route Intent Classifier.

Stage 2A: Classifies raw or messy STT text into one of four deterministic routes:
REFLEX, CONVERSATION, AMBIGUOUS, or ERROR.
"""

from __future__ import annotations

from datetime import datetime, timedelta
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

_COMPOUND_SECOND_VERB_RE = re.compile(
    r"(?<=\S)(?:\s*,\s*then|\s+\b(?:and|then)\b)\s+(?:also\s+|please\s+)?"
    r"(?:open|launch|start|close|snap|move|tile|focus|switch|bring|activate|"
    r"minimize|minimise|maximize|maximise|restore|unminimize|unminimise|"
    r"mute|unmute|set|turn|increase|decrease|raise|lower|volume|"
    r"tell|what|list|show|calculate|compute|evaluate|solve|check)\b",
    re.IGNORECASE,
)

_VOLUME_SET_RE = re.compile(
    r"^(?:"
    r"(?:set|change|adjust|make)\s+(?:the\s+)?(?:volume|sound|audio)(?:\s+to)?\s+(\d{1,3})"
    r"|(?:turn|bring|put)\s+(?:up|down)\s+(?:the\s+)?(?:volume|sound|audio)\s+(?:to\s+)?(\d{1,3})"
    r"|(?:turn|bring|put|raise|increase|lower|decrease)\s+(?:the\s+)?(?:volume|sound|audio)(?:\s+(?:up|down))?\s+(?:to\s+)?(\d{1,3})"
    r"|(?:volume|sound|audio)(?:\s+(?:up|down))?(?:\s+to)?\s+(\d{1,3})"
    r")\s*(?:%|percent)?$"
)

_CONFIRM_YES = frozenset({"yes", "y", "confirm", "do it", "go ahead", "proceed", "yes lock it", "yes do it", "yes please"})
_CONFIRM_NO = frozenset({"no", "n", "cancel", "stop", "abort", "never mind", "nevermind", "dont", "don't"})
_ORDINAL_SELECT = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
}

_NUM_UNITS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_NUM_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_NUM_SCALES = {"hundred": 100, "thousand": 1000}
_ONE_BLOCK_PREV = frozenset(
    {
        "which",
        "this",
        "that",
        "each",
        "every",
        "any",
        "no",
        "some",
        "the",
        "a",
        "next",
        "previous",
        "prev",
        "skip",
        "replay",
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "last",
        "other",
        "another",
        "good",
        "bad",
        "new",
        "old",
        "only",
    }
)
_HYPHEN_NUM_RE = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-(one|two|three|four|five|six|seven|eight|nine)\b",
    re.IGNORECASE,
)


def normalize_number_words(text: str) -> str:
    """Convert spoken English integers (zero..thousand scale) into digits cleanly."""
    if not text:
        return text

    prepped = _HYPHEN_NUM_RE.sub(r"\1 \2", text)
    raw_tokens = prepped.split(" ")
    out_tokens: list[str] = []
    idx = 0
    n = len(raw_tokens)

    while idx < n:
        tok = raw_tokens[idx]
        low = tok.lower()
        next_low = raw_tokens[idx + 1].lower() if idx + 1 < n else ""
        prev_low = out_tokens[-1].lower() if out_tokens else ""

        is_one_blocked = (
            low == "one"
            and prev_low in _ONE_BLOCK_PREV
            and next_low not in _NUM_SCALES
        )
        is_num_start = (
            (low in _NUM_UNITS or low in _NUM_TENS)
            and not is_one_blocked
        )
        if not is_num_start:
            out_tokens.append(tok)
            idx += 1
            continue

        total = 0
        current = 0
        consumed = 0
        j = idx
        while j < n:
            w = raw_tokens[j].lower()
            if w == "and" and current > 0 and (j + 1 < n) and (raw_tokens[j + 1].lower() in _NUM_UNITS or raw_tokens[j + 1].lower() in _NUM_TENS):
                j += 1
                continue
            if w in _NUM_UNITS:
                if w == "zero" and consumed > 0:
                    break
                if current >= 10 and (current % 10 != 0 or _NUM_UNITS[w] >= 10) and current < 100:
                    break
                current += _NUM_UNITS[w]
                consumed += 1
                j += 1
            elif w in _NUM_TENS:
                if current % 100 != 0 and current < 100:
                    break
                current += _NUM_TENS[w]
                consumed += 1
                j += 1
            elif w == "hundred":
                current = (current if current > 0 else 1) * 100
                consumed += 1
                j += 1
            elif w == "thousand":
                total += (current if current > 0 else 1) * 1000
                current = 0
                consumed += 1
                j += 1
            else:
                break

        if consumed > 0:
            out_tokens.append(str(total + current))
            idx = j
        else:
            out_tokens.append(tok)
            idx += 1

    return " ".join(out_tokens)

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
            r"^(?:focus(?:\s+on)?|switch\s+to|bring\s+up|activate)\s+(?:the\s+)?(.+?)(?:\s+window)?$",
            re.IGNORECASE,
        ),
    ),
    (
        "window.focus",
        re.compile(r"^show\s+(?:the\s+)?(.+?)\s+window$", re.IGNORECASE),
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
    text = re.sub(r"\s+", " ", raw_text).replace("\u2019", "'").replace("\u2018", "'").strip()
    text = _WAKE_PREFIX_RE.sub("", text).strip()
    text = _LEADING_FILLER_RE.sub("", text).strip()
    text = _POLITE_PREFIX_RE.sub("", text).strip()
    text = _LEADING_FILLER_RE.sub("", text).strip()
    # Strip trailing punctuation without altering inner math decimals/parentheses
    text = text.rstrip("?.!,").strip()
    text = _TRAILING_POLITE_RE.sub("", text).strip()
    text = text.rstrip("?.!,").strip()
    text = normalize_number_words(text)
    return text


class IntentRouter:
    """Deterministic 4-route intent classifier (REFLEX / CONVERSATION / AMBIGUOUS / ERROR)."""

    def __init__(self, now_fn: Any | None = None) -> None:
        self._now_fn = now_fn or datetime.now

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

        num_sel = re.fullmatch(r"(?:(?:confirm|number|option|choice)\s+|#)?([1-9])", lowered)
        if num_sel:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="confirm.select",
                args={"index": int(num_sel.group(1))},
                confidence=0.98,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        ord_sel = re.fullmatch(
            r"(?:the\s+)?(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)(?:\s+(?:one|option|window|choice))?",
            lowered,
        )
        if ord_sel:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="confirm.select",
                args={"index": _ORDINAL_SELECT[ord_sel.group(1)]},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # 1b. Persistent memory, personal task, local mail, & document RAG reflexes (checked before compound splitter)
        mail_match = self._match_mail(lowered, normalized, raw_text)
        if mail_match is not None:
            return mail_match

        rag_match = self._match_local_rag(lowered, normalized, raw_text)
        if rag_match is not None:
            return rag_match

        calendar_match = self._match_calendar(lowered, normalized, raw_text)
        if calendar_match is not None:
            return calendar_match

        memory_task_match = self._match_memory_and_tasks(lowered, normalized, raw_text)
        if memory_task_match is not None:
            return memory_task_match

        # 1c. Compound multi-action commands -> CONVERSATION for multi-tool LLM orchestration
        if _COMPOUND_SECOND_VERB_RE.search(normalized):
            return RouteResult(
                route=RouteType.CONVERSATION,
                intent="conversation.general",
                args={"query": normalized},
                confidence=0.85,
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
            if not self._looks_like_prose_clause(target_app):
                return RouteResult(
                    route=RouteType.REFLEX,
                    intent="app.open",
                    args={"app": target_app},
                    confidence=0.90,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )

        # 7b. Fail-closed guard for imperative PC/OS commands that missed all supported reflexes
        unhandled = self._match_unhandled_imperative(lowered, normalized, raw_text)
        if unhandled is not None:
            return unhandled

        # 8. General conversation fallback (Stage 3 LLM stub)
        return RouteResult(
            route=RouteType.CONVERSATION,
            intent="conversation.general",
            args={"query": normalized},
            confidence=0.60,
            normalized_text=normalized,
            raw_text=raw_text,
        )

    def _match_unhandled_imperative(
        self, lowered: str, normalized: str, raw_text: str
    ) -> RouteResult | None:
        if lowered in {
            "sleep",
            "restart",
            "shutdown",
            "shut down",
            "hibernate",
            "open",
            "launch",
            "start",
            "enable",
            "disable",
            "turn",
            "set",
            "delete",
            "send",
            "move",
        } or re.fullmatch(
            r"(?:(?:turn\s+(?:on|off)|toggle|enable|disable)\s+(?:the\s+|my\s+)?(?:wi-?fi|bluetooth|hotspot|airplane\s+mode|dark\s+mode|light\s+mode|night\s+light|dnd|do\s+not\s+disturb|firewall|vpn|location|notifications?)|"
            r"turn\s+(?:the\s+|my\s+)?(?:wi-?fi|bluetooth|hotspot|airplane\s+mode|dark\s+mode|light\s+mode|night\s+light|firewall|vpn)\s+(?:on|off)|"
            r"(?:turn\s+(?:up|down)|increase|decrease|raise|lower|set|adjust)\s+(?:the\s+)?(?:screen\s+)?brightness(?:\s+(?:to\s+)?\d{1,3}\s*(?:%|percent)?)?|"
            r"dim\s+(?:the\s+)?screen|brightness\s+(?:up|down|\d{1,3}\s*(?:%|percent)?)|"
            r"(?:restart|reboot|shut\s*down|power\s+off|hibernate)\s+(?:the\s+|my\s+)?(?:pc|computer|laptop|system|machine)|"
            r"put\s+(?:the\s+|my\s+)?(?:pc|computer|laptop|system)\s+to\s+sleep|"
            r"take\s+(?:a\s+)?screenshot|screenshot\s+(?:the\s+)?screen|"
            r"empty\s+(?:the\s+)?recycle\s+bin|"
            r"(?:send|compose|write|reply\s+to|forward|delete|trash)\s+(?:an?\s+)?(?:e-?mail|mail)(?:\s+.+)?)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.unhandled_action",
                args={
                    "prompt": (
                        "I can't execute that device action yet because no local reflex "
                        "or allowlisted tool is enabled for it."
                    ),
                    "command": normalized,
                },
                confidence=0.84,
                normalized_text=normalized,
                raw_text=raw_text,
            )
        return None

    def _match_system(self, lowered: str, normalized: str, raw_text: str) -> RouteResult | None:
        if lowered in {
            "hi",
            "hello",
            "hi there",
            "hello there",
            "hi victor",
            "hello victor",
            "good morning",
            "good afternoon",
            "good evening",
            "are you there",
            "you there",
            "are you awake",
            "are you online",
            "you online",
        }:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="assistant.greeting",
                confidence=0.98,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered == "continue":
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.continue",
                args={"prompt": "Did you want me to resume playback or continue our previous conversation?"},
                confidence=0.85,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {
            "time",
            "what time is it",
            "what's the time",
            "whats the time",
            "what's the time right now",
            "whats the time right now",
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
            "what's today's date",
            "whats today's date",
            "what's the date",
            "whats the date",
            "what is the date",
            "current date",
            "what day is it",
            "what day is today",
            "today's day",
        }:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.date",
                confidence=0.98,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:(?:what(?:'s|s|\s+is)\s+(?:my|the)\s+(?:(?:pc|laptop|computer)(?:'s)?\s+)?)?battery(?:\s+(?:level|status|percentage|life|charge|left|remaining))?|"
            r"how\s+much\s+battery(?:\s+(?:do\s+i\s+have|is\s+left|left|remaining))?|"
            r"(?:check|show)\s+(?:my\s+|the\s+)?(?:(?:pc|laptop|computer)(?:'s)?\s+)?battery(?:\s+(?:level|status|left))?|"
            r"(?:am\s+i|is\s+(?:my\s+)?(?:pc|laptop|computer|battery|it))\s+(?:charging|plugged\s+in))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.info",
                args={"metric": "battery"},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:cpu|(?:(?:what(?:'s|s|\s+is)\s+(?:my|the)\s+|check\s+(?:my\s+|the\s+)?|show\s+(?:my\s+|the\s+)?|how\s+much\s+)?(?:(?:pc|laptop|computer)(?:'s)?\s+)?cpu\s+(?:usage|load|util(?:ization)?|percent(?:age)?)))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.info",
                args={"metric": "cpu"},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:ram|memory|(?:(?:what(?:'s|s|\s+is)\s+(?:my|the)\s+|check\s+(?:my\s+|the\s+)?|show\s+(?:my\s+|the\s+)?|how\s+much\s+)?(?:(?:pc|laptop|computer)(?:'s)?\s+)?(?:ram|memory)\s+(?:usage|util(?:ization)?|left|free|used)))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.info",
                args={"metric": "ram"},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:gpu|vram|(?:(?:what(?:'s|s|\s+is)\s+(?:my|the)\s+|check\s+(?:my\s+|the\s+)?|show\s+(?:my\s+|the\s+)?|how\s+much\s+)?(?:(?:pc|laptop|computer)(?:'s)?\s+)?(?:gpu|vram|graphics)\s+(?:usage|load|util(?:ization)?|memory)))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.info",
                args={"metric": "gpu"},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:(?:what(?:'s|s|\s+is)\s+(?:my|the)\s+|check\s+(?:my\s+|the\s+)?|show\s+(?:my\s+|the\s+)?|how\s+much\s+)?(?:(?:pc|laptop|computer)(?:'s)?\s+)?(?:free\s+)?(?:disk\s+space|disk\s+usage|storage(?:\s+(?:space|left|free|used))?))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.info",
                args={"metric": "disk"},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:(?:what(?:'s|s|\s+is)\s+(?:my|the)\s+|check\s+(?:my\s+|the\s+)?|show\s+(?:my\s+|the\s+)?)?(?:system|pc|laptop|computer)?\s*uptime|how\s+long\s+(?:has\s+(?:my\s+|the\s+)?(?:pc|laptop|computer|system)\s+been\s+(?:on|running)|have\s+i\s+been\s+on))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.info",
                args={"metric": "uptime"},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:(?:check|show|what(?:'s|s|\s+is)\s+(?:my|the)\s+)?(?:network|wi-?fi|internet)(?:\s+(?:status|connection))?|am\s+i\s+(?:online|connected(?:\s+to\s+(?:wi-?fi|internet|the\s+internet))?))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.info",
                args={"metric": "network"},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {
            "ip",
            "ip address",
            "my ip",
            "my ip address",
            "local ip",
            "what's my ip",
            "whats my ip",
            "what is my ip",
            "what's my ip address",
            "what is my ip address",
        }:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.info",
                args={"metric": "ip"},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {
            "system info",
            "system stats",
            "system metrics",
            "pc info",
            "laptop info",
            "computer info",
            "pc stats",
            "laptop stats",
            "computer stats",
            "hardware stats",
            "resource usage",
        }:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.info",
                args={"metric": "all"},
                confidence=0.96,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {
            "doctor",
            "run doctor",
            "doctor check",
            "diagnostics",
            "run diagnostics",
        }:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.doctor",
                confidence=0.97,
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

        if re.fullmatch(
            r"(?:lock(?:\s+(?:it|screen|workstation|(?:the\s+|my\s+)?(?:screen|workstation|pc|laptop|computer)))?)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="system.lock",
                args={},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {
            "weather",
            "what's the weather",
            "whats the weather",
            "what is the weather",
            "what's the weather today",
            "whats the weather today",
            "what is the weather today",
            "what's the weather like",
            "whats the weather like",
            "weather forecast",
            "today's weather",
            "todays weather",
            "current weather",
            "weather report",
            "check weather",
            "check the weather",
            "check weather forecast",
            "get the weather",
        }:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="weather.check",
                confidence=0.96,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:(?:show|enable|turn\s+on|open)\s+(?:the\s+)?(?:camera|video|webcam)\s+feed|"
            r"(?:camera|video|webcam)\s+feed\s+on|turn\s+(?:the\s+)?(?:camera|video|webcam)\s+feed\s+on)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="vision.feed",
                args={"show_feed": True},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:(?:hide|disable|turn\s+off|close)\s+(?:the\s+)?(?:camera|video|webcam)\s+feed|"
            r"(?:camera|video|webcam)\s+feed\s+off|turn\s+(?:the\s+)?(?:camera|video|webcam)\s+feed\s+off)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="vision.feed",
                args={"show_feed": False},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:(?:turn\s+on|enable|start|open|activate)\s+(?:the\s+)?(?:hand[\s-]+tracking|hand\s+gestures|gestures|vision|camera)"
            r"|(?:turn\s+)?(?:the\s+)?(?:hand[\s-]+tracking|gestures|vision|camera)\s+(?:on|turn\s+on)|"
            r"(?:show|track)\s+my\s+hand)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="vision.control",
                args={"enabled": True},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:(?:turn\s+off|disable|stop|close|deactivate)\s+(?:the\s+)?(?:hand[\s-]+tracking|hand\s+gestures|gestures|vision|camera)"
            r"|(?:turn\s+)?(?:the\s+)?(?:hand[\s-]+tracking|gestures|vision|camera)\s+off|"
            r"stop\s+tracking\s+my\s+hand)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="vision.control",
                args={"enabled": False},
                confidence=0.97,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {
            "what's playing",
            "whats playing",
            "what is playing",
            "what's playing right now",
            "whats playing right now",
            "what is playing right now",
            "what's currently playing",
            "whats currently playing",
            "what is currently playing",
            "what song is playing",
            "what song is currently playing",
            "what song is this",
            "what track is playing",
            "what track is this",
            "what music is playing",
            "what audio is playing",
            "what artist is this",
            "what artist is playing",
            "which artist is playing",
            "name of this song",
            "what's the name of this song",
            "whats the name of this song",
            "what is the name of this song",
            "who sings this",
            "who sings this song",
            "who's singing this",
            "who is singing this",
            "who performs this",
            "who sang this",
            "who's the artist",
            "who is the artist",
            "tell me what's playing",
            "tell me whats playing",
            "now playing",
            "current song",
            "current track",
            "currently playing",
            "what am i listening to",
        } or re.fullmatch(
            r"(?:what(?:'s|s|\s+is)\s+(?:currently\s+)?playing(?:\s+right\s+now)?|"
            r"(?:what(?:'s|s|\s+is)\s+(?:the\s+)?)?(?:name|title)\s+of\s+(?:this|the)\s+(?:song|track|music)|"
            r"(?:what|which)\s+(?:song|track|artist)\s+is\s+(?:this|playing)|"
            r"who(?:'s|s|\s+is)?\s+(?:singing|playing|performing)(?:\s+this(?:\s+(?:song|track))?)?|"
            r"who\s+(?:sings|sang)\s+(?:this(?:\s+(?:song|track))?|it))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="media.now_playing",
                confidence=0.98,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {
            "pause",
            "resume",
            "unpause",
            "play",
            "play again",
            "play it again",
            "continue playing",
            "start playing",
            "stop music",
            "stop the music",
        } or re.fullmatch(
            r"(?:(?:pause|stop|resume|play|continue|unpause)\s+(?:that|it|this|one|(?:the\s+|this\s+|that\s+|my\s+)?(?:song|track|music|playback|audio))|"
            r"(?:pause|resume|unpause|start)\s+playing|(?:pause|resume|unpause)\s+playback)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.media",
                args={"action": "play_pause"},
                confidence=0.96,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {"skip", "next", "play the next one", "play next"} or re.fullmatch(
            r"(?:(?:skip(?:\s+to)?|play\s+next|go\s+to\s+next|play)\s+(?:that|it|this|one|(?:the\s+)?next\s+one|(?:the\s+|a\s+|next\s+)?(?:song|track|music|playback|audio))|"
            r"next\s+(?:one|1|(?:the\s+)?(?:song|track|music|playback|audio)|it|this|that)|"
            r"skip(?:\s+(?:one|1|forward|song|track|the\s+song|the\s+track))?)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.media",
                args={"action": "next"},
                confidence=0.96,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {"previous", "prev", "replay", "go back", "play previous"} or re.fullmatch(
            r"(?:(?:previous|prev|(?:go\s+)?back(?:\s+to)?|replay|restart|play\s+previous)\s+(?:that|it|this|one|(?:the\s+|a\s+|previous\s+|last\s+)?(?:song|track|music|playback|audio))|"
            r"(?:previous|prev|last)\s+(?:the\s+)?(?:song|track|one|1)|"
            r"go\s+back\s+(?:a\s+|one\s+)?(?:song|track))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.media",
                args={"action": "prev"},
                confidence=0.96,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:shuffle(?:\s+(?:music|songs|tracks|playlist|the\s+(?:music|playlist|songs)))?|toggle\s+shuffle)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.media",
                args={"action": "shuffle"},
                confidence=0.94,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:repeat(?:\s+(?:this|song|track|music|the\s+(?:song|track|music)))?|loop\s+(?:this|song|track|the\s+(?:song|track))|toggle\s+repeat)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.media",
                args={"action": "repeat"},
                confidence=0.94,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:mute\s+(?:the\s+|my\s+)?(?:mic|microphone)|"
            r"(?:the\s+|my\s+)?(?:mic|microphone)\s+off|"
            r"turn\s+(?:the\s+|my\s+)?(?:mic|microphone)\s+off|"
            r"turn\s+off\s+(?:the\s+|my\s+)?(?:mic|microphone))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.mute",
                args={"mute": True, "target": "mic"},
                confidence=0.96,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:unmute\s+(?:the\s+|my\s+)?(?:mic|microphone)|"
            r"(?:the\s+|my\s+)?(?:mic|microphone)\s+on|"
            r"turn\s+(?:the\s+|my\s+)?(?:mic|microphone)\s+on|"
            r"turn\s+on\s+(?:the\s+|my\s+)?(?:mic|microphone))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.mute",
                args={"mute": False, "target": "mic"},
                confidence=0.96,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:mute(?:\s+(?:that|it|this|(?:the\s+|my\s+)?(?:volume|audio|sound|system|speaker|speakers|pc|laptop|computer)))?|"
            r"(?:the\s+)?(?:volume|sound|audio)\s+off|"
            r"turn\s+(?:the\s+)?(?:volume|sound|audio)\s+off|"
            r"turn\s+off\s+(?:the\s+)?(?:volume|sound|audio))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.mute",
                args={"mute": True},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:unmute(?:\s+(?:that|it|this|(?:the\s+|my\s+)?(?:volume|audio|sound|system|speaker|speakers|pc|laptop|computer)))?|"
            r"(?:the\s+)?(?:volume|sound|audio)\s+on|"
            r"turn\s+(?:the\s+)?(?:volume|sound|audio)\s+on|"
            r"turn\s+on\s+(?:the\s+)?(?:volume|sound|audio))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.mute",
                args={"mute": False},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:what(?:'s|\s+is)\s+(?:my|the)\s+(?:current\s+)?(?:volume|sound)|(?:check|get|current|show)\s+(?:my\s+|the\s+)?(?:volume|sound)|(?:volume|sound)\s+level)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.volume",
                args={"action": "get"},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {"volume max", "max volume", "maximum volume", "full volume"}:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.volume",
                args={"action": "set", "level": 100},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {"half volume", "volume half"}:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.volume",
                args={"action": "set", "level": 50},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        vol_up_delta = re.fullmatch(
            r"(?:(?:turn\s+up|increase|raise)\s+(?:the\s+)?(?:volume|sound|audio)|turn\s+(?:the\s+)?(?:volume|sound|audio)\s+up|(?:volume|sound|audio)\s+up)\s+by\s+(\d{1,3})\s*(?:%|percent)?",
            lowered,
        )
        if vol_up_delta:
            delta = max(0, min(100, int(vol_up_delta.group(1))))
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.volume",
                args={"action": "up", "delta": delta},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        vol_down_delta = re.fullmatch(
            r"(?:(?:turn\s+down|decrease|lower)\s+(?:the\s+)?(?:volume|sound|audio)|turn\s+(?:the\s+)?(?:volume|sound|audio)\s+down|(?:volume|sound|audio)\s+down)\s+by\s+(\d{1,3})\s*(?:%|percent)?",
            lowered,
        )
        if vol_down_delta:
            delta = max(0, min(100, int(vol_down_delta.group(1))))
            return RouteResult(
                route=RouteType.REFLEX,
                intent="audio.volume",
                args={"action": "down", "delta": delta},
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
            r"(?:louder|make\s+it\s+louder|(?:turn|volume)\s+(?:up|louder)|(?:turn|bring)\s+(?:it|that|this)\s+up|(?:turn\s+up|increase|raise)\s+(?:the\s+)?(?:volume|sound|audio)|turn\s+(?:the\s+)?(?:volume|sound|audio)\s+up)",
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
            r"(?:quieter|softer|make\s+it\s+(?:quieter|softer)|(?:turn|volume)\s+(?:down|quieter|softer)|(?:turn|bring)\s+(?:it|that|this)\s+down|(?:turn\s+down|decrease|lower)\s+(?:the\s+)?(?:volume|sound|audio)|turn\s+(?:the\s+)?(?:volume|sound|audio)\s+down)",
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

    @staticmethod
    def _looks_like_prose_clause(target: str) -> bool:
        words = (target or "").strip().split()
        if len(words) < 4:
            return False
        return bool(
            re.search(
                r"\b(?:is|are|was|were|be|been|thrive|thrives|depend|depends|reveal|reveals|"
                r"mean|means|work|works|seem|seems|happen|happens|help|helps|remain|remains|"
                r"cause|causes|require|requires|on|of)\b",
                target,
                re.IGNORECASE,
            )
        )

    def _match_window(self, normalized: str, raw_text: str) -> RouteResult | None:
        for intent, pattern in _WINDOW_VERB_PATTERNS:
            m = pattern.match(normalized)
            if not m:
                continue
            if intent == "window.snap":
                target = m.group(1).strip()
                direction = m.group(2).lower()
                if self._looks_like_prose_clause(target):
                    continue
                args: dict[str, Any] = {"target": target, "direction": direction}
            else:
                target = m.group(1).strip()
                if self._looks_like_prose_clause(target):
                    continue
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

    def _match_mail(self, lowered: str, normalized: str, raw_text: str) -> RouteResult | None:
        if lowered in {
            "search my emails",
            "search emails",
            "search my email",
            "search my mail",
            "find in my emails",
            "find emails",
            "look in my emails",
        }:
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.mail_search",
                args={"prompt": "What subject, keyword, or sender should I search for in your emails?"},
                confidence=0.88,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        from_match = re.match(
            r"^(?:(?:any|check|search|find|show|get|do\s+i\s+have\s+any)\s+(?:my\s+|new\s+|recent\s+)?)?"
            r"(?:e-?mails?|mails?|messages?)\s+from\s+(.+)$",
            normalized,
            re.IGNORECASE,
        )
        if from_match:
            sender = from_match.group(1).strip().rstrip("?.!")
            if sender:
                return RouteResult(
                    route=RouteType.REFLEX,
                    intent="mail.search",
                    args={"sender": sender, "query": ""},
                    confidence=0.95,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )

        search_match = re.match(
            r"^(?:search\s+(?:my\s+)?(?:e-?mails?|mail|inbox)\s+(?:for|about)|"
            r"(?:find|look)\s+(?:in\s+(?:my\s+)?(?:e-?mails?|mail|inbox)|(?:e-?mails?|mails?))\s+(?:for|about))\s+(.+)$",
            normalized,
            re.IGNORECASE,
        )
        if search_match:
            query = search_match.group(1).strip().rstrip("?.!")
            if query:
                return RouteResult(
                    route=RouteType.REFLEX,
                    intent="mail.search",
                    args={"query": query, "sender": ""},
                    confidence=0.95,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )

        if re.match(
            r"^(?:check|summarize|summarise|read|show|get|any|what(?:'s|\s+is)\s+in)\s+"
            r"(?:(?:my|the)\s+)?(?:(?:pc|laptop|computer)(?:'s)?\s+)?(?:(?:recent|latest|new|unread)\s+)?(?:e-?mails?|mail|inbox)"
            r"(?:\s+(?:and\s+summarize(?:\s+them)?|summary))?$",
            lowered,
        ) or lowered in {
            "latest emails",
            "recent emails",
            "unread emails",
            "new emails",
            "any new emails",
            "mail summary",
            "email summary",
            "check inbox",
            "check mail",
            "check emails",
            "read inbox",
        }:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="mail.summary",
                args={"limit": 5},
                confidence=0.94,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        return None

    def _match_local_rag(self, lowered: str, normalized: str, raw_text: str) -> RouteResult | None:
        if lowered in {
            "reindex",
            "re-index",
            "rebuild the index",
            "refresh the index",
            "update the index",
            "index my documents",
            "index my files",
            "index local files",
            "index documents",
            "refresh document index",
            "refresh my documents",
            "rebuild document index",
            "rebuild rag index",
            "rebuild local index",
        } or re.fullmatch(
            r"(?:(?:re)?index|refresh|rebuild|update)\s+(?:(?:my|the|all)\s+)?(?:(?:pc|laptop|computer)(?:'s)?\s+)?(?:local\s+)?(?:documents?|files|notes|docs|rag(?:\s+index)?|document\s+index|index)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="rag.index",
                confidence=0.96,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:search|check|find\s+in|look\s+in)\s+(?:(?:my|the)\s+)?(?:(?:pc|laptop|computer)(?:'s)?\s+)?(?:documents|files|notes|docs)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.rag_search",
                args={"prompt": "What would you like me to search for in your local documents?"},
                confidence=0.88,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        rag_prefix = re.match(
            r"^(?:(?:search|check|scan)\s+(?:(?:my|the)\s+)?(?:(?:pc|laptop|computer)(?:'s)?\s+)?(?:documents|files|notes|docs)\s+(?:for|about)|"
            r"(?:find|look)\s+in\s+(?:(?:my|the)\s+)?(?:(?:pc|laptop|computer)(?:'s)?\s+)?(?:documents|files|notes|docs)\s+(?:for|about)?)\s+(.+)$",
            normalized,
            re.IGNORECASE,
        )
        if rag_prefix:
            query = rag_prefix.group(1).strip()
            if query:
                return RouteResult(
                    route=RouteType.REFLEX,
                    intent="rag.search",
                    args={"query": query},
                    confidence=0.94,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )

        rag_mid = re.match(
            r"^(?:find|search)\s+(.+?)\s+in\s+(?:(?:my|the)\s+)?(?:(?:pc|laptop|computer)(?:'s)?\s+)?(?:documents|files|notes|docs)$",
            normalized,
            re.IGNORECASE,
        )
        if rag_mid:
            query = rag_mid.group(1).strip()
            if query:
                return RouteResult(
                    route=RouteType.REFLEX,
                    intent="rag.search",
                    args={"query": query},
                    confidence=0.93,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )
        return None

    def _match_memory_and_tasks(self, lowered: str, normalized: str, raw_text: str) -> RouteResult | None:
        # Bare empty-target memory / task commands -> prompt clearly without mutating store
        if lowered in {"remember", "remember that", "remember this", "save fact", "save memory", "save to memory"}:
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.memory_save",
                args={"prompt": "What would you like me to remember?"},
                confidence=0.88,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {"forget", "forget that", "forget about", "delete memory", "delete fact"}:
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.memory_forget",
                args={"prompt": "What would you like me to forget?"},
                confidence=0.88,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {"recall", "search memory"}:
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.memory_recall",
                args={"prompt": "What topic would you like me to check in memory?"},
                confidence=0.86,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {"add task", "new task", "create task", "remind me", "remind me to"}:
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.task_add",
                args={"prompt": "What task would you like me to add?"},
                confidence=0.88,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {"complete task", "finish task", "done task", "mark task done"}:
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.task_complete",
                args={"prompt": "Which task would you like me to mark done?"},
                confidence=0.88,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # Memory save: "remember that ...", "remember my X is Y", "save fact ..."
        save_match = re.match(
            r"^(?:remember\s+that|remember|save\s+fact|save\s+to\s+memory|save\s+memory)\s+(.+)$",
            normalized,
            re.IGNORECASE,
        )
        if save_match:
            body = save_match.group(1).strip()
            if re.match(r"^(?:not|never)\s+to\b", body, re.IGNORECASE):
                return None
            if not body:
                return RouteResult(
                    route=RouteType.AMBIGUOUS,
                    intent="ambiguous.memory_save",
                    args={"prompt": "What would you like me to remember?"},
                    confidence=0.85,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )
            kv_match = re.match(
                r"^(?:that\s+)?(?:my\s+)?([^,;:.!?]{1,60}?)\s+(?:is|are|=)\s+(.+)$",
                body,
                re.IGNORECASE,
            )
            explicit_kv = False
            if kv_match and len(kv_match.group(1).split()) <= 6:
                key = kv_match.group(1).strip()
                value = kv_match.group(2).strip()
                explicit_kv = True
            else:
                words = body.split()
                key = " ".join(words[:6])[:48].strip()
                value = body
            return RouteResult(
                route=RouteType.REFLEX,
                intent="memory.save",
                args={
                    "key": key,
                    "value": value,
                    "category": "preference" if "favorite" in key.lower() or "prefer" in body.lower() else "general",
                    "explicit_kv": explicit_kv,
                },
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # Session resume: "continue what we were doing", "where did we leave off"
        if re.fullmatch(
            r"(?:continue\s+(?:what\s+we\s+were\s+doing|where\s+we\s+left\s+off|our\s+(?:last\s+)?session|last\s+session)|"
            r"(?:resume|pick\s+up)\s+(?:what\s+we\s+were\s+doing|where\s+we\s+left\s+off|last\s+session)|"
            r"where\s+did\s+we\s+leave\s+off|what\s+were\s+we\s+(?:doing|working\s+on|talking\s+about)|"
            r"(?:recap|summarize)\s+(?:what\s+we\s+were\s+doing|our\s+last\s+(?:session|conversation)))",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="memory.resume",
                args={},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # Memory recall: "what do you remember", "what do you remember about <topic>"
        if re.fullmatch(
            r"(?:what\s+do\s+you\s+remember|show\s+(?:my\s+)?memor(?:y|ies)|list\s+(?:my\s+)?memor(?:y|ies)|show\s+(?:my\s+)?facts|list\s+(?:my\s+)?facts)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="memory.recall",
                args={"query": ""},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        recall_topic = re.match(
            r"^(?:what\s+do\s+you\s+remember\s+about|recall|search\s+memory\s+for)\s+(.+)$",
            normalized,
            re.IGNORECASE,
        )
        if recall_topic:
            topic = recall_topic.group(1).strip()
            return RouteResult(
                route=RouteType.REFLEX,
                intent="memory.recall",
                args={"query": topic},
                confidence=0.94,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # Memory forget: "forget <topic>", "forget about <topic>", "delete memory <topic>"
        forget_match = re.match(
            r"^(?:forget\s+(?:that\s+|about\s+)?|delete\s+(?:memory|fact)\s+)(.+)$",
            normalized,
            re.IGNORECASE,
        )
        if forget_match:
            topic = forget_match.group(1).strip()
            if not topic:
                return RouteResult(
                    route=RouteType.AMBIGUOUS,
                    intent="ambiguous.memory_forget",
                    args={"prompt": "What would you like me to forget?"},
                    confidence=0.85,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )
            return RouteResult(
                route=RouteType.REFLEX,
                intent="memory.forget",
                args={"topic": topic},
                confidence=0.94,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # Tasks list: "list tasks", "show tasks", "what are my tasks"
        if re.fullmatch(
            r"(?:list\s+(?:my\s+)?tasks|show\s+(?:my\s+)?tasks|what\s+are\s+(?:my\s+)?tasks|my\s+tasks|open\s+tasks)",
            lowered,
        ):
            return RouteResult(
                route=RouteType.REFLEX,
                intent="task.list",
                args={},
                confidence=0.96,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # Tasks add: "add task <title>", "remind me to <title>"
        add_task_match = re.match(
            r"^(?:add\s+(?:a\s+)?task|create\s+(?:a\s+)?task|new\s+task|remind\s+me\s+to)\s+(.+)$",
            normalized,
            re.IGNORECASE,
        )
        if add_task_match:
            raw_title = add_task_match.group(1).strip()
            due_hint = ""
            due_re = re.match(
                r"^(.+?)\s+\b(today|tomorrow|tonight|this evening|this afternoon|by\s+\S+|at\s+\d+(?::\d+)?(?:\s*(?:am|pm))?)$",
                raw_title,
                re.IGNORECASE,
            )
            if due_re and due_re.group(1).strip():
                raw_title = due_re.group(1).strip()
                due_hint = due_re.group(2).strip()
            return RouteResult(
                route=RouteType.REFLEX,
                intent="task.add",
                args={"title": raw_title, "due_hint": due_hint},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # Tasks complete: "complete task <id/title>", "finish task <id/title>", "mark task <id/title> done"
        complete_match = re.match(
            r"^(?:(?:complete|finish)\s+(?:the\s+)?task|mark\s+(?:the\s+)?task|done\s+task)\s+(.+?)(?:\s+(?:as\s+)?done|\s+complete[d]?)?$",
            normalized,
            re.IGNORECASE,
        )
        if complete_match:
            target = re.sub(r"^(?:#|number\s+)", "", complete_match.group(1).strip(), flags=re.IGNORECASE).strip()
            if not target:
                return RouteResult(
                    route=RouteType.AMBIGUOUS,
                    intent="ambiguous.task_complete",
                    args={"prompt": "Which task would you like me to mark done?"},
                    confidence=0.85,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )
            return RouteResult(
                route=RouteType.REFLEX,
                intent="task.complete",
                args={"target": target},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        return None

    _WEEKDAY_MAP = {
        "mon": 0, "monday": 0,
        "tue": 1, "tues": 1, "tuesday": 1,
        "wed": 2, "wednesday": 2,
        "thu": 3, "thurs": 3, "thursday": 3,
        "fri": 4, "friday": 4,
        "sat": 5, "saturday": 5,
        "sun": 6, "sunday": 6,
    }
    _MONTH_MAP = {
        "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
        "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
        "jul": 7, "july": 7, "aug": 8, "august": 8,
        "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10,
        "nov": 11, "november": 11, "dec": 12, "december": 12,
    }

    def _resolve_calendar_date(self, raw_expr: str) -> str | None:
        clean = re.sub(r"\s+", " ", (raw_expr or "").strip().lower()).strip(",.")
        if not clean:
            return None
        today_d = self._now_fn().date()
        if clean == "today":
            return today_d.isoformat()
        if clean == "tomorrow":
            return (today_d + timedelta(days=1)).isoformat()
        if clean == "yesterday":
            return (today_d - timedelta(days=1)).isoformat()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", clean):
            try:
                return datetime.strptime(clean, "%Y-%m-%d").strftime("%Y-%m-%d")
            except ValueError:
                return None

        wd_m = re.fullmatch(
            r"(?:(next|this)\s+)?(mon(?:day)?|tue(?:s|sday)?|wed(?:nesday)?|thu(?:rs|rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)",
            clean,
        )
        if wd_m:
            mod = wd_m.group(1) or ""
            target_wd = self._WEEKDAY_MAP[wd_m.group(2)]
            delta = (target_wd - today_d.weekday()) % 7
            if mod == "next" and delta == 0:
                delta = 7
            return (today_d + timedelta(days=delta)).isoformat()

        m1 = re.fullmatch(
            r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?",
            clean,
        )
        if m1:
            month = self._MONTH_MAP[m1.group(1)]
            day = int(m1.group(2))
            year = int(m1.group(3)) if m1.group(3) else today_d.year
            try:
                return datetime(year, month, day).strftime("%Y-%m-%d")
            except ValueError:
                return None

        m2 = re.fullmatch(
            r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:,?\s+(\d{4}))?",
            clean,
        )
        if m2:
            day = int(m2.group(1))
            month = self._MONTH_MAP[m2.group(2)]
            year = int(m2.group(3)) if m2.group(3) else today_d.year
            try:
                return datetime(year, month, day).strftime("%Y-%m-%d")
            except ValueError:
                return None
        return None

    @staticmethod
    def _format_time_token(raw_time: str) -> str:
        t = re.sub(r"\s+", "", (raw_time or "").strip().lower())
        m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(am|pm)?", t)
        if not m:
            return raw_time.strip()
        hr = int(m.group(1))
        mn = int(m.group(2) or "0")
        ap = (m.group(3) or "").upper()
        if mn > 59 or hr > 23:
            return raw_time.strip()
        if ap:
            return f"{hr}:{mn:02d} {ap}"
        return f"{hr:02d}:{mn:02d}"

    def _match_calendar(self, lowered: str, normalized: str, raw_text: str) -> RouteResult | None:
        if re.match(r"^(?:don'?t|do\s+not|never|not)\b", lowered):
            return None

        if lowered in {"mark meeting", "mark a meeting", "add meeting", "add a meeting", "schedule meeting", "schedule a meeting", "book a meeting"}:
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.calendar_add",
                args={"prompt": "What date and title would you like for the meeting?"},
                confidence=0.88,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if lowered in {"cancel meeting", "cancel a meeting", "delete meeting", "delete a meeting", "remove meeting"}:
            return RouteResult(
                route=RouteType.AMBIGUOUS,
                intent="ambiguous.calendar_delete",
                args={"prompt": "Which meeting would you like me to cancel?"},
                confidence=0.88,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # List / check meetings: "what meetings do i have ...", "show my meetings", "check my calendar"
        list_m = re.fullmatch(
            r"(?:what\s+meetings\s+do\s+i\s+have|any\s+meetings(?:\s+scheduled)?|"
            r"(?:show|list|check|read|get)\s+(?:my\s+|all\s+|upcoming\s+)?meetings|"
            r"(?:show|check|open|read)\s+my\s+calendar)"
            r"(?:\s+(?:on|for)\s+(.+)|\s+(today|tomorrow|this\s+week))?",
            lowered,
        )
        if list_m:
            raw_scope = (list_m.group(1) or list_m.group(2) or "").strip()
            today_iso = self._now_fn().date().isoformat()
            scope = "upcoming"
            date_iso = ""
            if raw_scope == "today":
                scope = "today"
                date_iso = today_iso
            elif raw_scope == "tomorrow":
                scope = "tomorrow"
                date_iso = (self._now_fn().date() + timedelta(days=1)).isoformat()
            elif raw_scope == "this week":
                scope = "week"
            elif raw_scope:
                resolved = self._resolve_calendar_date(raw_scope)
                if resolved:
                    scope = "date"
                    date_iso = resolved
            return RouteResult(
                route=RouteType.REFLEX,
                intent="calendar.list",
                args={"scope": scope, "date_iso": date_iso},
                confidence=0.96,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        # Cancel / delete meeting
        del_m = re.match(
            r"^(?:cancel|delete|remove)\s+(?:the\s+|my\s+|a\s+)?meeting(?:\s+(?:called|named|titled|about))?\s+(.+)$",
            normalized,
            re.IGNORECASE,
        )
        if del_m:
            target = re.sub(r"^(?:#|number\s+)", "", del_m.group(1).strip(), flags=re.IGNORECASE).strip()
            if target:
                return RouteResult(
                    route=RouteType.REFLEX,
                    intent="calendar.delete",
                    args={"target": target},
                    confidence=0.95,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )

        # Add / schedule / mark meeting
        add_m = re.match(
            r"^(?:mark|add|create|schedule|book|set)\s+(?:a\s+|an\s+|the\s+)?(?:meeting|event|appointment|call)\b(.*)$",
            normalized,
            re.IGNORECASE,
        )
        if add_m:
            rest = add_m.group(1).strip()
            if not rest:
                return RouteResult(
                    route=RouteType.AMBIGUOUS,
                    intent="ambiguous.calendar_add",
                    args={"prompt": "What date and title would you like for the meeting?"},
                    confidence=0.88,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )

            date_iso = ""
            time_str = ""

            # Extract explicit time token ("at 3pm", "at 10:30 am", "14:00")
            t_m = re.search(
                r"(?:\bat\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm))|\bat\s+(\d{1,2}:\d{2})|\b(\d{1,2}:\d{2}\s*(?:am|pm)?|\d{1,2}\s*(?:am|pm)))\b",
                rest,
                re.IGNORECASE,
            )
            if t_m:
                raw_t = t_m.group(1) or t_m.group(2) or t_m.group(3) or ""
                time_str = self._format_time_token(raw_t)
                rest = (rest[: t_m.start()] + " " + rest[t_m.end() :]).strip()
                rest = re.sub(r"\s+", " ", rest)

            # Extract date expression ("on 2026-12-20", "on Dec 20", "tomorrow", "next Friday", etc.)
            date_patterns = (
                r"(?:\bon\s+|\bfor\s+)?(\d{4}-\d{2}-\d{2})\b",
                r"(?:\bon\s+|\bfor\s+)?(\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?)\b",
                r"(?:\bon\s+|\bfor\s+)?(\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:,?\s+\d{4})?)\b",
                r"(?:\bon\s+|\bfor\s+)?(\b(?:today|tomorrow|yesterday)\b)",
                r"(?:\bon\s+|\bfor\s+)?(\b(?:(?:next|this)\s+)?(?:mon(?:day)?|tue(?:s|sday)?|wed(?:nesday)?|thu(?:rs|rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)\b)",
            )
            for pat in date_patterns:
                dm = re.search(pat, rest, re.IGNORECASE)
                if dm:
                    candidate = self._resolve_calendar_date(dm.group(1))
                    if candidate:
                        date_iso = candidate
                        rest = (rest[: dm.start()] + " " + rest[dm.end() :]).strip()
                        rest = re.sub(r"\s+", " ", rest)
                        break

            title = re.sub(
                r"^(?:called|named|titled|about|regarding|for|with|to)\s+",
                "",
                rest,
                flags=re.IGNORECASE,
            ).strip(" ,.-")
            if not title:
                return RouteResult(
                    route=RouteType.AMBIGUOUS,
                    intent="ambiguous.calendar_add",
                    args={"prompt": "What should I title that meeting?"},
                    confidence=0.86,
                    normalized_text=normalized,
                    raw_text=raw_text,
                )
            if not date_iso:
                date_iso = self._now_fn().date().isoformat()
            return RouteResult(
                route=RouteType.REFLEX,
                intent="calendar.add",
                args={"date_iso": date_iso, "time_str": time_str, "title": title},
                confidence=0.95,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        return None
