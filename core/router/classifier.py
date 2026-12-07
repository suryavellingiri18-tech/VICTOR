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

_CONFIRM_YES = frozenset({"yes", "y", "confirm", "do it", "go ahead", "proceed", "sure", "ok", "okay"})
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
    text = normalize_number_words(text)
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

        num_sel = re.fullmatch(r"(?:(?:number|option|choice)\s+|#)?([1-9])", lowered)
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

        # 1b. Persistent memory & personal task reflexes (checked before compound splitter)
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

        if lowered in {
            "what's playing",
            "whats playing",
            "what is playing",
            "what's currently playing",
            "whats currently playing",
            "what is currently playing",
            "what song is playing",
            "what song is this",
            "what track is playing",
            "what track is this",
            "what music is playing",
            "what audio is playing",
            "now playing",
            "current song",
            "current track",
            "currently playing",
            "what am i listening to",
        }:
            return RouteResult(
                route=RouteType.REFLEX,
                intent="media.now_playing",
                confidence=0.98,
                normalized_text=normalized,
                raw_text=raw_text,
            )

        if re.fullmatch(
            r"(?:mute(?:\s+(?:the\s+)?(?:volume|audio|sound|mic|system))?|"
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
            r"(?:unmute(?:\s+(?:the\s+)?(?:volume|audio|sound|mic|system))?|"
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
