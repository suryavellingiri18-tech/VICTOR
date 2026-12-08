"""VICTOR — Lightweight Stdlib-Only Conversational Live Knowledge Lookup.

Exclusion-based world-knowledge web lookup with conversational follow-up query
rewriting and stopword/pronoun guards:
- Searches any world topic (people, living/non-living things, places, teams,
  products, movies, events, concepts) unless excluded as small talk, coding/
  math/translation/creative drafting, local/device/personal queries, or
  unresolved bare pronouns/stopwords.
- Rewrites pronoun and short implicit follow-ups using active conversation topic.
- Combines deduplicated DuckDuckGo web snippets + Wikipedia summary/infobox
  (up to ~1,400 chars total, <= 2.5s timeout). Falls back silently offline.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
import html
import json
import logging
import re
import threading
import time
from typing import Any, Callable, Sequence
import urllib.parse
import urllib.request

logger = logging.getLogger("victor.llm.live_lookup")

_DEFAULT_LIVE_TIMEOUT_S = 1.5
_DEFAULT_CACHE_TTL_S = 300.0
_CACHE_LOCK = threading.Lock()
# Maps (scope_id, normalized_query) -> (monotonic_ts, cached_snippet)
_LOOKUP_CACHE: dict[tuple[str | int, str], tuple[float, str]] = {}

ALLOWED_LIVE_LOOKUP_SOURCES = frozenset({"user", "hud", "hud_voice", "voice", "text"})


def is_source_allowed_for_live_lookup(source: str) -> bool:
    """Only interactive user sources may trigger live external search (never mail, call, or local_rag)."""
    clean = (source or "user").strip().lower() or "user"
    return clean in ALLOWED_LIVE_LOOKUP_SOURCES


def clear_live_lookup_cache() -> None:
    """Clear the in-memory live lookup TTL cache."""
    with _CACHE_LOCK:
        _LOOKUP_CACHE.clear()


def _normalize_cache_key(search_query: str) -> str:
    return " ".join((search_query or "").lower().split())

_SMALL_TALK_RE = re.compile(
    r"^(?:(?:hi+|hello+|hey+|yo+|hiya|howdy|sup|greetings|good\s+(?:morning|afternoon|evening|night)|"
    r"gm|gn|thanks(?:\s+(?:a\s+lot|so\s+much|again))?|thank\s+you(?:\s+(?:very\s+much|so\s+much))?|thx|ty|cheers|"
    r"bye+|goodbye|see\s+(?:you|ya)(?:\s+later)?|take\s+care|later|cya|"
    r"how\s+(?:are\s+you(?:\s+doing)?|is\s+it\s+going|do\s+you\s+do)|what(?:'s|s)\s+up|"
    r"nice\s+to\s+meet\s+you|ok(?:ay)?|k+|cool|nice|great|awesome|alright|all\s+right|"
    r"sounds\s+good|got\s+it|understood|noted|sure|yes|yeah|yep|nope|no|maybe|please|"
    r"sorry|excuse\s+me|pardon|never\s*mind|nothing|none)"
    r"(?:\s+(?:victor|please|buddy|mate|bro|friend))?)[!.,?\s]*$",
    re.IGNORECASE,
)

_LEADING_GREETING_RE = re.compile(
    r"^(?:hi+|hello+|hey+|yo+|good\s+(?:morning|afternoon|evening))(?:\s+victor)?[,!\s]+",
    re.IGNORECASE,
)

_SELF_OR_LOCAL_RE = re.compile(
    r"(?:\b(?:who\s+are\s+you|who\s+is\s+victor|what\s+(?:is\s+your\s+name|can\s+you\s+do|are\s+you)|"
    r"(?:tell\s+me\s+)?about\s+(?:yourself|you|victor|me|myself)|"
    r"who\s+am\s+i|where\s+am\s+i(?:\s+located)?|what\s+is\s+my\s+(?:name|location)|"
    r"what(?:'s| is)\s+playing|currently\s+playing|(?:which|what)\s+(?:song|track|app|window|tab)\b|"
    r"\bdid\s+i\s+(?:just\s+)?(?:ask|say|check|open|play|run|tell)\b|"
    r"my\s+(?:laptop|pc|computer|desktop|gpu|cpu|ram|memory|system|specs|hardware|"
    r"battery|volume|audio|screen|display|window|windows|wifi|wi-fi|network|"
    r"tasks|file|files|folder|folders|directory|directories|document|documents|doc|docs|"
    r"email|emails|mail|mails|inbox|"
    r"note|notes|reminders|alarms|timers|schedule|project|budget|code|workspace)|"
    r"(?:read|open|inspect|list|show|write|save|create|search|check|summarize|summarise|"
    r"resize|crop|vectorize|transcribe|reframe|convert|edit|adjust)\s+"
    r"(?:(?:the|a|my|this|recent|latest|new|unread)\s+)*"
    r"(?:file|files|folder|folders|directory|directories|document|documents|email|emails|mail|mails|inbox|"
    r"image|images|photo|photos|picture|pictures|png|jpg|jpeg|webp|svg|video|videos|mp4|mov)\b|"
    r"(?:self[- ]?dev|git\s+(?:branch|status)|prepare\s+(?:a\s+)?branch|apply\s+patch)\b|"
    r"battery\s+(?:status|level|percentage)|(?:turn\s+(?:up|down)|adjust|set|check)\s+(?:the\s+)?(?:volume|sound|brightness)|"
    r"set\s+(?:an?\s+)?(?:alarm|timer)|"
    r"lock\s+(?:workstation|screen|pc)|screen\s+ready|"
    r"(?:open|launch|close|minimize|minimise|maximize|maximise|snap|focus)\s+(?:the\s+)?"
    r"(?:window|windows|chrome|brave|notepad|calculator|terminal|powershell|explorer|spotify|vscode|app|tools)\b|"
    r"system\s+status|runtime\s+status|victor\s+status|health\s+check|"
    r"what(?:'s|\s+is)\s+(?:today(?:'s)?\s+)?date|what\s+day\s+is\s+(?:it|today)|"
    r"continue\s+what\s+we\s+were\s+doing|where\s+did\s+we\s+leave\s+off|what\s+did\s+we)\b"
    r"|^(?:check\s+)?(?:battery|volume|brightness|mute|unmute)[!.,?\s]*$"
    r"|\b(?:what(?:'s|\s+is)\s+(?:the\s+)?(?:current\s+)?time|time\s+is\s+it)\s*\??$)",
    re.IGNORECASE,
)

_CODING_OR_MATH_RE = re.compile(
    r"(?:\b(?:python|javascript|typescript|java|c\+\+|c#|rust|golang|sql|html|css|react|vite|nodejs|node\.js|"
    r"recursion|iteration|algorithm|data\s+structure|big\s+o|linked\s+list|binary\s+tree|binary\s+search|"
    r"code|coding|programming|program|script|function|class|regex|refactor|debug|debugging|"
    r"stack\s+trace|traceback|syntax\s+error|exception|compile|compiler|"
    r"unit\s*tests?|unittest|pytest|run\s+tests?|dockerfile|git\s+(?:commit|push|pull|merge|rebase|branch)|"
    r"calculate|compute|evaluate|solve|math|mathematics|equation|sqrt|square\s+root|matrix|integral|derivative|"
    r"factorial|fibonacci|algebra|calculus|percent(?:age)?\s+of|"
    r"translate|translation)\b"
    r"|\bhow\s+(?:do\s+you|to)\s+say\b.*\bin\s+[a-z]+\b"
    r"|\b(?:write|create|build|implement|fix|optimize)\s+(?:a|an|the|some)?\s*(?:simple|complex|quick|basic)?\s*"
    r"(?:program|script|code|function|class|method|loop|query|regex|api)\b"
    r"|^(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:draft|compose|write|rewrite|paraphrase|proofread)\s+"
    r"(?:me\s+)?(?:an?\s+|the\s+|this\s+|my\s+|some\s+)?(?:email|mail|letter|message|essay|poem|story|haiku|"
    r"speech|cover\s+letter|resume|cv|caption|tweet|post|paragraph|summary|notes|script|song|lyrics|"
    r"joke|riddle|apology|invitation|bio|blog|article)\b"
    r"|\b(?:tell\s+me\s+a\s+joke)\b"
    r"|\d+(?:\.\d+)?\s*(?:[+\-*/^%×÷]|times|plus|minus|divided\s+by|multiplied\s+by)\s*\d+)",
    re.IGNORECASE,
)

_PUBLIC_ROLE_RE = re.compile(
    r"\b(?:minister|cm|(?<!\d)(?<!\d\s)pm|governor|president|ceo|mla|mp|"
    r"cabinet|election|collector|mayor|captain|coach|founder|chairman|director|"
    r"chief\s+minister|prime\s+minister)\b",
    re.IGNORECASE,
)

_WHO_OR_ROLE_QUERY_RE = re.compile(
    r"\b(?:who\s+(?:is|are|was|were|'s)|whose|incumbent|officeholder|"
    r"minister|cm|(?<!\d)(?<!\d\s)pm|chief\s+minister|prime\s+minister|"
    r"governor|president|ceo|founder|captain|coach|mayor|collector|chairman|director)\b",
    re.IGNORECASE,
)

_DYNAMIC_QUERY_RE = re.compile(
    r"\b(?:latest|recent|news|headlines|today|yesterday|price|rate|cost|mrp|"
    r"stock|share|score|match|won|winner|weather|election|usd|inr|gold|silver|bitcoin|"
    r"captain|coach|squad|roster|ipl|rtx|specs|specifications|release|launched|standings|ranking)\b",
    re.IGNORECASE,
)

_PRONOUN_OR_DEICTIC_RE = re.compile(
    r"\b(?:he|him|his|himself|she|her|hers|herself|they|them|their|theirs|themselves|"
    r"it|its|itself|this|that|there)\b",
    re.IGNORECASE,
)

_PERSONAL_PRONOUN_RE = re.compile(r"\b(?:he|him|his|himself|she|her|hers|herself)\b", re.IGNORECASE)

_FOLLOWUP_CONTINUATION_RE = re.compile(
    r"^(?:tell\s+me\s+more|more(?:\s+(?:details?|info(?:rmation)?|about\s+(?:it|that|this|him|her|them)))?|"
    r"details?(?:\s+please)?|go\s+on|continue|elaborate(?:\s+more)?|explain\s+more|anything\s+else|what\s+else)[!.,?\s]*$",
    re.IGNORECASE,
)

_FOLLOWUP_ABOUT_PRONOUN_RE = re.compile(
    r"^(?:(?:tell\s+me\s+|what\s+|how\s+)?about\s+|(?:who|what)\s+(?:is|are|was|were)\s+|and\s+)?"
    r"(?:he|him|his|she|her|they|them|their|it|its|this|that|this\s+topic|that\s+topic)[!.,?\s]*$",
    re.IGNORECASE,
)

_FOLLOWUP_POSSESSIVE_RE = re.compile(
    r"^(?:(?:what|who|where|when)\s+(?:is|are|was|were)\s+)?(?:his|her|their|its)\s+(.+?)[!.,?\s]*$",
    re.IGNORECASE,
)

_BARE_ATTR_WORDS = (
    r"prices?|costs?|rates?|mrp|specs|specifications?|features?|"
    r"release\s+date|launch\s+date|captains?|coach(?:es)?|owners?|squad|roster|players?|"
    r"trophies|titles|history|origins?|founded|founders?|ceo|leaders?|headquarters|hq|"
    r"locations?|distances?|population|climate|pincode|pin\s+code|famous\s+for|"
    r"attractions?|best\s+time|height|age|birthday|born|nationality|"
    r"spouse|wife|husband|family|parents|education|party|net\s+worth|salary|"
    r"films?|movies?|filmography|songs?|career|biography|bio|awards?|habitat|diet|"
    r"lifespan|mileage|engine|variants?|colors?|reviews?|ratings?|timings?|schedule|"
    r"next\s+match|last\s+match|results?"
)

_ATTR_MODIFIER_WORDS = frozenset({
    "famous", "popular", "best", "top", "latest", "recent", "upcoming", "new",
    "old", "first", "last", "next", "current", "real", "full", "total", "early",
    "major", "notable", "hit", "all",
})

_ATTR_NOUN_TOKENS = frozenset({
    "price", "prices", "cost", "rate", "rates", "mrp", "spec", "specs", "specification",
    "specifications", "feature", "features", "release", "launch", "date", "captain",
    "captains", "coach", "coaches", "owner", "owners", "squad", "roster", "player",
    "players", "trophy", "trophies", "title", "titles", "history", "origin", "origins",
    "founded", "founder", "founders", "ceo", "leader", "leaders", "headquarters", "hq",
    "location", "locations", "distance", "distances", "population", "climate", "pincode",
    "pin", "code", "attractions", "height", "age", "birthday", "born", "nationality",
    "spouse", "wife", "husband", "family", "parents", "education", "party", "net",
    "worth", "salary", "film", "films", "movie", "movies", "filmography", "song",
    "songs", "career", "biography", "bio", "award", "awards", "habitat", "diet",
    "lifespan", "mileage", "engine", "variant", "variants", "color", "colors",
    "review", "reviews", "rating", "ratings", "timing", "timings", "schedule",
    "match", "result", "results", "weather", "details", "info", "information",
})

_IMPLICIT_ATTR_FOLLOWUP_RE = re.compile(
    rf"^(?:(?:what(?:'s|\s+is|\s+are)|who(?:'s|\s+is|\s+are)|where(?:'s|\s+is)|how(?:'s|\s+is)?)\s+(?:the\s+)?)?"
    rf"(?:(?:(?:famous|popular|best|top|latest|recent|upcoming|first|last|current|notable)\s+)?(?:{_BARE_ATTR_WORDS})"
    rf"(?:\s+(?:in|for|at|from|on|now|today)\s+[a-z0-9\s.'-]+)?|weather)[!.,?\s]*$",
    re.IGNORECASE,
)

_IMPLICIT_VERB_FOLLOWUP_RE = re.compile(
    r"^(?:when\s+was\s+(?:it\s+)?founded|who\s+founded(?:\s+it)?|how\s+far\s+(?:from\s+\S.*)?|"
    r"distance\s+from\s+(?!.*\bto\b)\S.*|where\s+is\s+(?:it|that|this)\s+located|"
    r"how\s+much\s+does\s+(?:it|that|this)\s+cost)[!.,?\s]*$",
    re.IGNORECASE,
)

_STOPWORDS_AND_PRONOUNS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "have", "has", "had", "can", "could", "will", "would",
    "should", "may", "might", "must", "of", "in", "on", "at", "to", "for", "from",
    "by", "with", "about", "as", "into", "like", "through", "after", "over",
    "between", "out", "against", "during", "without", "before", "under", "around",
    "among", "and", "or", "but", "if", "because", "while", "so", "than", "too",
    "very", "just", "only", "also", "more", "details", "detail", "info", "information",
    "elaborate", "explain", "tell", "me", "please", "anything", "else", "some",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "they", "them", "their", "theirs", "themselves",
    "it", "its", "itself", "this", "that", "these", "those", "there", "here",
})

_NON_ENTITY_STARTERS = frozenset({
    "the", "this", "that", "these", "those", "it", "they", "he", "she", "here",
    "there", "currently", "presently", "today", "according", "based", "live",
    "sorry", "unfortunately", "unable", "unknown", "unavailable", "yes", "no", "in", "on", "as", "for",
})

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_DDG_HTML_SNIPPET_RE = re.compile(
    r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>',
    re.IGNORECASE | re.DOTALL,
)
_DDG_LITE_SNIPPET_RE = re.compile(
    r'<td[^>]*class="[^"]*result-snippet[^"]*"[^>]*>(.*?)</td>',
    re.IGNORECASE | re.DOTALL,
)

_INFOBOX_FIELD_RE = re.compile(
    r"^\s*\|\s*(incumbent|officeholder|acting|leader_name1?|prime_minister|chief_minister|"
    r"president|governor|monarch|chancellor|ceo|chairman|director|party|since|term_start)\s*=\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_REF_BLOCK_RE = re.compile(r"<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/?>|<!--.*?-->", re.IGNORECASE | re.DOTALL)
_WIKILINK_PIPE_RE = re.compile(r"\[\[[^|\]]+\|([^\]]+)\]\]")
_WIKILINK_SIMPLE_RE = re.compile(r"\[\[([^\]]+)\]\]")
_WRAP_TEMPLATE_RE = re.compile(r"\{\{\s*(?:nowrap|small|big|abbr)\s*\|([^{}|]+)(?:\|[^{}]*)?\}\}", re.IGNORECASE)
_START_DATE_RE = re.compile(
    r"\{\{\s*(?:start\s+date(?:\s+and\s+age)?|date)\s*\|(\d{4})\|(\d{1,2})\|(\d{1,2})[^}]*\}\}",
    re.IGNORECASE,
)
_SIMPLE_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
_WIKI_QUERY_PREFIX_RE = re.compile(
    r"^(?:who\s+(?:is|are|was|'s)\s+(?:the\s+)?|what\s+(?:is|are|was)\s+(?:the\s+)?|"
    r"where\s+(?:is|are)\s+(?:the\s+)?|current\s+|incumbent\s+)",
    re.IGNORECASE,
)

_WIKI_USER_AGENT = "VICTOR-Assistant/1.0 (https://localhost/victor)"
_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _strip_leading_greeting(query: str) -> str:
    q = " ".join((query or "").split())
    if not q or _SMALL_TALK_RE.match(q):
        return q
    return _LEADING_GREETING_RE.sub("", q).strip() or q


def _has_meaningful_search_subject(query: str) -> bool:
    """Return False when a query has only stopwords, bare pronouns, or topicless attribute filler."""
    q = " ".join((query or "").split())
    if not q or not re.search(r"[A-Za-z0-9]", q):
        return False
    if _FOLLOWUP_CONTINUATION_RE.match(q) or _FOLLOWUP_ABOUT_PRONOUN_RE.match(q):
        return False
    if _IMPLICIT_ATTR_FOLLOWUP_RE.match(q) or _IMPLICIT_VERB_FOLLOWUP_RE.match(q):
        return False

    cleaned = re.sub(
        r"^(?:tell\s+me\s+about|what\s+about|how\s+about|about|what(?:'s|\s+is|\s+are)|who(?:'s|\s+is|\s+are|\s+was)|"
        r"where(?:'s|\s+is|\s+are)|when\s+(?:was|is|did)|explain(?:\s+about)?|search\s+(?:for\s+)?|look\s+up)\s+",
        "",
        q,
        flags=re.IGNORECASE,
    ).strip(" ?!.,;:'\"")
    tokens = re.findall(r"[A-Za-z0-9]+", cleaned.lower())
    if not tokens:
        return False
    non_stop = [t for t in tokens if t not in _STOPWORDS_AND_PRONOUNS]
    if not non_stop:
        return False
    # Catch unresolved queries such as "who is their captain?" or "its price in India?"
    if _PRONOUN_OR_DEICTIC_RE.search(cleaned):
        # Allow existential "is there <subject>" / "are there <subject>" when non_stop > 1
        if re.search(r"\b(?:is|are|was|were)\s+there\b", q, re.IGNORECASE) and len(non_stop) >= 1:
            return True
        if not re.search(r"\b(?:of|vs|versus)\s+[a-z0-9]+", cleaned, re.IGNORECASE):
            return False
    return True


def is_small_talk_or_excluded(query: str) -> bool:
    """Return True if query should skip live web lookup (small talk, local/device, coding/math/writing)."""
    q = " ".join((query or "").split())
    if not q or not re.search(r"[A-Za-z0-9]", q):
        return True
    if _SMALL_TALK_RE.match(q):
        return True
    stripped = _strip_leading_greeting(q)
    if _SELF_OR_LOCAL_RE.search(stripped) or _CODING_OR_MATH_RE.search(stripped):
        return True
    return False


def needs_live_lookup(query: str, *, source: str = "user") -> bool:
    """Default-ON exclusion-based trigger for allowlisted user sources; blocks mail/call/local_rag."""
    if not is_source_allowed_for_live_lookup(source):
        return False
    q = " ".join((query or "").split())
    if is_small_talk_or_excluded(q):
        return False
    stripped = _strip_leading_greeting(q)
    return _has_meaningful_search_subject(stripped)


def _extract_explicit_subject_from_user_query(query: str) -> str:
    """Extract clean entity/topic from an explicit user turn, ignoring pronouns and bare filler."""
    q = _strip_leading_greeting(query).strip(" ?!.,;:\"")
    if not q or is_small_talk_or_excluded(q) or not _has_meaningful_search_subject(q):
        return ""
    q = expand_locale_abbreviations(q)
    # Strip conversational lead-ins
    topic = re.sub(
        r"^(?:tell\s+me\s+about|what\s+about|how\s+about|about|"
        r"who\s+(?:is|are|was|'s)\s+(?:the\s+)?|"
        r"what\s+(?:is|are|was|'s)\s+(?:the\s+)?|"
        r"where\s+(?:is|are|'s)\s+(?:the\s+)?|"
        r"explain(?:\s+about)?|search\s+(?:for\s+)?|look\s+up)\s+",
        "",
        q,
        flags=re.IGNORECASE,
    ).strip(" ?!.,;:\"")
    # If question was "<attr> of <Entity>" (e.g. "price of RTX 5060", "captain of RCB"), extract <Entity>
    m_of = re.match(rf"^(?:the\s+)?(?:{_BARE_ATTR_WORDS})\s+(?:of|for)\s+(.+)$", topic, re.IGNORECASE)
    if m_of and _has_meaningful_search_subject(m_of.group(1)):
        topic = m_of.group(1).strip()
    return topic if _has_meaningful_search_subject(topic) else ""


def _extract_person_or_entity_from_snippet_or_reply(assistant_reply: str, live_snippet: str = "") -> str:
    """Resolve the concrete person/entity answered for a 'who is ...' or officeholder query."""
    reply = " ".join((assistant_reply or "").split())
    if reply:
        m_lead = re.match(
            r"^([A-Z][A-Za-z.']*(?:\s+[A-Z][A-Za-z.']*){0,4})\s+"
            r"(?:is|was|serves|currently\s+serves|took\s+office|became|leads|captains)\b",
            reply,
        )
        if m_lead:
            cand = m_lead.group(1).strip(" ,.")
            if cand.lower() not in _NON_ENTITY_STARTERS and len(cand) >= 2:
                return cand
        m_tail = re.search(
            r"\b(?:is|was)\s+([A-Z][A-Za-z.']*(?:\s+[A-Z][A-Za-z.']*){1,4})\b(?:[.,;]|$)",
            reply,
        )
        if m_tail:
            cand = m_tail.group(1).strip(" ,.")
            if cand.lower() not in _NON_ENTITY_STARTERS:
                return cand

    snippet = " ".join((live_snippet or "").split())
    if snippet:
        m_info = re.search(
            r"\b(?:Incumbent|Officeholder|Acting|Chief Minister|Prime Minister|President|Governor|Captain|CEO)\s*:\s*([^,|()]+)",
            snippet,
            re.IGNORECASE,
        )
        if m_info:
            cand = m_info.group(1).strip(" ,.")
            if cand and cand.lower() not in _NON_ENTITY_STARTERS:
                return cand
    return ""


def extract_turn_topic(
    user_text: str,
    *,
    resolved_query: str = "",
    assistant_reply: str = "",
    live_snippet: str = "",
    previous_topic: str = "",
) -> str:
    """Determine the updated active conversation topic after a completed turn."""
    q = _strip_leading_greeting(user_text).strip()
    prev = (previous_topic or "").strip()
    if not q:
        return prev

    # Brief small talk or local commands preserve the current world topic
    if _SMALL_TALK_RE.match(q) or _SELF_OR_LOCAL_RE.search(q):
        return prev

    # Substantive coding/math/writing turn clears stale world topic so future follow-ups don't conflate
    if _CODING_OR_MATH_RE.search(q):
        return ""

    is_role_or_who = bool(_WHO_OR_ROLE_QUERY_RE.search(q)) or bool(
        re.match(r"^(?:tell\s+me\s+)?about\s+(?:the\s+)?(?:cm|pm|chief\s+minister|prime\s+minister|governor|president|ceo|minister|captain|coach|founder)\b", q, re.IGNORECASE)
    )
    if is_role_or_who:
        resolved_entity = _extract_person_or_entity_from_snippet_or_reply(assistant_reply, live_snippet)
        if resolved_entity:
            return resolved_entity

    # If user sent a pronoun or bare attribute follow-up on previous_topic (not a role switch), keep previous_topic
    if prev and _is_followup_query(q, prev):
        return prev

    explicit = _extract_explicit_subject_from_user_query(resolved_query or q)
    return explicit or prev


def extract_active_topic_from_history(history: Sequence[Any]) -> str:
    """Recover the latest active world topic from rolling LLMMessage history."""
    if not history:
        return ""
    topic = ""
    pending_user = ""
    for msg in history:
        role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else "")
        content = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else "")
        if role == "user":
            pending_user = str(content or "")
        elif role == "assistant" and pending_user:
            resolved = resolve_followup_query(pending_user, active_topic=topic)
            topic = extract_turn_topic(
                pending_user,
                resolved_query=resolved,
                assistant_reply=str(content or ""),
                previous_topic=topic,
            )
            pending_user = ""
    if pending_user:
        topic = extract_turn_topic(pending_user, previous_topic=topic)
    return topic


def _extract_partial_topic_tokens(active_topic: str) -> list[str]:
    """Return meaningful multi-char tokens from a multi-word active topic for partial-name matching."""
    raw_tokens = re.findall(r"[A-Za-z0-9]+", (active_topic or "").lower())
    if len(raw_tokens) < 2:
        return []
    return [t for t in raw_tokens if len(t) >= 3 and t not in _STOPWORDS_AND_PRONOUNS]


def _rewrite_partial_topic_followup(query: str, active_topic: str) -> str:
    """Anchor partial/last-name follow-ups (e.g. 'vijay', 'vijay films') to multi-word active_topic."""
    topic = " ".join((active_topic or "").split())
    partial_tokens = _extract_partial_topic_tokens(topic)
    if not partial_tokens:
        return ""

    q_clean = re.sub(
        r"^(?:tell\s+me\s+about|what\s+about|how\s+about|about|"
        r"(?:who|what)\s+(?:is|are|was|were)\s+)",
        "",
        query.strip(" ?!.,;:\""),
        flags=re.IGNORECASE,
    ).strip()
    if not q_clean:
        return ""
    if topic.lower() in q_clean.lower():
        return ""

    q_no_poss = re.sub(r"['’]s\b", "", q_clean)
    words = re.findall(r"[A-Za-z0-9]+", q_no_poss.lower())
    if not words:
        return ""

    partial_set = set(partial_tokens)
    matched_partial = [w for w in words if w in partial_set]
    if not matched_partial:
        return ""

    # Every other non-stopword token must be a topic token or known attribute/modifier (not a different person like Sethupathi)
    in_qualifier = False
    for w in words:
        if w in {"in", "for", "at", "from", "on"}:
            in_qualifier = True
            continue
        if in_qualifier:
            continue
        if w in partial_set or w in _STOPWORDS_AND_PRONOUNS or w in _ATTR_NOUN_TOKENS or w in _ATTR_MODIFIER_WORDS:
            continue
        return ""

    # Strip trailing/extra topic-partial tokens and rebuild cleanly around full topic
    non_topic_tail = [
        w for w in re.findall(r"[A-Za-z0-9]+", q_no_poss)
        if w.lower() not in partial_set and w.lower() not in {"about", "tell", "me", "who", "what", "is", "are", "was", "were", "the"}
    ]
    if not non_topic_tail:
        return topic
    return f"{topic} {' '.join(non_topic_tail)}"


def _introduces_explicit_new_subject(query: str, active_topic: str = "") -> bool:
    """Return True when query explicitly names a fresh entity (topic switch)."""
    q = _strip_leading_greeting(query).strip(" ?!.,;")
    if not q:
        return False
    if active_topic and _rewrite_partial_topic_followup(q, active_topic):
        return False
    # "tell me about Pollachi" / "what about CSK" when target is NOT a pronoun/filler
    m_about = re.match(r"^(?:(?:tell\s+me\s+|what\s+|how\s+)?about)\s+(.+)$", q, re.IGNORECASE)
    if m_about:
        target = m_about.group(1).strip()
        return _has_meaningful_search_subject(target) and not _PRONOUN_OR_DEICTIC_RE.search(target)

    # Explicit "of <Entity>" like "captain of RCB", "price of iPhone 16", "cm of tn"
    if re.search(r"\b(?:of|vs|versus)\s+[A-Za-z0-9]{2,}", q, re.IGNORECASE) and not _PRONOUN_OR_DEICTIC_RE.search(q):
        return True

    # If no 3rd-person pronouns AND not an implicit follow-up / continuation, treat as new subject
    if (
        not _PRONOUN_OR_DEICTIC_RE.search(q)
        and not _FOLLOWUP_CONTINUATION_RE.match(q)
        and not _IMPLICIT_ATTR_FOLLOWUP_RE.match(q)
        and not _IMPLICIT_VERB_FOLLOWUP_RE.match(q)
    ):
        return True
    return False


def _is_followup_query(query: str, active_topic: str) -> bool:
    if not active_topic:
        return False
    q = _strip_leading_greeting(query).strip()
    if not q or is_small_talk_or_excluded(q):
        return False
    if _rewrite_partial_topic_followup(q, active_topic):
        return True
    if _introduces_explicit_new_subject(q, active_topic):
        return False
    if (
        _FOLLOWUP_CONTINUATION_RE.match(q)
        or _FOLLOWUP_ABOUT_PRONOUN_RE.match(q)
        or _FOLLOWUP_POSSESSIVE_RE.match(q)
        or _IMPLICIT_ATTR_FOLLOWUP_RE.match(q)
        or _IMPLICIT_VERB_FOLLOWUP_RE.match(q)
    ):
        return True
    if _PRONOUN_OR_DEICTIC_RE.search(q):
        # Avoid hijacking existential questions that already introduce a complete new subject
        if re.search(r"\b(?:is|are|was|were)\s+there\b", q, re.IGNORECASE):
            rest = re.sub(r"^.*?\bthere\b", "", q, count=1, flags=re.IGNORECASE).strip(" ?!.")
            if _has_meaningful_search_subject(rest):
                return False
        return True
    return False


def resolve_followup_query(
    query: str,
    active_topic: str = "",
    history: Sequence[Any] | None = None,
) -> str:
    """Rewrite pronoun, partial-name, or implicit follow-up queries using the active conversation topic."""
    q = " ".join((query or "").split())
    if not q:
        return ""
    if _SMALL_TALK_RE.match(q):
        return q
    stripped = _strip_leading_greeting(q)
    if _SELF_OR_LOCAL_RE.search(stripped) or _CODING_OR_MATH_RE.search(stripped):
        return q

    topic = (active_topic or "").strip()
    if not topic and history:
        topic = extract_active_topic_from_history(history)
    if not topic:
        return q

    if not _is_followup_query(stripped, topic):
        return q

    # 0. Partial/last-name anchoring ("vijay" / "vijay films" -> "C. Joseph Vijay" / "C. Joseph Vijay films")
    anchored = _rewrite_partial_topic_followup(stripped, topic)
    if anchored:
        return anchored

    # 1. Generic elaboration / bare pronoun ("about him", "tell me more", "who is he?") -> topic
    if _FOLLOWUP_CONTINUATION_RE.match(stripped) or _FOLLOWUP_ABOUT_PRONOUN_RE.match(stripped):
        return topic

    # 2. Possessive follow-up ("who is their captain?", "what is its price in India?", "his party?") -> "<topic> <attr>"
    m_poss = _FOLLOWUP_POSSESSIVE_RE.match(stripped)
    if m_poss:
        attr = m_poss.group(1).strip(" ?!.")
        return f"{topic} {attr}" if attr else topic

    # 3. Short implicit attribute follow-up ("price?", "price in India?", "captain?", "films?") -> "<topic> <attr>"
    m_attr = _IMPLICIT_ATTR_FOLLOWUP_RE.match(stripped)
    if m_attr:
        cleaned_attr = re.sub(
            r"^(?:(?:what(?:'s|\s+is|\s+are)|who(?:'s|\s+is|\s+are)|where(?:'s|\s+is)|how(?:'s|\s+is)?)\s+(?:the\s+)?)",
            "",
            stripped,
            flags=re.IGNORECASE,
        ).strip(" ?!.")
        return f"{topic} {cleaned_attr}" if cleaned_attr else topic

    # 4. Short implicit verb follow-up ("when was founded?", "distance from Coimbatore?")
    if _IMPLICIT_VERB_FOLLOWUP_RE.match(stripped):
        replaced = re.sub(r"\b(?:it|this|that)\b", topic, stripped, flags=re.IGNORECASE).strip(" ?!.")
        if topic.lower() not in replaced.lower():
            return f"{topic} {replaced}"
        return replaced

    # 5. Inline pronoun/deictic replacement ("where is it?", "weather there?", "when was it founded?", "how old is he?")
    rewritten = stripped.strip(" ?!.")
    if re.search(r"\bthere\b", rewritten, re.IGNORECASE):
        if re.search(r"\b(?:in|at|to|from|near|around|visit|reach)\s+there\b", rewritten, re.IGNORECASE):
            rewritten = re.sub(r"\bthere\b", topic, rewritten, flags=re.IGNORECASE)
        else:
            rewritten = re.sub(r"\bthere\b", f"in {topic}", rewritten, flags=re.IGNORECASE)
    rewritten = re.sub(
        r"\b(?:he|him|his|himself|she|her|hers|herself|they|them|their|theirs|themselves|it|its|itself|this|that)\b",
        topic,
        rewritten,
        flags=re.IGNORECASE,
    )
    return " ".join(rewritten.split())


def expand_locale_abbreviations(query: str) -> str:
    """Expand common Indian/Tamil Nadu abbreviations cleanly for web/entity lookup."""
    text = " ".join((query or "").split())
    if not text:
        return ""
    text = re.sub(r"\bTN\b", "Tamil Nadu", text, flags=re.IGNORECASE)
    text = re.sub(r"\bCM\b", "Chief Minister", text, flags=re.IGNORECASE)
    # Expand PM -> Prime Minister when not preceded by a clock digit (e.g. '7 PM')
    text = re.sub(r"(?<!\d)(?<!\d\s)\bPM\b", "Prime Minister", text, flags=re.IGNORECASE)
    text = re.sub(r"\bINR\b", "Indian Rupee", text, flags=re.IGNORECASE)
    return text


def _clean_text(raw: str, max_chars: int = 1200) -> str:
    stripped = _HTML_TAG_RE.sub(" ", raw or "")
    unescaped = html.unescape(stripped)
    collapsed = " ".join(unescaped.split())
    if len(collapsed) > max_chars:
        return f"{collapsed[: max_chars - 3].rstrip()}..."
    return collapsed


def _clean_wikitext_value(raw_val: str) -> str:
    txt = _REF_BLOCK_RE.sub(" ", raw_val or "")
    txt = _START_DATE_RE.sub(lambda m: f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}", txt)
    txt = _WRAP_TEMPLATE_RE.sub(r"\1", txt)
    txt = _WIKILINK_PIPE_RE.sub(r"\1", txt)
    txt = _WIKILINK_SIMPLE_RE.sub(r"\1", txt)
    for _ in range(3):
        prev = txt
        txt = _SIMPLE_TEMPLATE_RE.sub(" ", txt)
        if txt == prev:
            break
    txt = txt.replace("'''", "").replace("''", "")
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = html.unescape(txt)
    return " ".join(txt.split()).strip(" ,;|")


def extract_wikipedia_infobox_facts(wikitext: str) -> str:
    """Extract incumbent/officeholder/leader/party/since fields from Wikipedia section-0 wikitext."""
    if not wikitext:
        return ""
    found: dict[str, str] = {}
    for match in _INFOBOX_FIELD_RE.finditer(wikitext):
        field = match.group(1).strip().lower()
        val = _clean_wikitext_value(match.group(2))
        if val and field not in found:
            found[field] = val

    if not found:
        return ""

    priority = (
        ("incumbent", "Incumbent"),
        ("officeholder", "Officeholder"),
        ("acting", "Acting"),
        ("prime_minister", "Prime Minister"),
        ("chief_minister", "Chief Minister"),
        ("president", "President"),
        ("governor", "Governor"),
        ("leader_name", "Leader"),
        ("leader_name1", "Leader"),
        ("ceo", "CEO"),
        ("chairman", "Chairman"),
        ("director", "Director"),
        ("party", "Party"),
    )
    parts: list[str] = []
    seen_vals: set[str] = set()
    for key, label in priority:
        val = found.get(key)
        if val and val.lower() not in seen_vals:
            seen_vals.add(val.lower())
            parts.append(f"{label}: {val}")
    since_val = found.get("since") or found.get("term_start")
    if since_val and parts:
        parts.append(f"Since: {since_val}")
    return ", ".join(parts[:4])


def _dedupe_snippets(snippets: Sequence[str]) -> list[str]:
    """Remove duplicate or wholly subsumed snippets while preserving order."""
    out: list[str] = []
    norm_seen: list[str] = []
    for raw in snippets:
        for chunk in re.split(r"\s+\|\s+", (raw or "").strip()):
            cleaned = " ".join(chunk.split())
            if not cleaned:
                continue
            norm = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
            if not norm:
                continue
            if any(norm == existing or norm in existing for existing in norm_seen):
                continue
            # If the new snippet strictly supersedes an earlier shorter snippet, replace it
            replaced = False
            for idx, existing in enumerate(norm_seen):
                if len(norm) > len(existing) and existing in norm:
                    out[idx] = cleaned
                    norm_seen[idx] = norm
                    replaced = True
                    break
            if not replaced:
                out.append(cleaned)
                norm_seen.append(norm)
    return out


def _http_get_text(
    url: str,
    *,
    timeout_s: float,
    urlopen_fn: Callable[..., Any],
    user_agent: str = _BROWSER_USER_AGENT,
) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json, text/html;q=0.9",
        },
        method="GET",
    )
    with urlopen_fn(req, timeout=timeout_s) as resp:
        raw = resp.read()
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)


def _fetch_ddg_instant(
    search_query: str,
    *,
    timeout_s: float,
    urlopen_fn: Callable[..., Any],
) -> str:
    qs = urllib.parse.urlencode(
        {"q": search_query, "format": "json", "no_html": "1", "skip_disambig": "1"}
    )
    raw = _http_get_text(
        f"https://api.duckduckgo.com/?{qs}",
        timeout_s=timeout_s,
        urlopen_fn=urlopen_fn,
        user_agent=_BROWSER_USER_AGENT,
    )
    data = json.loads(raw)
    if not isinstance(data, dict):
        return ""

    parts: list[str] = []
    answer = _clean_text(str(data.get("Answer") or ""), max_chars=360)
    if answer:
        parts.append(answer)

    abstract = _clean_text(str(data.get("AbstractText") or ""), max_chars=600)
    heading = _clean_text(str(data.get("Heading") or ""), max_chars=80)
    if abstract:
        parts.append(f"{heading}: {abstract}" if heading else abstract)

    if not parts:
        for topic in data.get("RelatedTopics") or ():
            if isinstance(topic, dict) and topic.get("Text"):
                snippet = _clean_text(str(topic["Text"]), max_chars=300)
                if snippet:
                    parts.append(snippet)
                    break

    return " | ".join(_dedupe_snippets(parts))


def _fetch_wikipedia_intro(
    search_query: str,
    *,
    timeout_s: float,
    urlopen_fn: Callable[..., Any],
) -> str:
    wiki_query = _WIKI_QUERY_PREFIX_RE.sub("", search_query).strip(" ?!.") or search_query
    qs = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": wiki_query,
            "gsrlimit": "2",
            "prop": "extracts|revisions",
            "exintro": "1",
            "explaintext": "1",
            "rvprop": "content",
            "rvslots": "main",
            "rvsection": "0",
            "format": "json",
            "utf8": "1",
        }
    )
    raw = _http_get_text(
        f"https://en.wikipedia.org/w/api.php?{qs}",
        timeout_s=timeout_s,
        urlopen_fn=urlopen_fn,
        user_agent=_WIKI_USER_AGENT,
    )
    data = json.loads(raw)
    pages = (data.get("query") or {}).get("pages") if isinstance(data, dict) else None
    if not isinstance(pages, dict):
        return ""

    ordered = sorted(
        (p for p in pages.values() if isinstance(p, dict)),
        key=lambda p: int(p.get("index", 999)),
    )
    snippets: list[str] = []
    for idx, page in enumerate(ordered[:2]):
        title = _clean_text(str(page.get("title") or ""), max_chars=90)
        # Keep up to ~1,000 chars of primary article intro so later sentences naming incumbents survive
        intro_cap = 1000 if idx == 0 else 360
        extract = _clean_text(str(page.get("extract") or ""), max_chars=intro_cap)

        infobox_facts = ""
        revs = page.get("revisions")
        if isinstance(revs, list) and revs and isinstance(revs[0], dict):
            rev0 = revs[0]
            slots = rev0.get("slots")
            wikitext = ""
            if isinstance(slots, dict) and isinstance(slots.get("main"), dict):
                wikitext = str(slots["main"].get("*") or slots["main"].get("content") or "")
            elif "*" in rev0:
                wikitext = str(rev0.get("*") or "")
            infobox_facts = extract_wikipedia_infobox_facts(wikitext)

        if infobox_facts:
            snippets.append(f"{infobox_facts} ({title})" if title else infobox_facts)
        if extract:
            snippets.append(f"{title}: {extract}" if title else extract)
    return " | ".join(_dedupe_snippets(snippets))


def _fetch_ddg_html_snippets(
    search_query: str,
    *,
    timeout_s: float,
    urlopen_fn: Callable[..., Any],
) -> str:
    qs = urllib.parse.urlencode({"q": search_query})
    snippets: list[str] = []

    try:
        raw_html = _http_get_text(
            f"https://html.duckduckgo.com/html/?{qs}",
            timeout_s=timeout_s,
            urlopen_fn=urlopen_fn,
            user_agent=_BROWSER_USER_AGENT,
        )
        for m in _DDG_HTML_SNIPPET_RE.findall(raw_html or "")[:3]:
            cleaned = _clean_text(m, max_chars=320)
            if cleaned:
                snippets.append(cleaned)
    except Exception as exc:
        logger.debug("[live_lookup] DuckDuckGo HTML unavailable: %s", exc)

    if not snippets:
        try:
            raw_lite = _http_get_text(
                f"https://lite.duckduckgo.com/lite/?{qs}",
                timeout_s=timeout_s,
                urlopen_fn=urlopen_fn,
                user_agent=_BROWSER_USER_AGENT,
            )
            for m in _DDG_LITE_SNIPPET_RE.findall(raw_lite or "")[:3]:
                cleaned = _clean_text(m, max_chars=320)
                if cleaned:
                    snippets.append(cleaned)
        except Exception as exc:
            logger.debug("[live_lookup] DuckDuckGo Lite unavailable: %s", exc)

    return " | ".join(_dedupe_snippets(snippets))


def fetch_live_web_context(
    query: str,
    *,
    source: str = "user",
    timeout_s: float = _DEFAULT_LIVE_TIMEOUT_S,
    max_chars: int = 1400,
    urlopen_fn: Callable[..., Any] | None = None,
    ttl_s: float = _DEFAULT_CACHE_TTL_S,
    use_cache: bool = True,
    clock_fn: Callable[[], float] | None = None,
) -> str:
    """Fetch bounded, deduplicated live snippets concurrently (DDG + Wikipedia) with 5-min TTL cache."""
    if not is_source_allowed_for_live_lookup(source):
        return ""
    raw_clean = _strip_leading_greeting(query)
    if is_small_talk_or_excluded(raw_clean) or not _has_meaningful_search_subject(raw_clean):
        return ""

    search_query = expand_locale_abbreviations(raw_clean).strip(" ?!.")
    stripped_about = re.sub(
        r"^(?:tell\s+me\s+about|what\s+about|how\s+about|about)\s+",
        "",
        search_query,
        flags=re.IGNORECASE,
    ).strip()
    if stripped_about:
        search_query = stripped_about
    if not _has_meaningful_search_subject(search_query):
        return ""

    effective_clock = clock_fn or time.monotonic
    effective_timeout = max(0.2, float(timeout_s))
    cache_scope: str | int = "live" if urlopen_fn is None else id(urlopen_fn)
    cache_key = (cache_scope, _normalize_cache_key(search_query))

    if use_cache and ttl_s > 0:
        now_ts = effective_clock()
        with _CACHE_LOCK:
            cached = _LOOKUP_CACHE.get(cache_key)
            if cached is not None:
                cached_ts, cached_val = cached
                if (now_ts - cached_ts) < ttl_s:
                    return cached_val
                _LOOKUP_CACHE.pop(cache_key, None)

    opener = urlopen_fn or urllib.request.urlopen
    is_dynamic = bool(_DYNAMIC_QUERY_RE.search(search_query))
    html_res = ""
    wiki_res = ""
    ddg_res = ""

    def _run_html() -> str:
        try:
            return _fetch_ddg_html_snippets(
                search_query, timeout_s=effective_timeout, urlopen_fn=opener
            )
        except Exception as exc:
            logger.debug("[live_lookup] DuckDuckGo search snippets failed: %s", exc)
            return ""

    def _run_wiki() -> str:
        try:
            return _fetch_wikipedia_intro(
                search_query, timeout_s=effective_timeout, urlopen_fn=opener
            )
        except Exception as exc:
            logger.debug("[live_lookup] Wikipedia lookup unavailable: %s", exc)
            return ""

    def _run_ddg_instant() -> str:
        try:
            return _fetch_ddg_instant(
                search_query, timeout_s=effective_timeout, urlopen_fn=opener
            )
        except Exception as exc:
            logger.debug("[live_lookup] DuckDuckGo instant unavailable: %s", exc)
            return ""

    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="victor-lookup")
    futures: tuple[Any, ...] = ()
    try:
        fut_html = pool.submit(_run_html)
        fut_wiki = pool.submit(_run_wiki)
        fut_ddg = pool.submit(_run_ddg_instant)
        futures = (fut_html, fut_wiki, fut_ddg)
        _done, not_done = wait_futures(futures, timeout=effective_timeout + 0.25)
        for pending in not_done:
            pending.cancel()
        html_res = fut_html.result() if fut_html.done() and not fut_html.cancelled() else ""
        wiki_res = fut_wiki.result() if fut_wiki.done() and not fut_wiki.cancelled() else ""
        ddg_res = fut_ddg.result() if fut_ddg.done() and not fut_ddg.cancelled() else ""
    finally:
        for fut in futures:
            if not fut.done():
                fut.cancel()
        pool.shutdown(wait=False, cancel_futures=True)

    # Blend DDG web snippets + Wikipedia so neither source starves the ~1,400-char budget
    collected: list[str] = []
    if is_dynamic:
        if html_res:
            collected.append(html_res)
        if wiki_res:
            collected.append(wiki_res)
        if ddg_res:
            collected.append(ddg_res)
    else:
        # Preserve Wikipedia infobox + primary intro first while guaranteeing DDG web snippets fit
        if wiki_res and html_res:
            wiki_chunks = _dedupe_snippets([wiki_res])
            ddg_chunks = _dedupe_snippets([html_res, ddg_res]) if ddg_res else _dedupe_snippets([html_res])
            ddg_joined = " | ".join(ddg_chunks)
            wiki_budget = max(850, max_chars - min(len(ddg_joined) + 3, 450))
            wiki_acc: list[str] = []
            used = 0
            for chunk in wiki_chunks:
                add_len = len(chunk) + (3 if wiki_acc else 0)
                if used + add_len <= wiki_budget or not wiki_acc:
                    wiki_acc.append(chunk)
                    used += add_len
            collected.extend(wiki_acc)
            collected.extend(ddg_chunks)
        else:
            if wiki_res:
                collected.append(wiki_res)
            if html_res:
                collected.append(html_res)
            if ddg_res:
                collected.append(ddg_res)

    deduped = _dedupe_snippets(collected)
    combined = " | ".join(deduped).strip()
    if len(combined) > max_chars:
        combined = f"{combined[: max_chars - 3].rstrip()}..."

    if use_cache and ttl_s > 0 and combined:
        with _CACHE_LOCK:
            _LOOKUP_CACHE[cache_key] = (effective_clock(), combined)

    return combined
