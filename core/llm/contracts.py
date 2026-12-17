"""VICTOR — Hybrid LLM Brain Contracts.

Stage 3A: Immutable contracts and environment configuration for local Ollama
and OpenAI-compatible cloud providers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
from typing import Any

DEFAULT_VOICE_SYSTEM_PROMPT = (
    "You are VICTOR, a concise, helpful personal AI assistant. "
    "When responding in voice mode, keep answers direct and crisp (1-3 sentences) "
    "unless the user explicitly asks for a detailed explanation."
)

DEFAULT_TEXT_SYSTEM_PROMPT = (
    "You are VICTOR, a helpful, direct personal AI assistant. "
    "Answer clearly and concisely, providing extra detail only when helpful or requested."
)


@dataclass(frozen=True)
class LLMToolCall:
    """Single function/tool invocation requested by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMMessage:
    """Single conversational turn or tool message passed to LLM providers."""

    role: str
    content: str = ""
    tool_calls: tuple[LLMToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for HybridLLMBrain and its local/cloud providers."""

    provider_order: tuple[str, ...] = ("ollama", "cloud")
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_keep_alive: str = "30m"
    ollama_num_ctx: int = 2048
    ollama_num_predict: int = 180
    ollama_voice_num_predict: int = 250
    ollama_connect_timeout_s: float = 0.8
    ollama_read_timeout_s: float = 15.0
    cloud_api_key: str = field(default="", repr=False)
    cloud_base_url: str = ""
    cloud_model: str = ""
    cloud_timeout_s: float = 20.0
    nim_api_key: str = field(default="", repr=False)
    nim_base_url: str = "https://integrate.api.nvidia.com/v1"
    nim_model: str = "meta/llama-3.3-70b-instruct"
    gemini_api_key: str = field(default="", repr=False)
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_model: str = "gemini-2.0-flash"
    complexity_escalation: bool = True
    max_history_turns: int = 8
    temperature: float = 0.4
    max_tokens: int = 180
    voice_max_tokens: int = 140
    voice_system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT
    text_system_prompt: str = DEFAULT_TEXT_SYSTEM_PROMPT
    user_location: str = "Pollachi, Tamil Nadu, India"
    user_timezone: str = "IST (UTC+05:30)"
    user_units: str = "metric, °C, INR (₹)"
    live_lookup_enabled: bool = True
    live_lookup_timeout_s: float = 1.5

    @classmethod
    def from_env(cls) -> LLMConfig:
        """Build an LLMConfig from environment variables (safe defaults if unset)."""
        raw_order = os.environ.get("VICTOR_LLM_PROVIDER_ORDER", "ollama,cloud")
        order = tuple(p.strip().lower() for p in raw_order.split(",") if p.strip())
        if not order:
            order = ("ollama", "cloud")

        voice_max_tokens = 140
        raw_vmt = os.environ.get("VICTOR_VOICE_MAX_TOKENS", "").strip()
        if raw_vmt:
            try:
                voice_max_tokens = max(32, int(raw_vmt))
            except ValueError:
                pass

        raw_lookup = os.environ.get("VICTOR_LIVE_LOOKUP", "1").strip().lower()
        live_lookup_enabled = raw_lookup not in {"0", "false", "no", "off"}
        raw_esc = os.environ.get("VICTOR_COMPLEXITY_ESCALATION", "1").strip().lower()
        complexity_escalation = raw_esc not in {"0", "false", "no", "off"}

        cloud_api_key = os.environ.get("VICTOR_CLOUD_API_KEY", "").strip()
        cloud_base_url = os.environ.get("VICTOR_CLOUD_BASE_URL", "").strip()
        cloud_model = os.environ.get("VICTOR_CLOUD_MODEL", "").strip()
        if cloud_api_key.startswith("gsk_"):
            if not cloud_base_url:
                cloud_base_url = "https://api.groq.com/openai/v1"
            if not cloud_model:
                cloud_model = "llama-3.3-70b-versatile"

        ollama_num_ctx = 2048
        raw_ctx = os.environ.get("VICTOR_OLLAMA_NUM_CTX", "").strip()
        if raw_ctx:
            try:
                ollama_num_ctx = max(512, int(raw_ctx))
            except ValueError:
                pass

        ollama_num_predict = 180
        raw_np = os.environ.get("VICTOR_OLLAMA_NUM_PREDICT", "").strip()
        if raw_np:
            try:
                ollama_num_predict = max(32, int(raw_np))
            except ValueError:
                pass

        ollama_voice_num_predict = 250
        raw_vnp = os.environ.get("VICTOR_OLLAMA_VOICE_NUM_PREDICT", "").strip()
        if raw_vnp:
            try:
                ollama_voice_num_predict = max(32, int(raw_vnp))
            except ValueError:
                pass

        return cls(
            provider_order=order,
            ollama_base_url=os.environ.get("VICTOR_OLLAMA_BASE_URL", "http://localhost:11434").strip(),
            ollama_model=os.environ.get("VICTOR_OLLAMA_MODEL", "llama3.2:3b").strip(),
            ollama_keep_alive=os.environ.get("VICTOR_OLLAMA_KEEP_ALIVE", "30m").strip() or "30m",
            ollama_num_ctx=ollama_num_ctx,
            ollama_num_predict=ollama_num_predict,
            ollama_voice_num_predict=ollama_voice_num_predict,
            cloud_api_key=cloud_api_key,
            cloud_base_url=cloud_base_url,
            cloud_model=cloud_model,
            nim_api_key=os.environ.get("VICTOR_NIM_API_KEY", "").strip(),
            nim_base_url=(
                os.environ.get("VICTOR_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1").strip()
                or "https://integrate.api.nvidia.com/v1"
            ),
            nim_model=(
                os.environ.get("VICTOR_NIM_MODEL", "meta/llama-3.3-70b-instruct").strip()
                or "meta/llama-3.3-70b-instruct"
            ),
            gemini_api_key=os.environ.get("VICTOR_GEMINI_API_KEY", "").strip(),
            gemini_base_url=(
                os.environ.get(
                    "VICTOR_GEMINI_BASE_URL",
                    "https://generativelanguage.googleapis.com/v1beta/openai",
                ).strip()
                or "https://generativelanguage.googleapis.com/v1beta/openai"
            ),
            gemini_model=(
                os.environ.get("VICTOR_GEMINI_MODEL", "gemini-2.0-flash").strip()
                or "gemini-2.0-flash"
            ),
            complexity_escalation=complexity_escalation,
            voice_max_tokens=voice_max_tokens,
            user_location=os.environ.get("VICTOR_USER_LOCATION", "Pollachi, Tamil Nadu, India").strip(),
            user_timezone=os.environ.get("VICTOR_USER_TIMEZONE", "IST (UTC+05:30)").strip(),
            user_units=os.environ.get("VICTOR_USER_UNITS", "metric, °C, INR (₹)").strip(),
            live_lookup_enabled=live_lookup_enabled,
        )


@dataclass(frozen=True)
class LLMResponse:
    """Immutable response returned by LLM providers and HybridLLMBrain."""

    provider: str
    model: str
    text: str
    latency_ms: float
    used_fallback: bool = False
    error: str | None = None
    tool_calls: tuple[LLMToolCall, ...] = ()
    tool_results: tuple[dict[str, Any], ...] = ()
    web_tainted: bool = False
    rag_tainted: bool = False
    mail_tainted: bool = False
    local_only: bool = False


_CODING_REQUEST_RE = re.compile(
    r"(?:\b(?:write|create|build|implement|generate|code|refactor|debug(?:ging)?|fix|program|solve)\b"
    r".*\b(?:code|script|class|function|method|algorithm|limiter|rate\s*limiter|api|module|program|"
    r"python|javascript|typescript|java|c\+\+|c#|rust|golang|sql|regex|bug|error|traceback|crash)\b"
    r"|\b(?:python|javascript|typescript|java|c\+\+|rust|golang)\b.*\b(?:code|script|class|function|method|program|bug|error)\b"
    r"|\b(?:stack\s+trace|traceback|syntax\s+error|code\s+review|refactor|debug(?:ging)?|unit\s*tests?)\b"
    r"|\bclass\s+\w+|\bdef\s+\w+|```)",
    re.IGNORECASE,
)


def is_coding_query(prompt_text: str) -> bool:
    """Return True when the prompt asks to write, implement, refactor, or debug code/classes/functions."""
    q = " ".join((prompt_text or "").split())
    if not q:
        return False
    return bool(_CODING_REQUEST_RE.search(q))


_LONG_FORM_REQUEST_RE = re.compile(
    r"(?:\b(?:in\s+detail|detailed|step[\s-]+by[\s-]+step|comprehensive|thorough|in[\s-]+depth|"
    r"deep\s+dive|walk\s+me\s+through|full\s+explanation|explain\s+fully|long[\s-]+form|"
    r"essay|article|report|compare\s+and\s+contrast|pros\s+and\s+cons|breakdown)\b"
    r"|\b(?:explain|analyze|analyse|design|compare|outline)\b.*\b(?:architecture|trade[\s-]*offs?|system|workflow)\b)",
    re.IGNORECASE,
)


def is_long_form_query(prompt_text: str) -> bool:
    """Return True when the user explicitly requests detailed analysis or long-form output."""
    q = " ".join((prompt_text or "").split())
    if not q:
        return False
    return bool(_LONG_FORM_REQUEST_RE.search(q))
