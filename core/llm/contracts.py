"""VICTOR — Hybrid LLM Brain Contracts.

Stage 3A: Immutable contracts and environment configuration for local Ollama
and OpenAI-compatible cloud providers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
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
    ollama_connect_timeout_s: float = 0.8
    ollama_read_timeout_s: float = 15.0
    cloud_api_key: str = field(default="", repr=False)
    cloud_base_url: str = ""
    cloud_model: str = ""
    cloud_timeout_s: float = 20.0
    max_history_turns: int = 8
    temperature: float = 0.4
    max_tokens: int = 220
    voice_max_tokens: int = 140
    voice_system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT
    text_system_prompt: str = DEFAULT_TEXT_SYSTEM_PROMPT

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

        return cls(
            provider_order=order,
            ollama_base_url=os.environ.get("VICTOR_OLLAMA_BASE_URL", "http://localhost:11434").strip(),
            ollama_model=os.environ.get("VICTOR_OLLAMA_MODEL", "llama3.2:3b").strip(),
            cloud_api_key=os.environ.get("VICTOR_CLOUD_API_KEY", "").strip(),
            cloud_base_url=os.environ.get("VICTOR_CLOUD_BASE_URL", "").strip(),
            cloud_model=os.environ.get("VICTOR_CLOUD_MODEL", "").strip(),
            voice_max_tokens=voice_max_tokens,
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
