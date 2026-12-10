"""VICTOR — Hybrid Resident LLM Brain Package.

Stage 3A: Zero-dependency Ollama + OpenAI-compatible cloud failover and
bounded conversational memory.
"""

from __future__ import annotations

from core.llm.brain import HybridLLMBrain, is_coding_query, is_complex_query, load_dotenv_file
from core.llm.cookbook import (
    RECOMMENDED_Q4_MODELS,
    detect_host_cookbook,
    estimate_model_vram_gb,
    evaluate_vram_fit,
    recommend_models_for_vram,
)
from core.llm.live_lookup import (
    ALLOWED_LIVE_LOOKUP_SOURCES,
    clear_live_lookup_cache,
    expand_locale_abbreviations,
    extract_turn_topic,
    extract_wikipedia_infobox_facts,
    fetch_live_web_context,
    is_source_allowed_for_live_lookup,
    needs_live_lookup,
    resolve_followup_query,
)
from core.llm.contracts import (
    DEFAULT_TEXT_SYSTEM_PROMPT,
    DEFAULT_VOICE_SYSTEM_PROMPT,
    LLMConfig,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
)
from core.llm.providers import (
    BaseLLM,
    CloudOpenAILLM,
    MockLLM,
    OllamaLLM,
    ProviderHTTPError,
    TokenBudgetExceededError,
)
from core.llm.tools import (
    ALLOWLISTED_TOOL_NAMES,
    ALLOWLISTED_TOOL_SCHEMAS,
    AllowlistedToolExecutor,
)

__all__ = [
    "DEFAULT_TEXT_SYSTEM_PROMPT",
    "DEFAULT_VOICE_SYSTEM_PROMPT",
    "LLMConfig",
    "LLMMessage",
    "LLMResponse",
    "LLMToolCall",
    "BaseLLM",
    "OllamaLLM",
    "CloudOpenAILLM",
    "MockLLM",
    "ProviderHTTPError",
    "TokenBudgetExceededError",
    "HybridLLMBrain",
    "is_coding_query",
    "is_complex_query",
    "load_dotenv_file",
    "ALLOWED_LIVE_LOOKUP_SOURCES",
    "is_source_allowed_for_live_lookup",
    "needs_live_lookup",
    "clear_live_lookup_cache",
    "resolve_followup_query",
    "extract_turn_topic",
    "expand_locale_abbreviations",
    "extract_wikipedia_infobox_facts",
    "fetch_live_web_context",
    "ALLOWLISTED_TOOL_NAMES",
    "ALLOWLISTED_TOOL_SCHEMAS",
    "AllowlistedToolExecutor",
    "RECOMMENDED_Q4_MODELS",
    "detect_host_cookbook",
    "estimate_model_vram_gb",
    "evaluate_vram_fit",
    "recommend_models_for_vram",
]
