"""VICTOR — Hybrid Resident LLM Brain Package.

Stage 3A: Zero-dependency Ollama + OpenAI-compatible cloud failover and
bounded conversational memory.
"""

from __future__ import annotations

from core.llm.brain import HybridLLMBrain, load_dotenv_file
from core.llm.contracts import (
    DEFAULT_TEXT_SYSTEM_PROMPT,
    DEFAULT_VOICE_SYSTEM_PROMPT,
    LLMConfig,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
)
from core.llm.providers import BaseLLM, CloudOpenAILLM, MockLLM, OllamaLLM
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
    "HybridLLMBrain",
    "load_dotenv_file",
    "ALLOWLISTED_TOOL_NAMES",
    "ALLOWLISTED_TOOL_SCHEMAS",
    "AllowlistedToolExecutor",
]
