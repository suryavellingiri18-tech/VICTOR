"""VICTOR — Hybrid Resident LLM Brain & .env Loader.

Stage 3A: Manages ordered local/cloud provider failover, voice-friendly system
prompting, bounded rolling conversation memory, and stdlib .env loading.
"""

from __future__ import annotations

import collections
import logging
import os
import time
from typing import Mapping

from core.llm.contracts import LLMConfig, LLMMessage, LLMResponse
from core.llm.providers import BaseLLM, CloudOpenAILLM, OllamaLLM

logger = logging.getLogger("victor.llm.brain")


def load_dotenv_file(path: str = ".env", *, override: bool = False) -> int:
    """Load KEY=VALUE pairs from a local .env file into os.environ without external packages."""
    if not os.path.isfile(path):
        return 0

    loaded = 0
    with open(path, "r", encoding="utf-8-sig") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
                val = val[1:-1]
            if override:
                os.environ[key] = val
                loaded += 1
            elif key not in os.environ:
                os.environ[key] = val
                loaded += 1
    return loaded


class HybridLLMBrain:
    """Hybrid resident LLM brain coordinating ordered failover and bounded history."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        providers: Mapping[str, BaseLLM] | None = None,
    ) -> None:
        self.config = config or LLMConfig()
        self.providers: dict[str, BaseLLM] = (
            dict(providers)
            if providers is not None
            else {
                "ollama": OllamaLLM(config=self.config),
                "cloud": CloudOpenAILLM(config=self.config),
            }
        )
        max_msgs = max(0, int(self.config.max_history_turns) * 2)
        self._history: collections.deque[LLMMessage] = collections.deque(maxlen=max_msgs)

    @classmethod
    def from_env(cls, dotenv_path: str = ".env") -> HybridLLMBrain:
        """Load optional .env if present and initialize HybridLLMBrain from environment."""
        load_dotenv_file(dotenv_path, override=False)
        return cls(config=LLMConfig.from_env())

    @property
    def history(self) -> list[LLMMessage]:
        """Return a snapshot copy of the bounded conversation history."""
        return list(self._history)

    def clear_history(self) -> None:
        """Clear all stored rolling conversation turns."""
        self._history.clear()

    def ask(self, user_text: str, *, voice_mode: bool = True) -> LLMResponse:
        """Query configured LLM providers in order with automatic failover."""
        prompt_text = (user_text or "").strip()
        if not prompt_text:
            return LLMResponse(
                provider="none",
                model="",
                text="Please say or type a question first.",
                latency_ms=0.0,
                used_fallback=False,
                error="Empty query.",
            )

        sys_prompt = self.config.voice_system_prompt if voice_mode else self.config.text_system_prompt
        messages: list[LLMMessage] = [
            LLMMessage(role="system", content=sys_prompt),
            *list(self._history),
            LLMMessage(role="user", content=prompt_text),
        ]

        t0 = time.perf_counter()
        errors: list[str] = []

        for idx, name in enumerate(self.config.provider_order):
            provider = self.providers.get(name)
            if provider is None:
                errors.append(f"{name}: unknown provider")
                continue

            try:
                raw_resp = provider.generate(
                    messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                )
                used_fallback = idx > 0
                if self._history.maxlen:
                    self._history.append(LLMMessage(role="user", content=prompt_text))
                    self._history.append(LLMMessage(role="assistant", content=raw_resp.text))
                return LLMResponse(
                    provider=raw_resp.provider,
                    model=raw_resp.model,
                    text=raw_resp.text,
                    latency_ms=raw_resp.latency_ms,
                    used_fallback=used_fallback,
                    error=None,
                )
            except Exception as exc:
                err_msg = f"{name}: {exc}"
                errors.append(err_msg)
                logger.warning("[HybridLLMBrain] Provider '%s' failed (%s); trying next.", name, exc)

        total_ms = (time.perf_counter() - t0) * 1000.0
        summary = "; ".join(errors) if errors else "No LLM providers configured."
        return LLMResponse(
            provider="none",
            model="",
            text="I'm currently offline — neither local Ollama nor a cloud LLM is reachable right now.",
            latency_ms=round(total_ms, 2),
            used_fallback=False,
            error=summary,
        )
