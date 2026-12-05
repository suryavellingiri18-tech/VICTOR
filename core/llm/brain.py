"""VICTOR — Hybrid Resident LLM Brain & .env Loader.

Stage 3A: Manages ordered local/cloud provider failover, voice-friendly system
prompting, bounded rolling conversation memory, and stdlib .env loading.
"""

from __future__ import annotations

import collections
import json
import logging
import os
import time
from typing import Any, Callable, Mapping, Sequence

from core.llm.contracts import LLMConfig, LLMMessage, LLMResponse, LLMToolCall
from core.llm.providers import BaseLLM, CloudOpenAILLM, OllamaLLM

logger = logging.getLogger("victor.llm.brain")

_TOOL_SYSTEM_INSTRUCTION = (
    "\n\nYou have access to strictly allowlisted local assistant tools. "
    "Use them only when needed to inspect or control safe local state, never "
    "invent unlisted tools, and give a concise final answer from tool outputs."
)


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

    @staticmethod
    def _synthesize_from_tool_results(tool_results: Sequence[dict[str, Any]]) -> str:
        parts = [
            str(r.get("message") or r.get("error") or "").strip()
            for r in tool_results
            if isinstance(r, dict)
        ]
        parts = [p for p in parts if p]
        return " ".join(parts) if parts else "Done."

    def ask(
        self,
        user_text: str,
        *,
        voice_mode: bool = True,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_executor: Callable[[LLMToolCall], dict[str, Any]] | None = None,
        max_tool_rounds: int = 2,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
        memory_context: str | None = None,
    ) -> LLMResponse:
        """Query configured LLM providers in order with automatic failover and bounded tool calls."""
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
        active_tools = list(tools) if (tools and tool_executor is not None) else None
        if active_tools:
            sys_prompt = f"{sys_prompt}{_TOOL_SYSTEM_INSTRUCTION}"
        clean_memory = (memory_context or "").strip()
        if clean_memory:
            if len(clean_memory) > 600:
                clean_memory = f"{clean_memory[:597].rstrip()}..."
            sys_prompt = f"{sys_prompt}\n\n[Local Memory]\n{clean_memory}"

        base_messages: list[LLMMessage] = [
            LLMMessage(role="system", content=sys_prompt),
            *list(self._history),
            LLMMessage(role="user", content=prompt_text),
        ]

        t0 = time.perf_counter()
        errors: list[str] = []
        rounds_limit = max(0, int(max_tool_rounds))
        effective_max_tokens = self.config.voice_max_tokens if voice_mode else self.config.max_tokens

        for idx, name in enumerate(self.config.provider_order):
            provider = self.providers.get(name)
            if provider is None:
                errors.append(f"{name}: unknown provider")
                continue

            turn_messages = list(base_messages)
            collected_results: list[dict[str, Any]] = []
            provider_t0 = time.perf_counter()

            try:
                raw_resp: LLMResponse | None = None
                for round_idx in range(rounds_limit + 1):
                    round_tools = active_tools if (active_tools and round_idx < rounds_limit) else None
                    if round_tools:
                        raw_resp = provider.generate(
                            turn_messages,
                            temperature=self.config.temperature,
                            max_tokens=effective_max_tokens,
                            tools=round_tools,
                        )
                    else:
                        raw_resp = provider.generate(
                            turn_messages,
                            temperature=self.config.temperature,
                            max_tokens=effective_max_tokens,
                        )

                    if not raw_resp.tool_calls or tool_executor is None or round_idx >= rounds_limit:
                        break

                    turn_messages.append(
                        LLMMessage(
                            role="assistant",
                            content=raw_resp.text,
                            tool_calls=raw_resp.tool_calls,
                        )
                    )
                    for tc in raw_resp.tool_calls:
                        try:
                            tool_out = tool_executor(tc)
                        except Exception as tool_exc:
                            tool_out = {
                                "ok": False,
                                "tool": tc.name,
                                "error": str(tool_exc),
                            }
                        collected_results.append(tool_out)
                        if on_tool_call is not None and getattr(tool_executor, "on_tool_call", None) is None:
                            try:
                                on_tool_call(
                                    {
                                        "tool_name": str(tool_out.get("tool") or tc.name),
                                        "ok": bool(tool_out.get("ok", False)),
                                        "summary": str(tool_out.get("message") or tool_out.get("error") or ""),
                                        "intent": str(tool_out.get("intent") or ""),
                                    }
                                )
                            except Exception:
                                pass
                        turn_messages.append(
                            LLMMessage(
                                role="tool",
                                content=json.dumps(tool_out),
                                tool_call_id=tc.id,
                                name=tc.name,
                            )
                        )

                assert raw_resp is not None
                final_text = raw_resp.text.strip()
                if not final_text and collected_results:
                    final_text = self._synthesize_from_tool_results(collected_results)

                used_fallback = idx > 0
                if self._history.maxlen:
                    self._history.append(LLMMessage(role="user", content=prompt_text))
                    self._history.append(LLMMessage(role="assistant", content=final_text))

                total_provider_ms = (time.perf_counter() - provider_t0) * 1000.0
                return LLMResponse(
                    provider=raw_resp.provider,
                    model=raw_resp.model,
                    text=final_text,
                    latency_ms=round(total_provider_ms, 2) if collected_results else raw_resp.latency_ms,
                    used_fallback=used_fallback,
                    error=None,
                    tool_results=tuple(collected_results),
                )
            except Exception as exc:
                err_msg = f"{name}: {exc}"
                errors.append(err_msg)
                logger.warning("[HybridLLMBrain] Provider '%s' failed (%s); trying next.", name, exc)
                if collected_results:
                    total_provider_ms = (time.perf_counter() - provider_t0) * 1000.0
                    return LLMResponse(
                        provider=name,
                        model=provider.model_name,
                        text=self._synthesize_from_tool_results(collected_results),
                        latency_ms=round(total_provider_ms, 2),
                        used_fallback=idx > 0,
                        error=err_msg,
                        tool_results=tuple(collected_results),
                    )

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
