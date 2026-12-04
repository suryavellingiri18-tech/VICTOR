"""VICTOR — Zero-Dependency LLM Provider Backends.

Stage 3A: Implements BaseLLM, OllamaLLM (/api/chat), CloudOpenAILLM
(/chat/completions), and MockLLM using Python standard library only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import socket
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request

from core.llm.contracts import LLMConfig, LLMMessage, LLMResponse


class BaseLLM(ABC):
    """Abstract interface for conversational LLM providers."""

    provider_name: str = "base"

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return configured model identifier."""
        raise NotImplementedError

    @abstractmethod
    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.4,
        max_tokens: int = 220,
    ) -> LLMResponse:
        """Generate an assistant completion or raise RuntimeError/OSError on failure."""
        raise NotImplementedError


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
    urlopen_fn: Callable[..., Any],
) -> dict[str, Any]:
    """Execute a JSON HTTP POST request using urllib.request without leaking secrets."""
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urlopen_fn(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"HTTP {err.code} from {urllib.parse.urlsplit(url).netloc}: {err.reason}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"Network error contacting {urllib.parse.urlsplit(url).netloc}: {err.reason}") from err
    except TimeoutError as err:
        raise RuntimeError(f"Request timed out contacting {urllib.parse.urlsplit(url).netloc}") from err

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as err:
        raise RuntimeError("Invalid JSON response from LLM endpoint.") from err

    if not isinstance(parsed, dict):
        raise RuntimeError("Unexpected non-object JSON response from LLM endpoint.")
    return parsed


class OllamaLLM(BaseLLM):
    """Local Ollama provider calling POST /api/chat with fast connection probing."""

    provider_name = "ollama"

    def __init__(
        self,
        config: LLMConfig | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
        connect_probe_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config or LLMConfig()
        self._urlopen = urlopen_fn or urllib.request.urlopen
        self._connect_probe = connect_probe_fn or socket.create_connection

    @property
    def model_name(self) -> str:
        return self.config.ollama_model

    def _probe_reachable(self) -> None:
        parsed = urllib.parse.urlsplit(self.config.ollama_base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            sock = self._connect_probe((host, port), timeout=self.config.ollama_connect_timeout_s)
            if sock is not None:
                sock.close()
        except OSError as err:
            raise RuntimeError(
                f"Ollama unreachable at {host}:{port} within {self.config.ollama_connect_timeout_s:.1f}s"
            ) from err

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.4,
        max_tokens: int = 220,
    ) -> LLMResponse:
        if not self.config.ollama_base_url or not self.config.ollama_model:
            raise RuntimeError("Ollama base URL or model is not configured.")

        t0 = time.perf_counter()
        self._probe_reachable()

        url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.config.ollama_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        data = _post_json(
            url=url,
            payload=payload,
            headers={},
            timeout_s=self.config.ollama_read_timeout_s,
            urlopen_fn=self._urlopen,
        )
        msg = data.get("message")
        text = msg.get("content", "").strip() if isinstance(msg, dict) else ""
        if not text:
            raise RuntimeError("Ollama returned an empty response.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            provider=self.provider_name,
            model=self.config.ollama_model,
            text=text,
            latency_ms=round(latency_ms, 2),
            used_fallback=False,
        )


class CloudOpenAILLM(BaseLLM):
    """OpenAI-compatible cloud chat completions client (Groq, OpenRouter, Gemini, OmniRoute)."""

    provider_name = "cloud"

    def __init__(
        self,
        config: LLMConfig | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config or LLMConfig()
        self._urlopen = urlopen_fn or urllib.request.urlopen

    @property
    def model_name(self) -> str:
        return self.config.cloud_model

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.4,
        max_tokens: int = 220,
    ) -> LLMResponse:
        if not self.config.cloud_api_key or not self.config.cloud_base_url or not self.config.cloud_model:
            raise RuntimeError(
                "Cloud LLM is not configured (VICTOR_CLOUD_API_KEY, VICTOR_CLOUD_BASE_URL, or VICTOR_CLOUD_MODEL missing)."
            )

        base = self.config.cloud_base_url.rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        t0 = time.perf_counter()
        payload = {
            "model": self.config.cloud_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = _post_json(
            url=url,
            payload=payload,
            headers={
                "Authorization": f"Bearer {self.config.cloud_api_key}",
                "User-Agent": "VICTOR/0.3.0",
                "Accept": "application/json",
            },
            timeout_s=self.config.cloud_timeout_s,
            urlopen_fn=self._urlopen,
        )

        choices = data.get("choices")
        text = ""
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict) and isinstance(first.get("message"), dict):
                text = str(first["message"].get("content", "")).strip()
        if not text:
            raise RuntimeError("Cloud LLM returned an empty completion.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            provider=self.provider_name,
            model=self.config.cloud_model,
            text=text,
            latency_ms=round(latency_ms, 2),
            used_fallback=False,
        )


class MockLLM(BaseLLM):
    """Deterministic mock LLM backend for offline unit tests."""

    def __init__(
        self,
        provider_name: str = "mock",
        model: str = "mock-model",
        responses: Sequence[str] | None = None,
        error_to_raise: Exception | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._model = model
        self._responses = list(responses) if responses is not None else ["Mock LLM reply."]
        self._idx = 0
        self.error_to_raise = error_to_raise
        self.received_messages: list[list[LLMMessage]] = []

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.4,
        max_tokens: int = 220,
    ) -> LLMResponse:
        self.received_messages.append(list(messages))
        if self.error_to_raise is not None:
            raise self.error_to_raise

        text = self._responses[self._idx] if self._idx < len(self._responses) else self._responses[-1]
        if self._idx < len(self._responses) - 1:
            self._idx += 1

        return LLMResponse(
            provider=self.provider_name,
            model=self._model,
            text=text,
            latency_ms=1.0,
            used_fallback=False,
        )
