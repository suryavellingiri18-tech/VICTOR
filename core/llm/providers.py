"""VICTOR — Zero-Dependency LLM Provider Backends.

Stage 3A: Implements BaseLLM, OllamaLLM (/api/chat), CloudOpenAILLM
(/chat/completions), and MockLLM using Python standard library only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import re
import socket
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request

from core.llm.contracts import LLMConfig, LLMMessage, LLMResponse, LLMToolCall


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Normalize provider tool arguments (JSON string or dict) into a dict."""
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _extract_tool_calls(raw_calls: Any) -> tuple[LLMToolCall, ...]:
    """Parse OpenAI/Ollama JSON tool_calls into immutable LLMToolCall tuples."""
    if not isinstance(raw_calls, list):
        return ()
    calls: list[LLMToolCall] = []
    for idx, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            continue
        fn_obj = item.get("function")
        if not isinstance(fn_obj, dict):
            continue
        name = str(fn_obj.get("name", "")).strip()
        if not name:
            continue
        call_id = str(item.get("id") or f"call_{idx}")
        args = _parse_tool_arguments(fn_obj.get("arguments"))
        calls.append(LLMToolCall(id=call_id, name=name, arguments=args))
    return tuple(calls)


def _serialize_ollama_messages(messages: Sequence[LLMMessage]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for msg in messages:
        entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.role == "assistant" and msg.tool_calls:
            entry["tool_calls"] = [
                {
                    "type": "function",
                    "function": {"name": tc.name, "arguments": dict(tc.arguments)},
                }
                for tc in msg.tool_calls
            ]
        elif msg.role == "tool" and msg.name:
            entry["tool_name"] = msg.name
        serialized.append(entry)
    return serialized


def _serialize_openai_messages(messages: Sequence[LLMMessage]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "assistant" and msg.tool_calls:
            serialized.append(
                {
                    "role": "assistant",
                    "content": msg.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )
        elif msg.role == "tool":
            entry: dict[str, Any] = {
                "role": "tool",
                "content": msg.content,
                "tool_call_id": msg.tool_call_id or "",
            }
            if msg.name:
                entry["name"] = msg.name
            serialized.append(entry)
        else:
            serialized.append({"role": msg.role, "content": msg.content})
    return serialized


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
        tools: Sequence[dict[str, Any]] | None = None,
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
        max_tokens: int | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        if not self.config.ollama_base_url or not self.config.ollama_model:
            raise RuntimeError("Ollama base URL or model is not configured.")

        t0 = time.perf_counter()
        self._probe_reachable()

        num_ctx = int(getattr(self.config, "ollama_num_ctx", 2048) or 2048)
        default_predict = int(getattr(self.config, "ollama_num_predict", 180) or 180)
        if max_tokens is not None:
            num_predict = int(max_tokens)
        else:
            last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
            looks_like_code = bool(
                re.search(
                    r"\b(?:write\s+(?:a\s+)?(?:python|javascript|typescript|java|c\+\+|rust|code|script|class|function)"
                    r"|class\s+\w+|def\s+\w+|debug(?:ging)?|stack\s+trace|traceback|refactor)\b",
                    last_user,
                    re.IGNORECASE,
                )
            )
            num_predict = max(default_predict, 768) if looks_like_code else default_predict

        url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
        payload: dict[str, Any] = {
            "model": self.config.ollama_model,
            "messages": _serialize_ollama_messages(messages),
            "stream": False,
            "keep_alive": getattr(self.config, "ollama_keep_alive", "30m") or "30m",
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
        }
        if tools:
            payload["tools"] = list(tools)

        data = _post_json(
            url=url,
            payload=payload,
            headers={},
            timeout_s=self.config.ollama_read_timeout_s,
            urlopen_fn=self._urlopen,
        )
        msg = data.get("message")
        text = str(msg.get("content", "") or "").strip() if isinstance(msg, dict) else ""
        tool_calls = _extract_tool_calls(msg.get("tool_calls") if isinstance(msg, dict) else None)
        if not text and not tool_calls:
            raise RuntimeError("Ollama returned an empty response.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            provider=self.provider_name,
            model=self.config.ollama_model,
            text=text,
            latency_ms=round(latency_ms, 2),
            used_fallback=False,
            tool_calls=tool_calls,
        )

    def prewarm(self) -> bool:
        """Warm Ollama model weights into memory with keep_alive without generating tokens."""
        if not self.config.ollama_base_url or not self.config.ollama_model:
            return False
        try:
            self._probe_reachable()
            url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
            payload: dict[str, Any] = {
                "model": self.config.ollama_model,
                "messages": [],
                "stream": False,
                "keep_alive": getattr(self.config, "ollama_keep_alive", "30m") or "30m",
            }
            _post_json(
                url=url,
                payload=payload,
                headers={},
                timeout_s=self.config.ollama_read_timeout_s,
                urlopen_fn=self._urlopen,
            )
            return True
        except Exception:
            return False


class CloudOpenAILLM(BaseLLM):
    """OpenAI-compatible cloud chat completions client (Groq, OpenRouter, Gemini, OmniRoute)."""

    provider_name = "cloud"

    def __init__(
        self,
        config: LLMConfig | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
        *,
        provider_name: str = "cloud",
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.config = config or LLMConfig()
        self._urlopen = urlopen_fn or urllib.request.urlopen
        self.provider_name = provider_name
        self._api_key_override = api_key
        self._base_url_override = base_url
        self._model_override = model

    @property
    def api_key(self) -> str:
        return (self._api_key_override if self._api_key_override is not None else self.config.cloud_api_key).strip()

    @property
    def base_url(self) -> str:
        return (self._base_url_override if self._base_url_override is not None else self.config.cloud_base_url).strip()

    @property
    def model_name(self) -> str:
        return (self._model_override if self._model_override is not None else self.config.cloud_model).strip()

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.4,
        max_tokens: int = 220,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        if not self.api_key or not self.base_url or not self.model_name:
            raise RuntimeError(
                f"Cloud LLM '{self.provider_name}' is not configured (API key, base URL, or model missing)."
            )

        base = self.base_url.rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": _serialize_openai_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = list(tools)

        data = _post_json(
            url=url,
            payload=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "VICTOR/0.3.0",
                "Accept": "application/json",
            },
            timeout_s=self.config.cloud_timeout_s,
            urlopen_fn=self._urlopen,
        )

        choices = data.get("choices")
        text = ""
        tool_calls: tuple[LLMToolCall, ...] = ()
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict) and isinstance(first.get("message"), dict):
                msg_obj = first["message"]
                raw_content = msg_obj.get("content")
                text = str(raw_content).strip() if raw_content is not None else ""
                tool_calls = _extract_tool_calls(msg_obj.get("tool_calls"))
        if not text and not tool_calls:
            raise RuntimeError("Cloud LLM returned an empty completion.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            provider=self.provider_name,
            model=self.model_name,
            text=text,
            latency_ms=round(latency_ms, 2),
            used_fallback=False,
            tool_calls=tool_calls,
        )


class MockLLM(BaseLLM):
    """Deterministic mock LLM backend for offline unit tests."""

    def __init__(
        self,
        provider_name: str = "mock",
        model: str = "mock-model",
        responses: Sequence[str | LLMResponse | tuple[str, Sequence[LLMToolCall]]] | None = None,
        error_to_raise: Exception | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._model = model
        self._responses = list(responses) if responses is not None else ["Mock LLM reply."]
        self._idx = 0
        self.error_to_raise = error_to_raise
        self.received_messages: list[list[LLMMessage]] = []
        self.received_tools: list[list[dict[str, Any]] | None] = []
        self.received_max_tokens: list[int] = []

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.4,
        max_tokens: int = 220,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.received_messages.append(list(messages))
        self.received_tools.append(list(tools) if tools is not None else None)
        self.received_max_tokens.append(max_tokens)
        if self.error_to_raise is not None:
            raise self.error_to_raise

        item = self._responses[self._idx] if self._idx < len(self._responses) else self._responses[-1]
        if self._idx < len(self._responses) - 1:
            self._idx += 1

        if isinstance(item, LLMResponse):
            return item
        if isinstance(item, tuple):
            text, calls = item
            return LLMResponse(
                provider=self.provider_name,
                model=self._model,
                text=text,
                latency_ms=1.0,
                used_fallback=False,
                tool_calls=tuple(calls),
            )

        return LLMResponse(
            provider=self.provider_name,
            model=self._model,
            text=item,
            latency_ms=1.0,
            used_fallback=False,
        )
