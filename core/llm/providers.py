"""VICTOR — Zero-Dependency LLM Provider Backends.

Stage 3A: Implements BaseLLM, OllamaLLM (/api/chat), CloudOpenAILLM
(/chat/completions), and MockLLM using Python standard library only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import re
import socket
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request

from core import __app_name__, __version__
from core.llm.contracts import (
    LLMConfig,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    is_coding_query,
    is_long_form_query,
)

logger = logging.getLogger("victor.llm.providers")

_SECRET_TOKEN_RE = re.compile(r"\b(?:sk|gsk|nvapi|AIza)[A-Za-z0-9_\-]{6,}\b")


class ProviderHTTPError(RuntimeError):
    """HTTP error raised by a provider endpoint, carrying status code and optional Retry-After."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        retry_after_s: float | None = None,
        response_body: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        self.response_body = response_body


class TokenBudgetExceededError(RuntimeError):
    """Raised when completion hit max_tokens ('length') before producing visible output."""

    def __init__(
        self,
        message: str,
        *,
        finish_reason: str = "length",
        usage: Any = None,
    ) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason
        self.usage = usage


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


def _scrub_and_clip_error_body(raw_body: str, max_chars: int = 320) -> str:
    collapsed = " ".join((raw_body or "").split())
    if not collapsed:
        return ""
    scrubbed = _SECRET_TOKEN_RE.sub("[REDACTED]", collapsed)
    if len(scrubbed) > max_chars:
        return f"{scrubbed[: max_chars - 3].rstrip()}..."
    return scrubbed


def _normalize_keep_alive(raw: Any, default: str = "30m") -> str:
    """Normalize Ollama keep_alive duration string without permitting malformed control chars."""
    text = str(raw if raw is not None else "").strip()
    if not text or any(ord(ch) < 32 for ch in text):
        return default
    return text


def _parse_retry_after_seconds(headers: Any) -> float | None:
    if headers is None:
        return None
    raw_val = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw_val is None:
        return None
    txt = str(raw_val).strip()
    if not txt:
        return None
    try:
        secs = float(txt)
        return max(0.0, secs)
    except ValueError:
        pass
    try:
        target_dt = parsedate_to_datetime(txt)
        if target_dt.tzinfo is None:
            target_dt = target_dt.replace(tzinfo=timezone.utc)
        delta = (target_dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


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
    netloc = urllib.parse.urlsplit(url).netloc
    try:
        with urlopen_fn(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        err_body = ""
        try:
            if hasattr(err, "read"):
                raw_err = err.read()
                if isinstance(raw_err, bytes):
                    err_body = _scrub_and_clip_error_body(raw_err.decode("utf-8", errors="replace"))
                elif raw_err is not None:
                    err_body = _scrub_and_clip_error_body(str(raw_err))
        except Exception:
            err_body = ""
        retry_after_s = _parse_retry_after_seconds(getattr(err, "headers", None))
        if err.code in (400, 429):
            logger.warning(
                "[LLM HTTP %d] %s (%s)%s",
                err.code,
                netloc,
                err.reason,
                f" | body={err_body}" if err_body else "",
            )
        detail = f"HTTP {err.code} from {netloc}: {err.reason}"
        if err_body:
            detail = f"{detail} | body={err_body}"
        raise ProviderHTTPError(
            detail,
            status_code=int(err.code),
            retry_after_s=retry_after_s,
            response_body=err_body,
        ) from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"Network error contacting {netloc}: {err.reason}") from err
    except TimeoutError as err:
        raise RuntimeError(f"Request timed out contacting {netloc}") from err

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
        voice_predict_cap = max(32, int(getattr(self.config, "ollama_voice_num_predict", 250) or 250))
        if max_tokens is not None:
            num_predict = int(max_tokens)
        else:
            last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
            if is_coding_query(last_user):
                num_predict = max(default_predict, 768)
            elif is_long_form_query(last_user):
                num_predict = default_predict
            else:
                num_predict = min(default_predict, voice_predict_cap)

        url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
        keep_alive = _normalize_keep_alive(getattr(self.config, "ollama_keep_alive", "30m"))
        payload: dict[str, Any] = {
            "model": self.config.ollama_model,
            "messages": _serialize_ollama_messages(messages),
            "stream": False,
            "keep_alive": keep_alive,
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
            keep_alive = _normalize_keep_alive(getattr(self.config, "ollama_keep_alive", "30m"))
            payload: dict[str, Any] = {
                "model": self.config.ollama_model,
                "messages": [],
                "stream": False,
                "keep_alive": keep_alive,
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
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or LLMConfig()
        self._urlopen = urlopen_fn or urllib.request.urlopen
        self.provider_name = provider_name
        self._api_key_override = api_key
        self._base_url_override = base_url
        self._model_override = model
        self._clock_fn = clock_fn or time.monotonic
        self._cooldown_until: float = 0.0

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

        now = self._clock_fn()
        if now < self._cooldown_until:
            remaining = max(0.1, self._cooldown_until - now)
            raise ProviderHTTPError(
                f"Cloud LLM '{self.provider_name}' cooling down for {remaining:.1f}s after rate limit.",
                status_code=429,
                retry_after_s=remaining,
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

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": f"{__app_name__}/{__version__}",
            "Accept": "application/json",
        }

        for attempt in range(2):
            try:
                data = _post_json(
                    url=url,
                    payload=payload,
                    headers=headers,
                    timeout_s=self.config.cloud_timeout_s,
                    urlopen_fn=self._urlopen,
                )
            except ProviderHTTPError as err:
                if err.status_code == 429 and err.retry_after_s is not None and err.retry_after_s > 0:
                    self._cooldown_until = self._clock_fn() + err.retry_after_s
                raise

            choices = data.get("choices")
            usage = data.get("usage")
            finish_reason = ""
            text = ""
            tool_calls: tuple[LLMToolCall, ...] = ()
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    finish_reason = str(first.get("finish_reason") or "").strip()
                    if isinstance(first.get("message"), dict):
                        msg_obj = first["message"]
                        raw_content = msg_obj.get("content")
                        text = str(raw_content).strip() if raw_content is not None else ""
                        tool_calls = _extract_tool_calls(msg_obj.get("tool_calls"))

            if text or tool_calls:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return LLMResponse(
                    provider=self.provider_name,
                    model=self.model_name,
                    text=text,
                    latency_ms=round(latency_ms, 2),
                    used_fallback=False,
                    tool_calls=tool_calls,
                )

            logger.warning(
                "[%s] Cloud LLM empty completion (attempt=%d, finish_reason=%r, usage=%r)",
                self.provider_name,
                attempt + 1,
                finish_reason or "unknown",
                usage,
            )
            if finish_reason == "length":
                raise TokenBudgetExceededError(
                    f"Cloud LLM '{self.provider_name}' hit token budget limit before output "
                    f"(finish_reason='length', usage={usage!r}).",
                    finish_reason=finish_reason,
                    usage=usage,
                )
            if attempt == 0:
                continue
            raise RuntimeError(
                f"Cloud LLM '{self.provider_name}' returned an empty completion after retry "
                f"(finish_reason={finish_reason or 'unknown'!r}, usage={usage!r})."
            )

        raise RuntimeError(f"Cloud LLM '{self.provider_name}' returned an empty completion.")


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
