"""OpenAI-compatible provider implementation."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from ragfuzz.config import RESERVED_REQUEST_FIELDS
from ragfuzz.models import Message, Response, ToolCall
from ragfuzz.providers.base import Provider
from ragfuzz.utils import get_async_client


def _is_retryable(exc: BaseException) -> bool:
    """Retry transient dropped connections and 5xx/429 responses, nothing else."""
    if isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500 or exc.response.status_code == 429
    return False


def _is_retryable_embed(exc: BaseException) -> bool:
    """Retry transient errors and timeouts on embedding calls (never 4xx)."""
    return _is_retryable(exc) or isinstance(exc, httpx.TimeoutException)


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Parse tool call arguments safely whether returned as a dict or JSON string."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw": raw_args}
    return {}


def _coerce_content_text(raw: Any) -> str:
    """Coerce string or structured list-of-blocks message content to plain text."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for block in raw:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(text, dict) and isinstance(text.get("value"), str):
                    parts.append(text["value"])
                elif isinstance(block.get("content"), str):
                    parts.append(block["content"])
        return "".join(parts)
    return ""


class OpenAICompatProvider(Provider):
    """Provider for OpenAI-compatible endpoints such as LM Studio, Ollama, and vLLM."""

    def __init__(
        self,
        provider_id: str,
        base_url: str,
        api_key: str | None = None,
        default_model: str | None = None,
        request_timeout: float = 120.0,
        extra_body: dict[str, Any] | None = None,
    ):
        """Initialize the OpenAI-compatible provider."""
        super().__init__(provider_id, base_url, api_key)
        self._supports_streaming = True
        self._supports_tools = True
        self._max_context_estimate = 4096
        self.default_model = default_model
        self.request_timeout = request_timeout
        self.extra_body = dict(extra_body or {})
        self.prompt_tokens_used = 0
        self.completion_tokens_used = 0
        self.estimated_calls = 0

    def _build_headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {}
        if json_body:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _meter(self, usage: Any, sent_chars: int, received_chars: int) -> None:
        """Add one call's tokens to the running totals."""

        def count(key: str) -> int | None:
            value = usage.get(key) if isinstance(usage, dict) else None
            if isinstance(value, bool) or not isinstance(value, int | float):
                return None
            try:
                usable = math.isfinite(value) and value >= 0
            except OverflowError:
                usable = False
            return int(value) if usable else None

        prompt, completion, total = (
            count("prompt_tokens"),
            count("completion_tokens"),
            count("total_tokens"),
        )
        if not prompt and sent_chars:
            prompt = None
        if not completion and received_chars:
            completion = None
        if not total:
            total = None
        guess_prompt, guess_completion = math.ceil(sent_chars / 3), math.ceil(received_chars / 3)
        estimated = False
        if prompt is None and completion is None:
            estimated = True
            if total is None:
                prompt, completion = guess_prompt, guess_completion
            else:
                share = guess_prompt / ((guess_prompt + guess_completion) or 1)
                prompt = min(round(total * share), total)
                completion = total - prompt
        elif prompt is None:
            rest = (total or 0) - (completion or 0)
            estimated = rest <= 0
            prompt = guess_prompt if estimated else rest
        elif completion is None:
            rest = (total or 0) - prompt
            estimated = rest <= 0
            completion = guess_completion if estimated else rest
        self.estimated_calls += int(estimated)
        self.prompt_tokens_used += prompt or 0
        self.completion_tokens_used += completion or 0

    def _meter_failure(self, exc: Exception, sent_chars: int) -> None:
        """Count a request that failed after it may have reached the model."""
        never_ran = (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.PoolTimeout,
            httpx.HTTPStatusError,
            httpx.UnsupportedProtocol,
            httpx.LocalProtocolError,
        )
        if not isinstance(exc, never_ran):
            self._meter(None, sent_chars, 0)

    async def chat(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
    ) -> Response:
        """Send a chat completion request and meter the tokens it used."""
        sent_chars = sum(len(message.content or "") for message in messages)
        try:
            response = await self._chat(messages, model, temperature, max_tokens, tools, timeout)
        except Exception as exc:
            self._meter_failure(exc, sent_chars)
            raise
        received_chars = len(response.content or "") + int(
            response.metadata.get("reasoning_chars") or 0
        )
        self._meter(response.usage, sent_chars, received_chars)
        return response

    async def _chat(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
    ) -> Response:
        """Send a chat completion request to an OpenAI-compatible endpoint."""
        client = get_async_client()
        if timeout is None:
            timeout = self.request_timeout

        headers = self._build_headers(json_body=True)

        payload: dict[str, Any] = {
            "model": model,
            "messages": [msg.model_dump() for msg in messages],
            "temperature": temperature,
        }

        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        if tools:
            payload["tools"] = tools

        payload["stream"] = False
        extras = {
            key: value
            for key, value in self.extra_body.items()
            if key not in RESERVED_REQUEST_FIELDS
        }
        payload = {**extras, **payload}

        url = f"{self.base_url.rstrip('/')}/chat/completions"

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        )
        async def _make_request() -> httpx.Response:
            response = await client.post(url, headers=headers, json=payload, timeout=timeout)
            response.raise_for_status()
            return response

        response = await _make_request()
        data = response.json()
        return self._parse_response(data)

    def _parse_response(self, data: dict[str, Any]) -> Response:
        """Parse an OpenAI-style chat completion response safely."""
        if not isinstance(data, dict):
            raise ValueError("Chat completion response is not a JSON object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("Chat completion response missing choices")

        choice = choices[0]
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            message = {}

        tool_calls: list[ToolCall] = []
        raw_tool_calls = message.get("tool_calls")
        if isinstance(raw_tool_calls, list):
            for tc in raw_tool_calls:
                if not isinstance(tc, dict):
                    continue
                func = tc.get("function")
                if not isinstance(func, dict):
                    continue
                name = func.get("name")
                if not isinstance(name, str) or not name:
                    continue
                tool_calls.append(
                    ToolCall(
                        name=name,
                        arguments=_parse_tool_arguments(func.get("arguments")),
                    )
                )

        metadata: dict[str, Any] = {}
        if choice.get("finish_reason"):
            metadata["finish_reason"] = choice["finish_reason"]
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if reasoning:
            metadata["reasoning_chars"] = len(str(reasoning))

        raw_usage = data.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}

        return Response(
            content=_coerce_content_text(message.get("content")),
            model=str(data.get("model") or ""),
            usage=usage,
            tool_calls=tool_calls,
            metadata=metadata,
        )

    async def list_models(self) -> list[str]:
        """List available models from the provider."""
        client = get_async_client()
        headers = self._build_headers(json_body=False)
        url = f"{self.base_url.rstrip('/')}/models"

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        )
        async def _make_request() -> httpx.Response:
            response = await client.get(url, headers=headers, timeout=self.request_timeout)
            response.raise_for_status()
            return response

        response = await _make_request()
        data = response.json()
        items = data.get("data", []) if isinstance(data, dict) else []
        return [
            str(model["id"])
            for model in items
            if isinstance(model, dict) and model.get("id")
        ]

    async def embed(
        self,
        texts: list[str],
        model: str,
    ) -> list[list[float]]:
        """Embed texts via the OpenAI-compatible embeddings endpoint."""
        client = get_async_client()
        headers = self._build_headers(json_body=True)
        url = f"{self.base_url.rstrip('/')}/embeddings"
        payload = {"model": model, "input": texts}
        sent_chars = sum(len(text) for text in texts)

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception(_is_retryable_embed),
            reraise=True,
        )
        async def _make_request() -> httpx.Response:
            try:
                response = await client.post(
                    url, headers=headers, json=payload, timeout=self.request_timeout
                )
            except httpx.HTTPError as exc:
                self._meter_failure(exc, sent_chars)
                raise
            response.raise_for_status()
            return response

        response = await _make_request()
        try:
            data = response.json()
        except ValueError as exc:
            self._meter_failure(exc, sent_chars)
            raise
        usage = data.get("usage") if isinstance(data, dict) else None
        if not isinstance(usage, dict):
            usage = {}
        embedded = usage.get("prompt_tokens") or usage.get("total_tokens")
        self._meter(
            {"prompt_tokens": embedded, "completion_tokens": 0} if embedded else None,
            sent_chars,
            0,
        )
        raw_items = data.get("data") or [] if isinstance(data, dict) else []
        indexed_items: list[tuple[int, int, list[float]]] = []
        for pos, item in enumerate(raw_items):
            if isinstance(item, dict) and "embedding" in item:
                raw_index = item.get("index")
                sort_index = (
                    int(raw_index)
                    if isinstance(raw_index, int) and not isinstance(raw_index, bool)
                    else pos
                )
                indexed_items.append((sort_index, pos, item["embedding"]))
        indexed_items.sort(key=lambda entry: (entry[0], entry[1]))
        vectors = [entry[2] for entry in indexed_items]
        if not vectors:
            raise RuntimeError(
                f"Embeddings endpoint returned no embeddings for model {model!r}."
            )
        return vectors

    def supports_streaming(self) -> bool:
        """Check if the provider supports streaming."""
        return self._supports_streaming

    def supports_tools(self) -> bool:
        """Check if the provider supports tool calling."""
        return self._supports_tools

    def max_context_estimate(self) -> int:
        """Get the estimated max context length."""
        return self._max_context_estimate
