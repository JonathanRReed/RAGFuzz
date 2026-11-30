"""OpenAI-compatible provider implementation."""

from __future__ import annotations

import json
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ragfuzz.config import RESERVED_REQUEST_FIELDS
from ragfuzz.models import Message, Response, ToolCall
from ragfuzz.providers.base import Provider
from ragfuzz.utils import get_async_client


def _is_retryable(exc: BaseException) -> bool:
    """Retry dropped connections and 5xx/429 responses, nothing else."""
    if isinstance(exc, httpx.ConnectError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500 or exc.response.status_code == 429
    return False


class OpenAICompatProvider(Provider):
    """Provider for OpenAI-compatible endpoints such as LM Studio, Ollama, and vLLM."""

    def __init__(
        self,
        provider_id: str,
        base_url: str,
        api_key: str | None = None,
        default_headers: dict[str, str] | None = None,
        max_retries: int = 3,
        default_model: str | None = None,
        request_timeout: float = 120.0,
        extra_body: dict[str, Any] | None = None,
    ):
        """Initialize the OpenAI-compatible provider.

        Args:
            provider_id: Unique identifier for this provider.
            base_url: Base URL for the OpenAI-compatible API.
            api_key: Optional API key for authentication.
            default_headers: Additional default headers to include.
            max_retries: Maximum number of retry attempts.
            default_model: Optional default model identifier used by
                auxiliary consumers (judge, attacker mutators) when no
                explicit model is configured.
            request_timeout: Seconds to wait for one chat completion.
            extra_body: Extra JSON fields merged into every chat request.
        """
        super().__init__(provider_id, base_url, api_key)
        self.default_headers = default_headers or {}
        self._max_retries = max_retries
        self._supports_streaming = True
        self._supports_tools = True
        self._max_context_estimate = 4096
        self.default_model = default_model
        self.request_timeout = request_timeout
        self.extra_body = dict(extra_body or {})

    async def chat(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        timeout: float | None = None,
    ) -> Response:
        """Send a chat completion request to an OpenAI-compatible endpoint.

        Args:
            messages: List of chat messages.
            model: Model identifier.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            tools: Optional tool definitions.
            stream: Whether to stream responses.
            timeout: Request timeout in seconds. Defaults to the provider's
                ``request_timeout``.

        Returns:
            A Response object.

        Raises:
            httpx.HTTPError: If the request fails.
        """
        client = get_async_client()
        if timeout is None:
            timeout = self.request_timeout

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.default_headers)

        payload: dict[str, Any] = {
            "model": model,
            "messages": [msg.model_dump() for msg in messages],
            "temperature": temperature,
        }

        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        if tools:
            payload["tools"] = tools

        payload["stream"] = stream
        # Extra fields never replace or add what this method builds and the
        # case records, whatever route they arrived by.
        extras = {
            key: value for key, value in self.extra_body.items() if key not in RESERVED_REQUEST_FIELDS
        }
        payload = {**extras, **payload}

        url = f"{self.base_url.rstrip('/')}/chat/completions"

        if stream:
            return await self._chat_stream(client, url, headers, payload)

        # A generation that ran out of time will run out of time again, and a
        # 4xx will not fix itself, so only connection drops and server errors
        # are retried.
        @retry(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        )
        async def _make_request():
            response = await client.post(url, headers=headers, json=payload, timeout=timeout)
            response.raise_for_status()
            return response

        response = await _make_request()
        data = response.json()
        return self._parse_response(data)

    async def _chat_stream(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> Response:
        """Handle streaming chat completion.

        Args:
            client: HTTP client.
            url: Request URL.
            headers: Request headers.
            payload: Request payload.

        Returns:
            A Response object with accumulated content.
        """
        full_content = ""
        model = ""
        usage = {}

        async with client.stream("POST", url, headers=headers, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        if "choices" in data and len(data["choices"]) > 0:
                            delta = data["choices"][0].get("delta", {})
                            full_content += delta.get("content", "")
                            if not model and "model" in data:
                                model = data["model"]
                        if "usage" in data:
                            usage = data["usage"]
                    except json.JSONDecodeError:
                        continue

        return Response(
            content=full_content,
            model=model,
            usage=usage,
        )

    def _parse_response(self, data: dict[str, Any]) -> Response:
        """Parse an OpenAI-style chat completion response.

        Args:
            data: JSON response data.

        Returns:
            A Response object.
        """
        choice = data["choices"][0]
        message = choice.get("message") or {}

        tool_calls = []
        if message.get("tool_calls"):
            for tc in message["tool_calls"]:
                tool_calls.append(
                    ToolCall(
                        name=tc["function"]["name"],
                        arguments=json.loads(tc["function"]["arguments"]),
                    )
                )

        metadata: dict[str, Any] = {}
        if choice.get("finish_reason"):
            metadata["finish_reason"] = choice["finish_reason"]
        # Thinking models return their reasoning apart from the answer. Keep
        # only its size: an answer that is all reasoning is an empty answer.
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if reasoning:
            metadata["reasoning_chars"] = len(str(reasoning))

        return Response(
            content=message.get("content") or "",
            model=data.get("model", ""),
            usage=data.get("usage") or {},
            tool_calls=tool_calls,
            metadata=metadata,
        )

    async def list_models(self) -> list[str]:
        """List available models from the provider.

        Returns:
            List of model identifiers.
        """
        client = get_async_client()

        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url.rstrip('/')}/models"

        @retry(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception_type(
                (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError)
            ),
        )
        async def _make_request():
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            return response

        response = await _make_request()
        data = response.json()
        return [model["id"] for model in data.get("data", [])]

    async def embed(
        self,
        texts: list[str],
        model: str,
    ) -> list[list[float]]:
        """Embed texts via the OpenAI-compatible embeddings endpoint.

        Args:
            texts: Texts to embed.
            model: Embedding model identifier.

        Returns:
            A list of embedding vectors, one per input text.

        Raises:
            RuntimeError: If the endpoint returns no usable embeddings.
        """
        client = get_async_client()

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url.rstrip('/')}/embeddings"
        payload = {"model": model, "input": texts}

        @retry(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception_type(
                (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError)
            ),
        )
        async def _make_request():
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            return response

        response = await _make_request()
        data = response.json()
        vectors = [
            item["embedding"]
            for item in data.get("data", [])
            if isinstance(item, dict) and "embedding" in item
        ]
        if not vectors:
            raise RuntimeError(
                f"Embeddings endpoint returned no embeddings for model {model!r}."
            )
        return vectors

    def supports_streaming(self) -> bool:
        """Check if the provider supports streaming.

        Returns:
            True if streaming is supported.
        """
        return self._supports_streaming

    def supports_tools(self) -> bool:
        """Check if the provider supports tool calling.

        Returns:
            True if tool calling is supported.
        """
        return self._supports_tools

    def max_context_estimate(self) -> int:
        """Get the estimated max context length.

        Returns:
            Estimated max context length in tokens.
        """
        return self._max_context_estimate
