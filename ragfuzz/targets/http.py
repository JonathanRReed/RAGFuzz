"""Generic HTTP target."""

from __future__ import annotations

import json
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from ragfuzz.models import Response
from ragfuzz.targets.base import Target
from ragfuzz.utils import get_async_client


def _is_transient_http_error(exc: BaseException) -> bool:
    """Retry only transient network/server errors, never 4xx client errors."""
    if isinstance(
        exc,
        (
            httpx.ConnectError,
            httpx.TimeoutException,
            httpx.RemoteProtocolError,
            httpx.ReadError,
        ),
    ):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500 or exc.response.status_code == 429
    return False


class HTTPTarget(Target):
    """Target that sends requests to a generic HTTP endpoint."""

    def __init__(
        self,
        target_id: str,
        endpoint: str,
        headers: dict[str, str] | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ):
        """Initialize HTTP target.

        Args:
            target_id: Unique identifier for this target.
            endpoint: Target endpoint URL.
            headers: Optional additional headers.
            timeout: Per-request timeout in seconds.
            max_retries: Maximum retry attempts on transient failures.
        """
        super().__init__(target_id=target_id, endpoint=endpoint, capabilities=["http"])
        self.headers = headers or {}
        self.timeout = timeout
        self._max_retries = max(1, int(max_retries))

    async def execute(self, input_data: dict[str, Any]) -> Response:
        """Execute a test case by POSTing to an HTTP endpoint."""
        client = get_async_client()

        @retry(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(multiplier=0.5, min=0.2, max=5.0),
            retry=retry_if_exception(_is_transient_http_error),
            reraise=True,
        )
        async def _make_request() -> httpx.Response:
            response = await client.post(
                self.endpoint,
                json=input_data,
                headers=self.headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response

        response = await _make_request()
        data = response.json()
        if not isinstance(data, dict):
            content = data if isinstance(data, str) else json.dumps(data, default=str)
            return Response(content=content, model="http_target", metadata={})

        raw_output = data.get("output", "")
        if raw_output is None:
            output = ""
        elif isinstance(raw_output, str):
            output = raw_output
        else:
            output = json.dumps(raw_output, default=str)

        metadata = {k: v for k, v in data.items() if k != "output"}

        return Response(
            content=output,
            model="http_target",
            metadata=metadata,
        )
