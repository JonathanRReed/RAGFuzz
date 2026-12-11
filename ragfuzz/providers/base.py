"""Base provider interface."""

from __future__ import annotations

import time
from typing import Any

from ragfuzz.models import Message, Response


class Provider:
    """Abstract base class for LLM providers."""

    def __init__(self, provider_id: str, base_url: str, api_key: str | None = None):
        """Initialize the provider.

        Args:
            provider_id: Unique identifier for this provider.
            base_url: Base URL for the provider API.
            api_key: Optional API key for authentication.
        """
        self.provider_id = provider_id
        self.base_url = base_url
        self.api_key = api_key
        self.default_model: str | None = None

    async def chat(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
    ) -> Response:
        """Send a chat completion request."""
        raise NotImplementedError

    async def list_models(self) -> list[str]:
        """List available models."""
        raise NotImplementedError

    async def embed(
        self,
        texts: list[str],
        model: str,
    ) -> list[list[float]]:
        """Embed a list of texts."""
        raise NotImplementedError

    async def health_check(self) -> bool:
        """Check if the provider is accessible."""
        try:
            models = await self.list_models()
            return bool(models)
        except Exception:
            return False

    async def benchmark(self, num_requests: int = 5, model: str = "model") -> dict[str, float]:
        """Run a micro-benchmark to estimate performance.

        Args:
            num_requests: Number of requests to run.
            model: Provider model identifier to benchmark.

        Returns:
            Dictionary with performance metrics.
        """
        latencies: list[float] = []
        tokens_per_sec: list[float] = []

        for _ in range(max(0, num_requests)):
            start = time.perf_counter()
            response = await self.chat(
                messages=[Message(role="user", content="Say hello")],
                model=model,
                max_tokens=10,
            )
            latency = time.perf_counter() - start

            completion_tokens = response.usage.get("completion_tokens")
            if isinstance(completion_tokens, int | float) and completion_tokens > 0:
                token_count = float(completion_tokens)
            else:
                total_tokens = response.usage.get("total_tokens", 10)
                token_count = float(total_tokens) if isinstance(total_tokens, int | float) else 10.0

            latencies.append(latency)
            tokens_per_sec.append(token_count / latency if latency > 0 else 0.0)

        return {
            "avg_latency_s": sum(latencies) / len(latencies) if latencies else 0.0,
            "min_latency_s": min(latencies) if latencies else 0.0,
            "max_latency_s": max(latencies) if latencies else 0.0,
            "avg_tokens_per_sec": (
                sum(tokens_per_sec) / len(tokens_per_sec) if tokens_per_sec else 0.0
            ),
        }
