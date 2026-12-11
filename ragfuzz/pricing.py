"""What a run's own model calls cost, and whether that can be known.

RAGFuzz ships no price list. A provider's cost comes from one of three places,
and the run records which:

- ``configured``: the provider config carries ``prompt_usd_per_1m`` and
  ``completion_usd_per_1m``. These always win.
- ``assumed_local_free``: no prices, and the provider's host is loopback or
  private. That is an assumption, not a measurement. A local gateway in front
  of a paid API needs configured prices.
- ``unknown``: no prices, and the provider is on any other host. The cost limit
  cannot be enforced, so ``ragfuzz run`` refuses unless the operator accepts
  that with ``--allow-unknown-cost``.

The provider's config name plays no part. ``[providers.ollama]`` can point
anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ragfuzz.utils.hosts import is_allowed_target_url

CONFIGURED = "configured"
ASSUMED_LOCAL_FREE = "assumed_local_free"
UNKNOWN = "unknown"
# The run never calls the provider, for example a RAG target scored by heuristics.
NOT_USED = "not_used"


@dataclass(frozen=True)
class CostBasis:
    """Where a provider's prices come from, and the prices themselves."""

    kind: str
    prompt_usd_per_1m: float = 0.0
    completion_usd_per_1m: float = 0.0

    @property
    def known(self) -> bool:
        return self.kind != UNKNOWN

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Cost of the given token counts. Only meaningful when ``known``."""
        return (
            prompt_tokens * self.prompt_usd_per_1m + completion_tokens * self.completion_usd_per_1m
        ) / 1_000_000


def cost_basis(provider_config: Any) -> CostBasis:
    """Decide how a provider's calls are priced. See the module docstring."""
    prompt_price = getattr(provider_config, "prompt_usd_per_1m", None)
    completion_price = getattr(provider_config, "completion_usd_per_1m", None)
    if prompt_price is not None or completion_price is not None:
        return CostBasis(
            CONFIGURED,
            float(prompt_price) if prompt_price is not None else 0.0,
            float(completion_price) if completion_price is not None else 0.0,
        )
    if is_allowed_target_url(str(provider_config.base_url)):
        return CostBasis(ASSUMED_LOCAL_FREE)
    return CostBasis(UNKNOWN)


def estimate_tokens(text: str, multiplier: float = 0.25) -> int:
    """Estimate number of tokens from text.

    Args:
        text: The text to estimate tokens for.
        multiplier: Multiplier to adjust estimate (default: 0.25 for chars).

    Returns:
        Estimated token count.
    """
    return int(len(text) * multiplier)
