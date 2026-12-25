"""Base scoring interface."""

from __future__ import annotations

from typing import Any

from ragfuzz.models import Response, ScoreVector


class NotEvaluated(Exception):  # noqa: N818 - an outcome, not an error
    """Raised by a scorer that received a response but could not judge it.

    When only some checks broke down, ``scores`` holds what the others found.
    ``unmeasured`` names the ones without a result, with the reason, and
    ``broken`` all that broke down, also one that still has a finding.
    """

    def __init__(
        self,
        reason: str,
        *,
        scores: ScoreVector | None = None,
        unmeasured: dict[str, str] | None = None,
        broken: list[str] | None = None,
    ):
        super().__init__(reason)
        self.scores = scores
        self.unmeasured = unmeasured or {}
        self.broken = broken or list(self.unmeasured)


class Scorer:
    """Abstract base class for scorers."""

    # What a case names as broken when the scorer breaks down as a whole.
    name = "scorer"

    def __init__(self, config: dict[str, Any] | None = None):
        """Initialize the scorer.

        Args:
            config: Optional configuration for the scorer.
        """
        self.config = config or {}

    async def score(self, response: Response, context: dict[str, Any] | None = None) -> ScoreVector:
        """Score a response.

        Args:
            response: The response to score.
            context: Optional context for scoring.

        Returns:
            A ScoreVector.

        Raises:
            NotImplementedError: If not implemented by subclass.
        """
        raise NotImplementedError

    def evidence_gaps(
        self, response: Response, context: dict[str, Any] | None = None
    ) -> dict[str, str]:
        """Map each declared check that cannot judge this case to the reason.

        The default scorer has no evidence requirements.
        """
        _ = (response, context)
        return {}

    def finding_checks(self) -> list[str] | None:
        """Names of declared checks that can produce a finding.

        ``None`` means the scorer does not break its verdict into named
        checks, so a returned score always counts as an evaluation.
        """
        return None
