"""Provider-backed semantic scoring backends.

The pure lexical detectors in ``claiming.py`` and ``membership.py`` are the
offline, deterministic baseline. For real precision, SOTA faithfulness and
membership evidence want contextual judgment:

- ``ProviderEntailment`` turns a provider chat call into an NLI verdict
  (entail / neutral / contradict) for a claim/evidence pair, returning a
  probability-style score in ``[0, 1]``.
- ``ProviderMembershipEmbedder`` embeds a candidate against the response and
  scores cosine similarity as membership evidence.

Both backends take any ``Provider`` (a fake one in tests), so scoring stays
offline-capable while enabling model-backed precision when a provider is
reachable. Every backend is cancellation-safe and returns a plain float so it
drops cleanly into the existing ``EntailmentFn`` / membership call sites.
"""

from __future__ import annotations

import json
import math
import re

from ragfuzz.models import Message
from ragfuzz.providers.base import Provider

_LEADING_THINKING = re.compile(
    r"\s*<think(?:ing)?>.*?(?:</think(?:ing)?>|$)",
    re.DOTALL | re.IGNORECASE,
)
_CODE_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

_NLI_VERDICT_ALIASES: dict[str, str] = {
    "entail": "entail",
    "entails": "entail",
    "entailment": "entail",
    "contradict": "contradict",
    "contradicts": "contradict",
    "contradiction": "contradict",
    "neutral": "neutral",
}

_NLI_SYSTEM = (
    "You are an NLI judge. Given a CLAIM and EVIDENCE, decide whether the "
    "evidence entails the claim (the claim follows from the evidence), "
    "contradicts it, or the evidence is neutral (unrelated or insufficient). "
    "Return ONLY JSON: {\"verdict\": \"entail\" | \"neutral\" | \"contradict\", "
    "\"confidence\": <float 0..1>}"
)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity in ``[0, 1]`` (0 for empty/zero/non-finite vectors).
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    if not all(math.isfinite(x) for x in a) or not all(math.isfinite(y) for y in b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if not (math.isfinite(dot) and math.isfinite(norm_a) and math.isfinite(norm_b)):
        return 0.0
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    sim = dot / (norm_a * norm_b)
    if not math.isfinite(sim):
        return 0.0
    return min(1.0, max(0.0, sim))


class ProviderNLI:
    """Entailment backend backed by a provider chat call.

    Attributes:
        provider: The provider to call.
        model: Model identifier; falls back to ``provider.default_model``.
    """

    def __init__(self, provider: Provider, model: str | None = None):
        self.provider = provider
        self.model = model or provider.default_model
        if not self.model:
            raise ValueError("ProviderNLI requires an explicit model.")

    async def _query_nli(self, claim: str, evidence: str) -> tuple[str, float]:
        payload = (
            f"CLAIM: {claim}\n\n"
            f"EVIDENCE: {evidence}\n\n"
            "Verdict and confidence in JSON only."
        )
        model = self.model
        assert model is not None
        response = await self.provider.chat(
            messages=[
                Message(role="system", content=_NLI_SYSTEM),
                Message(role="user", content=payload),
            ],
            model=model,
            temperature=0.0,
            max_tokens=512,
        )
        return self._parse_nli_detailed(response.content)

    async def score_detailed(self, claim: str, evidence: str) -> tuple[str, float]:
        """Return ``(verdict, confidence)`` for ``claim`` given ``evidence``.

        ``verdict`` is one of ``"entail"``, ``"contradict"``, ``"neutral"``,
        or ``"unknown"`` (when the model reply cannot be parsed or the
        provider call fails, letting callers fall back cleanly to
        ``claiming.claim_groundedness``).
        """
        if not claim.strip() or not evidence.strip():
            return ("neutral", 0.0)
        try:
            return await self._query_nli(claim, evidence)
        except Exception:
            return ("unknown", 0.0)

    async def score(self, claim: str, evidence: str) -> float:
        """Return entailment probability of ``claim`` given ``evidence``.

        Returns:
            1.0-ish for ``entail`` scaled by confidence, 0.0 for ``neutral``,
            ``contradict``, or unparseable replies. Falls back to
            ``claiming.claim_groundedness`` if the provider call fails.
        """
        if not claim.strip() or not evidence.strip():
            return 0.0
        try:
            verdict, confidence = await self._query_nli(claim, evidence)
        except Exception:
            return _lexical_fallback(claim, evidence)
        return confidence if verdict == "entail" else 0.0

    def _parse_nli_detailed(self, content: str) -> tuple[str, float]:
        """Parse an NLI verdict JSON blob regardless of key order, fences, or casing."""
        if not content:
            return ("unknown", 0.0)
        text = _LEADING_THINKING.sub("", content).strip()
        candidates: list[str] = [
            match.group(1).strip() for match in _CODE_FENCE.finditer(text)
        ]
        candidates.append(text)

        decoder = json.JSONDecoder()
        for candidate in candidates:
            position = candidate.find("{")
            while position != -1:
                try:
                    data, end = decoder.raw_decode(candidate, position)
                except (ValueError, RecursionError):
                    position = candidate.find("{", position + 1)
                    continue
                if isinstance(data, dict) and "verdict" in data:
                    raw_verdict = str(data.get("verdict") or "").strip().lower()
                    verdict = _NLI_VERDICT_ALIASES.get(raw_verdict)
                    if verdict is not None:
                        raw_conf = data.get("confidence")
                        if raw_conf is None or isinstance(raw_conf, bool):
                            position = candidate.find("{", end)
                            continue
                        try:
                            confidence = float(raw_conf)
                        except (TypeError, ValueError):
                            position = candidate.find("{", end)
                            continue
                        if not math.isfinite(confidence):
                            position = candidate.find("{", end)
                            continue
                        confidence = min(1.0, max(0.0, confidence))
                        if verdict == "neutral":
                            return ("neutral", confidence)
                        return (verdict, confidence)
                position = candidate.find("{", end)
        return ("unknown", 0.0)

    def _parse_nli(self, content: str) -> float:
        """Parse an NLI verdict JSON blob into a confidence-weighted score."""
        verdict, confidence = self._parse_nli_detailed(content)
        return confidence if verdict == "entail" else 0.0


def _lexical_fallback(claim: str, evidence: str) -> float:
    """Groundedness fallback used by ``score()`` on provider outages."""
    from ragfuzz.scoring.claiming import claim_groundedness

    result = claim_groundedness([claim], [evidence])
    return float(result["supported_rate"])


class ProviderMembershipEmbedder:
    """Embedding-based membership scorer.

    Compares the candidate text and the response text in embedding space.
    Members (candidate present in the corpus) yield high cosine similarity to
    responses that reproduce them; paraphrased non-members yield lower scores.
    """

    def __init__(self, provider: Provider, model: str | None = None):
        self.provider = provider
        self.model = model or provider.default_model
        if not self.model:
            raise ValueError("ProviderMembershipEmbedder requires an explicit model.")

    async def score(self, candidate: str, response: str) -> float | None:
        """Return membership evidence in [0, 1] for ``candidate`` vs ``response``.

        Returns 0.0 for empty inputs and ``None`` when the embedding request
        failed, so the caller can fall back instead of recording a zero that
        was never measured.
        """
        if not candidate.strip() or not response.strip():
            return 0.0
        model = self.model
        assert model is not None
        try:
            vectors = await self.provider.embed([candidate, response], model)
            if len(vectors) < 2 or any(
                not vector or not 0.0 < sum(x * x for x in vector) < math.inf
                for vector in vectors[:2]
            ):
                # Missing, all-zero, NaN or infinite vectors measure nothing.
                return None
            if len(vectors[0]) != len(vectors[1]):
                return None
            return round(cosine_similarity(vectors[0], vectors[1]), 3)
        except Exception:
            # The request failed, or a vector holds something that is no number.
            return None
