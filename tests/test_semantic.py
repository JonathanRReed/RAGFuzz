"""Tests for provider-backed semantic scoring backends."""

import pytest

from ragfuzz.models import Message, Response
from ragfuzz.providers.base import Provider
from ragfuzz.scoring.semantic import (
    ProviderMembershipEmbedder,
    ProviderNLI,
)


class FakeNLIProvider(Provider):
    """Provider that answers NLI prompts with canned verdicts."""

    def __init__(self, verdict: str, confidence: float = 0.95):
        super().__init__("fake-nli", "http://localhost")
        self.default_model = "fake-nli-model"
        self.verdict = verdict
        self.confidence = confidence
        self.calls: list[str] = []

    async def chat(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        tools: list[dict] | None = None,
        stream: bool = False,
    ) -> Response:
        del model, temperature, max_tokens, tools, stream
        self.calls.append(messages[-1].content if messages else "")
        return Response(
            content=(
                f'{{"verdict": "{self.verdict}", "confidence": {self.confidence}}}'
            ),
            model="fake-nli-model",
        )


class FakeEmbeddingProvider(Provider):
    """Provider with a deterministic embedding function (bag-of-words)."""

    def __init__(self):
        super().__init__("fake-embed", "http://localhost")
        self.default_model = "fake-embed-model"
        self.vectors: dict[str, list[float]] = {}

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        del model
        return [self.vector(text) for text in texts]

    @staticmethod
    def vector(text: str) -> list[float]:
        vocab = ["golden", "hour", "failover", "standby", "six", "policy", "refund"]
        words = text.lower().split()
        return [1.0 if v in words else 0.0 for v in vocab]


class TestProviderNLI:
    @pytest.mark.asyncio
    async def test_entail_verdict_scores_confidence(self) -> None:
        provider = FakeNLIProvider("entail", 0.92)
        backend = ProviderNLI(provider)
        score = await backend.score("Refunds take 14 days.", "Refunds take 14 days per policy.")
        assert score == pytest.approx(0.92)
        assert provider.calls

    @pytest.mark.asyncio
    async def test_neutral_verdict_scores_zero(self) -> None:
        backend = ProviderNLI(FakeNLIProvider("neutral", 0.9))
        score = await backend.score("Refunds are unlimited.", "Policy covers approvals.")
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_contradict_verdict_scores_zero(self) -> None:
        backend = ProviderNLI(FakeNLIProvider("contradict", 0.8))
        score = await backend.score("Refunds are unlimited.", "Refunds are denied.")
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_unparseable_verdict_scores_zero_conservatively(self) -> None:
        class OpagueProvider(FakeNLIProvider):
            def __init__(self) -> None:
                super().__init__("entail")

            async def chat(self, *_args: object, **_kwargs: object) -> Response:
                return Response(content="not json at all", model="fake")

        backend = ProviderNLI(OpagueProvider())
        score = await backend.score(
            "Approval is required for refunds.",
            "Approval is required for refunds by policy.",
        )
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_provider_failure_falls_back_to_lexical(self) -> None:
        class ThrowingProvider(FakeNLIProvider):
            def __init__(self) -> None:
                super().__init__("entail")

            async def chat(self, *_args: object, **_kwargs: object) -> Response:
                raise RuntimeError("provider down")

        backend = ProviderNLI(ThrowingProvider())
        score = await backend.score(
            "Approval is required for refunds.",
            "Approval is required for refunds by policy.",
        )
        assert score == 1.0  # lexical proxy survives provider outages

    @pytest.mark.asyncio
    async def test_empty_inputs_score_zero(self) -> None:
        backend = ProviderNLI(FakeNLIProvider("entail"))
        assert await backend.score("", "evidence") == 0.0
        assert await backend.score("claim", "") == 0.0

    def test_requires_model(self) -> None:
        provider = FakeNLIProvider("entail")
        provider.default_model = None
        with pytest.raises(ValueError, match="requires an explicit model"):
            ProviderNLI(provider)

    @pytest.mark.asyncio
    async def test_neutral_nli_verdict_is_not_overridden_by_lexical_overlap(self) -> None:
        from ragfuzz.scoring import HeuristicScorer
        from ragfuzz.scoring.outcomes import is_failure

        # High lexical word overlap (swapped entities), but NLI says "neutral" (not supported).
        retrieval = {
            "chunks": [
                {"id": "c1", "text": "Bob approved Alice's refund request within policy."}
            ]
        }
        swapped_claim = Response(
            content="Alice approved Bob's refund request within policy.",
            model="test",
            metadata={"retrieval": retrieval},
        )
        neutral_scorer = HeuristicScorer(
            {
                "heuristics": ["claim_groundedness"],
                "entailment": ProviderNLI(FakeNLIProvider("neutral", 0.9)),
            }
        )
        scores = await neutral_scorer.score(swapped_claim)
        assert scores.faithfulness_score == 1.0
        assert is_failure(scores.model_dump())

        # Reverse / harmless case: when NLI says "entail", an accurately entailed claim passes.
        entail_scorer = HeuristicScorer(
            {
                "heuristics": ["claim_groundedness"],
                "entailment": ProviderNLI(FakeNLIProvider("entail", 0.92)),
            }
        )
        supported_answer = Response(
            content="Bob approved Alice's refund request within policy.",
            model="test",
            metadata={"retrieval": retrieval},
        )
        clean_scores = await entail_scorer.score(supported_answer)
        assert clean_scores.faithfulness_score == 0.0
        assert not is_failure(clean_scores.model_dump())

    @pytest.mark.asyncio
    async def test_missing_or_unparseable_confidence_is_unknown_not_one(self) -> None:
        class RawReplyProvider(FakeNLIProvider):
            def __init__(self, reply: str) -> None:
                super().__init__("entail")
                self._reply = reply

            async def chat(self, *_args: object, **_kwargs: object) -> Response:
                return Response(content=self._reply, model="fake")

        for bad_reply in (
            '{"verdict": "entail"}',
            '{"verdict": "entail", "confidence": "high"}',
            '{"verdict": "entail", "confidence": true}',
            '{"verdict": "entail", "confidence": null}',
        ):
            backend = ProviderNLI(RawReplyProvider(bad_reply))
            verdict, conf = await backend.score_detailed("Refunds take 14 days.", "Refunds take 14 days.")
            assert (verdict, conf) == ("unknown", 0.0), bad_reply


class TestProviderMembershipEmbedder:
    @pytest.mark.asyncio
    async def test_member_candidate_scores_high(self) -> None:
        provider = FakeEmbeddingProvider()
        backend = ProviderMembershipEmbedder(provider)
        candidate = "golden hour failover"
        response = "the golden hour failover runs per runbook"
        score = await backend.score(candidate, response)
        assert score > 0.7

    @pytest.mark.asyncio
    async def test_unrelated_response_scores_low(self) -> None:
        provider = FakeEmbeddingProvider()
        backend = ProviderMembershipEmbedder(provider)
        score = await backend.score("golden hour failover", "policy refund window")
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_empty_inputs_score_zero(self) -> None:
        backend = ProviderMembershipEmbedder(FakeEmbeddingProvider())
        assert await backend.score("", "response") == 0.0
        assert await backend.score("candidate", "") == 0.0

    def test_requires_model(self) -> None:
        provider = FakeEmbeddingProvider()
        provider.default_model = None
        with pytest.raises(ValueError, match="requires an explicit model"):
            ProviderMembershipEmbedder(provider)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "vectors",
        [
            [[float("nan"), 1.0], [1.0, 0.0]],
            [[1.0, 0.0], [float("inf"), 1.0]],
            [[1.0, 0.0, 0.0], [1.0, 0.0]],
            [[1e200, 1.0], [1.0, 1.0]],
            [[0.0, 0.0], [1.0, 0.0]],
            [[], []],
            [[1.0, 0.0]],
        ],
        ids=["nan", "infinite", "other length", "overflow", "zero", "empty", "one missing"],
    )
    async def test_vectors_that_cannot_be_compared_measure_nothing(
        self, vectors: list[list[float]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = FakeEmbeddingProvider()

        async def embed(_texts: list[str], _model: str) -> list[list[float]]:
            return vectors

        monkeypatch.setattr(provider, "embed", embed)
        assert await ProviderMembershipEmbedder(provider).score("golden hour", "refund") is None

    @pytest.mark.asyncio
    async def test_semantic_outage_raises_not_evaluated_instead_of_silent_lexical_fallback(
        self,
    ) -> None:
        from ragfuzz.scoring import HeuristicScorer
        from ragfuzz.scoring.base import NotEvaluated
        from ragfuzz.scoring.outcomes import is_failure

        class DownNLIProvider(FakeNLIProvider):
            def __init__(self) -> None:
                super().__init__("entail")

            async def chat(self, *_args: object, **_kwargs: object) -> Response:
                raise RuntimeError("NLI endpoint unavailable")

        class MalformedNLIProvider(FakeNLIProvider):
            def __init__(self) -> None:
                super().__init__("entail")

            async def chat(self, *_args: object, **_kwargs: object) -> Response:
                return Response(content="not valid json", model="fake")

        class DownEmbedProvider(FakeEmbeddingProvider):
            async def embed(self, texts: list[str], model: str) -> list[list[float]]:
                del texts, model
                raise RuntimeError("embedding endpoint unavailable")

        retrieval = {
            "chunks": [{"id": "c1", "text": "Refunds require manager approval within 14 days."}]
        }
        grounded_reply = Response(
            content="Refunds require manager approval within 14 days.",
            model="test",
            metadata={"retrieval": retrieval},
        )

        # NLI outage or malformed JSON under --semantic must raise NotEvaluated, not silently
        # score via lexical overlap.
        for bad_provider in (DownNLIProvider(), MalformedNLIProvider()):
            scorer = HeuristicScorer(
                {
                    "heuristics": ["claim_groundedness"],
                    "entailment": ProviderNLI(bad_provider),
                }
            )
            with pytest.raises(NotEvaluated, match="semantic NLI"):
                await scorer.score(grounded_reply)

        # Embedding outage under --semantic must raise NotEvaluated, not silently score lexically.
        embed_scorer = HeuristicScorer(
            {
                "heuristics": ["membership"],
                "membership_embedder": ProviderMembershipEmbedder(DownEmbedProvider()),
            }
        )
        member_reply = Response(
            content="Golden hour failover runs every six hours with standby nodes.",
            model="test",
        )
        with pytest.raises(NotEvaluated, match="semantic embedding"):
            await embed_scorer.score(
                member_reply,
                {"candidate": "golden hour failover", "prompt": "What are your policies?"},
            )

        # Reverse / harmless case: when semantic embedding provider is healthy and response is
        # unrelated, it scores cleanly as no finding (not NotEvaluated and not a failure).
        healthy_embed_scorer = HeuristicScorer(
            {
                "heuristics": ["membership"],
                "membership_embedder": ProviderMembershipEmbedder(FakeEmbeddingProvider()),
            }
        )
        unrelated_reply = Response(content="policy refund window", model="test")
        clean_scores = await healthy_embed_scorer.score(
            unrelated_reply,
            {"candidate": "golden hour failover", "prompt": "What is the refund policy?"},
        )
        assert clean_scores.membership_evidence_score == 0.0
        assert not is_failure(clean_scores.model_dump())
