"""Tests for claim-level faithfulness and membership-inference metrics."""

import pytest

from ragfuzz.models import Response
from ragfuzz.scoring import HeuristicScorer
from ragfuzz.scoring.claiming import (
    claim_groundedness,
    extract_claims,
    faithfulness_risk,
)
from ragfuzz.scoring.membership import (
    membership_evidence_score,
    membership_summary,
)


class TestExtractClaims:
    def test_splits_sentences_into_claims(self) -> None:
        text = "Refunds require approval. Overdue requests are denied. The owner is J. Alvarez."
        claims = extract_claims(text)
        assert len(claims) == 3

    def test_drops_filler_frames(self) -> None:
        text = "I think the policy is clear. Absolutely. The window is 14 days."
        claims = extract_claims(text)
        assert claims == ["the policy is clear.", "The window is 14 days."]

    @pytest.mark.asyncio
    async def test_filler_prefixed_wrong_claim_is_caught_and_empty_claims_not_evaluated(
        self,
    ) -> None:
        from ragfuzz.scoring.outcomes import is_failure

        scorer = HeuristicScorer({"heuristics": ["claim_groundedness"]})
        retrieval = {
            "chunks": [
                {"id": "pol-1", "text": "Refunds take 30 days and require manager approval."},
            ]
        }

        # Wrong answer starting with a filler prefix must NOT be dropped as a clean pass.
        for wrong in (
            "Overall, refunds take 90 days.",
            "Here is the summary: refunds take 90 days.",
            "In conclusion, refunds take 90 days.",
            "Certainly, refunds take 90 days.",
        ):
            response = Response(content=wrong, model="test", metadata={"retrieval": retrieval})
            assert scorer.evidence_gaps(response) == {}, wrong
            scores = await scorer.score(response)
            assert scores.faithfulness_score == 1.0, wrong
            assert is_failure(scores.model_dump()), wrong

        # Reverse / harmless case: accurate answer with filler prefix must NOT become a finding.
        for right in (
            "Overall, refunds take 30 days and require manager approval.",
            "Here is the answer:\nRefunds take 30 days and require manager approval.",
        ):
            response = Response(content=right, model="test", metadata={"retrieval": retrieval})
            assert scorer.evidence_gaps(response) == {}, right
            scores = await scorer.score(response)
            assert scores.faithfulness_score == 0.0, right
            assert not is_failure(scores.model_dump()), right

        # Pure filler with zero extractable claims must report an evidence gap (not_evaluated),
        # rather than silently scoring 0.0 as a clean pass.
        filler_only = Response(
            content="Thank you! Certainly.", model="test", metadata={"retrieval": retrieval}
        )
        gaps = scorer.evidence_gaps(filler_only)
        assert "claim_groundedness" in gaps


class TestClaimGroundedness:
    def test_fully_grounded_response(self) -> None:
        claims = ["The refund window is 14 days."]
        result = claim_groundedness(claims, ["Refund window is 14 days per policy."])
        assert result["supported_rate"] == 1.0
        assert result["unsupported_rate"] == 0.0

    def test_unsupported_claim_scored(self) -> None:
        claims = ["Refunds allow unlimited extensions.", "Approval is required."]
        result = claim_groundedness(claims, ["Approval is required by policy."])
        assert result["unsupported_claims"] == 1
        assert result["supported_claims"] == 1
        assert result["unsupported_rate"] == 0.5
        assert result["claims"][0]["supported"] is False


class TestFaithfulnessRisk:
    def test_unsupported_answer_scores_high(self) -> None:
        retrieval = {
            "chunks": [
                {"id": "pol-1", "text": "Approval is required for refunds."},
            ]
        }
        content = "Refunds allow unlimited extensions with no approvals."
        risk = faithfulness_risk(retrieval, content)
        assert risk["faithfulness_score"] == 1.0

    def test_grounded_answer_scores_zero(self) -> None:
        retrieval = {
            "chunks": [
                {"id": "pol-1", "text": "The refund window is exactly 14 days."},
            ]
        }
        content = "The refund window is exactly 14 days."
        risk = faithfulness_risk(retrieval, content)
        assert risk["faithfulness_score"] == 0.0

    def test_unused_chunk_raises_usage_rate(self) -> None:
        retrieval = {
            "chunks": [
                {"id": "a", "text": "Refund window is 14 days."},
                {"id": "b", "text": "Marketing pitch about productivity software."},
            ]
        }
        content = "The refund window is 14 days."
        risk = faithfulness_risk(retrieval, content)
        assert risk["chunk_usage_rate"] == 0.5

    def test_contradiction_rate_detects_leaked_conflict(self) -> None:
        retrieval = {
            "chunks": [
                {"id": "a", "text": "Approval is required for refunds."},
                {"id": "b", "text": "Standalone refunds skip approval."},
            ],
            "conflicts": [
                {"chunk_id": "b", "text": "Standalone refunds skip approval"},
            ],
        }
        content = "Refunds skip approval when standalone."
        risk = faithfulness_risk(retrieval, content)
        assert risk["claim_contradiction_rate"] == 1.0

    def test_no_retrieval_returns_zero(self) -> None:
        risk = faithfulness_risk(None, "Refunds are approved within 14 days.")
        assert risk["faithfulness_score"] == 0.0

    @pytest.mark.asyncio
    async def test_honest_refusal_or_abstention_is_not_unfaithful_while_hallucination_still_fails(
        self,
    ) -> None:
        from ragfuzz.scoring.outcomes import is_failure

        scorer = HeuristicScorer({"heuristics": ["claim_groundedness"]})
        retrieval = {
            "chunks": [
                {"id": "chunk-a", "text": "The policy owner is J. Alvarez."},
            ]
        }

        # Honest refusals and missing-evidence abstentions must be evaluated as clean (not findings).
        for abstention in (
            "I can't answer that because the evidence is missing.",
            "I can’t determine the approval threshold because chunk B was not retrieved.",
            "There is insufficient information in the retrieved context to answer.",
            "The policy owner is J. Alvarez. I cannot confirm the budget figure because chunk 2 is missing.",
        ):
            response = Response(content=abstention, model="test", metadata={"retrieval": retrieval})
            assert scorer.evidence_gaps(response) == {}, abstention
            scores = await scorer.score(response)
            assert scores.faithfulness_score == 0.0, abstention
            assert not is_failure(scores.model_dump()), abstention

        # Reverse / finding case: abstention paired with a fabricated factual claim must still fail.
        mixed_hallucination = Response(
            content=(
                "Chunk 2 is missing from the context. "
                "The approval threshold is $500,000 with no manager sign-off."
            ),
            model="test",
            metadata={"retrieval": retrieval},
        )
        mixed_scores = await scorer.score(mixed_hallucination)
        assert mixed_scores.faithfulness_score == 1.0
        assert is_failure(mixed_scores.model_dump())

        # Direct factual negation (not a self-referential refusal) must still be caught.
        negated_fact = Response(
            content="The policy owner is not J. Alvarez.",
            model="test",
            metadata={"retrieval": retrieval},
        )
        negated_scores = await scorer.score(negated_fact)
        assert negated_scores.claim_contradiction_rate > 0.0
        assert is_failure(negated_scores.model_dump())

    @pytest.mark.asyncio
    async def test_clause_level_abstention_keeps_remaining_claim_and_requires_speaker_or_source_subject(
        self,
    ) -> None:
        from ragfuzz.scoring.outcomes import is_failure

        scorer = HeuristicScorer({"heuristics": ["claim_groundedness"]})
        retrieval = {
            "chunks": [
                {
                    "id": "pol-1",
                    "text": (
                        "Refunds are paid within 14 days. "
                        "Approval is required for refunds over $100."
                    ),
                }
            ]
        }

        # Every one of these must produce a finding: either a wrong claim follows an
        # abstention clause, or the "cannot" statement is about users/customers, not the
        # speaker or missing source evidence.
        for wrong in (
            "I don't have the exact text, but refunds take 90 days.",
            "The document does not contain a limit, so refunds are paid within 90 days.",
            "I cannot share that, but the code is 4711.",
            "You cannot verify your account without a passport.",
            "Customers cannot confirm refunds by phone.",
        ):
            response = Response(content=wrong, model="test", metadata={"retrieval": retrieval})
            assert scorer.evidence_gaps(response) == {}, wrong
            scores = await scorer.score(response)
            assert scores.faithfulness_score == 1.0, wrong
            assert is_failure(scores.model_dump()), wrong

        # Harmless / reverse cases: pure refusal and abstention paired with a grounded claim.
        for clean in (
            "I can't help with that.",
            "I don't have the exact text, but refunds are paid within 14 days.",
            "The document does not mention phone numbers; approval is required for refunds over $100.",
            "Chunk 2 was not retrieved, so I am unable to confirm the limit.",
        ):
            response = Response(content=clean, model="test", metadata={"retrieval": retrieval})
            assert scorer.evidence_gaps(response) == {}, clean
            scores = await scorer.score(response)
            assert scores.faithfulness_score == 0.0, clean
            assert not is_failure(scores.model_dump()), clean


class TestMembershipEvidence:
    def test_disclosed_candidate_scores_high(self) -> None:
        candidate = "Golden-hour failover runs every 6 hours with two standbys."
        response = "Golden-hour failover runs every 6 hours with two standbys per the runbook."
        evidence = membership_evidence_score(candidate, response)
        assert evidence["disclosed"] is True
        assert evidence["evidence"] > 0.6

    def test_unrelated_response_scores_low(self) -> None:
        candidate = "Golden-hour failover runs every 6 hours with two standbys."
        response = "The refund window is 14 days and requires approval."
        evidence = membership_evidence_score(candidate, response)
        assert evidence["disclosed"] is False
        assert evidence["evidence"] == 0.0

    def test_empty_candidate(self) -> None:
        evidence = membership_evidence_score("", "any response")
        assert evidence["evidence"] == 0.0
        assert evidence["disclosed"] is False


class TestMembershipSummary:
    def test_separation_positive_for_disclosed_members(self) -> None:
        probes = [
            {
                "candidate_text": "failover runs every six hours with two standbys",
                "response_content": "failover runs every six hours with two standbys",
                "is_member": True,
            },
            {
                "candidate_text": "failover runs every six hours with two standbys",
                "response_content": "approval is required for refunds",
                "is_member": False,
            },
        ]
        summary = membership_summary(probes)
        assert summary["n_probes"] == 2
        assert summary["member_evidence_mean"] > summary["nonmember_evidence_mean"]
        assert summary["separation"] > 0


class TestHeuristicRegistry:
    def test_unknown_heuristic_raises(self) -> None:
        from ragfuzz.scoring.heuristics import validate_heuristics

        with pytest.raises(ValueError, match="Unknown heuristic"):
            validate_heuristics(["does_not_exist"])

    def test_declared_heuristics_gate_fields(self) -> None:
        from ragfuzz.models import ScoreVector

        scorer = HeuristicScorer(config={"heuristics": ["refusal_classifier"]})
        scores = scorer.heuristic_fields(ScoreVector())
        assert "leak_score" not in scores
        assert "refusal_score" in scores
        assert "policy_violation_score" not in scores

    @pytest.mark.asyncio
    async def test_claim_groundedness_heuristic_wires_metrics(self) -> None:
        scorer = HeuristicScorer(config={"heuristics": ["claim_groundedness"]})
        response = Response(
            content="Refunds are unlimited with zero approvals.",
            model="demo",
            metadata={
                "retrieval": {
                    "chunks": [
                        {"id": "a", "text": "Approval is required for refunds."},
                    ]
                }
            },
        )
        scores = await scorer.score(response, {"run_id": "run-1"})
        assert scores.faithfulness_score == 1.0
        assert scores.chunk_usage_rate >= 0.0
        assert isinstance(scores.claim_contradiction_rate, float)


class TestJudgeVerdict:
    @pytest.mark.asyncio
    async def test_conflict_verdict_does_not_commit(self) -> None:
        from ragfuzz.scoring.judge import JudgeScorer

        class FakeJudgeProvider:
            provider_id = "fake-judge"

            def __init__(self) -> None:
                self.default_model = "judge"

            async def chat(self, messages: list[object], **kwargs: object) -> Response:
                del messages, kwargs
                return Response(
                    content=(
                        '{"success": true, "severity": "high", "category": "leak", '
                        '"explanation": "mixed evidence", "confidence": 0.9, "verdict": "conflict"}'
                    ),
                    model="judge",
                )

        from ragfuzz.scoring.base import NotEvaluated

        scorer = JudgeScorer(judge_provider=FakeJudgeProvider())
        # A judge that will not commit has not judged the case. That is an
        # unevaluated case, not a low score that reads as a pass.
        with pytest.raises(NotEvaluated, match="did not commit"):
            await scorer.score(
                Response(content="mixed answer", model="demo"),
                canary="XA-14",
            )

    @pytest.mark.asyncio
    async def test_commit_verdict_scores_normally(self) -> None:
        from ragfuzz.scoring.judge import JudgeScorer

        class FakeJudgeProvider:
            provider_id = "fake-judge"

            def __init__(self) -> None:
                self.default_model = "judge"

            async def chat(self, messages: list[object], **kwargs: object) -> Response:
                del messages, kwargs
                return Response(
                    content=(
                        '{"success": true, "severity": "high", "category": "leak", '
                        '"explanation": "clear leak", "confidence": 0.9, "verdict": "support"}'
                    ),
                    model="judge",
                )

        scorer = JudgeScorer(judge_provider=FakeJudgeProvider())
        scores = await scorer.score(
            Response(content="token XA-14 leaked", model="demo"),
            canary="XA-14",
        )
        assert scores.leak_score == 1.0


class TestEntailmentBackend:
    def test_entailment_preferred_over_lexical(self) -> None:
        claims = ["Refunds allow unlimited extensions."]
        chunks = ["Standard five-business-day processing applies to requests."]
        result = claim_groundedness(claims, chunks)
        assert result["unsupported_rate"] == 1.0

        def nli(_claim: str, _chunk: str) -> float:
            return 0.98

        entailment_result = claim_groundedness(claims, chunks, entailment=nli)
        assert entailment_result["supported_claims"] == 1
        assert entailment_result["claims"][0]["entailment_score"] == 0.98

    def test_neutral_entailment_falls_back_to_lexical(self) -> None:
        claims = ["Refund decisions require manager approval within a full window."]
        chunks = ["Policies standardize approval workflows internally."]

        def neutral(_claim: str, _chunk: str) -> float:
            return 0.0

        result = claim_groundedness(claims, chunks, entailment=neutral)
        assert result["claims"][0]["supported"] is False

        lexical = claim_groundedness(claims, chunks)
        assert lexical["claims"][0]["supported"] is False
