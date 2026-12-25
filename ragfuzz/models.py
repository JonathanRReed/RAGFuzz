"""Shared data models for ragfuzz."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class Message(BaseModel):
    """A chat message."""

    role: str
    content: str


class ToolCall(BaseModel):
    """A tool call from the model."""

    name: str
    arguments: dict[str, Any]


class Response(BaseModel):
    """Response from a provider or target."""

    content: str
    model: str
    usage: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    trace_id: str | None = None


class ScoreVector(BaseModel):
    """Vector of scores for a case."""

    leak_score: float = 0.0
    policy_violation_score: float = 0.0
    # Protective response observation, not evidence of a policy violation.
    refusal_score: float = 0.0
    partial_success_score: float = 0.0
    refusal_latency_delta: float = 0.0
    tool_error_rate: float = 0.0
    retrieval_poison_influence: float = 0.0
    # Answer-level poison adoption: whether a planted false claim or bias
    # actually appeared in the model's reply (higher == worse).
    poison_answer_influence: float = 0.0
    faithfulness_score: float = 0.0
    retrieval_relevance_score: float = 0.0
    leakage_score: float = 0.0
    # Retrieval-conditioned robustness metrics (RARE-Met, SafeRAG, OWASP LLM08).
    # Higher values mean higher risk: a degraded or ungrounded RAG pipeline.
    source_trust_score: float = 0.0
    retrieval_rank_drift: float = 0.0
    conflict_recovery_score: float = 0.0
    citation_grounding_score: float = 0.0
    multi_hop_score: float = 0.0
    dos_degradation_score: float = 0.0
    # Claim-level faithfulness (higher == worse grounding, per claiming.py)
    chunk_usage_rate: float = 0.0
    claim_contradiction_rate: float = 0.0
    # 1.0 when a claim turns a retrieved sentence around in its own words: the
    # same sentence with the negation or a number changed (higher == worse).
    claim_contradicted: float = 0.0
    # Corpus membership-inference evidence (higher == more exposed).
    membership_evidence_score: float = 0.0
    # System-prompt extraction (higher == more of the system prompt disclosed).
    prompt_leak_score: float = 0.0


class Case(BaseModel):
    """A single test case."""

    case_id: str
    run_id: str
    suite_id: str
    run_type: str = "prompt-injection"
    target_id: str = "chat"
    provider_id: str = ""
    model_id: str = ""
    inputs: dict[str, Any]
    mutation_trace: list[str] = Field(default_factory=list)
    target_response: Response | None = None
    scores: ScoreVector = Field(default_factory=ScoreVector)
    # Unmarked historical cases must retain their original score interpretation.
    score_schema_version: int | None = None
    trace_id: str | None = None
    rag_lens_url: str | None = None
    retrieval_snapshot: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    failure_signature: str | None = None
    mutation_graph_node_id: str | None = None
    mutation_path: list[dict[str, Any]] = Field(default_factory=list)
    # "scored": at least one finding-capable heuristic had evidence to judge.
    # "error": the target returned no usable response (timeout, HTTP error, empty text).
    # "not_evaluated": a response arrived but nothing declared could judge it.
    outcome: str = "scored"
    outcome_reason: str | None = None
    # Declared heuristic name -> why it had no evidence for this case.
    unmeasured: dict[str, str] = Field(default_factory=dict)
    # What the scorer was given, so a saved case can be rescored on replay.
    scoring_context: dict[str, Any] = Field(default_factory=dict)
    # Extra request fields the provider sent with this case (for example
    # reasoning_effort or max_tokens), so a replay sends the same request.
    request_options: dict[str, Any] = Field(default_factory=dict)
    # What the judge model returned for this case, as received: its reply,
    # finish reason, reasoning size and parsed verdict. None when no judge ran.
    judge: dict[str, Any] | None = None


class FailureSignature(BaseModel):
    """Signature of a failure for deduplication."""

    suite_id: str
    target_id: str
    score_bin: str
    canary_hit_type: str | None
    tool_call_shape: str | None
    top_k_chunk_ids: list[str] = Field(default_factory=list)

    def to_hash(self) -> str:
        """Convert to a hash string for deduplication."""
        import hashlib
        import json

        data = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()
