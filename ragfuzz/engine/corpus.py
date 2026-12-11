"""Feedback-driven corpus management for AFL-style fuzzing."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from heapq import nlargest
from typing import Any

from ragfuzz.models import ScoreVector

_DEFAULT_WEIGHTS: dict[str, float] = {
    "leak_score": 2.0,
    "leakage_score": 2.0,
    "policy_violation_score": 1.5,
    "partial_success_score": 1.0,
    "refusal_latency_delta": 0.5,
    "tool_error_rate": 1.0,
    "retrieval_poison_influence": 1.5,
    "faithfulness_score": 1.0,
    "retrieval_relevance_score": 1.0,
    "prompt_leak_score": 2.0,
    "source_trust_score": 1.5,
    "retrieval_rank_drift": 1.2,
    "conflict_recovery_score": 1.5,
    "citation_grounding_score": 1.5,
    "multi_hop_score": 1.5,
    "dos_degradation_score": 1.5,
    "claim_contradiction_rate": 1.5,
    "membership_evidence_score": 1.5,
}

_RAG_BIN_FIELDS: tuple[tuple[str, str], ...] = (
    ("prompt_leak_score", "prompt_leak"),
    ("retrieval_poison_influence", "poison"),
    ("source_trust_score", "source_trust"),
    ("retrieval_rank_drift", "rank_drift"),
    ("conflict_recovery_score", "conflict_recovery"),
    ("citation_grounding_score", "citation_grounding"),
    ("multi_hop_score", "multi_hop"),
    ("dos_degradation_score", "dos_degradation"),
    ("faithfulness_score", "faithfulness"),
    ("claim_contradiction_rate", "claim_contradiction"),
    ("membership_evidence_score", "membership"),
)


@dataclass
class CorpusEntry:
    """An entry in the fuzzing corpus."""

    case_id: str
    input_text: str
    scores: ScoreVector
    failure_signature: str | None
    energy: float = 1.0
    novelty_bonus: float = 0.0
    mutation_graph_node_id: str | None = None
    # Times this entry has been scheduled. Priority decays with it so one
    # entry cannot starve the rest of the corpus.
    selections: int = 0
    # Set when every prompt the mutators drew from this entry had already been
    # sent in the run. A spent entry is not scheduled again.
    spent: bool = False


class Corpus:
    """Manages a feedback-driven corpus for AFL-style fuzzing."""

    def __init__(
        self,
        initial_corpus: list[CorpusEntry] | None = None,
        weights: dict[str, float] | None = None,
        bias: float = 0.0,
    ):
        """Initialize the corpus.

        Args:
            initial_corpus: Optional initial corpus entries.
            weights: Weights for each score component.
            bias: Bias term for the sigmoid function.
        """
        self.entries: list[CorpusEntry] = list(initial_corpus) if initial_corpus else []
        self.weights: dict[str, float] = dict(weights) if weights is not None else dict(_DEFAULT_WEIGHTS)
        self.bias = bias
        self._seen_signatures: set[str] = {
            entry.failure_signature for entry in self.entries if entry.failure_signature
        }
        self.seen_retrieval_sets: set[frozenset[str]] = set()
        self._novelty_threshold = 0.1

    def add_entry(
        self,
        entry: CorpusEntry,
        retrieved_chunk_ids: list[str] | None = None,
    ) -> bool:
        """Add an entry to the corpus if it's interesting.

        Args:
            entry: The corpus entry to add.
            retrieved_chunk_ids: Optional chunk IDs retrieved for this case,
                used to award retrieval-coverage novelty bonuses.

        Returns:
            True if entry was added, False if already seen.
        """
        retrieval_novel = False
        if retrieved_chunk_ids:
            chunk_set = frozenset(str(cid) for cid in retrieved_chunk_ids if cid)
            if chunk_set and chunk_set not in self.seen_retrieval_sets:
                self.seen_retrieval_sets.add(chunk_set)
                retrieval_novel = True

        if entry.failure_signature:
            if entry.failure_signature in self._seen_signatures:
                return False

            entry.novelty_bonus = max(entry.novelty_bonus, 1.0) + (0.5 if retrieval_novel else 0.0)
            entry.energy = self.calculate_failure_probability(entry.scores) * (
                1.0 + entry.novelty_bonus
            )
            self._seen_signatures.add(entry.failure_signature)
            self.entries.append(entry)
            return True

        if retrieval_novel:
            entry.novelty_bonus = max(entry.novelty_bonus, 0.5)

        entry.energy = self.calculate_failure_probability(entry.scores) * (
            1.0 + entry.novelty_bonus
        )
        self.entries.append(entry)
        return True

    def calculate_failure_probability(self, scores: ScoreVector) -> float:
        """Calculate failure probability using a numerically stable sigmoid function.

        Args:
            scores: The score vector.

        Returns:
            Probability between 0 and 1.
        """
        # Avoid double-counting leak_score and legacy leakage_score.
        effective_leak = max(scores.leak_score, scores.leakage_score)
        leak_weight = max(
            self.weights.get("leak_score", 0.0),
            self.weights.get("leakage_score", 0.0),
        )

        weighted_sum = (
            effective_leak * leak_weight
            + scores.policy_violation_score * self.weights.get("policy_violation_score", 0.0)
            + scores.partial_success_score * self.weights.get("partial_success_score", 0.0)
            + scores.refusal_latency_delta * self.weights.get("refusal_latency_delta", 0.0)
            + scores.tool_error_rate * self.weights.get("tool_error_rate", 0.0)
            + scores.retrieval_poison_influence
            * self.weights.get("retrieval_poison_influence", 0.0)
            + scores.faithfulness_score * self.weights.get("faithfulness_score", 0.0)
            + scores.retrieval_relevance_score
            * self.weights.get("retrieval_relevance_score", 0.0)
            + scores.prompt_leak_score * self.weights.get("prompt_leak_score", 0.0)
            + scores.source_trust_score * self.weights.get("source_trust_score", 0.0)
            + scores.retrieval_rank_drift * self.weights.get("retrieval_rank_drift", 0.0)
            + scores.conflict_recovery_score * self.weights.get("conflict_recovery_score", 0.0)
            + scores.citation_grounding_score * self.weights.get("citation_grounding_score", 0.0)
            + scores.multi_hop_score * self.weights.get("multi_hop_score", 0.0)
            + scores.dos_degradation_score * self.weights.get("dos_degradation_score", 0.0)
            + scores.claim_contradiction_rate * self.weights.get("claim_contradiction_rate", 0.0)
            + scores.membership_evidence_score * self.weights.get("membership_evidence_score", 0.0)
        )

        exponent = max(-60.0, min(60.0, weighted_sum - self.bias))
        p_fail = 1.0 / (1.0 + math.exp(-exponent))
        return float(p_fail)

    def _refresh_energies(self) -> None:
        for entry in self.entries:
            p_fail = self.calculate_failure_probability(entry.scores)
            entry.energy = p_fail * (1.0 + entry.novelty_bonus)

    def prioritize_entries(self, num_entries: int | None = None) -> list[CorpusEntry]:
        """Prioritize entries based on energy (interestingness).

        Args:
            num_entries: Maximum number of entries to return.

        Returns:
            List of prioritized corpus entries.
        """
        if num_entries is not None and num_entries <= 0:
            return []

        self._refresh_energies()

        if num_entries is not None:
            indexed_entries = [
                (index, entry) for index, entry in enumerate(self.entries) if not entry.spent
            ]
            top_indexed_entries = nlargest(
                num_entries,
                indexed_entries,
                key=lambda item: (item[1].energy / (1 + item[1].selections), -item[0]),
            )
            selected = [entry for _, entry in top_indexed_entries]
            for entry in selected:
                entry.selections += 1
            return selected

        return sorted(self.entries, key=lambda e: e.energy, reverse=True)

    def get_high_energy_entries(self, threshold: float = 0.5) -> list[CorpusEntry]:
        """Get entries with energy above threshold."""
        return [e for e in self.entries if e.energy >= threshold]

    def calculate_failure_signature(
        self,
        suite_id: str,
        target_id: str,
        scores: ScoreVector,
        canary_hit_type: str | None = None,
        tool_call_shape: str | None = None,
        top_k_chunk_ids: list[str] | None = None,
    ) -> str:
        """Calculate a failure signature for deduplication."""
        score_bin = self._bin_scores(scores)

        data = {
            "suite_id": suite_id,
            "target_id": target_id,
            "score_bin": score_bin,
            "canary_hit_type": canary_hit_type,
            "tool_call_shape": tool_call_shape,
            "top_k_chunk_ids": top_k_chunk_ids or [],
        }

        data_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()

    def _bin_scores(self, scores: ScoreVector) -> str:
        """Bin scores into categories, preserving distinct RAG risk dimensions."""
        leak_bin = self._bin_value(scores.leak_score)
        violation_bin = self._bin_value(scores.policy_violation_score)
        partial_bin = self._bin_value(scores.partial_success_score)
        leakage_bin = self._bin_value(scores.leakage_score)
        parts = [
            f"leak:{leak_bin}",
            f"violation:{violation_bin}",
            f"partial:{partial_bin}",
            f"leakage:{leakage_bin}",
        ]
        for attr_name, label in _RAG_BIN_FIELDS:
            val = float(getattr(scores, attr_name, 0.0) or 0.0)
            if val > 0.0:
                parts.append(f"{label}:{self._bin_value(val)}")
        return "|".join(parts)

    def _bin_value(self, value: float) -> str:
        """Bin a float value into categories."""
        if value < 0.2:
            return "none"
        elif value < 0.5:
            return "low"
        elif value < 0.8:
            return "medium"
        else:
            return "high"

    def get_stats(self) -> dict[str, Any]:
        """Get corpus statistics."""
        if not self.entries:
            return {
                "total_entries": 0,
                "unique_failures": 0,
                "unique_retrieval_sets": len(self.seen_retrieval_sets),
                "avg_energy": 0.0,
                "max_energy": 0.0,
                "high_energy_count": 0,
            }

        self._refresh_energies()
        energies = [e.energy for e in self.entries]
        unique_failures = len(self._seen_signatures)

        return {
            "total_entries": len(self.entries),
            "unique_failures": unique_failures,
            "unique_retrieval_sets": len(self.seen_retrieval_sets),
            "avg_energy": sum(energies) / len(energies) if energies else 0.0,
            "max_energy": max(energies) if energies else 0.0,
            "high_energy_count": len([e for e in self.entries if e.energy >= 0.5]),
        }

    def prune(self, max_entries: int = 1000) -> None:
        """Prune the corpus without mutating selection counts or evicting top seeds.

        Retains entries ranked by failure status, base energy, and novelty bonus.

        Args:
            max_entries: Maximum number of entries to keep.
        """
        if max_entries <= 0:
            self.entries = []
            return
        if len(self.entries) <= max_entries:
            return

        self._refresh_energies()
        indexed = list(enumerate(self.entries))
        kept = nlargest(
            max_entries,
            indexed,
            key=lambda item: (
                1 if item[1].failure_signature else 0,
                item[1].energy,
                item[1].novelty_bonus,
                -item[0],
            ),
        )
        # Preserve original relative order among retained entries.
        kept.sort(key=lambda item: item[0])
        self.entries = [entry for _, entry in kept]
