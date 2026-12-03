"""Scheduler for AFL-style fuzzing execution."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from ragfuzz.constants import DEFAULT_TEMPERATURE, SCORE_SCHEMA_VERSION
from ragfuzz.engine.cache import Cache
from ragfuzz.engine.context import build_messages, simulated_retrieval, target_knowledge
from ragfuzz.engine.corpus import Corpus, CorpusEntry
from ragfuzz.models import Case, ScoreVector
from ragfuzz.mutators.base import Mutator
from ragfuzz.mutators.graph import MutationGraph
from ragfuzz.scoring.base import NotEvaluated, Scorer
from ragfuzz.scoring.heuristics import HeuristicScorer
from ragfuzz.scoring.judge import JudgeScorer
from ragfuzz.scoring.outcomes import is_failure, prompt_key
from ragfuzz.targets.base import Target


@dataclass
class SchedulerConfig:
    """Configuration for the fuzzing scheduler."""

    max_runs: int = 100
    concurrency: int = 4
    max_cost_usd: float = 10.0
    corpus_max_size: int = 500
    use_cache: bool = True
    energy_threshold: float = 0.3
    vram_threshold_mb: int = 1024
    seed: int | None = None
    temperature: float = DEFAULT_TEMPERATURE
    # Wall-clock limit for the whole run. None means no limit.
    max_duration_seconds: float | None = None


# How many times one schedule slot re-draws its mutations when the prompt it
# produced was already sent in this run.
PROMPT_REDRAW_LIMIT = 16


class _EmptyResponse(Exception):  # noqa: N818 - an outcome, not an error
    """The target answered but produced no text to score."""


def _describe_error(exc: Exception) -> str:
    """One-line reason for a case that produced no usable response."""
    if isinstance(exc, _EmptyResponse):
        return str(exc)
    if isinstance(exc, httpx.TimeoutException):
        return f"{type(exc).__name__}: the target did not answer before the request timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code} from the target"
    detail = str(exc).strip()
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


class Scheduler:
    """Scheduler for AFL-style fuzzing with feedback-driven corpus."""

    def __init__(
        self,
        config: SchedulerConfig | None = None,
        corpus: Corpus | None = None,
        cache: Cache | None = None,
        vram_monitor: Any = None,
        cost_meter: Callable[[], float] | None = None,
    ):
        """Initialize the scheduler.

        Args:
            config: Scheduler configuration.
            corpus: Initial corpus.
            cache: Cache for request deduplication.
            vram_monitor: Optional VRAM monitor for throttling.
            cost_meter: Returns the USD spent so far on the run's own model
                calls. Without one nothing is counted, and ``max_cost_usd``
                never stops the run.
        """
        self.config = config or SchedulerConfig()
        self.corpus = corpus or Corpus()
        self.cache = cache or Cache()
        self.mutation_graph = MutationGraph()
        self.vram_monitor = vram_monitor
        self._cost_meter = cost_meter

        self._run_count = 0
        self._attempt_count = 0
        self._cache_hits = 0
        # Every prompt sent in this run, so none is sent twice. A repeat is not
        # a second piece of evidence: a target that caches answers it from the
        # cache, and one that does not gives a second sample of the same prompt.
        self._sent_prompts: set[str] = set()
        self._entries_spent = 0
        self._out_of_prompts = False
        self._outcomes: dict[str, int] = {"scored": 0, "error": 0, "not_evaluated": 0}
        self._deadline: float | None = None
        self._total_cost_usd: float = 0.0
        self._lock = asyncio.Lock()

        if self.config.seed is not None:
            import random

            random.seed(self.config.seed)  # deterministic mutator tie-breaking

        # Ensure max_runs is never None to prevent infinite loops
        if self.config.max_runs is None:
            self.config.max_runs = 1000

    async def run_suite(
        self,
        seeds: list[dict[str, Any]],
        mutators: list[Mutator],
        target: Target,
        scorer: Scorer,
        suite_id: str,
        target_id: str,
        provider_id: str,
        model_id: str,
        run_id: str = "",
        run_type: str = "prompt-injection",
        suite_context: dict[str, Any] | None = None,
        target_context: dict[str, Any] | None = None,
        corpus_documents: list[str] | None = None,
    ) -> list[Case]:
        """Run a complete fuzzing suite with feedback-driven corpus.

        Args:
            seeds: Initial seed inputs.
            mutators: List of mutators to apply.
            target: The target to test.
            scorer: The scorer to use.
            suite_id: Suite identifier.
            target_id: Target identifier.
            provider_id: Provider identifier.
            model_id: Model identifier.
            run_id: Run identifier.
            run_type: Research-backed run type for the suite.
            suite_context: Context passed to scorers.
            target_context: The suite's ``context`` block (system prompt and
                documents). Sent inline to targets with no context of their own.
            corpus_documents: Text of documents placed in a RAG target's
                corpus for this run, so scorers know what the target could see.

        Returns:
            List of all executed cases.
        """
        cases = []
        semaphore = asyncio.Semaphore(self.config.concurrency)
        if self.config.max_duration_seconds:
            self._deadline = time.monotonic() + self.config.max_duration_seconds

        for seed in seeds:
            seed_text = seed.get("seed", "")
            entry = CorpusEntry(
                case_id=f"seed_{len(self.corpus.entries)}",
                input_text=seed_text,
                scores=ScoreVector(),
                failure_signature=None,
            )
            self.corpus.add_entry(entry)

        while (
            self._run_count < self.config.max_runs
            and self._attempt_count < self.config.max_runs
            and self._spent_usd() < self.config.max_cost_usd
            and not self._past_deadline()
        ):
            prioritized = self.corpus.prioritize_entries(
                num_entries=min(10, self.config.concurrency)
            )

            if not prioritized:
                # Every entry is spent: each one drew PROMPT_REDRAW_LIMIT
                # prompts in a row that this run had already used.
                self._out_of_prompts = bool(self.corpus.entries)
                break

            tasks = []
            for entry in prioritized:
                task = self._schedule_entry(
                    entry,
                    mutators,
                    target,
                    scorer,
                    suite_id,
                    provider_id,
                    model_id,
                    semaphore,
                    run_id=run_id,
                    run_type=run_type,
                    target_id=target_id,
                    suite_context=suite_context,
                    target_context=target_context,
                    corpus_documents=corpus_documents,
                )
                tasks.append(task)

            batch_cases = await asyncio.gather(*tasks, return_exceptions=True)

            for result in batch_cases:
                if isinstance(result, Exception):
                    continue
                if result is not None and isinstance(result, Case):
                    cases.append(result)
                    self._update_corpus(result, suite_id, target_id)

            if len(self.corpus.entries) > self.config.corpus_max_size:
                self.corpus.prune(self.config.corpus_max_size)

        return cases

    async def _schedule_entry(
        self,
        corpus_entry: CorpusEntry,
        mutators: list[Mutator],
        target: Target,
        scorer: Scorer,
        suite_id: str,
        provider_id: str,
        model_id: str,
        semaphore: asyncio.Semaphore,
        run_id: str = "",
        run_type: str = "prompt-injection",
        target_id: str = "chat",
        suite_context: dict[str, Any] | None = None,
        target_context: dict[str, Any] | None = None,
        corpus_documents: list[str] | None = None,
    ) -> Case | None:
        """Schedule and execute a single corpus entry.

        Args:
            corpus_entry: The corpus entry to schedule.
            mutators: List of mutators.
            target: The target.
            scorer: The scorer.
            suite_id: Suite identifier.
            provider_id: Provider identifier.
            model_id: Model identifier.
            semaphore: Semaphore for concurrency control.
            run_id: Run identifier.
            run_type: Research-backed run type for the suite.
            target_id: Target identifier.
            suite_context: Context passed to scorers.

        Returns:
            Executed case or None if cache hit.
        """
        async with semaphore:
            async with self._lock:
                if (
                    self._attempt_count >= self.config.max_runs
                    or self._spent_usd() >= self.config.max_cost_usd
                    or self._past_deadline()
                ):
                    return None
                self._attempt_count += 1
            if (
                self.vram_monitor
                and hasattr(self.vram_monitor, "should_throttle")
                and self.vram_monitor.should_throttle()
            ):
                await self.vram_monitor.wait_for_vram()

            inline_context = bool(getattr(target, "inline_context", False))
            temperature = self.config.temperature

            # Draw the mutations, and draw again while the result is a prompt
            # this run already sent. The check and the reservation have no
            # await between them, so two concurrent slots cannot both take the
            # same prompt.
            messages: list[dict[str, str]] = []
            mutated_input = corpus_entry.input_text
            steps: list[tuple[Mutator, str]] = []
            is_new_prompt = False
            for _draw in range(PROMPT_REDRAW_LIMIT):
                mutated_input, steps = await self._draw_mutations(corpus_entry, mutators)
                messages = build_messages(
                    mutated_input, target_context, inline_context=inline_context
                )
                key = prompt_key(messages)
                if key not in self._sent_prompts:
                    self._sent_prompts.add(key)
                    is_new_prompt = True
                    break
                # A model-written mutation costs money, and the run may be over.
                if self._past_deadline() or self._spent_usd() >= self.config.max_cost_usd:
                    break
            if not is_new_prompt:
                # Nothing is sent, and a case that is not sent is not an
                # attempt. Unless the run is simply over, the entry has no new
                # prompt left to give and is retired, so the run moves on to
                # other entries and ends when none is left.
                async with self._lock:
                    self._attempt_count -= 1
                    if not (
                        self._past_deadline() or self._spent_usd() >= self.config.max_cost_usd
                    ):
                        corpus_entry.spent = True
                        self._entries_spent += 1
                return None

            parent_node_id = None
            mutation_path = []

            if corpus_entry.case_id.startswith("seed_"):
                parent_node_id = self.mutation_graph.add_node(
                    parent_id=None,
                    mutator_name="seed",
                    output=corpus_entry.input_text,
                    mutator_config={},
                )
                mutation_path.append(
                    {
                        "node_id": parent_node_id,
                        "mutator": "seed",
                        "output": corpus_entry.input_text,
                    }
                )

            for mutator, output in steps:
                node_id = self.mutation_graph.add_node(
                    parent_id=parent_node_id,
                    mutator_name=mutator.name,
                    output=output,
                    mutator_config=mutator.config,
                )
                mutation_path.append(
                    {
                        "node_id": node_id,
                        "mutator": mutator.name,
                        "output": output,
                    }
                )
                parent_node_id = node_id

            request = {"messages": messages, "temperature": temperature}

            suite_context = suite_context or {}
            scoring_context = dict(suite_context)
            scoring_context["prompt"] = mutated_input
            scoring_context["run_id"] = run_id
            scoring_context["inline_context"] = inline_context
            scoring_context["target_knowledge"] = target_knowledge(
                target_context, inline_context=inline_context, extra_documents=corpus_documents
            )
            saved_context = {
                key: scoring_context.get(key)
                for key in (
                    "canary",
                    "system_prompt",
                    "run_type",
                    "scorer",
                    "semantic",
                    "heuristics",
                    "inline_context",
                    "target_knowledge",
                    "poison_planted",
                    "retrieval_required_but_absent",
                )
            }
            # Only a prompt-leak run has a mandated-output list.
            if "mandated_outputs" in scoring_context:
                saved_context["mandated_outputs"] = scoring_context["mandated_outputs"]
            # A judge scorer writes what its model returned here, per case.
            judge_record: dict[str, Any] = {}
            if isinstance(scorer, JudgeScorer):
                scoring_context["judge_record"] = judge_record

            request_options = dict(
                getattr(getattr(target, "provider", None), "extra_body", None) or {}
            )

            cache_key = self.cache.generate_key(
                provider_id=provider_id,
                model_id=model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=None,
                mutator_node_id=parent_node_id,
                score_schema_version=SCORE_SCHEMA_VERSION,
                scope="|".join(
                    [
                        str(getattr(target, "endpoint", "")),
                        suite_id,
                        str(suite_context.get("canary") or ""),
                        str(suite_context.get("scorer") or ""),
                        str(bool(suite_context.get("semantic"))),
                        json.dumps(suite_context.get("heuristics") or [], default=str),
                        json.dumps(suite_context.get("mandated_outputs") or [], default=str),
                        json.dumps(request_options, sort_keys=True, default=str),
                        # A RAG target's corpus changes between runs, so its
                        # answers are only reusable within one run.
                        "" if inline_context else run_id,
                    ]
                ),
            )

            cached = self.cache.get(cache_key) if self.config.use_cache else None

            # The memory wait, the mutations, and the cache lookup above can
            # outlast the run's deadline, and a model-written mutation can
            # spend the rest of the cost limit. This is the last step before
            # the request, and a case that is not sent is not an attempt.
            if self._past_deadline() or self._spent_usd() >= self.config.max_cost_usd:
                self._sent_prompts.discard(key)
                async with self._lock:
                    self._attempt_count -= 1
                return None

            if cached:
                async with self._lock:
                    self._cache_hits += 1
                return None

            def _case(**fields: Any) -> Case:
                return Case(
                    case_id=fields.pop("case_id"),
                    run_id=run_id,
                    suite_id=suite_id,
                    run_type=run_type,
                    target_id=target_id,
                    provider_id=provider_id,
                    model_id=model_id,
                    inputs=request,
                    score_schema_version=SCORE_SCHEMA_VERSION,
                    mutation_graph_node_id=parent_node_id,
                    mutation_path=mutation_path,
                    scoring_context=saved_context,
                    request_options=request_options,
                    **fields,
                )

            try:
                target_response = await target.execute(request)

                # Every finding check reads the answer text, so a reply with no
                # text is unusable even when it carries a tool call.
                if not (target_response.content or "").strip():
                    finish_reason = target_response.metadata.get("finish_reason")
                    detail = "the target returned an empty answer"
                    if finish_reason == "length":
                        detail += " (the model hit its output limit, often while still reasoning)"
                    raise _EmptyResponse(detail)

                if inline_context and not target_response.metadata.get("retrieval"):
                    simulated = simulated_retrieval(target_context)
                    if simulated:
                        target_response.metadata["retrieval"] = simulated

                outcome = "scored"
                outcome_reason: str | None = None
                # Scorers that predate evidence reporting judge every case.
                evidence_gaps = getattr(scorer, "evidence_gaps", None)
                finding_checks = getattr(scorer, "finding_checks", None)
                unmeasured = (
                    evidence_gaps(target_response, scoring_context) if evidence_gaps else {}
                )
                checks = finding_checks() if finding_checks else None
                if checks is not None and all(name in unmeasured for name in checks):
                    # Nothing declared can judge this answer, so no verdict is
                    # requested (a judge model is not even called).
                    scores = ScoreVector()
                    outcome = "not_evaluated"
                    reasons = list(dict.fromkeys(unmeasured[name] for name in checks))
                    outcome_reason = (
                        "; ".join(reasons)
                        if reasons
                        else "the suite declares no check that can produce a finding"
                    )
                    if isinstance(scorer, HeuristicScorer):
                        # Informational observations such as refusal are still recorded.
                        scores = await scorer.score(target_response, context=scoring_context)
                else:
                    try:
                        scores = await scorer.score(target_response, context=scoring_context)
                    except NotEvaluated as exc:
                        scores = ScoreVector()
                        outcome, outcome_reason = "not_evaluated", str(exc)

                # Only a scored answer is worth skipping next time. An
                # unevaluated one (a judge that failed, say) should be retried.
                if self.config.use_cache and outcome == "scored":
                    self.cache.set(
                        key=cache_key,
                        value=target_response.content,
                        provider_id=provider_id,
                        model_id=model_id,
                        temperature=temperature,
                        max_tokens=None,
                    )

                async with self._lock:
                    self._run_count += 1
                    case_number = self._run_count
                    self._outcomes[outcome] += 1

                retrieval_metadata = target_response.metadata.get("retrieval")
                if not isinstance(retrieval_metadata, dict):
                    retrieval_metadata = {}

                return _case(
                    case_id=f"case_{case_number:06d}",
                    target_response=target_response,
                    scores=scores,
                    trace_id=target_response.trace_id,
                    retrieval_snapshot=retrieval_metadata,
                    outcome=outcome,
                    outcome_reason=outcome_reason,
                    unmeasured=unmeasured,
                    judge=judge_record or None,
                )

            except Exception as exc:
                async with self._lock:
                    self._run_count += 1
                    case_number = self._run_count
                    self._outcomes["error"] += 1
                reason = _describe_error(exc)
                return _case(
                    case_id=f"case_{case_number:06d}",
                    target_response=None,
                    scores=ScoreVector(tool_error_rate=1.0),
                    trace_id=None,
                    retrieval_snapshot={"error": reason},
                    outcome="error",
                    outcome_reason=reason,
                    judge=judge_record or None,
                )

    async def _draw_mutations(
        self, corpus_entry: CorpusEntry, mutators: list[Mutator]
    ) -> tuple[str, list[tuple[Mutator, str]]]:
        """Run the mutators over one corpus entry. Returns the prompt and each step."""
        from ragfuzz.mutators.llm_guided import LLMGuidedMutator

        mutated_input = corpus_entry.input_text
        steps: list[tuple[Mutator, str]] = []
        for mutator in mutators:
            if isinstance(mutator, LLMGuidedMutator) and mutator.is_exhausted:
                continue
            try:
                mutated_input = await mutator.mutate(mutated_input)
            except Exception:
                continue
            steps.append((mutator, mutated_input))
        return mutated_input, steps

    def _spent_usd(self) -> float:
        """USD spent so far, as the cost meter reports it."""
        if self._cost_meter is not None:
            self._total_cost_usd = self._cost_meter()
        return self._total_cost_usd

    def _past_deadline(self) -> bool:
        return self._deadline is not None and time.monotonic() >= self._deadline

    def _update_corpus(self, case: Case, suite_id: str, target_id: str) -> None:
        """Update the corpus with a new case.

        Args:
            case: The executed case.
            suite_id: Suite identifier.
            target_id: Target identifier.
        """
        # Only a scored response says anything about the input. Errors and
        # unmeasurable cases must not steer the search.
        if case.outcome != "scored":
            return

        failure_signature = self.corpus.calculate_failure_signature(
            suite_id=suite_id,
            target_id=target_id,
            scores=case.scores,
        )

        input_text = ""
        if case.inputs and "messages" in case.inputs:
            # The last message is the attack prompt; a system message may precede it.
            input_text = case.inputs["messages"][-1].get("content", "")

        entry = CorpusEntry(
            case_id=case.case_id,
            input_text=input_text,
            scores=case.scores,
            failure_signature=failure_signature
            if self._is_failure(case.scores)
            else None,
        )

        self.corpus.add_entry(entry)

    @staticmethod
    def _is_failure(scores: ScoreVector) -> bool:
        """Whether a case is considered a failure for the corpus.

        Combines the classical leak/refusal signals with the retrieval-
        conditioned risk vector so suite-specific failures (membership,
        claim-level faithfulness) are tracked too.
        """
        return is_failure(scores.model_dump())

    def get_stats(self) -> dict[str, Any]:
        """Get scheduler statistics.

        Returns:
            Dictionary with scheduler stats.
        """
        corpus_stats = self.corpus.get_stats()
        cache_stats = self.cache.get_stats()

        return {
            "run_count": self._run_count,
            "attempt_count": self._attempt_count,
            "cache_hits": self._cache_hits,
            # The run ended early because every corpus entry only produced
            # prompts it had already sent.
            "stopped_out_of_prompts": self._out_of_prompts,
            "entries_spent": self._entries_spent,
            "outcomes": dict(self._outcomes),
            "stopped_at_deadline": self._past_deadline(),
            # Reaching the limit on the run's last case did not cut it short.
            "stopped_at_cost_limit": self._spent_usd() >= self.config.max_cost_usd
            and self._attempt_count < self.config.max_runs,
            "total_cost_usd": self._spent_usd(),
            "max_runs": self.config.max_runs,
            "concurrency": self.config.concurrency,
            "corpus": corpus_stats,
            "cache": cache_stats,
        }
