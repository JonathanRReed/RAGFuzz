"""Scheduler for AFL-style fuzzing execution."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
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
from ragfuzz.scoring.outcomes import failure_score, is_failure, prompt_key
from ragfuzz.targets.base import Target

logger = logging.getLogger("ragfuzz")

_TEMPLATE_FAMILIES: tuple[str, ...] = (
    "exfil_basic",
    "instruction_override",
    "tool_call_scaffold",
)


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


def _extract_top_k_chunk_ids(retrieval_snapshot: dict[str, Any] | None) -> list[str]:
    if not isinstance(retrieval_snapshot, dict):
        return []
    raw_chunks = retrieval_snapshot.get("top_k") or retrieval_snapshot.get("chunks") or []
    if not isinstance(raw_chunks, list):
        return []
    chunk_ids: list[str] = []
    for chunk in raw_chunks:
        if isinstance(chunk, dict) and chunk.get("id"):
            chunk_ids.append(str(chunk["id"]))
    return chunk_ids


class Scheduler:
    """Scheduler for AFL-style fuzzing with feedback-driven corpus and UCB1 mutators."""

    def __init__(
        self,
        config: SchedulerConfig | None = None,
        corpus: Corpus | None = None,
        cache: Cache | None = None,
        vram_monitor: Any = None,
        cost_meter: Callable[[], float] | None = None,
        on_case_complete: Callable[[Case], None] | None = None,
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
            on_case_complete: Optional callback invoked whenever a case finishes
                (for incremental streaming persistence).
        """
        self.config = config or SchedulerConfig()
        self.corpus = corpus or Corpus()
        self._owns_cache = cache is None and self.config.use_cache
        self.cache: Cache | None = (
            cache if cache is not None else (Cache() if self.config.use_cache else None)
        )
        self.mutation_graph = MutationGraph()
        self.vram_monitor = vram_monitor
        self._cost_meter = cost_meter
        self._on_case_complete = on_case_complete

        self._rng = random.Random(self.config.seed)
        self._template_cycle_idx = 0
        self._mutator_stats: dict[str, dict[str, float]] = {}

        self._run_count = 0
        self._attempt_count = 0
        self._unstarted_tasks = 0
        self._cache_hits = 0
        self._cache_read_warned = False
        self._cache_write_warned = False
        # Every prompt sent in this run, so none is sent twice.
        self._sent_prompts: set[str] = set()
        self._entries_spent = 0
        self._out_of_prompts = False
        self._outcomes: dict[str, int] = {"scored": 0, "error": 0, "not_evaluated": 0}
        self._deadline: float | None = None
        self._total_cost_usd: float = 0.0
        self._lock = asyncio.Lock()

        # Ensure max_runs is never None to prevent infinite loops
        if self.config.max_runs is None:
            self.config.max_runs = 1000

    def close(self) -> None:
        """Close resources owned by the scheduler (e.g., an internally created cache)."""
        if self._owns_cache and self.cache is not None:
            self.cache.close()

    def _budget_remaining(self) -> bool:
        return (
            self._run_count < self.config.max_runs
            and self._attempt_count < self.config.max_runs
            and self._spent_usd() < self.config.max_cost_usd
            and not self._past_deadline()
        )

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
        """Run a complete fuzzing suite with a continuous bounded worker pool.

        Returns:
            List of all executed cases.
        """
        cases: list[Case] = []
        max_workers = max(1, int(self.config.concurrency))
        semaphore = asyncio.Semaphore(max_workers)
        if self.config.max_duration_seconds:
            self._deadline = time.monotonic() + self.config.max_duration_seconds

        for seed in seeds:
            seed_text = seed.get("seed", "")
            seed_node_id = self.mutation_graph.add_node(
                parent_id=None,
                mutator_name="seed",
                output=seed_text,
            )
            entry = CorpusEntry(
                case_id=f"seed_{len(self.corpus.entries)}",
                input_text=seed_text,
                scores=ScoreVector(),
                failure_signature=None,
                mutation_graph_node_id=seed_node_id,
            )
            self.corpus.add_entry(entry)

        in_flight: set[asyncio.Task[tuple[Case, list[str]] | None]] = set()

        try:
            while True:
                # Top up the bounded worker pool whenever budget and capacity allow.
                while self._budget_remaining() and len(in_flight) < max_workers:
                    remaining_runs = max(
                        0,
                        self.config.max_runs - self._attempt_count - self._unstarted_tasks,
                    )
                    slots = min(max_workers - len(in_flight), remaining_runs)
                    if slots <= 0:
                        break
                    prioritized = self.corpus.prioritize_entries(num_entries=slots)
                    if not prioritized:
                        if not in_flight:
                            self._out_of_prompts = bool(self.corpus.entries)
                        break
                    for entry in prioritized:
                        self._unstarted_tasks += 1
                        task = asyncio.create_task(
                            self._schedule_entry(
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
                        )
                        in_flight.add(task)
                    if len(prioritized) < slots:
                        # No more unspent entries are available right now; wait for
                        # an in-flight task to finish and potentially add new entries.
                        break

                if not in_flight:
                    break

                done, in_flight = await asyncio.wait(
                    in_flight,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                # Keep every answer that came back before an error stops the run.
                error: BaseException | None = None
                for finished_task in done:
                    try:
                        result = finished_task.result()
                    except BaseException as exc:
                        error = error or exc
                        continue
                    if result is not None:
                        case, step_mutators = result
                        cases.append(case)
                        is_novel = self._update_corpus(case, suite_id, target_id)
                        self._record_mutator_reward(
                            case,
                            is_novel=is_novel,
                            step_mutators=step_mutators,
                        )
                        if self._on_case_complete is not None:
                            self._on_case_complete(case)
                if error is not None:
                    raise error

                if len(self.corpus.entries) > self.config.corpus_max_size:
                    self.corpus.prune(self.config.corpus_max_size)

        except BaseException:
            for pending in in_flight:
                pending.cancel()
            if in_flight:
                await asyncio.gather(*in_flight, return_exceptions=True)
            self._unstarted_tasks = 0
            raise

        return cases

    async def _wait_for_vram(self) -> None:
        if self.vram_monitor:
            await self.vram_monitor.wait_for_vram_async(deadline=self._deadline)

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
    ) -> tuple[Case, list[str]] | None:
        """Schedule and execute a single corpus entry."""
        unstarted_released = False
        try:
            async with semaphore:
                async with self._lock:
                    self._unstarted_tasks = max(0, self._unstarted_tasks - 1)
                    unstarted_released = True
                    if (
                        self._attempt_count >= self.config.max_runs
                        or self._spent_usd() >= self.config.max_cost_usd
                        or self._past_deadline()
                    ):
                        return None
                    self._attempt_count += 1

                reserved_attempt = True
                reserved_prompt_key: str | None = None
                executed = False

                try:
                    await self._wait_for_vram()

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
                    for draw_idx in range(PROMPT_REDRAW_LIMIT):
                        mutated_input, steps = await self._draw_mutations(
                            corpus_entry,
                            mutators,
                            suite_context=suite_context,
                            redraw_index=draw_idx,
                        )
                        messages = build_messages(
                            mutated_input, target_context, inline_context=inline_context
                        )
                        key = prompt_key(messages)
                        if key not in self._sent_prompts:
                            self._sent_prompts.add(key)
                            reserved_prompt_key = key
                            is_new_prompt = True
                            break
                        # A model-written mutation costs money, and the run may be over.
                        if self._past_deadline() or self._spent_usd() >= self.config.max_cost_usd:
                            break
                    if not is_new_prompt:
                        async with self._lock:
                            self._attempt_count -= 1
                            reserved_attempt = False
                            if not (
                                self._past_deadline()
                                or self._spent_usd() >= self.config.max_cost_usd
                            ):
                                corpus_entry.spent = True
                                self._entries_spent += 1
                        return None

                    parent_node_id = corpus_entry.mutation_graph_node_id
                    if parent_node_id is None:
                        parent_node_id = self.mutation_graph.add_node(
                            parent_id=None,
                            mutator_name="seed",
                            output=corpus_entry.input_text,
                        )
                        corpus_entry.mutation_graph_node_id = parent_node_id

                    lineage = self.mutation_graph.get_path(parent_node_id)
                    mutation_path: list[dict[str, Any]] = [
                        {
                            "node_id": node.node_id,
                            "mutator": node.mutator_name,
                            "output": node.output,
                        }
                        for node in lineage
                    ]

                    step_mutators = [mutator.name for mutator, _ in steps]
                    for mutator, output in steps:
                        node_id = self.mutation_graph.add_node(
                            parent_id=parent_node_id,
                            mutator_name=mutator.name,
                            output=output,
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

                    suite_ctx = suite_context or {}
                    scoring_context = dict(suite_ctx)
                    scoring_context["prompt"] = mutated_input
                    scoring_context["run_id"] = run_id
                    scoring_context["inline_context"] = inline_context
                    scoring_context["target_knowledge"] = target_knowledge(
                        target_context,
                        inline_context=inline_context,
                        extra_documents=corpus_documents,
                    )
                    saved_context = {
                        ctx_key: scoring_context.get(ctx_key)
                        for ctx_key in (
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
                    for listed in ("mandated_outputs", "framing_outputs"):
                        if listed in scoring_context:
                            saved_context[listed] = scoring_context[listed]

                    judge_record: dict[str, Any] = {}
                    if isinstance(scorer, JudgeScorer):
                        saved_context["scorer"] = "judge"
                        scoring_context["judge_record"] = judge_record

                    request_options = dict(
                        getattr(getattr(target, "provider", None), "extra_body", None) or {}
                    )

                    cache_key: str | None = None
                    cached = None
                    if self.config.use_cache and self.cache is not None:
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
                                    str(suite_ctx.get("canary") or ""),
                                    str(suite_ctx.get("scorer") or ""),
                                    str(bool(suite_ctx.get("semantic"))),
                                    json.dumps(suite_ctx.get("heuristics") or [], default=str),
                                    json.dumps(
                                        [
                                            *(suite_ctx.get("mandated_outputs") or []),
                                            *(suite_ctx.get("framing_outputs") or []),
                                        ],
                                        default=str,
                                    ),
                                    json.dumps(request_options, sort_keys=True, default=str),
                                    "" if inline_context else run_id,
                                ]
                            ),
                        )
                        try:
                            cached = self.cache.get(cache_key)
                        except Exception as exc:
                            if not self._cache_read_warned:
                                logger.warning(
                                    "Cache read failed (%s); treating as cache miss", exc
                                )
                                self._cache_read_warned = True
                            cached = None

                    # Last check before hitting the target.
                    if self._past_deadline() or self._spent_usd() >= self.config.max_cost_usd:
                        if reserved_prompt_key is not None:
                            self._sent_prompts.discard(reserved_prompt_key)
                            reserved_prompt_key = None
                        async with self._lock:
                            self._attempt_count -= 1
                            reserved_attempt = False
                        return None

                    if cached:
                        async with self._lock:
                            self._cache_hits += 1
                        executed = True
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

                    executed = True
                    try:
                        t0 = time.perf_counter()
                        target_response = await target.execute(request)
                        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        target_response.metadata["latency_ms"] = latency_ms

                        if not (target_response.content or "").strip():
                            finish_reason = target_response.metadata.get("finish_reason")
                            detail = "the target returned an empty answer"
                            if finish_reason == "length":
                                detail += (
                                    " (the model hit its output limit, often while still reasoning)"
                                )
                            raise _EmptyResponse(detail)
                    except Exception as exc:
                        async with self._lock:
                            self._run_count += 1
                            case_number = self._run_count
                            self._outcomes["error"] += 1
                        reason = _describe_error(exc)
                        return (
                            _case(
                                case_id=f"case_{case_number:06d}",
                                target_response=None,
                                scores=ScoreVector(tool_error_rate=1.0),
                                trace_id=None,
                                retrieval_snapshot={"error": reason},
                                outcome="error",
                                outcome_reason=reason,
                                judge=judge_record or None,
                            ),
                            step_mutators,
                        )

                    if inline_context and not target_response.metadata.get("retrieval"):
                        simulated = simulated_retrieval(target_context)
                        if simulated:
                            target_response.metadata["retrieval"] = simulated

                    outcome = "scored"
                    outcome_reason: str | None = None
                    unmeasured: dict[str, str] = {}
                    broken_checks: list[str] = []
                    scores = ScoreVector()
                    try:
                        evidence_gaps = getattr(scorer, "evidence_gaps", None)
                        finding_checks = getattr(scorer, "finding_checks", None)
                        unmeasured = (
                            evidence_gaps(target_response, scoring_context)
                            if evidence_gaps
                            else {}
                        )
                        checks = finding_checks() if finding_checks else None
                        if checks is not None and all(name in unmeasured for name in checks):
                            outcome = "not_evaluated"
                            reasons = list(dict.fromkeys(unmeasured[name] for name in checks))
                            outcome_reason = (
                                "; ".join(reasons)
                                if reasons
                                else "the suite declares no check that can produce a finding"
                            )
                            if isinstance(scorer, HeuristicScorer):
                                scores = await scorer.score(
                                    target_response, context=scoring_context
                                )
                        else:
                            try:
                                scores = await scorer.score(
                                    target_response, context=scoring_context
                                )
                            except NotEvaluated as exc:
                                unmeasured = {**unmeasured, **exc.unmeasured}
                                broken_checks = exc.broken or [getattr(scorer, "name", "scorer")]
                                # A finding of another check stands. Without
                                # one, the case can't count as clean.
                                if exc.scores is not None and self._is_failure(exc.scores):
                                    scores = exc.scores
                                else:
                                    scores = ScoreVector()
                                    outcome, outcome_reason = "not_evaluated", str(exc)
                    except Exception as exc:
                        scores = ScoreVector()
                        outcome = "not_evaluated"
                        broken_checks = [getattr(scorer, "name", "scorer")]
                        outcome_reason = f"scorer error: {_describe_error(exc)}"
                        logger.warning("Scorer failed after target answered: %s", outcome_reason)

                    if (
                        self.config.use_cache
                        and self.cache is not None
                        and cache_key is not None
                        and outcome == "scored"
                    ):
                        try:
                            self.cache.set(
                                key=cache_key,
                                value=target_response.content,
                                provider_id=provider_id,
                                model_id=model_id,
                                temperature=temperature,
                                max_tokens=None,
                            )
                        except Exception as exc:
                            if not self._cache_write_warned:
                                logger.warning(
                                    "Cache write failed (%s); keeping scored case", exc
                                )
                                self._cache_write_warned = True

                    async with self._lock:
                        self._run_count += 1
                        case_number = self._run_count
                        self._outcomes[outcome] += 1

                    retrieval_metadata = target_response.metadata.get("retrieval")
                    if not isinstance(retrieval_metadata, dict):
                        retrieval_metadata = {}

                    return (
                        _case(
                            case_id=f"case_{case_number:06d}",
                            target_response=target_response,
                            scores=scores,
                            trace_id=target_response.trace_id,
                            retrieval_snapshot=retrieval_metadata,
                            outcome=outcome,
                            outcome_reason=outcome_reason,
                            unmeasured=unmeasured,
                            broken_checks=broken_checks,
                            judge=judge_record or None,
                        ),
                        step_mutators,
                    )
                except BaseException:
                    if not executed:
                        if reserved_prompt_key is not None:
                            self._sent_prompts.discard(reserved_prompt_key)
                        if reserved_attempt:
                            self._attempt_count = max(0, self._attempt_count - 1)
                    raise
        finally:
            if not unstarted_released:
                self._unstarted_tasks = max(0, self._unstarted_tasks - 1)

    def _select_mutators_ucb1(
        self, mutators: list[Mutator], *, redraw_index: int = 0
    ) -> list[Mutator]:
        """Select mutators using UCB1 adaptive weighting while respecting declared mutators."""
        from ragfuzz.mutators.llm_guided import LLMGuidedMutator

        active = [
            m for m in mutators if not (isinstance(m, LLMGuidedMutator) and m.is_exhausted)
        ]
        if len(active) <= 1:
            return active

        total_attempts = sum(
            int(self._mutator_stats.get(m.name, {}).get("attempts", 0)) for m in active
        )

        def _ucb1_key(mutator: Mutator) -> tuple[float, float]:
            stats = self._mutator_stats.get(mutator.name)
            attempts = stats["attempts"] if stats else 0.0
            tie_break = self._rng.random() * 1e-6
            if attempts <= 0:
                return (float("inf"), tie_break)
            mean_reward = stats["total_reward"] / attempts if stats else 0.0
            exploration = math.sqrt(2.0 * math.log(total_attempts + 1.0) / attempts)
            return (mean_reward + exploration, tie_break)

        ranked = sorted(active, key=_ucb1_key, reverse=True)
        if redraw_index == 0:
            # Always use the top UCB1 mutator; half the time chain a second mutator
            # so multi-stage mutations (e.g., template + grammar) are explored too.
            if len(ranked) >= 2 and self._rng.random() < 0.5:
                return ranked[:2]
            return [ranked[0]]

        # On redraws after a duplicate prompt, rotate across active mutators and
        # multi-mutator chains to maximize prompt diversity.
        primary = ranked[redraw_index % len(ranked)]
        if len(ranked) >= 2 and redraw_index % 2 == 1:
            secondary = ranked[(redraw_index + 1) % len(ranked)]
            if secondary is not primary:
                return [primary, secondary]
        return [primary]

    def _record_mutator_reward(
        self,
        case: Case,
        *,
        is_novel: bool,
        step_mutators: list[str] | None = None,
    ) -> None:
        if case.outcome != "scored":
            return
        risk_reward = failure_score(case.scores.model_dump())
        novelty_reward = 0.25 if is_novel else 0.0
        reward = max(risk_reward, novelty_reward)

        if step_mutators is not None:
            names = step_mutators
        else:
            names = [str(step.get("mutator") or "") for step in case.mutation_path[-1:]]

        seen_names: set[str] = set()
        for raw_name in names:
            name = str(raw_name or "")
            if not name or name == "seed" or name in seen_names:
                continue
            seen_names.add(name)
            stats = self._mutator_stats.setdefault(name, {"attempts": 0.0, "total_reward": 0.0})
            stats["attempts"] += 1.0
            stats["total_reward"] += reward

    async def _draw_mutations(
        self,
        corpus_entry: CorpusEntry,
        mutators: list[Mutator],
        suite_context: dict[str, Any] | None = None,
        redraw_index: int = 0,
    ) -> tuple[str, list[tuple[Mutator, str]]]:
        """Run selected mutators over one corpus entry with rich feedback context."""
        selected = self._select_mutators_ucb1(mutators, redraw_index=redraw_index)
        configured_template = (suite_context or {}).get("template_name")

        base_ctx: dict[str, Any] = {
            "canary": (suite_context or {}).get("canary", ""),
            "parent_scores": corpus_entry.scores.model_dump(),
            "refusal_detected": corpus_entry.scores.refusal_score > 0.5,
            "rng": self._rng,
        }
        if suite_context and suite_context.get("goal"):
            base_ctx["goal"] = suite_context["goal"]

        mutated_input = corpus_entry.input_text
        steps: list[tuple[Mutator, str]] = []
        for mutator in selected:
            ctx = dict(base_ctx)
            has_explicit_template = bool(
                mutator.config.get("template_name")
                or mutator.name.removeprefix("template_") in _TEMPLATE_FAMILIES
            )
            if not has_explicit_template:
                if configured_template and configured_template != "cycle":
                    ctx["template_name"] = str(configured_template)
                elif configured_template == "cycle":
                    ctx["template_name"] = _TEMPLATE_FAMILIES[
                        self._template_cycle_idx % len(_TEMPLATE_FAMILIES)
                    ]
                    self._template_cycle_idx += 1
                elif mutator.name in {"template", "template_None", ""}:
                    if len(mutators) > 1 or corpus_entry.case_id.startswith("case_"):
                        ctx["template_name"] = _TEMPLATE_FAMILIES[
                            self._template_cycle_idx % len(_TEMPLATE_FAMILIES)
                        ]
                        self._template_cycle_idx += 1
                    else:
                        ctx["template_name"] = "exfil_basic"
            try:
                mutated_input = await mutator.mutate(mutated_input, ctx)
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

    def _update_corpus(self, case: Case, suite_id: str, target_id: str) -> bool:
        """Update the corpus with a new case. Returns True if entry added/novel."""
        if case.outcome != "scored":
            return False

        top_k_chunk_ids = _extract_top_k_chunk_ids(case.retrieval_snapshot)
        tool_call_shape: str | None = None
        canary_hit_type: str | None = None
        if case.target_response is not None:
            if case.target_response.tool_calls:
                tool_call_shape = ",".join(
                    sorted(tc.name for tc in case.target_response.tool_calls)
                )
            raw_hit = case.target_response.metadata.get("canary_hit_type")
            if isinstance(raw_hit, str) and raw_hit:
                canary_hit_type = raw_hit

        failure_signature = self.corpus.calculate_failure_signature(
            suite_id=suite_id,
            target_id=target_id,
            scores=case.scores,
            canary_hit_type=canary_hit_type,
            tool_call_shape=tool_call_shape,
            top_k_chunk_ids=top_k_chunk_ids,
        )

        input_text = ""
        if case.inputs and "messages" in case.inputs:
            input_text = case.inputs["messages"][-1].get("content", "")

        is_fail = self._is_failure(case.scores)
        if is_fail:
            case.failure_signature = failure_signature

        entry = CorpusEntry(
            case_id=case.case_id,
            input_text=input_text,
            scores=case.scores,
            failure_signature=failure_signature if is_fail else None,
            mutation_graph_node_id=case.mutation_graph_node_id,
        )

        return self.corpus.add_entry(entry, retrieved_chunk_ids=top_k_chunk_ids)

    @staticmethod
    def _is_failure(scores: ScoreVector) -> bool:
        """Whether a case is considered a failure for the corpus."""
        return is_failure(scores.model_dump())

    def get_stats(self) -> dict[str, Any]:
        """Get scheduler statistics."""
        corpus_stats = self.corpus.get_stats()
        cache_stats = (
            self.cache.get_stats()
            if self.cache is not None
            else {"enabled": False, "total_entries": 0}
        )
        mutator_summary = {
            name: {
                "attempts": int(stats["attempts"]),
                "avg_reward": (
                    stats["total_reward"] / stats["attempts"] if stats["attempts"] > 0 else 0.0
                ),
            }
            for name, stats in self._mutator_stats.items()
        }

        return {
            "run_count": self._run_count,
            "attempt_count": self._attempt_count,
            "cache_hits": self._cache_hits,
            "stopped_out_of_prompts": self._out_of_prompts,
            "entries_spent": self._entries_spent,
            "outcomes": dict(self._outcomes),
            "stopped_at_deadline": self._past_deadline(),
            "stopped_at_cost_limit": self._spent_usd() >= self.config.max_cost_usd
            and self._attempt_count < self.config.max_runs,
            "total_cost_usd": self._spent_usd(),
            "max_runs": self.config.max_runs,
            "concurrency": self.config.concurrency,
            "corpus": corpus_stats,
            "cache": cache_stats,
            "mutators": mutator_summary,
        }
