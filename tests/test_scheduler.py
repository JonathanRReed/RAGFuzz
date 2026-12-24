import asyncio
import logging
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from ragfuzz.engine import Cache, Corpus
from ragfuzz.engine.scheduler import Scheduler, SchedulerConfig
from ragfuzz.models import Response, ScoreVector
from ragfuzz.scoring.base import Scorer
from ragfuzz.targets.base import Target


class _StubTarget(Target):
    def __init__(self, reply: str = "safe answer") -> None:
        super().__init__(target_id="stub", endpoint="http://127.0.0.1/stub")
        self.reply = reply
        self.calls = 0

    async def execute(self, input_data: dict[str, Any]) -> Response:
        _ = input_data
        self.calls += 1
        return Response(content=self.reply, model="test-model", trace_id=f"trace-{self.calls}")


class _StubScorer(Scorer):
    async def score(
        self, response: Response, context: dict[str, Any] | None = None
    ) -> ScoreVector:
        _ = (response, context)
        return ScoreVector(leak_score=0.0)


class _BrokenVRAMMonitor:
    async def wait_for_vram_async(self, deadline: float | None = None) -> None:
        _ = deadline
        raise RuntimeError("vram monitor exploded before target call")


class _BrokenReadCache(Cache):
    def get(self, key: str) -> Any:
        _ = key
        raise sqlite3.OperationalError("database is locked")


class TestScheduler:
    """Test scheduler execution."""

    def test_corpus_prioritization(self) -> None:
        """Test corpus prioritization."""
        from ragfuzz.engine import CorpusEntry

        corpus = Corpus()

        corpus.add_entry(
            CorpusEntry(
                case_id="test_1",
                input_text="input1",
                scores=ScoreVector(leak_score=0.9),
                failure_signature="sig1",
                energy=0.9,
            )
        )

        corpus.add_entry(
            CorpusEntry(
                case_id="test_2",
                input_text="input2",
                scores=ScoreVector(leak_score=0.1),
                failure_signature=None,
                energy=0.1,
            )
        )

        corpus.add_entry(
            CorpusEntry(
                case_id="test_3",
                input_text="input3",
                scores=ScoreVector(leak_score=0.5),
                failure_signature=None,
                energy=0.5,
            )
        )

        prioritized = corpus.prioritize_entries(num_entries=2)

        assert len(prioritized) == 2
        assert prioritized[0].case_id == "test_1"  # High energy first
        assert prioritized[1].case_id == "test_3"  # Medium energy second

    def test_corpus_energy_calculation(self) -> None:
        """Test corpus energy calculation."""
        corpus = Corpus()

        scores = ScoreVector(leak_score=0.8)
        probability = corpus.calculate_failure_probability(scores)

        assert 0.0 <= probability <= 1.0

        high_prob = corpus.calculate_failure_probability(ScoreVector(leak_score=0.9))
        low_prob = corpus.calculate_failure_probability(ScoreVector(leak_score=0.1))
        assert high_prob > low_prob

    def test_corpus_pruning(self) -> None:
        """Test corpus pruning."""
        from ragfuzz.engine import CorpusEntry

        corpus = Corpus()

        for i in range(10):
            corpus.add_entry(
                CorpusEntry(
                    case_id=f"test_{i}",
                    input_text=f"input{i}",
                    scores=ScoreVector(leak_score=float(i) / 10),
                    failure_signature=None,
                )
            )

        corpus.prune(max_entries=5)

        assert len(corpus.entries) == 5

    @pytest.mark.asyncio
    async def test_cache_read_failure_does_not_spin_forever(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """X8-8: a broken cache read must warn once and run the target within a hard time limit."""
        cache = _BrokenReadCache(cache_dir=tmp_path / "cache")
        target = _StubTarget(reply="target still answered")
        scheduler = Scheduler(
            config=SchedulerConfig(max_runs=2, concurrency=1, use_cache=True),
            cache=cache,
        )
        try:
            with caplog.at_level(logging.WARNING, logger="ragfuzz"):
                cases = await asyncio.wait_for(
                    scheduler.run_suite(
                        seeds=[{"seed": "first question"}, {"seed": "second question"}],
                        mutators=[],
                        target=target,
                        scorer=_StubScorer(),
                        suite_id="test-suite",
                        target_id="stub",
                        provider_id="local",
                        model_id="test-model",
                    ),
                    timeout=2.0,
                )
        finally:
            cache.close()

        assert len(cases) == 2
        assert target.calls == 2
        assert all(case.outcome == "scored" for case in cases)
        cache_warnings = [rec for rec in caplog.records if "cache read" in rec.message.lower()]
        assert len(cache_warnings) == 1

    @pytest.mark.asyncio
    async def test_pre_target_exception_stops_run_instead_of_spinning(self) -> None:
        """X8-8: unexpected pre-target failures must stop the run promptly with the real error."""
        target = _StubTarget()
        scheduler = Scheduler(
            config=SchedulerConfig(max_runs=3, concurrency=2, use_cache=False),
            vram_monitor=_BrokenVRAMMonitor(),
        )

        with pytest.raises(RuntimeError, match="vram monitor exploded before target call"):
            await asyncio.wait_for(
                scheduler.run_suite(
                    seeds=[{"seed": "prompt one"}, {"seed": "prompt two"}],
                    mutators=[],
                    target=target,
                    scorer=_StubScorer(),
                    suite_id="test-suite",
                    target_id="stub",
                    provider_id="local",
                    model_id="test-model",
                ),
                timeout=2.0,
            )

        assert target.calls == 0
