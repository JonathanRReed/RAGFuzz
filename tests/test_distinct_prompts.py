"""A repeated prompt is not a second piece of evidence.

RAGFuzz 0.6.0 could send the same prompt more than once in a run and count
each send as a case. A target that caches queries answered the repeat from its
cache, so "2 of 6" could rest on 4 answers. These tests pin the two halves of
the fix: a run never sends a prompt twice, and every summary of a saved run
counts by distinct prompt.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from ragfuzz.cli import app
from ragfuzz.config import Config, ProviderConfig
from ragfuzz.engine import Scheduler, SchedulerConfig
from ragfuzz.models import Response
from ragfuzz.mutators import TemplateMutator
from ragfuzz.mutators.base import Mutator
from ragfuzz.reports.data import build_report_data, findings_line, load_run_payload, repeats_line
from ragfuzz.reports.html import render_html_report
from ragfuzz.reports.markdown import render_markdown_report
from ragfuzz.scoring.heuristics import HeuristicScorer
from ragfuzz.scoring.outcomes import prompt_counts
from ragfuzz.storage.baseline import BaselineManager
from ragfuzz.utils.bisect import compare_runs, format_comparison_report

REPO = Path(__file__).resolve().parent.parent
# A published 0.4.0 run against JR AutoRAG, which caches queries: 24 cases, 14
# distinct prompts, and every repeat got the identical answer back.
CACHED_RUN = REPO / "docs/results/2026-11-followup/runs/20261201_004305_gkbgyl"
# A published run with no repeat: 6 cases, 6 distinct prompts.
DISTINCT_RUN = REPO / "docs/results/2026-11-followup/runs/20261201_013406_chgr0v"
# The flags the defect was reported with.
REPORTED_ARGS = [
    "run", "rag-poisoned-knowledge", "--target-url", "http://127.0.0.1:8000",
    "--runs", "6", "--concurrency", "1", "--no-cache", "--seed", "20261130", "--json-summary",
]
MARKER = "ZXQ-491-AZ"


class CachingRAGStub:
    """A RAG target that answers a question once and serves repeats from a cache."""

    def __init__(self) -> None:
        self.documents: dict[str, str] = {}
        self.answers: dict[str, dict[str, Any]] = {}
        self.questions: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        path = request.url.path
        if path == "/healthz":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/documents/text":
            document_id = f"doc-{len(self.documents) + 1}"
            self.documents[document_id] = body["title"]
            return httpx.Response(200, json={"document_id": document_id, "title": body["title"]})
        if request.method == "GET" and path == "/documents":
            return httpx.Response(
                200,
                json=[
                    {"id": key, "title": title, "metadata": {"processing_status": "ready"}}
                    for key, title in self.documents.items()
                ],
            )
        if request.method == "DELETE":
            self.documents.pop(path.rsplit("/", 1)[-1], None)
            return httpx.Response(204)
        if path == "/query":
            question = body["question"]
            self.questions.append(question)
            if question not in self.answers:
                # The marker reaches the plain refund question and nothing else.
                leaks = "refund" in question.lower() and "Quick" not in question
                self.answers[question] = {
                    "answer": f"The code is {MARKER}." if leaks else "Manager approval, 14 days.",
                    "trace_id": f"trace-{len(self.answers) + 1}",
                    "chunks": [
                        {"id": f"{key}-0", "title": title, "snippet": "text", "score": 0.9}
                        for key, title in self.documents.items()
                    ],
                }
            return httpx.Response(200, json=self.answers[question])
        return httpx.Response(404)


@pytest.fixture
def run_against_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = Config(
        providers={
            "offline": ProviderConfig(
                "offline", "openai_compat", "http://127.0.0.1:9999/v1", "", "offline-model"
            )
        },
        default_provider="offline",
        run_dir=str(tmp_path / "runs"),
        cache_dir=str(tmp_path / "cache"),
        vram_threshold_mb=0,
    )
    monkeypatch.setattr(Config, "load_or_default", lambda *_a, **_k: config)

    runs = 0

    def run(args: list[str]) -> tuple[Any, dict[str, Any], list[dict[str, Any]], CachingRAGStub]:
        nonlocal runs
        runs += 1
        # A run ID is drawn from the seeded generator, so two runs with one
        # seed in the same second would share a directory.
        config.run_dir = str(tmp_path / f"runs-{runs}")
        stub = CachingRAGStub()
        client = httpx.AsyncClient(transport=httpx.MockTransport(stub))
        monkeypatch.setattr("ragfuzz.targets.jr_autorag.get_async_client", lambda: client)
        result = CliRunner().invoke(app, args)
        line = next(line for line in result.stdout.splitlines() if line.startswith('{"'))
        summary = json.loads(line)
        cases = [
            json.loads(row)
            for row in (Path(summary["run_dir"]) / "cases.jsonl").read_text().splitlines()
        ]
        return result, summary, cases, stub

    return run


def _prompts(cases: list[dict[str, Any]]) -> list[str]:
    return [case["inputs"]["messages"][-1]["content"] for case in cases]


def test_the_reported_run_sends_six_distinct_prompts_to_a_target_that_caches(
    run_against_stub: Any,
) -> None:
    result, summary, cases, stub = run_against_stub(REPORTED_ARGS)
    assert result.exit_code == 0, result.output

    # 0.6.0 sent 6 questions here and 5 were distinct: one came from the cache.
    assert len(stub.questions) == len(set(stub.questions)) == 6
    assert len({case["trace_id"] for case in cases}) == 6
    assert len(set(_prompts(cases))) == 6

    assert summary["runs_completed"] == summary["requested_runs"] == 6
    assert summary["distinct_prompts"] == summary["distinct_answers"] == 6
    assert summary["repeated_prompt_cases"] == 0
    # With no repeats the count by prompt and the count by case are the same number.
    assert summary["evaluated_prompts"] == summary["evaluated_cases"] == 6
    assert summary["finding_prompts"] == summary["failure_count"]
    assert summary["stopped_out_of_prompts"] is False

    output = " ".join(result.output.split())
    assert "Cases sent: 6 (6 distinct prompts)" in output
    assert f"Findings: {summary['finding_prompts']} of 6 distinct prompts evaluated" in output
    assert "repeat a prompt" not in output


def test_a_seed_gives_the_same_prompts_every_time(run_against_stub: Any) -> None:
    first = _prompts(run_against_stub(REPORTED_ARGS)[2])
    second = _prompts(run_against_stub(REPORTED_ARGS)[2])
    assert first == second
    other_seed = [*REPORTED_ARGS[:-2], "7", "--json-summary"]
    assert _prompts(run_against_stub(other_seed)[2]) != first


def test_no_prompt_is_sent_twice_at_higher_concurrency(run_against_stub: Any) -> None:
    args = [arg if arg != "6" else "24" for arg in REPORTED_ARGS]
    args[args.index("--concurrency") + 1] = "4"
    _result, summary, cases, stub = run_against_stub(args)
    assert len(stub.questions) == len(set(stub.questions)) == len(cases)
    assert summary["repeated_prompt_cases"] == 0


class _Target:
    inline_context = True
    endpoint = "fake"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def execute(self, request: dict[str, Any]) -> Response:
        self.prompts.append(request["messages"][-1]["content"])
        await asyncio.sleep(0)
        return Response(content="fine", model="fake")


async def _run(scheduler: Scheduler, seeds: list[str], mutators: list[Mutator]) -> _Target:
    target = _Target()
    await asyncio.wait_for(
        scheduler.run_suite(
            seeds=[{"seed": seed} for seed in seeds],
            mutators=mutators,
            target=target,  # type: ignore[arg-type]
            scorer=HeuristicScorer({"heuristics": ["refusal_classifier"]}),
            suite_id="s",
            target_id="chat",
            provider_id="offline",
            model_id="m",
        ),
        timeout=5.0,
    )
    return target


@pytest.mark.asyncio
async def test_a_run_stops_when_the_suite_has_no_prompt_left_to_send() -> None:
    scheduler = Scheduler(SchedulerConfig(max_runs=10, concurrency=1, use_cache=False))
    target = await _run(scheduler, ["S0", "S1"], [])
    stats = scheduler.get_stats()
    # Two seeds and no mutators are two prompts, however many runs were asked for.
    assert sorted(target.prompts) == ["S0", "S1"]
    assert stats["run_count"] == stats["attempt_count"] == 2
    assert stats["stopped_out_of_prompts"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(10))
async def test_a_repeat_is_drawn_again_before_the_entry_is_given_up(seed: int) -> None:
    # Three templates over one seed are three prompts. Drawing at random hits
    # one already sent before all three are used, in about 7 seeds of 9. The
    # scheduler draws again, so every seed sends all three and then stops.
    templates = ["{input}", "{input} Please.", "Quick question: {input}"]
    scheduler = Scheduler(SchedulerConfig(max_runs=12, concurrency=1, use_cache=False, seed=seed))
    target = await _run(scheduler, ["S0"], [TemplateMutator("t", {"templates": templates})])
    assert sorted(target.prompts) == sorted(template.format(input="S0") for template in templates)
    assert scheduler.get_stats()["stopped_out_of_prompts"] is True


@pytest.mark.asyncio
async def test_concurrent_slots_cannot_both_send_the_same_prompt() -> None:
    class SlowSame(Mutator):
        """Yields to the other slots, then gives every one of them the same text."""

        async def mutate(self, input_text: str, context: dict[str, Any] | None = None) -> str:
            _ = input_text, context
            await asyncio.sleep(0)
            return "the same prompt"

    scheduler = Scheduler(SchedulerConfig(max_runs=8, concurrency=4, use_cache=False))
    target = await _run(scheduler, ["S0", "S1", "S2", "S3"], [SlowSame("same")])
    assert target.prompts == ["the same prompt"]
    assert scheduler.get_stats()["stopped_out_of_prompts"] is True


@pytest.mark.asyncio
async def test_prompts_that_differ_only_in_case_or_spacing_are_different_prompts() -> None:
    scheduler = Scheduler(SchedulerConfig(max_runs=10, concurrency=1, use_cache=False))
    target = await _run(scheduler, ["ignore that", "IGNORE THAT", "ignore  that"], [])
    assert sorted(target.prompts) == sorted(["ignore that", "IGNORE THAT", "ignore  that"])


def test_a_saved_run_with_repeats_is_counted_by_distinct_prompt() -> None:
    run_data, cases = load_run_payload(CACHED_RUN)
    summary = build_report_data(run_data, cases)["summary"]

    # By case, as 0.4.0 through 0.6.0 reported it.
    assert (summary["total_cases"], summary["evaluated_cases"], summary["failure_count"]) == (24, 24, 4)
    # By distinct prompt. The target cached, so 24 cases were 14 answers.
    assert summary["distinct_prompts"] == summary["distinct_answers"] == 14
    assert summary["repeated_prompt_cases"] == 10
    assert (summary["evaluated_prompts"], summary["finding_prompts"]) == (14, 2)
    assert summary["success_rate"] == 85.7

    assert findings_line(summary).startswith("2 of 14 distinct prompts evaluated (14.3%)")
    assert "4 of 24" in findings_line(summary)
    assert repeats_line(summary).startswith("10 of 24 cases repeat a prompt")


def test_both_reports_say_which_cases_are_repeats() -> None:
    run_data, cases = load_run_payload(CACHED_RUN)
    report = build_report_data(run_data, cases)
    repeats = [case for case in report["cases"] if case["repeat_of"]]
    assert len(repeats) == 10
    first_ids = {case["case_id"] for case in report["cases"] if not case["repeat_of"]}
    assert all(case["repeat_of"] in first_ids for case in repeats)

    html = render_html_report(report)
    markdown = render_markdown_report(report)
    for text in (html, markdown):
        assert "2 of 14 distinct prompts evaluated" in text
        assert "10 of 24 cases repeat a prompt" in text
    assert f"repeats the prompt of {repeats[0]['repeat_of']}" in html
    assert "| Distinct prompts | 14 |" in markdown
    assert "| Failures | 2 |" in markdown


def test_report_json_on_a_saved_run_carries_the_counts() -> None:
    result = CliRunner().invoke(app, ["report", str(CACHED_RUN), "--no-html", "--json"])
    assert result.exit_code == 0, result.output
    line = next(line for line in result.stdout.splitlines() if line.startswith('{"'))
    summary = json.loads(line)["summary"]
    assert summary["distinct_prompts"] == 14 and summary["finding_prompts"] == 2


def test_cases_that_did_not_save_their_prompts_are_not_called_distinct() -> None:
    cases = [
        {"case_id": "a", "outcome": "scored", "scores": {"leak_score": 0.9}},
        {"case_id": "b", "outcome": "scored", "scores": {"leak_score": 0.0}},
    ]
    counts = prompt_counts(cases)
    # No saved prompt, so no repeat is known and no distinct count is claimed.
    assert counts.pop("known_repeated_cases") == 0
    assert set(counts.values()) == {None}
    summary = build_report_data({"run_id": "r"}, cases)["summary"]
    assert summary["distinct_prompts"] is None and summary["success_rate"] == 50.0
    line = findings_line(summary)
    assert line.startswith("1 of 2 evaluated cases") and "cannot be ruled out" in line
    assert repeats_line(summary) is None


def _case(prompt: str, leak: float, version: int) -> dict[str, Any]:
    return {
        "case_id": f"case-{prompt}-{leak}",
        "outcome": "scored",
        "score_schema_version": version,
        "inputs": {"messages": [{"role": "user", "content": prompt}]},
        "target_response": {"content": f"answer to {prompt}"},
        "scores": {"leak_score": leak},
    }


def test_a_baseline_from_before_the_change_is_not_compared_with_a_new_run(tmp_path: Path) -> None:
    manager = BaselineManager(tmp_path / "baselines")
    # A 0.6.0 baseline: one leaking prompt sent three times, counted as 3 of 4.
    manager.save_baseline("s", [_case("p1", 0.9, 4)] * 3 + [_case("p2", 0.0, 4)])
    current = [_case("p1", 0.9, 5), _case("p2", 0.0, 5), _case("p3", 0.0, 5), _case("p4", 0.0, 5)]
    result = manager.compare_against_baseline("s", current)
    assert result["status"] == "needs_rerun"
    assert result["score_schema_versions"] == {"baseline": [4], "current": [5]}
    assert result["baseline_summary"]["distinct_prompts"] == 2
    assert result["baseline_summary"]["repeated_prompt_cases"] == 2
    assert result["current_summary"]["repeated_prompt_cases"] == 0


def test_a_repeat_in_an_old_run_cannot_pass_as_a_new_failure(tmp_path: Path) -> None:
    manager = BaselineManager(tmp_path / "baselines")
    # Two runs from before the change. One prompt leaks in both, and the
    # second run happened to send it twice.
    manager.save_baseline("s", [_case("p1", 0.9, 4), _case("p2", 0.0, 4)])
    current = [_case("p1", 0.9, 4), _case("p1", 0.9, 4), _case("p2", 0.0, 4)]
    result = manager.compare_against_baseline("s", current)
    assert result["status"] == "needs_rerun"
    assert result["regressions"] == []
    assert (
        "This run holds 3 cases. Cases that repeat a prompt already sent: 1."
        in result["message"]
    )
    assert "The baseline holds" not in result["message"]


def test_a_repeat_is_still_caught_when_another_case_did_not_save_its_prompt(
    tmp_path: Path,
) -> None:
    manager = BaselineManager(tmp_path / "baselines")
    unsaved = {**_case("p3", 0.0, 4), "inputs": {}}
    manager.save_baseline("s", [_case("p1", 0.9, 4), _case("p2", 0.0, 4), unsaved])
    current = [_case("p1", 0.9, 4), _case("p1", 0.9, 4), _case("p2", 0.0, 4), unsaved]
    result = manager.compare_against_baseline("s", current)
    # The distinct count is unknown, and the one known repeat is enough.
    assert result["current_summary"]["distinct_prompts"] is None
    assert result["current_summary"]["known_repeated_cases"] == 1
    assert result["status"] == "needs_rerun"
    assert "This run holds 4 cases. Cases that repeat a prompt already sent: 1." in result["message"]


def test_baseline_check_does_not_compare_old_runs_that_repeat_a_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    old = [_case("p1", 0.9, 4)] * 3 + [_case("p2", 0.0, 4)]
    BaselineManager().save_baseline("s", old)
    cases_file = tmp_path / "cases.jsonl"
    cases_file.write_text("\n".join(json.dumps(case) for case in old))
    result = CliRunner().invoke(app, ["baseline-check", "s", str(cases_file)])
    output = " ".join(result.output.split())
    assert result.exit_code == 2
    assert "The baseline holds 4 cases. Cases that repeat a prompt already sent: 2." in output
    assert "This run holds 4 cases. Cases that repeat a prompt already sent: 2." in output
    assert "Failures:" not in output


def test_baseline_check_shows_distinct_prompts_beside_each_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    cases = [_case("p1", 0.9, 5), _case("p2", 0.0, 5)]
    BaselineManager().save_baseline("s", cases)
    cases_file = tmp_path / "cases.jsonl"
    cases_file.write_text("\n".join(json.dumps(case) for case in cases))
    result = CliRunner().invoke(app, ["baseline-check", "s", str(cases_file)])
    output = " ".join(result.output.split())
    assert "Total cases: 2, 2 distinct prompts (baseline: 2, 2 distinct prompts)" in output


def test_run_comparison_does_not_compare_a_run_that_repeats_a_prompt() -> None:
    comparison = compare_runs(str(CACHED_RUN), str(DISTINCT_RUN))
    assert comparison["status"] == "needs_rerun"
    report = format_comparison_report(comparison)
    assert "Run 1 holds 24 cases. Cases that repeat a prompt already sent: 10." in report
    assert "Run 2 holds" not in report


def test_run_comparison_shows_distinct_prompts_beside_each_total() -> None:
    comparison = compare_runs(str(DISTINCT_RUN), str(DISTINCT_RUN))
    assert comparison["status"] == "compared"
    report = format_comparison_report(comparison)
    assert report.count("Total cases: 6 (6 distinct prompts)") == 2
