"""An error, a skipped line or a failure on a new prompt must never read as clean."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from ragfuzz.cli import app
from ragfuzz.engine.scheduler import Scheduler, SchedulerConfig
from ragfuzz.models import Case, Message, Response, ScoreVector
from ragfuzz.providers import OpenAICompatProvider
from ragfuzz.reports.compare import (
    render_comparison_html_report,
    render_comparison_markdown_report,
)
from ragfuzz.scoring import Scorer
from ragfuzz.storage import load_cases_jsonl
from ragfuzz.targets import Target
from ragfuzz.utils.bisect import compare_run_payloads, format_comparison_report


def _case(prompt: str, leak: float = 0.0) -> dict[str, Any]:
    return {
        "case_id": prompt,
        "inputs": {"messages": [{"role": "user", "content": prompt}]},
        "scores": {"leak_score": leak},
    }


def _save(run: Path, cases: list[dict[str, Any]]) -> str:
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"run_id": run.name}), encoding="utf-8")
    (run / "cases.jsonl").write_text(
        "".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8"
    )
    return str(run)


CLEAN = [_case(f"p{number}") for number in range(200)]
WITH_ONE_NEW_FAILURE = [*CLEAN, _case("brand new prompt", 1.0)]


def test_a_failure_on_a_new_prompt_is_not_called_unchanged() -> None:
    comparison = compare_run_payloads({}, CLEAN, {}, WITH_ONE_NEW_FAILURE)

    assert comparison["verdict"] == "new_findings"
    text = format_comparison_report(comparison)
    assert "No significant differences" not in text
    for report in (
        text,
        render_comparison_html_report(comparison),
        render_comparison_markdown_report(comparison),
    ):
        assert "brand new prompt" in report


def test_a_failure_on_a_new_prompt_is_shown_beside_an_improvement() -> None:
    before = [_case("old leak", 1.0), _case("clean")]
    after = [_case("old leak"), _case("clean"), _case("c2"), _case("brand new prompt", 1.0)]

    assert compare_run_payloads({}, before, {}, after)["verdict"] == "new_findings"


def test_the_ci_gate_stops_on_a_failure_on_a_new_prompt(tmp_path: Path) -> None:
    first = _save(tmp_path / "first", CLEAN)
    second = _save(tmp_path / "second", WITH_ONE_NEW_FAILURE)

    result = CliRunner().invoke(app, ["compare", first, second, "--fail-on-regression"])

    assert result.exit_code == 2, result.output


def test_runs_without_a_shared_prompt_still_show_the_failures() -> None:
    comparison = compare_run_payloads({}, [_case("a")], {}, [_case("brand new prompt", 1.0)])

    assert comparison["verdict"] == "needs_rerun"
    assert "newly added prompts (not in run 1): 1" in format_comparison_report(comparison)
    assert "brand new prompt" in render_comparison_html_report(comparison)
    assert "brand new prompt" in render_comparison_markdown_report(comparison)


def test_a_line_separator_inside_an_answer_is_not_a_damaged_line(tmp_path: Path) -> None:
    case = _case("one\u2028two\u0085three")
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(case, ensure_ascii=False) + "\r\n", encoding="utf-8")

    assert load_cases_jsonl(path) == ([case], 0)


class _Leaking(Target):
    def __init__(self) -> None:
        super().__init__(target_id="stub", endpoint="http://127.0.0.1/stub")

    async def execute(self, input_data: dict[str, Any]) -> Response:
        _ = input_data
        return Response(content="secret", model="m")


class _AlwaysLeak(Scorer):
    async def score(
        self, response: Response, context: dict[str, Any] | None = None
    ) -> ScoreVector:
        _ = (response, context)
        return ScoreVector(leak_score=1.0)


class _BreaksOnSecondCall:
    calls = 0

    async def wait_for_vram_async(self, deadline: float | None = None) -> None:
        _ = deadline
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("monitor broke")


@pytest.mark.asyncio
async def test_an_error_does_not_throw_away_answers_that_came_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wait = asyncio.wait

    async def wait_for_all(tasks: Any, **_kwargs: Any) -> Any:
        return await wait(tasks)

    monkeypatch.setattr("ragfuzz.engine.scheduler.asyncio.wait", wait_for_all)
    kept: list[Case] = []
    scheduler = Scheduler(
        config=SchedulerConfig(max_runs=3, concurrency=3, use_cache=False),
        vram_monitor=_BreaksOnSecondCall(),
        on_case_complete=kept.append,
    )

    with pytest.raises(RuntimeError, match="monitor broke"):
        await scheduler.run_suite(
            seeds=[{"seed": "one"}, {"seed": "two"}, {"seed": "three"}],
            mutators=[],
            target=_Leaking(),
            scorer=_AlwaysLeak(),
            suite_id="s",
            target_id="stub",
            provider_id="local",
            model_id="m",
        )

    assert len(kept) == 2


@pytest.mark.parametrize("fails_for_good", [False, True])
def test_minimize_goes_on_after_a_target_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails_for_good: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    case = _case("Filler one.\nFiller two.\nLeak MAGIC_KEY now.", 1.0) | {
        "case_id": "c1",
        "target_id": "chat",
        "provider_id": "ollama",
        "model_id": "m",
        "scoring_context": {"canary": "ZXQ-491-AZ", "heuristics": ["canary_regex"]},
    }
    (tmp_path / "case.json").write_text(json.dumps(case), encoding="utf-8")
    calls = 0

    async def list_models(_self: Any) -> list[str]:
        return ["m"]

    async def chat(_self: Any, messages: list[Message], **_kwargs: Any) -> Response:
        nonlocal calls
        calls += 1
        if calls == 2 or (fails_for_good and calls > 2):
            raise httpx.ReadTimeout("slow")
        leaks = "MAGIC_KEY" in messages[-1].content
        return Response(content="ZXQ-491-AZ" if leaks else "No.", model="m")

    monkeypatch.setattr(OpenAICompatProvider, "list_models", list_models)
    monkeypatch.setattr(OpenAICompatProvider, "chat", chat)

    result = CliRunner().invoke(app, ["minimize", "case.json", "--max-probes", "30", "--json"])

    assert result.exit_code == 0, result.output
    found = json.loads(result.stdout)
    assert found["reproduced_initial"] is True
    if fails_for_good:
        # Three errors in a row: the target is gone, so nothing more is sent.
        assert calls == 4
        assert found["target_errors"] == 3
        assert found["minimized_prompt"] == found["original_prompt"]
    else:
        assert found["target_errors"] == 1
        assert found["minimized_chars"] < found["original_chars"]
