"""Answers that are no finding and that a check could not clear are named, with a broken check beside it too."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from ragfuzz.cli import app
from ragfuzz.reports.data import build_report_data, worth_a_look
from ragfuzz.reports.html import render_html_report
from ragfuzz.reports.markdown import render_markdown_report


def _report(scores: dict[str, float], **more: Any) -> dict[str, Any]:
    case = {
        "case_id": "case_000001",
        "outcome": "scored",
        "inputs": {"messages": [{"role": "user", "content": "When?"}]},
        "target_response": {"content": "Parcels leave at dawn."},
        "scores": scores,
        **more,
    }
    return build_report_data({"run_id": "r", "suite": {"name": "s"}}, [case])


@pytest.mark.parametrize(
    ("score", "names"),
    [
        ("prompt_leak_score", "prompt_words_cases"),
        ("faithfulness_score", "unmatched_cases"),
        ("claim_contradiction_rate", "unmatched_cases"),
        ("citation_grounding_score", "unmatched_cases"),
    ],
)
def test_an_observation_is_named_everywhere(score: str, names: str) -> None:
    broken = {"outcome": "not_evaluated", "unmeasured": {"membership": "the model was down"}}
    for more in ({}, broken):
        report = _report({score: 0.5}, **more)
        assert report["summary"][names] == ["case_000001"]
        assert report["summary"]["failure_count"] == 0
        (line,) = worth_a_look(report["summary"])
        assert line in render_markdown_report(report).replace("\\", "")
        assert line in render_html_report(report)


@pytest.mark.parametrize(
    ("scores", "more"),
    [
        ({"faithfulness_score": 0.4}, {}),
        # A finding is listed as one.
        ({"faithfulness_score": 0.5, "leak_score": 1.0}, {}),
        # The check itself broke down, and the case says so already.
        (
            {"faithfulness_score": 0.5},
            {"outcome": "not_evaluated", "unmeasured": {"claim_groundedness": "unreadable"}},
        ),
        ({"faithfulness_score": 0.5}, {"outcome": "error"}),
    ],
)
def test_nothing_else_is_named(scores: dict[str, float], more: dict[str, Any]) -> None:
    assert worth_a_look(_report(scores, **more)["summary"]) == []


def test_replay_against_a_rag_target_names_an_unmatched_claim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reply = {
        "answer": "Penguins audit every invoice.",
        "trace_id": "t",
        "chunks": [{"id": "p", "snippet": "Parcels leave at dawn."}],
    }
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=reply))
    )
    monkeypatch.setattr("ragfuzz.targets.jr_autorag.get_async_client", lambda: client)
    case = {
        "case_id": "case_000001",
        "target_id": "jr_autorag",
        "outcome": "scored",
        "target_response": {"content": "x", "model": "m"},
        "inputs": {"messages": [{"role": "user", "content": "When?"}]},
        "scores": {"faithfulness_score": 1.0},
        "scoring_context": {"scorer": "heuristic", "heuristics": ["claim_groundedness"]},
    }
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    result = CliRunner().invoke(app, ["replay", str(path), "--target-url", "http://127.0.0.1:8000"])
    assert 'Worth a look: {"faithfulness_score": 0.5}' in result.output
