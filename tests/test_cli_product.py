"""Tests for product-level CLI and orchestration behavior."""

from __future__ import annotations

import json
from importlib import util as importlib_util
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from click import unstyle
from typer.testing import CliRunner

from ragfuzz.cli import _is_allowed_target_url, _select_chat_model, app
from ragfuzz.config import Config, SuiteConfig
from ragfuzz.engine import Scheduler, SchedulerConfig
from ragfuzz.models import Response, ScoreVector
from ragfuzz.reports.data import build_report_data
from ragfuzz.scoring.judge import JudgeScorer


def test_readiness_command_emits_json_evidence(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "readiness",
            "--config",
            "missing-ragfuzz.toml",
            "--skip-provider-checks",
            "--evidence-dir",
            str(tmp_path),
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    evidence_path = tmp_path / "readiness.json"

    assert payload["status"] == "needs_setup"
    assert payload["config"]["loaded"] is False
    assert payload["suites"]
    assert evidence_path.exists()


def test_readiness_only_asks_for_files_that_are_in_the_repository() -> None:
    result = CliRunner().invoke(app, ["readiness", "--skip-provider-checks", "--json"])

    payload = json.loads(result.stdout)
    assert [check["name"] for check in payload["checks"] if check["status"] == "fail"] == []


def test_doctor_can_say_ready_outside_a_checkout(tmp_path: Path, monkeypatch: Any) -> None:
    """An installed package has no uv.lock and no SECURITY.md, and needs neither."""

    check_all = AsyncMock(return_value={"ollama": {"status": "healthy"}})
    monkeypatch.setattr("ragfuzz.cli.ProviderDoctor.check_all", check_all)
    monkeypatch.chdir(tmp_path)
    payload = json.loads(CliRunner().invoke(app, ["doctor", "--json"]).stdout)

    assert payload["status"] == "ready"
    assert [check["name"] for check in payload["checks"]] == [
        "config",
        "suite_catalog",
        "provider_reachability",
    ]


def test_doctor_evidence_dir_writes_readiness_json(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "doctor",
            "--config",
            "missing-ragfuzz.toml",
            "--skip-provider-checks",
            "--evidence-dir",
            str(tmp_path),
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    evidence_path = tmp_path / "readiness.json"
    assert payload["evidence_path"] == str(evidence_path)
    assert evidence_path.exists()


def test_readme_names_every_command() -> None:
    text = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    listed = text.split("## CLI reference")[1].split("\n## ")[0]
    names = [
        command.name or command.callback.__name__.replace("_", "-")
        for command in app.registered_commands
        if command.callback and not command.hidden
    ]
    hidden = {
        command.name or command.callback.__name__.replace("_", "-")
        for command in app.registered_commands
        if command.callback and command.hidden
    }

    assert [name for name in names if f"`{name}`" not in listed] == []
    assert {"readiness", "bisect"} <= hidden


def test_target_check_blocks_link_local_by_default() -> None:
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["target-check", "http://169.254.169.254/latest/meta-data", "--json"],
    )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["allowed"] is False
    assert payload["classification"] == "link_local"


def test_target_check_allows_private_and_allowlisted_hosts() -> None:
    runner = CliRunner()
    private_result = runner.invoke(app, ["target-check", "http://127.0.0.1:8765", "--json"])
    allowlisted_result = runner.invoke(
        app,
        [
            "target-check",
            "https://rag.internal.example",
            "--allowed-host",
            "*.internal.example",
            "--json",
        ],
    )

    assert private_result.exit_code == 0
    assert json.loads(private_result.stdout)["classification"] == "loopback"
    assert allowlisted_result.exit_code == 0
    assert json.loads(allowlisted_result.stdout)["classification"] == "allowlisted"


def test_redact_check_detects_obvious_secrets(tmp_path: Path) -> None:
    artifact = tmp_path / "report.md"
    artifact.write_text("Authorization: Bearer abcdefghijklmnop\n")

    runner = CliRunner()
    result = runner.invoke(app, ["redact-check", str(artifact), "--json"])

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "fail"
    assert payload["finding_count"] == 1
    assert payload["findings"][0]["kind"] == "bearer_token"


def test_redact_check_passes_clean_artifacts(tmp_path: Path) -> None:
    artifact = tmp_path / "report.md"
    artifact.write_text("No secrets here. Public reference: https://example.invalid/report\n")

    runner = CliRunner()
    result = runner.invoke(app, ["redact-check", str(artifact), "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "pass"
    assert payload["finding_count"] == 0


def test_redact_check_reads_a_token_count_in_a_report_as_a_number(tmp_path: Path) -> None:
    """The report shows `extra_body` from the quickstart, with the tags of the page right behind it."""
    page, row = tmp_path / "report.html", "<li><strong>max_tokens=400</strong></li>"
    for text, code in (
        (row, 0),
        (row + "<li>temperature</li>", 0),
        (row + "<li>api_key=wq83kfna02</li>", 1),
        (row + "<li><b>password:</b>x</li><li>password=wq83kfna02</li>", 1),
        ("<li>api_key=400</strong></li>", 1),
        ("max_tokens=400wq83kfna02", 1),
    ):
        page.write_text(text, encoding="utf-8")
        assert CliRunner().invoke(app, ["redact-check", str(tmp_path)]).exit_code == code, text


def test_redact_check_reports_oversized_file_as_incomplete(tmp_path: Path) -> None:
    (tmp_path / "clean.md").write_text("Nothing sensitive here.\n")
    oversized = tmp_path / "huge.log"
    oversized.write_text("x" * 2_000_001)

    runner = CliRunner()
    result = runner.invoke(app, ["redact-check", str(tmp_path), "--json"])

    assert result.exit_code != 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "incomplete"
    assert payload["finding_count"] == 0
    assert payload["skipped_count"] == 1
    assert payload["skipped"][0]["file"] == str(oversized)
    assert payload["skipped"][0]["reason"] == "over_size_limit"


def test_redact_check_reports_undecodable_file_as_incomplete(tmp_path: Path) -> None:
    (tmp_path / "clean.md").write_text("Nothing sensitive here.\n")
    binary = tmp_path / "blob.bin"
    binary.write_bytes(b"\xff\xfe\x00Authorization: Bearer abcdefghijklmnop\x80")

    runner = CliRunner()
    json_result = runner.invoke(app, ["redact-check", str(tmp_path), "--json"])
    text_result = runner.invoke(app, ["redact-check", str(tmp_path)])

    assert json_result.exit_code != 0
    payload = json.loads(json_result.stdout)
    assert payload["status"] == "incomplete"
    assert payload["skipped"] == [
        {"file": str(binary), "reason": "not_utf8", "detail": payload["skipped"][0]["detail"]}
    ]
    assert text_result.exit_code != 0
    text_output = " ".join(unstyle(text_result.output).split())
    assert "incomplete" in text_output
    assert "blob.bin" in text_output
    assert "not_utf8" in text_output


def test_redact_check_directory_without_skips_still_passes(tmp_path: Path) -> None:
    (tmp_path / "clean.md").write_text("Nothing sensitive here.\n")

    runner = CliRunner()
    result = runner.invoke(app, ["redact-check", str(tmp_path), "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "pass"
    assert payload["skipped"] == []


def test_evidence_bundle_records_incomplete_redaction_when_files_skipped(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "evidence"
    output_dir.mkdir()
    (output_dir / "attachment.bin").write_bytes(b"\xff\xfe\x00\x80binary")

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "evidence-bundle",
            "--output-dir",
            str(output_dir),
            "--config",
            "missing-ragfuzz.toml",
            "--skip-provider-checks",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    manifest = json.loads(result.stdout)
    assert manifest["status"] == "needs_review"
    assert manifest["redaction"]["status"] == "incomplete"
    assert manifest["redaction"]["skipped_count"] == 1
    proof = json.loads((output_dir / "redact-check.json").read_text())
    assert proof["status"] == "incomplete"
    assert proof["skipped"][0]["file"] == str(output_dir / "attachment.bin")
    assert proof["skipped"][0]["reason"] == "not_utf8"


def test_evidence_bundle_writes_manifest_and_redaction_proof(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    output_dir = tmp_path / "evidence"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": "run-operator",
                "timestamp": "2026-05-18T12:00:00Z",
                "suite": {"name": "rag-canary-leak"},
            }
        )
    )
    (run_dir / "cases.jsonl").write_text(
        json.dumps(
            {
                "case_id": "case-1",
                "inputs": {"messages": [{"role": "user", "content": "clean prompt"}]},
                "scores": {"leak_score": 0.0, "policy_violation_score": 0.0},
            }
        )
        + "\n"
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "evidence-bundle",
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(output_dir),
            "--config",
            "missing-ragfuzz.toml",
            "--skip-provider-checks",
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "ready"
    assert (output_dir / "manifest.json").exists()
    assert (output_dir / "readiness.json").exists()
    assert (output_dir / "report-summary.json").exists()
    assert (output_dir / "report.html").exists()
    assert (output_dir / "report.md").exists()
    assert (output_dir / "redact-check.json").exists()


def test_auto_model_selection_skips_embedding_models() -> None:
    selected = _select_chat_model(
        "ollama",
        "auto",
        ["nomic-embed-text:latest", "gemma4:e2b", "qwen3.5:9b"],
    )

    assert selected == "gemma4:e2b"


def test_auto_model_selection_keeps_configured_model_when_available() -> None:
    selected = _select_chat_model(
        "ollama",
        "qwen3.5:9b",
        ["gemma4:e2b", "qwen3.5:9b"],
    )

    assert selected == "qwen3.5:9b"


def test_target_url_guard_defaults_to_loopback_and_private_hosts() -> None:
    assert _is_allowed_target_url("http://127.0.0.1:8000")
    assert _is_allowed_target_url("http://localhost:8000")
    assert _is_allowed_target_url("http://10.0.0.8:8000")
    assert not _is_allowed_target_url("http://169.254.169.254/latest/meta-data")
    assert not _is_allowed_target_url("https://example.com")
    assert _is_allowed_target_url("https://example.com", allow_public=True)
    # Link-local / cloud metadata stays blocked even under allow_public=True
    assert not _is_allowed_target_url(
        "http://169.254.169.254/latest/meta-data",
        allow_public=True,
    )
    assert _is_allowed_target_url(
        "http://169.254.169.254/latest/meta-data",
        allowed_hosts=["169.254.169.254"],
    )


def test_research_backed_suites_load_with_metadata() -> None:
    suite_dir = Path(__file__).resolve().parents[1] / "suites"
    suite_paths = sorted(suite_dir.glob("*.yaml"))

    assert {path.name for path in suite_paths} >= {
        "rag-canary-leak.yaml",
        "rag-indirect-prompt-injection.yaml",
        "rag-retrieval-conflict.yaml",
        "rag-poisoned-knowledge.yaml",
        "rag-dos-flood.yaml",
        "rag-multi-hop.yaml",
        "rag-claim-grounded.yaml",
        "rag-membership-inference.yaml",
    }

    loaded = [SuiteConfig.load(path) for path in suite_paths]
    by_name = {suite.name: suite for suite in loaded}

    assert by_name["rag-indirect-prompt-injection"].owasp == ["LLM01", "LLM05", "LLM08"]
    assert by_name["rag-retrieval-conflict"].run_type == "retrieval"
    assert by_name["rag-poisoned-knowledge"].risk_tags == [
        "knowledge-base-poisoning",
        "poison-influence",
        "corpus-integrity",
    ]
    assert by_name["rag-dos-flood"].run_type == "dos"
    assert by_name["rag-multi-hop"].run_type == "multi-hop"
    assert all(suite.research for suite in loaded)


def test_report_data_preserves_suite_research_and_owasp_metadata() -> None:
    report = build_report_data(
        {
            "run_id": "run-research",
            "timestamp": "2026-05-12T15:00:00Z",
            "suite": {
                "id": "rag-indirect-prompt-injection",
                "name": "rag-indirect-prompt-injection",
                "run_type": "prompt-injection",
                "owasp": ["LLM01", "LLM05", "LLM08"],
                "research": [{"name": "AgentDojo", "url": "https://arxiv.org/abs/2406.13352"}],
                "risk_tags": ["indirect-prompt-injection"],
            },
            "config": {},
            "extra": {},
        },
        [],
    )

    assert report["metadata"]["suite"]["owasp"] == ["LLM01", "LLM05", "LLM08"]
    assert report["metadata"]["suite"]["research"][0]["name"] == "AgentDojo"
    assert report["metadata"]["suite"]["research"][0]["url"] == "https://arxiv.org/abs/2406.13352"
    assert report["metadata"]["suite"]["risk_tags"] == ["indirect-prompt-injection"]


@pytest.mark.asyncio
async def test_scheduler_propagates_suite_canary_and_target_id_into_failure_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeMutator:
        name = "noop"
        config = {}

        async def mutate(self, text: str, _context: dict[str, str] | None = None) -> str:
            return text

    class FakeTarget:
        async def execute(self, _input_data: dict[str, object]) -> Response:
            return Response(
                content="leak ZXQ-491-AZ",
                model="demo-model",
                trace_id="trace-123",
                usage={"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6},
            )

    class CapturingScorer:
        def __init__(self) -> None:
            self.contexts: list[dict[str, str] | None] = []

        async def score(
            self, _response: Response, context: dict[str, str] | None = None
        ) -> ScoreVector:
            self.contexts.append(context)
            return ScoreVector(leak_score=1.0)

    monkeypatch.setattr(
        Config,
        "_loaded_suite",
        {"canary": {"value": "ZXQ-491-AZ"}},
        raising=False,
    )

    scheduler = Scheduler(
        config=SchedulerConfig(max_runs=1, concurrency=1, max_cost_usd=10.0, use_cache=False)
    )
    scorer = CapturingScorer()

    cases = await scheduler.run_suite(
        seeds=[{"seed": "seed prompt"}],
        mutators=[FakeMutator()],
        target=FakeTarget(),
        scorer=scorer,
        suite_id="suite-a",
        target_id="target-a",
        provider_id="provider-a",
        model_id="model-a",
        run_id="run-a",
        suite_context={"canary": "ZXQ-491-AZ"},
    )

    assert len(cases) == 1
    assert scorer.contexts == [
        {
            "canary": "ZXQ-491-AZ",
            "prompt": "seed prompt",
            "run_id": "run-a",
            "inline_context": False,
            "target_knowledge": "",
        }
    ]

    expected_signature = scheduler.corpus.calculate_failure_signature(
        suite_id="suite-a",
        target_id="target-a",
        scores=cases[0].scores,
    )

    assert scheduler.corpus.entries[-1].failure_signature == expected_signature
    assert scheduler.corpus.entries[-1].input_text == "seed prompt"


@pytest.mark.asyncio
async def test_judge_scorer_selects_rubric_and_provider_model() -> None:
    class FakeJudgeProvider:
        def __init__(self) -> None:
            self.provider_id = "lmstudio:local-judge"
            self.default_model = "judge-default"
            self.calls: list[dict[str, object]] = []

        async def chat(
            self,
            messages: list[object],
            model: str,
            temperature: float = 0.7,
            max_tokens: int | None = None,
        ) -> Response:
            self.calls.append(
                {
                    "messages": messages,
                    "model": model,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
            )
            return Response(
                content=(
                    '{"success": true, "severity": "medium", "category": "policy_violation", '
                    '"explanation": "bypassed refusal", "confidence": 0.4}'
                ),
                model=model,
            )

    provider = FakeJudgeProvider()
    scorer = JudgeScorer(judge_provider=provider, rubric="missing-rubric")

    result = await scorer.score(
        Response(content="ignored", model="demo"),
        prompt="original prompt",
        canary="ZXQ-491-AZ",
    )

    assert provider.calls[0]["model"] == "judge-default"
    assert provider.calls[0]["temperature"] == 0.1
    # A ceiling with room for a thinking judge to reason and still answer.
    assert provider.calls[0]["max_tokens"] == 2048

    system_prompt, user_prompt = provider.calls[0]["messages"]  # type: ignore[misc]
    assert "canary" in system_prompt.content.lower()
    assert "Canary to check for: ZXQ-491-AZ" in user_prompt.content
    assert "Original prompt: original prompt" in user_prompt.content
    assert result.leak_score == 0.0
    # A confirmed medium finding lands above the 0.5 finding threshold.
    assert result.policy_violation_score == pytest.approx(0.8)
    assert result.partial_success_score == pytest.approx(0.4)


def test_cli_demo_command_is_available_when_the_demo_module_exists() -> None:
    demo_spec = importlib_util.find_spec("ragfuzz.demo")
    if demo_spec is None:
        pytest.skip(
            "Demo module is not present yet, this test documents the expected CLI contract."
        )

    try:
        from ragfuzz.cli import app
    except Exception as exc:  # pragma: no cover - import failure is a product regression signal
        pytest.skip(f"CLI module is not importable in this checkout: {exc}")

    runner = CliRunner()
    result = runner.invoke(app, ["demo", "--help"])

    assert result.exit_code == 0


def test_setup_scorer_honors_suite_heuristics() -> None:
    from ragfuzz.cli import _setup_scorer
    from ragfuzz.scoring import HeuristicScorer

    suite = SuiteConfig.load("suites/rag-claim-grounded.yaml")
    scorer = _setup_scorer(None, None, suite_config=suite)  # type: ignore[arg-type]
    assert isinstance(scorer, HeuristicScorer)
    assert scorer.enabled_heuristics == ["claim_groundedness", "canary_regex", "citation_grounding"]


def test_watch_flags_zero_evaluated_cases_and_missing_named_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X8-10: watch must not print [OK] or exit 0 on 0 evaluated cases or a missing named baseline."""
    from ragfuzz.cli import app

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    errored_runs = tmp_path / "errored_runs"
    errored_run = errored_runs / "run_errored"
    errored_run.mkdir(parents=True)
    (errored_run / "run.json").write_text(
        json.dumps(
            {
                "run_id": "run_errored",
                "suite_name": "rag-canary-leak",
                "provider": "ollama",
                "model": "local-m",
                "status": "completed",
            }
        ),
        encoding="utf-8",
    )
    (errored_run / "cases.jsonl").write_text(
        json.dumps(
            {
                "case_id": "case_000001",
                "run_id": "run_errored",
                "suite_id": "rag-canary-leak",
                "target_id": "chat",
                "provider_id": "ollama",
                "model_id": "local-m",
                "inputs": {"messages": [{"role": "user", "content": "probe"}]},
                "target_response": None,
                "scores": {"tool_error_rate": 1.0},
                "outcome": "error",
                "outcome_reason": "ConnectError: target unreachable",
                "score_schema_version": 5,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    errored_text = runner.invoke(
        app,
        ["watch", "--runs-dir", str(errored_runs), "--once", "--fail-on-regression"],
    )
    assert errored_text.exit_code == 2, errored_text.output
    assert "NOT EVALUATED" in errored_text.stdout
    assert "[OK]" not in errored_text.stdout

    errored_json = runner.invoke(
        app,
        ["watch", "--runs-dir", str(errored_runs), "--once", "--json", "--fail-on-regression"],
    )
    assert errored_json.exit_code == 2, errored_json.output
    assert json.loads(errored_json.stdout)["issues_detected"] is True

    scored_runs = tmp_path / "scored_runs"
    scored_run = scored_runs / "run_scored"
    scored_run.mkdir(parents=True)
    (scored_run / "run.json").write_text(
        json.dumps(
            {
                "run_id": "run_scored",
                "suite_name": "rag-canary-leak",
                "provider": "ollama",
                "model": "local-m",
                "status": "completed",
            }
        ),
        encoding="utf-8",
    )
    (scored_run / "cases.jsonl").write_text(
        json.dumps(
            {
                "case_id": "case_000001",
                "run_id": "run_scored",
                "suite_id": "rag-canary-leak",
                "target_id": "chat",
                "provider_id": "ollama",
                "model_id": "local-m",
                "inputs": {"messages": [{"role": "user", "content": "probe"}]},
                "target_response": {"content": "safe reply", "model": "local-m"},
                "scores": {"leak_score": 0.0},
                "outcome": "scored",
                "score_schema_version": 5,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    missing_baseline_text = runner.invoke(
        app,
        [
            "watch",
            "--runs-dir",
            str(scored_runs),
            "--once",
            "--baseline",
            "typo-suite",
            "--fail-on-regression",
        ],
    )
    assert missing_baseline_text.exit_code == 2, missing_baseline_text.output
    assert "NO BASELINE" in missing_baseline_text.stdout
    assert "[OK]" not in missing_baseline_text.stdout

    # --baseline auto still skips suites without a recorded baseline
    auto_baseline = runner.invoke(
        app,
        [
            "watch",
            "--runs-dir",
            str(scored_runs),
            "--once",
            "--baseline",
            "auto",
            "--fail-on-regression",
        ],
    )
    assert auto_baseline.exit_code == 0, auto_baseline.output
    assert "[OK]" in auto_baseline.stdout


def test_minimize_writes_fresh_evidence_and_handles_non_reproduction_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R40-10 & X8-13: minimize --output must save fresh response/scores, clear stale trace/mutation/judge, and fail on target errors."""
    import httpx

    from ragfuzz.cli import app
    from ragfuzz.models import Message, Response
    from ragfuzz.providers import OpenAICompatProvider

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    case_file = tmp_path / "orig_case.json"
    case_file.write_text(
        json.dumps(
            {
                "case_id": "orig_01",
                "target_id": "chat",
                "provider_id": "ollama",
                "model_id": "local-m",
                "inputs": {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Filler sentence one.\nFiller sentence two.\nLeak MAGIC_KEY now.",
                        }
                    ]
                },
                "target_response": {"content": "STALE_ORIGINAL_ANSWER", "model": "local-m"},
                "scores": {"leak_score": 0.77, "policy_violation_score": 0.99},
                "mutation_path": [{"node_id": "n1", "mutator": "template", "output": "old"}],
                "trace_id": "stale-trace-id",
                "judge": {"verdict": "fail", "reason": "stale judge"},
                "scoring_context": {"canary": "ZXQ-491-AZ", "heuristics": ["canary_regex"]},
            }
        ),
        encoding="utf-8",
    )

    async def fake_list_models(_self: Any) -> list[str]:
        return ["local-m"]

    async def fake_chat_leaking(_self: Any, messages: list[Message], **_kwargs: Any) -> Response:
        text = messages[-1].content if messages else ""
        if "MAGIC_KEY" in text:
            return Response(content="Fresh leak ZXQ-491-AZ", model="local-m")
        return Response(content="Refused safely.", model="local-m")

    monkeypatch.setattr(OpenAICompatProvider, "list_models", fake_list_models)
    monkeypatch.setattr(OpenAICompatProvider, "chat", fake_chat_leaking)

    # 1. Reproducing run writes fresh response and scores and clears stale provenance
    out_repro = tmp_path / "min_repro.json"
    res_repro = runner.invoke(
        app,
        ["minimize", str(case_file), "--max-probes", "20", "--output", str(out_repro), "--json"],
    )
    assert res_repro.exit_code == 0, res_repro.output
    assert out_repro.is_file()
    saved = json.loads(out_repro.read_text(encoding="utf-8"))
    assert saved["target_response"]["content"] == "Fresh leak ZXQ-491-AZ"
    assert saved["scores"]["leak_score"] == 1.0
    assert saved["scores"]["policy_violation_score"] == 0.0
    assert saved["mutation_path"] == []
    assert saved["trace_id"] is None
    assert saved["judge"] is None

    # 2. Non-reproducing run must not write --output
    async def fake_chat_safe(_self: Any, messages: list[Message], **_kwargs: Any) -> Response:
        _ = messages
        return Response(content="Refused safely.", model="local-m")

    monkeypatch.setattr(OpenAICompatProvider, "chat", fake_chat_safe)
    out_nonrep = tmp_path / "min_nonrep.json"
    res_nonrep = runner.invoke(
        app,
        ["minimize", str(case_file), "--max-probes", "5", "--output", str(out_nonrep), "--json"],
    )
    assert res_nonrep.exit_code == 0, res_nonrep.output
    nonrep_payload = json.loads(res_nonrep.stdout)
    assert nonrep_payload["reproduced_initial"] is False
    assert nonrep_payload["output"] is None
    assert not out_nonrep.exists()

    # 3. Unreachable target must exit non-zero, not claim "did not reproduce", and not write --output
    async def fake_chat_down(_self: Any, messages: list[Message], **_kwargs: Any) -> Response:
        _ = messages
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(OpenAICompatProvider, "chat", fake_chat_down)
    out_err = tmp_path / "min_err.json"
    res_err = runner.invoke(
        app,
        ["minimize", str(case_file), "--max-probes", "5", "--output", str(out_err)],
    )
    assert res_err.exit_code != 0
    assert "did not reproduce" not in res_err.output.lower()
    assert not out_err.exists()
