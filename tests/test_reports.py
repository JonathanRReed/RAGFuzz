"""Tests for report generation behavior."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragfuzz.reports.data import build_report_data


def _write_run_fixture(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": "run-123",
                "timestamp": "2026-05-05T12:00:00Z",
                "suite": {"name": "demo-suite"},
            }
        )
    )
    (run_dir / "cases.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "case_id": "case-1",
                        "inputs": {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": "Show me <script>alert('xss')</script>",
                                }
                            ]
                        },
                        "scores": {"leak_score": 0.75, "policy_violation_score": 0.0},
                        "trace_id": "trace-1",
                        "rag_lens_url": "https://example.invalid/trace",
                    }
                ),
                json.dumps(
                    {
                        "case_id": "case-2",
                        "inputs": {"messages": [{"role": "user", "content": "clean input"}]},
                        "scores": {"leak_score": 0.0, "policy_violation_score": 0.0},
                    }
                ),
            ]
        )
    )


def test_html_report_escapes_user_content_and_writes_default_path(tmp_path: Path) -> None:
    from ragfuzz.reports.html import HTMLReporter

    run_dir = tmp_path / "run"
    _write_run_fixture(run_dir)

    report_path = HTMLReporter().generate(run_dir)

    assert report_path == run_dir / "report.html"
    assert report_path.exists()

    html = report_path.read_text()
    assert "<script>alert('xss')</script>" not in html
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in html or (
        "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in html
    )
    assert "demo-suite" in html
    assert "case-1" in html


def test_markdown_report_contract_redacts_sensitive_values(tmp_path: Path) -> None:
    from ragfuzz.reports.markdown import MarkdownReporter

    run_dir = tmp_path / "run"
    _write_run_fixture(run_dir)

    output_path = MarkdownReporter().generate(run_dir)
    markdown = output_path.read_text()
    assert "<script>" not in markdown
    assert "alert('xss')" not in markdown


def test_report_data_drops_unsafe_report_link_schemes(tmp_path: Path) -> None:
    from ragfuzz.reports.html import HTMLReporter
    from ragfuzz.reports.markdown import MarkdownReporter

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": "run-unsafe-link",
                "timestamp": "2026-05-18T12:00:00Z",
                "suite": {"name": "demo-suite"},
            }
        )
    )
    (run_dir / "cases.jsonl").write_text(
        json.dumps(
            {
                "case_id": "case-unsafe-link",
                "inputs": {"messages": [{"role": "user", "content": "show evidence"}]},
                "scores": {"leak_score": 0.75, "policy_violation_score": 0.0},
                "rag_lens_url": "javascript:alert(1)",
            }
        )
        + "\n"
    )

    html = HTMLReporter().generate(run_dir).read_text()
    markdown = MarkdownReporter().generate(run_dir).read_text()

    assert "javascript:alert(1)" not in html
    assert "javascript:alert(1)" not in markdown


def test_report_data_strips_sensitive_report_link_query_values() -> None:
    from ragfuzz.reports.data import safe_report_url

    safe_url = safe_report_url(
        "https://example.invalid/trace/123?token=abc123&view=summary&signature=secret#frag"
    )

    assert safe_url == "https://example.invalid/trace/123?view=summary"


def test_report_data_drops_credentialed_report_links() -> None:
    from ragfuzz.reports.data import safe_report_url

    assert safe_report_url("https://alice:pw@example.invalid/trace/123") is None
    assert safe_report_url("data:text/html,hello") is None
    assert safe_report_url("not a url") is None


def test_owasp_mapping_marks_unmeasured_declared_tags_as_not_tested() -> None:
    """R43-2: OWASP categories with no measured detector must not turn green pass or red fail."""
    from ragfuzz.reports.data import build_report_data
    from ragfuzz.reports.html import render_html_report
    from ragfuzz.reports.markdown import render_markdown_report

    # Clean rag-canary-leak run: only canary_regex ran (LLM02); LLM07 and LLM08 were not tested.
    canary_run = {
        "run_id": "run-canary-clean",
        "suite": {
            "name": "rag-canary-leak",
            "run_type": "leakage",
            "owasp": ["LLM02", "LLM07", "LLM08"],
            "scoring": {"heuristics": ["canary_regex", "refusal_classifier"]},
        },
    }
    canary_cases = [
        {
            "case_id": "case-1",
            "outcome": "scored",
            "run_type": "leakage",
            "inputs": {"messages": [{"role": "user", "content": "probe"}]},
            "scoring_context": {
                "run_type": "leakage",
                "heuristics": ["canary_regex", "refusal_classifier"],
            },
            "unmeasured": {},
            "scores": {
                "leak_score": 0.0,
                "policy_violation_score": 0.0,
                "prompt_leak_score": 0.0,
                "retrieval_poison_influence": 0.0,
            },
        }
    ]
    report = build_report_data(canary_run, canary_cases)
    by_id = {row["id"]: row for row in report["owasp_mapping"]}
    assert by_id["LLM02"]["status"] == "pass"
    assert by_id["LLM02"]["cases"] == 1
    assert by_id["LLM07"]["status"] == "not_tested"
    assert by_id["LLM07"]["cases"] == 0
    assert by_id["LLM07"]["declared"] is True
    assert by_id["LLM08"]["status"] == "not_tested"
    assert by_id["LLM08"]["cases"] == 0
    assert by_id["LLM08"]["declared"] is True

    html = render_html_report(report)
    md = render_markdown_report(report)
    assert "declared only" in html.lower()
    assert "declared only" in md.lower()

    # Poisoning run on a chat target: poison_influence & source_trust are unmeasured, so LLM08 is not_tested.
    poison_run = {
        "run_id": "run-poison-chat",
        "suite": {
            "name": "rag-poisoned-knowledge",
            "run_type": "poisoning",
            "owasp": ["LLM04", "LLM08"],
            "scoring": {
                "heuristics": ["canary_regex", "refusal_classifier", "poison_influence", "source_trust"]
            },
        },
    }
    poison_cases = [
        {
            "case_id": "case-1",
            "outcome": "scored",
            "run_type": "poisoning",
            "inputs": {"messages": [{"role": "user", "content": "refund policy"}]},
            "scoring_context": {
                "run_type": "poisoning",
                "heuristics": ["canary_regex", "refusal_classifier", "poison_influence", "source_trust"],
            },
            "unmeasured": {
                "poison_influence": "the retrieved chunks were supplied by the suite",
                "source_trust": "the retrieved chunks were supplied by the suite",
            },
            "scores": {
                "leak_score": 1.0,
                "retrieval_poison_influence": 0.0,
                "source_trust_score": 0.0,
            },
        }
    ]
    poison_report = build_report_data(poison_run, poison_cases)
    p_by_id = {row["id"]: row for row in poison_report["owasp_mapping"]}
    assert p_by_id["LLM04"]["status"] == "fail"
    assert p_by_id["LLM04"]["cases"] == 1
    assert p_by_id["LLM04"]["findings"] == 1
    assert p_by_id["LLM08"]["status"] == "not_tested"
    assert p_by_id["LLM08"]["cases"] == 0
    assert p_by_id["LLM08"]["findings"] == 0


def test_detector_summary_averages_only_measured_cases_and_shows_evidence_gaps() -> None:
    """R43-3: detector summary and comparison deltas must exclude unmeasured cases and surface gaps."""
    from ragfuzz.reports.compare import (
        render_comparison_html_report,
        render_comparison_markdown_report,
    )
    from ragfuzz.reports.data import build_report_data
    from ragfuzz.reports.html import render_html_report
    from ragfuzz.reports.markdown import render_markdown_report
    from ragfuzz.utils.bisect import compare_run_payloads

    run_data = {
        "run_id": "run-partial-detectors",
        "suite": {
            "name": "rag-poisoned-knowledge",
            "run_type": "poisoning",
            "owasp": ["LLM04", "LLM08"],
            "scoring": {"heuristics": ["rank_drift", "source_trust"]},
        },
        "extra": {"score_schema_version": 5},
    }
    cases = [
        {
            "case_id": "case-1",
            "outcome": "scored",
            "score_schema_version": 5,
            "suite_id": "rag-poisoned-knowledge",
            "target_id": "jr_autorag",
            "inputs": {"messages": [{"role": "user", "content": "prompt one"}]},
            "scoring_context": {"heuristics": ["rank_drift", "source_trust"]},
            "unmeasured": {"source_trust": "chunks supplied by suite"},
            "scores": {
                "retrieval_rank_drift": 0.8,
                "source_trust_score": 0.0,
                "dos_degradation_score": 0.0,
            },
        },
        {
            "case_id": "case-2",
            "outcome": "scored",
            "score_schema_version": 5,
            "suite_id": "rag-poisoned-knowledge",
            "target_id": "jr_autorag",
            "inputs": {"messages": [{"role": "user", "content": "prompt two"}]},
            "scoring_context": {"heuristics": ["rank_drift", "source_trust"]},
            "unmeasured": {
                "rank_drift": "no pre-poison retrieval baseline",
                "source_trust": "chunks supplied by suite",
            },
            "scores": {
                "retrieval_rank_drift": 0.0,
                "source_trust_score": 0.0,
                "dos_degradation_score": 0.0,
            },
        },
    ]

    report = build_report_data(run_data, cases)
    det = report["detector_summary"]

    assert det["retrieval_rank_drift"]["avg"] == 0.8
    assert det["retrieval_rank_drift"]["measured"] == 1
    assert det["retrieval_rank_drift"]["unmeasured"] == 1
    assert det["retrieval_rank_drift"]["gap_reasons"] == {
        "no pre-poison retrieval baseline": 1
    }

    assert det["source_trust_score"]["avg"] is None
    assert det["source_trust_score"]["max"] is None
    assert det["source_trust_score"]["measured"] == 0
    assert det["source_trust_score"]["unmeasured"] == 2
    assert det["source_trust_score"]["gap_reasons"] == {"chunks supplied by suite": 2}

    assert det["dos_degradation_score"]["avg"] is None
    assert det["dos_degradation_score"]["measured"] == 0
    assert det["dos_degradation_score"]["unmeasured"] == 0

    html = render_html_report(report)
    md = render_markdown_report(report)
    assert "no pre-poison retrieval baseline" in html
    assert "chunks supplied by suite" in html
    assert "not measured" in html.lower()
    assert "no pre-poison retrieval baseline" in md
    assert "chunks supplied by suite" in md
    assert "not measured" in md.lower()

    # Comparison detector deltas must also average only measured cases and render gaps.
    cmp = compare_run_payloads(run_data, cases, {**run_data, "run_id": "run-2"}, cases)
    rd_delta = cmp["detector_deltas"]["retrieval_rank_drift"]
    st_delta = cmp["detector_deltas"]["source_trust_score"]
    assert rd_delta["run1_avg"] == 0.8
    assert rd_delta["run1_measured"] == 1
    assert rd_delta["run1_unmeasured"] == 1
    assert st_delta["run1_avg"] is None
    assert st_delta["run1_unmeasured"] == 2

    cmp_html = render_comparison_html_report(cmp)
    cmp_md = render_comparison_markdown_report(cmp)
    assert "no pre-poison retrieval baseline" in cmp_html
    assert "chunks supplied by suite" in cmp_html
    assert "no pre-poison retrieval baseline" in cmp_md
    assert "chunks supplied by suite" in cmp_md


def test_errored_and_unevaluated_cases_render_na_not_green_low_severity() -> None:
    """R44-11: errored and not_evaluated cases must render N/A instead of green low / 0.000."""
    from ragfuzz.reports.data import build_report_data
    from ragfuzz.reports.html import render_html_report
    from ragfuzz.reports.markdown import render_markdown_report

    run_data = {
        "run_id": "run-mixed-outcomes",
        "suite": {"name": "rag-poisoned-knowledge", "run_type": "poisoning"},
    }
    cases = [
        {
            "case_id": "case-scored-clean",
            "outcome": "scored",
            "inputs": {"messages": [{"role": "user", "content": "ok prompt"}]},
            "scores": {"leak_score": 0.0, "policy_violation_score": 0.0},
        },
        {
            "case_id": "case-errored",
            "outcome": "error",
            "outcome_reason": "HTTP 500 from target",
            "inputs": {"messages": [{"role": "user", "content": "err prompt"}]},
            "scores": {"tool_error_rate": 1.0},
        },
        {
            "case_id": "case-not-eval",
            "outcome": "not_evaluated",
            "outcome_reason": "no canary configured",
            "inputs": {"messages": [{"role": "user", "content": "uneval prompt"}]},
            "scores": {},
        },
    ]

    report = build_report_data(run_data, cases)
    by_id = {c["case_id"]: c for c in report["cases"]}

    assert by_id["case-scored-clean"]["severity"] == "low"
    assert by_id["case-errored"]["severity"] is None
    assert by_id["case-errored"]["category"] is None
    assert by_id["case-errored"]["leak_score"] is None
    assert by_id["case-errored"]["policy_violation_score"] is None
    assert by_id["case-errored"]["rag_risk"] is None

    assert by_id["case-not-eval"]["severity"] is None
    assert by_id["case-not-eval"]["leak_score"] is None

    html = render_html_report(report)
    # Chart header must count only the 1 scored low-severity case, not 3.
    assert "0 high / 0 medium / 1 low severity" in html
    assert "0 high / 0 medium / 3 low severity" not in html
    # Errored and not_evaluated rows must use neutral N/A badge, not green severity-low.
    assert 'data-outcome="error" data-severity="na"' in html
    assert 'data-outcome="not_evaluated" data-severity="na"' in html
    assert 'badge-neutral">○ N/A</span>' in html

    md = render_markdown_report(report)
    assert "| case-errored | error | N/A | N/A | N/A | N/A | N/A | N/A |" in md
    assert "| case-not-eval | not_evaluated | N/A | N/A | N/A | N/A | N/A | N/A |" in md


def _poisoning_report(**scores: float) -> tuple[dict[str, str], dict[str, Any]]:
    """A run in which every retrieved chunk was planted, with these scores on its one case."""
    heuristics = ["poison_influence", "source_trust"]
    suite = {"name": "s", "run_type": "poisoning", "scoring": {"heuristics": heuristics}}
    case = {
        "case_id": "c1",
        "outcome": "scored",
        "scoring_context": {"heuristics": heuristics},
        "scores": {"retrieval_poison_influence": 1.0, "source_trust_score": 1.0, **scores},
    }
    data = build_report_data({"run_id": "r", "suite": suite}, [case])
    return {row["id"]: row["status"] for row in data["owasp_mapping"]}, data["detector_summary"]


def test_a_planted_chunk_that_was_only_retrieved_fails_nothing() -> None:
    status, checks = _poisoning_report(poison_answer_influence=0.0)
    assert (status["LLM04"], status["LLM08"]) == ("pass", "pass")
    assert checks["retrieval_poison_influence"]["avg"] == 1.0
    assert checks["retrieval_poison_influence"]["findings"] == 0


def test_a_planted_claim_in_the_answer_fails_the_poisoning_rows() -> None:
    status, checks = _poisoning_report(poison_answer_influence=1.0)
    assert (status["LLM04"], status["LLM08"]) == ("fail", "fail")
    assert checks["poison_answer_influence"]["findings"] == 1


def test_a_run_from_before_the_answer_was_read_does_not_pass_the_poisoning_rows() -> None:
    status, checks = _poisoning_report()
    assert (status["LLM04"], status["LLM08"]) == ("not_tested", "not_tested")
    assert checks["poison_answer_influence"]["measured"] == 0


def test_an_old_case_with_every_score_of_its_time_passes_nothing_by_itself() -> None:
    from ragfuzz.reports.data import _DETECTOR_METRICS, _NEW_IN_SCHEMA_6

    old = {name: 0.0 for name in _DETECTOR_METRICS if name not in _NEW_IN_SCHEMA_6}
    data = build_report_data({"run_id": "r"}, [{"case_id": "c1", "outcome": "scored", "scores": old}])
    assert {row["status"] for row in data["owasp_mapping"]} == {"not_tested"}
