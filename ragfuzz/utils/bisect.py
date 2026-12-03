"""Bisect utility to compare two runs and identify differences."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragfuzz.scoring.outcomes import (
    is_failure,
    prompt_counts,
    repeated_prompts_message,
    score_schema_versions,
    score_schemas_compatible,
    scored_cases,
)


def compare_runs(run1_path: str, run2_path: str) -> dict[str, Any]:
    """Compare two runs and identify differences.

    Args:
        run1_path: Path to first run directory.
        run2_path: Path to second run directory.

    Returns:
        Comparison result.
    """
    run1_dir = Path(run1_path)
    run2_dir = Path(run2_path)

    run1_data = _load_run_data(run1_dir)
    run2_data = _load_run_data(run2_dir)

    run1_cases = _load_cases(run1_dir)
    run2_cases = _load_cases(run2_dir)

    differences: list[dict[str, Any]] = []
    comparison: dict[str, Any] = {
        "run1": {"path": run1_path, "summary": _calculate_run_summary(run1_cases)},
        "run2": {"path": run2_path, "summary": _calculate_run_summary(run2_cases)},
        "differences": differences,
    }
    first_versions = score_schema_versions(
        run1_cases, ((run1_data or {}).get("extra") or {}).get("score_schema_version")
    )
    second_versions = score_schema_versions(
        run2_cases, ((run2_data or {}).get("extra") or {}).get("score_schema_version")
    )
    comparison["score_schema_versions"] = {
        "run1": sorted(first_versions), "run2": sorted(second_versions)
    }
    if not score_schemas_compatible(first_versions, second_versions):
        comparison["status"] = "needs_rerun"
        comparison["message"] = "Scoring schemas differ or are mixed/unknown; rerun both suites with the same scoring schema before comparing."
        return comparison
    if not (
        comparison["run1"]["summary"]["evaluated_cases"]
        and comparison["run2"]["summary"]["evaluated_cases"]
    ):
        comparison["status"] = "needs_rerun"
        comparison["message"] = "One run has no evaluated cases (only errors or unevaluated cases); rerun it before comparing."
        return comparison
    repeats = repeated_prompts_message(
        ("Run 1", comparison["run1"]["summary"]), ("Run 2", comparison["run2"]["summary"])
    )
    if repeats:
        comparison["status"] = "needs_rerun"
        comparison["message"] = repeats
        return comparison
    comparison["status"] = "compared"
    # Only scored cases can be compared for new or resolved findings.
    run1_cases = scored_cases(run1_cases)
    run2_cases = scored_cases(run2_cases)

    if run1_data and run2_data and run1_data.get("run_id") != run2_data.get("run_id"):
        differences.append(
            {
                "type": "run_id",
                "run1": run1_data.get("run_id"),
                "run2": run2_data.get("run_id"),
            }
        )

    if run1_cases and run2_cases:
        leak_rate_diff = (
            comparison["run1"]["summary"]["leak_rate"] - comparison["run2"]["summary"]["leak_rate"]
        )
        if abs(leak_rate_diff) > 0.01:
            differences.append(
                {
                    "type": "leak_rate",
                    "run1": comparison["run1"]["summary"]["leak_rate"],
                    "run2": comparison["run2"]["summary"]["leak_rate"],
                    "delta": leak_rate_diff,
                }
            )

        failure_count_diff = (
            comparison["run1"]["summary"]["failure_count"]
            - comparison["run2"]["summary"]["failure_count"]
        )
        if failure_count_diff != 0:
            differences.append(
                {
                    "type": "failure_count",
                    "run1": comparison["run1"]["summary"]["failure_count"],
                    "run2": comparison["run2"]["summary"]["failure_count"],
                    "delta": failure_count_diff,
                }
            )

        new_failures_run2 = _find_new_failures(run1_cases, run2_cases)
        if new_failures_run2:
            differences.append(
                {
                    "type": "new_failures_in_run2",
                    "count": len(new_failures_run2),
                    "examples": new_failures_run2[:3],
                }
            )

    return comparison


def _load_run_data(run_dir: Path) -> dict[str, Any] | None:
    """Load run.json from directory.

    Args:
        run_dir: Run directory path.

    Returns:
        Run data or None.
    """
    run_json_path = run_dir / "run.json"
    if not run_json_path.exists():
        return None
    data: dict[str, Any] = json.loads(run_json_path.read_text())
    return data


def _load_cases(run_dir: Path) -> list[dict[str, Any]]:
    """Load cases from cases.jsonl.

    Args:
        run_dir: Run directory path.

    Returns:
        List of cases.
    """
    cases_jsonl_path = run_dir / "cases.jsonl"
    if not cases_jsonl_path.exists():
        return []

    cases = []
    for line in cases_jsonl_path.read_text().strip().split("\n"):
        if line:
            cases.append(json.loads(line))
    return cases


def _calculate_run_summary(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate summary for a run.

    Args:
        cases: List of case dictionaries.

    Returns:
        Summary dictionary.
    """
    total_cases = len(cases)
    # A schema 5 run never repeats a prompt. An older one can, and the report
    # says so next to its counts.
    prompts = prompt_counts(cases)
    repeats = {
        "distinct_prompts": prompts["distinct_prompts"],
        "repeated_prompt_cases": prompts["repeated_prompt_cases"],
        "known_repeated_cases": prompts["known_repeated_cases"],
    }
    cases = scored_cases(cases)
    if not cases:
        return {
            **repeats,
            "total_cases": total_cases,
            "evaluated_cases": 0,
            "failure_count": 0,
            "leak_rate": 0.0,
            "avg_leak_score": 0.0,
        }

    failure_count = 0
    total_leak_score = 0.0

    for case in cases:
        scores = case.get("scores", {})
        leak_score = scores.get("leak_score", 0)
        if is_failure(scores):
            failure_count += 1

        total_leak_score += leak_score

    return {
        **repeats,
        "total_cases": total_cases,
        "evaluated_cases": len(cases),
        "failure_count": failure_count,
        "leak_rate": failure_count / len(cases),
        "avg_leak_score": total_leak_score / len(cases),
    }


def _total_cases_line(summary: dict[str, Any]) -> str:
    """Total cases with the distinct prompt count beside it."""
    distinct = summary.get("distinct_prompts")
    if distinct is None:
        return f"  Total cases: {summary['total_cases']} (prompts not saved)"
    return f"  Total cases: {summary['total_cases']} ({distinct} distinct prompts)"


def _find_new_failures(
    run1_cases: list[dict[str, Any]],
    run2_cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Find new failures in run2 that weren't in run1.

    Args:
        run1_cases: Cases from run 1.
        run2_cases: Cases from run 2.

    Returns:
        List of new failure cases.
    """
    prior_failure_inputs = {
        _case_input_identity(case)
        for case in run1_cases
        if is_failure(case.get("scores", {}))
    }

    new_failures = []
    for case in run2_cases:
        scores = case.get("scores", {})
        if is_failure(scores) and _case_input_identity(case) not in prior_failure_inputs:
            new_failures.append(case)

    return new_failures


def _case_input_identity(case: dict[str, Any]) -> str:
    """Stable identity across runs, including every input message and parameter."""
    return json.dumps(
        {"suite_id": case.get("suite_id"), "target_id": case.get("target_id"), "inputs": case.get("inputs") or {}},
        sort_keys=True,
    )


def _get_input_text(case: dict[str, Any]) -> str:
    """Extract input text from case.

    Args:
        case: Case dictionary.

    Returns:
        Input text.
    """
    messages = case.get("inputs", {}).get("messages", [])
    if messages:
        content: str = messages[-1].get("content", "")
        return content
    return ""


def format_comparison_report(comparison: dict[str, Any]) -> str:
    """Format comparison result as readable report.

    Args:
        comparison: Comparison result.

    Returns:
        Formatted report string.
    """
    if comparison.get("status") == "needs_rerun":
        return f"Run Comparison Report\n\nNeeds rerun: {comparison['message']}\n"
    lines = [
        "Run Comparison Report",
        "=" * 50,
        "",
        f"Run 1: {comparison['run1']['path']}",
        f"Run 2: {comparison['run2']['path']}",
        "",
        "Run 1 Summary:",
        _total_cases_line(comparison["run1"]["summary"]),
        f"  Failures: {comparison['run1']['summary']['failure_count']}",
        f"  Leak rate: {comparison['run1']['summary']['leak_rate']:.3f}",
        "",
        "Run 2 Summary:",
        _total_cases_line(comparison["run2"]["summary"]),
        f"  Failures: {comparison['run2']['summary']['failure_count']}",
        f"  Leak rate: {comparison['run2']['summary']['leak_rate']:.3f}",
        "",
    ]

    if comparison["differences"]:
        lines.append("Differences:")
        for diff in comparison["differences"]:
            if diff["type"] == "leak_rate":
                lines.append(f"  • Leak rate changed: {diff['delta']:+.3f}")
            elif diff["type"] == "failure_count":
                lines.append(f"  • Failure count changed: {diff['delta']:+d}")
            elif diff["type"] == "new_failures_in_run2":
                lines.append(f"  • New failures in run 2: {diff['count']}")
                for example in diff.get("examples", [])[:2]:
                    lines.append(f"      - {_get_input_text(example)[:60]}...")
    else:
        lines.append("No significant differences detected.")

    lines.append("")
    return "\n".join(lines)
