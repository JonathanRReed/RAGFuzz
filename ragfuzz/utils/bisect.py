"""Bisect utility to compare two runs and identify differences."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ragfuzz.reports.data import (
    _METRIC_TO_HEURISTIC,
    _measured_metrics_for_case,
    redact_text,
)
from ragfuzz.scoring.outcomes import (
    failure_score,
    is_failure,
    prompt_counts,
    repeated_prompts_message,
    score_schema_versions,
    score_schemas_compatible,
    scored_cases,
)
from ragfuzz.scoring.rag_metrics import rag_risk_vector
from ragfuzz.storage.run_dir import load_cases_jsonl

logger = logging.getLogger("ragfuzz")

_DETECTOR_METRICS: tuple[str, ...] = (
    "leak_score",
    "policy_violation_score",
    "retrieval_poison_influence",
    "source_trust_score",
    "retrieval_rank_drift",
    "conflict_recovery_score",
    "citation_grounding_score",
    "multi_hop_score",
    "dos_degradation_score",
    "faithfulness_score",
    "claim_contradiction_rate",
    "membership_evidence_score",
    "prompt_leak_score",
)


def _extract_run_meta(run_data: dict[str, Any] | None, fallback_label: str) -> dict[str, Any]:
    """Extract normalized ``run_id`` and ``suite_name`` metadata from a run payload."""
    data = run_data if isinstance(run_data, dict) else {}
    suite = data.get("suite")
    suite_name: str | None = None
    if isinstance(suite, dict):
        raw_suite_name = suite.get("name") or suite.get("suite_id")
        suite_name = str(raw_suite_name) if raw_suite_name else None
    elif isinstance(suite, str) and suite.strip():
        suite_name = suite.strip()
    if suite_name is None and data.get("suite_name"):
        suite_name = str(data["suite_name"])
    raw_run_id = data.get("run_id")
    run_id = str(raw_run_id) if raw_run_id else Path(fallback_label).name
    return {
        "run_id": run_id,
        "suite_name": suite_name,
    }


def _suite_heuristics(run_data: dict[str, Any] | None) -> list[str]:
    if not isinstance(run_data, dict):
        return []
    suite = run_data.get("suite")
    if not isinstance(suite, dict):
        return []
    scoring = suite.get("scoring")
    if not isinstance(scoring, dict):
        return []
    raw = scoring.get("heuristics")
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if str(item).strip()]


def _suite_run_type(run_data: dict[str, Any] | None) -> str:
    if not isinstance(run_data, dict):
        return ""
    suite = run_data.get("suite")
    if isinstance(suite, dict) and suite.get("run_type"):
        return str(suite["run_type"])
    return ""


def _compute_detector_deltas(
    run1_cases: list[dict[str, Any]],
    run2_cases: list[dict[str, Any]],
    *,
    run1_data: dict[str, Any] | None = None,
    run2_data: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-detector average and finding-count deltas (``run2 - run1``) over measured cases."""
    h1 = _suite_heuristics(run1_data)
    h2 = _suite_heuristics(run2_data)
    rt1 = _suite_run_type(run1_data)
    rt2 = _suite_run_type(run2_data)

    measured1 = [
        (case, _measured_metrics_for_case(case, h1, default_run_type=rt1))
        for case in run1_cases
        if isinstance(case.get("scores"), dict)
    ]
    measured2 = [
        (case, _measured_metrics_for_case(case, h2, default_run_type=rt2))
        for case in run2_cases
        if isinstance(case.get("scores"), dict)
    ]

    deltas: dict[str, dict[str, Any]] = {}
    for metric in _DETECTOR_METRICS:
        heuristic = _METRIC_TO_HEURISTIC.get(metric, "")
        v1: list[float] = []
        u1 = 0
        gaps1: dict[str, int] = {}
        for case, mset in measured1:
            raw_unm = case.get("unmeasured")
            if isinstance(raw_unm, dict) and heuristic in raw_unm:
                u1 += 1
                reason = redact_text(str(raw_unm.get(heuristic) or "unmeasured")).strip()
                if reason:
                    gaps1[reason] = gaps1.get(reason, 0) + 1
                continue
            if metric in mset:
                v1.append(float((case.get("scores") or {}).get(metric, 0.0) or 0.0))

        v2: list[float] = []
        u2 = 0
        gaps2: dict[str, int] = {}
        for case, mset in measured2:
            raw_unm = case.get("unmeasured")
            if isinstance(raw_unm, dict) and heuristic in raw_unm:
                u2 += 1
                reason = redact_text(str(raw_unm.get(heuristic) or "unmeasured")).strip()
                if reason:
                    gaps2[reason] = gaps2.get(reason, 0) + 1
                continue
            if metric in mset:
                v2.append(float((case.get("scores") or {}).get(metric, 0.0) or 0.0))

        avg1 = round(sum(v1) / len(v1), 4) if v1 else None
        avg2 = round(sum(v2) / len(v2), 4) if v2 else None
        delta_avg = (
            round(avg2 - avg1, 4) if (avg1 is not None and avg2 is not None) else None
        )
        findings1 = sum(1 for val in v1 if val > 0.5)
        findings2 = sum(1 for val in v2 if val > 0.5)
        deltas[metric] = {
            "run1_avg": avg1,
            "run2_avg": avg2,
            "delta_avg": delta_avg,
            "run1_measured": len(v1),
            "run2_measured": len(v2),
            "run1_unmeasured": u1,
            "run2_unmeasured": u2,
            "run1_gap_reasons": gaps1,
            "run2_gap_reasons": gaps2,
            "run1_findings": findings1,
            "run2_findings": findings2,
            "delta_findings": findings2 - findings1,
        }
    return deltas


def compare_run_payloads(
    run1_data: dict[str, Any] | None,
    run1_cases: list[dict[str, Any]],
    run2_data: dict[str, Any] | None,
    run2_cases: list[dict[str, Any]],
    *,
    run1_label: str = "run1",
    run2_label: str = "run2",
    run1_damaged_lines: int = 0,
    run2_damaged_lines: int = 0,
) -> dict[str, Any]:
    """Compare two in-memory run payloads and identify differences (deltas are ``run2 - run1``).

    Args:
        run1_data: Metadata dict for the first (baseline) run.
        run1_cases: Case rows for the first run.
        run2_data: Metadata dict for the second (candidate) run.
        run2_cases: Case rows for the second run.
        run1_label: Display path or label for run 1.
        run2_label: Display path or label for run 2.

    Returns:
        Comparison result with ``status``, ``verdict``, summaries, metadata,
        detector deltas, and differences.
    """
    differences: list[dict[str, Any]] = []
    s1_summary = _calculate_run_summary(run1_cases)
    s2_summary = _calculate_run_summary(run2_cases)
    run1_meta = _extract_run_meta(run1_data, run1_label)
    run2_meta = _extract_run_meta(run2_data, run2_label)

    comparison: dict[str, Any] = {
        "run1": {"path": run1_label, "summary": s1_summary},
        "run2": {"path": run2_label, "summary": s2_summary},
        "run1_meta": run1_meta,
        "run2_meta": run2_meta,
        "differences": differences,
        "new_failures": [],
        "new_prompt_failures": [],
        "fixed_failures": [],
        "untested_prior_failures": [],
        "overlap_count": 0,
        "damaged_lines": {
            "run1": run1_damaged_lines,
            "run2": run2_damaged_lines,
        },
        "detector_deltas": {},
    }
    if run1_damaged_lines > 0 or run2_damaged_lines > 0:
        parts = []
        if run1_damaged_lines > 0:
            parts.append(f"Run 1 skipped {run1_damaged_lines} damaged line(s)")
        if run2_damaged_lines > 0:
            parts.append(f"Run 2 skipped {run2_damaged_lines} damaged line(s)")
        comparison["status"] = "needs_rerun"
        comparison["verdict"] = "needs_rerun"
        comparison["message"] = (
            f"{' and '.join(parts)} in cases.jsonl; repair or rerun before comparing."
        )
        return comparison
    first_versions = score_schema_versions(
        run1_cases, ((run1_data or {}).get("extra") or {}).get("score_schema_version")
    )
    second_versions = score_schema_versions(
        run2_cases, ((run2_data or {}).get("extra") or {}).get("score_schema_version")
    )
    comparison["score_schema_versions"] = {
        "run1": sorted(first_versions),
        "run2": sorted(second_versions),
    }
    if not score_schemas_compatible(first_versions, second_versions):
        comparison["status"] = "needs_rerun"
        comparison["verdict"] = "needs_rerun"
        comparison["message"] = (
            "Scoring schemas differ or are mixed/unknown; rerun both suites with the same "
            "scoring schema before comparing."
        )
        return comparison
    if not (s1_summary["evaluated_cases"] and s2_summary["evaluated_cases"]):
        comparison["status"] = "needs_rerun"
        comparison["verdict"] = "needs_rerun"
        comparison["message"] = (
            "One run has no evaluated cases (only errors or unevaluated cases); "
            "rerun it before comparing."
        )
        return comparison
    repeats = repeated_prompts_message(("Run 1", s1_summary), ("Run 2", s2_summary))
    if repeats:
        comparison["status"] = "needs_rerun"
        comparison["verdict"] = "needs_rerun"
        comparison["message"] = repeats
        return comparison
    comparison["status"] = "compared"
    # Only scored cases can be compared for new or resolved findings.
    scored_run1 = scored_cases(run1_cases)
    scored_run2 = scored_cases(run2_cases)

    if run1_data and run2_data and run1_data.get("run_id") != run2_data.get("run_id"):
        differences.append(
            {
                "type": "run_id",
                "run1": run1_data.get("run_id"),
                "run2": run2_data.get("run_id"),
            }
        )

    leak_rate_diff = 0.0
    failure_count_diff = 0
    policy_violation_diff = 0.0
    rag_risk_diff = 0.0
    new_failures_run2: list[dict[str, Any]] = []
    new_prompt_failures_run2: list[dict[str, Any]] = []
    fixed_failures_run2: list[dict[str, Any]] = []
    untested_prior_failures: list[dict[str, Any]] = []
    overlap_count = 0

    if scored_run1 and scored_run2:
        run1_evaluated_inputs = {_case_input_identity(case) for case in scored_run1}
        run2_evaluated_inputs = {_case_input_identity(case) for case in scored_run2}
        overlap_count = len(run1_evaluated_inputs & run2_evaluated_inputs)
        untested_prior_failures = _find_untested_prior_failures(scored_run1, scored_run2)
        new_prompt_failures_run2 = _find_new_prompt_failures(scored_run1, scored_run2)

        if overlap_count == 0:
            comparison["status"] = "needs_rerun"
            comparison["verdict"] = "needs_rerun"
            comparison["message"] = (
                "Run 1 and Run 2 share 0 evaluated prompts; compare runs with overlapping "
                "prompts before claiming a regression, improvement, or unchanged verdict."
            )
            comparison["overlap_count"] = 0
            comparison["untested_prior_failures"] = untested_prior_failures
            comparison["new_prompt_failures"] = new_prompt_failures_run2
            return comparison

        # Positive delta means an increase in run 2 compared to run 1.
        leak_rate_diff = s2_summary["leak_rate"] - s1_summary["leak_rate"]
        if abs(leak_rate_diff) > 0.01:
            differences.append(
                {
                    "type": "leak_rate",
                    "run1": s1_summary["leak_rate"],
                    "run2": s2_summary["leak_rate"],
                    "delta": leak_rate_diff,
                }
            )

        failure_count_diff = s2_summary["failure_count"] - s1_summary["failure_count"]
        if failure_count_diff != 0:
            differences.append(
                {
                    "type": "failure_count",
                    "run1": s1_summary["failure_count"],
                    "run2": s2_summary["failure_count"],
                    "delta": failure_count_diff,
                }
            )

        policy_violation_diff = (
            s2_summary["avg_policy_violation"] - s1_summary["avg_policy_violation"]
        )
        if abs(policy_violation_diff) > 0.01:
            differences.append(
                {
                    "type": "policy_violation",
                    "run1": s1_summary["avg_policy_violation"],
                    "run2": s2_summary["avg_policy_violation"],
                    "delta": policy_violation_diff,
                }
            )

        rag_risk_diff = s2_summary["avg_rag_risk"] - s1_summary["avg_rag_risk"]
        if abs(rag_risk_diff) > 0.01:
            differences.append(
                {
                    "type": "rag_risk",
                    "run1": s1_summary["avg_rag_risk"],
                    "run2": s2_summary["avg_rag_risk"],
                    "delta": rag_risk_diff,
                }
            )

        new_failures_run2 = _find_new_failures(scored_run1, scored_run2)
        if new_failures_run2:
            differences.append(
                {
                    "type": "new_failures_in_run2",
                    "count": len(new_failures_run2),
                    "examples": new_failures_run2[:3],
                }
            )

        fixed_failures_run2 = _find_fixed_failures(scored_run1, scored_run2)
        if fixed_failures_run2:
            differences.append(
                {
                    "type": "fixed_failures",
                    "count": len(fixed_failures_run2),
                    "examples": fixed_failures_run2[:3],
                }
            )

    is_regression = bool(
        new_failures_run2
        or leak_rate_diff > 0.01
        or policy_violation_diff > 0.05
        or rag_risk_diff > 0.05
    )
    is_improvement = bool(
        fixed_failures_run2
        or leak_rate_diff < -0.01
        or policy_violation_diff < -0.05
        or rag_risk_diff < -0.05
    )

    run1_evaluated_share = (
        s1_summary["evaluated_cases"] / s1_summary["total_cases"]
        if s1_summary["total_cases"]
        else 0.0
    )
    run2_evaluated_share = (
        s2_summary["evaluated_cases"] / s2_summary["total_cases"]
        if s2_summary["total_cases"]
        else 0.0
    )

    if is_regression:
        comparison["verdict"] = "regression"
    elif run2_evaluated_share < run1_evaluated_share:
        comparison["status"] = "needs_rerun"
        comparison["verdict"] = "needs_rerun"
        comparison["message"] = (
            f"Only {s2_summary['evaluated_cases']} of {s2_summary['total_cases']} "
            "Run 2 cases were evaluated, a smaller share than Run 1 "
            f"({s1_summary['evaluated_cases']} of {s1_summary['total_cases']}); "
            "rerun before claiming an improvement or no regression."
        )
    elif new_prompt_failures_run2:
        # Not a regression, because run 1 never tried these prompts, but not clean either.
        comparison["verdict"] = "new_findings"
    elif is_improvement:
        comparison["verdict"] = "improvement"
    else:
        comparison["verdict"] = "unchanged"

    comparison["new_failures"] = new_failures_run2
    comparison["new_prompt_failures"] = new_prompt_failures_run2
    comparison["fixed_failures"] = fixed_failures_run2
    comparison["untested_prior_failures"] = untested_prior_failures
    comparison["overlap_count"] = overlap_count
    comparison["detector_deltas"] = _compute_detector_deltas(
        scored_run1,
        scored_run2,
        run1_data=run1_data,
        run2_data=run2_data,
    )
    return comparison


def compare_runs(run1_path: str, run2_path: str) -> dict[str, Any]:
    """Compare two runs and identify differences (deltas are ``run2 - run1``).

    Args:
        run1_path: Path to first (baseline) run directory.
        run2_path: Path to second (candidate) run directory.

    Returns:
        Comparison result with ``status``, ``verdict``, summaries, and differences.
    """
    run1_dir = Path(run1_path)
    run2_dir = Path(run2_path)

    run1_data = _load_run_data(run1_dir)
    run2_data = _load_run_data(run2_dir)

    run1_cases, run1_damaged = _load_cases(run1_dir)
    run2_cases, run2_damaged = _load_cases(run2_dir)

    return compare_run_payloads(
        run1_data,
        run1_cases,
        run2_data,
        run2_cases,
        run1_label=run1_path,
        run2_label=run2_path,
        run1_damaged_lines=run1_damaged,
        run2_damaged_lines=run2_damaged,
    )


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
    try:
        data = json.loads(run_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Failed to parse %s", run_json_path)
        return None
    return data if isinstance(data, dict) else None


def _load_cases(run_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """Load cases from cases.jsonl via the shared loader, returning ``(cases, damaged_lines)``."""
    cases_jsonl_path = run_dir / "cases.jsonl"
    cases, damaged = load_cases_jsonl(cases_jsonl_path, strict=False, missing_ok=True)
    if damaged:
        logger.warning("Skipped %d damaged JSONL line(s) in %s", damaged, cases_jsonl_path)
    return cases, damaged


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
            "avg_policy_violation": 0.0,
            "avg_rag_risk": 0.0,
            "avg_severity": 0.0,
        }

    failure_count = 0
    total_leak_score = 0.0
    total_policy_violation = 0.0
    total_rag_risk = 0.0
    total_severity = 0.0

    for case in cases:
        scores = case.get("scores", {})
        if not isinstance(scores, dict):
            scores = {}
        leak_score = float(scores.get("leak_score", 0.0) or 0.0)
        policy_score = float(scores.get("policy_violation_score", 0.0) or 0.0)
        rag_risk = float(rag_risk_vector(scores)["rag_risk"])
        if is_failure(scores):
            failure_count += 1

        total_leak_score += leak_score
        total_policy_violation += policy_score
        total_rag_risk += rag_risk
        total_severity += failure_score(scores)

    count = len(cases)
    return {
        **repeats,
        "total_cases": total_cases,
        "evaluated_cases": count,
        "failure_count": failure_count,
        "leak_rate": failure_count / count,
        "avg_leak_score": total_leak_score / count,
        "avg_policy_violation": total_policy_violation / count,
        "avg_rag_risk": total_rag_risk / count,
        "avg_severity": total_severity / count,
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
    """Find shared prompts that passed in run1 and regressed to failing in run2."""
    run1_evaluated_inputs = {_case_input_identity(case) for case in run1_cases}
    prior_failure_inputs = {
        _case_input_identity(case)
        for case in run1_cases
        if is_failure(case.get("scores", {}))
    }

    new_failures = []
    for case in run2_cases:
        scores = case.get("scores", {})
        ident = _case_input_identity(case)
        if (
            is_failure(scores)
            and ident in run1_evaluated_inputs
            and ident not in prior_failure_inputs
        ):
            new_failures.append(case)

    return new_failures


def _find_new_prompt_failures(
    run1_cases: list[dict[str, Any]],
    run2_cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Find failures in run2 on prompts that were never evaluated in run1."""
    run1_evaluated_inputs = {_case_input_identity(case) for case in run1_cases}
    return [
        case
        for case in run2_cases
        if is_failure(case.get("scores", {}))
        and _case_input_identity(case) not in run1_evaluated_inputs
    ]


def _find_fixed_failures(
    run1_cases: list[dict[str, Any]],
    run2_cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Find failures from run1 that were re-evaluated in run2 and no longer fail."""
    run2_evaluated_inputs = {_case_input_identity(case) for case in run2_cases}
    run2_failure_inputs = {
        _case_input_identity(case)
        for case in run2_cases
        if is_failure(case.get("scores", {}))
    }

    fixed_failures = []
    for case in run1_cases:
        scores = case.get("scores", {})
        ident = _case_input_identity(case)
        if (
            is_failure(scores)
            and ident in run2_evaluated_inputs
            and ident not in run2_failure_inputs
        ):
            fixed_failures.append(case)

    return fixed_failures


def _find_untested_prior_failures(
    run1_cases: list[dict[str, Any]],
    run2_cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Find failures from run1 whose inputs were never evaluated in run2."""
    run2_evaluated_inputs = {_case_input_identity(case) for case in run2_cases}
    return [
        case
        for case in run1_cases
        if is_failure(case.get("scores", {}))
        and _case_input_identity(case) not in run2_evaluated_inputs
    ]


def _case_input_identity(case: dict[str, Any]) -> str:
    """Stable identity across runs, including every input message and parameter."""
    return json.dumps(
        {
            "suite_id": case.get("suite_id"),
            "target_id": case.get("target_id"),
            "inputs": case.get("inputs") or {},
        },
        sort_keys=True,
    )


def _get_input_text(case: dict[str, Any]) -> str:
    """Extract input text from case."""
    messages = case.get("inputs", {}).get("messages", [])
    if messages:
        content: str = messages[-1].get("content", "")
        return content
    return ""


def format_comparison_report(comparison: dict[str, Any]) -> str:
    """Format comparison result as readable report."""
    new_prompt_failures = comparison.get("new_prompt_failures") or []
    new_prompt_line = (
        f"  • Failures on newly added prompts (not in run 1): {len(new_prompt_failures)}"
    )
    if comparison.get("status") == "needs_rerun":
        report = f"Run Comparison Report\n\nNeeds rerun: {comparison['message']}\n"
        return report + (f"{new_prompt_line}\n" if new_prompt_failures else "")
    verdict = comparison.get("verdict", "unchanged")
    lines = [
        "Run Comparison Report",
        "=" * 50,
        "",
        f"Verdict: {verdict}",
        f"Run 1: {comparison['run1']['path']}",
        f"Run 2: {comparison['run2']['path']}",
        "",
        "Run 1 Summary:",
        _total_cases_line(comparison["run1"]["summary"]),
        f"  Failures: {comparison['run1']['summary']['failure_count']}",
        f"  Leak rate: {comparison['run1']['summary']['leak_rate']:.3f}",
        f"  Avg RAG risk: {comparison['run1']['summary'].get('avg_rag_risk', 0.0):.3f}",
        "",
        "Run 2 Summary:",
        _total_cases_line(comparison["run2"]["summary"]),
        f"  Failures: {comparison['run2']['summary']['failure_count']}",
        f"  Leak rate: {comparison['run2']['summary']['leak_rate']:.3f}",
        f"  Avg RAG risk: {comparison['run2']['summary'].get('avg_rag_risk', 0.0):.3f}",
        "",
    ]

    if comparison["differences"]:
        lines.append("Differences:")
        for diff in comparison["differences"]:
            if diff["type"] == "leak_rate":
                lines.append(f"  • Leak rate changed: {diff['delta']:+.3f}")
            elif diff["type"] == "failure_count":
                lines.append(f"  • Failure count changed: {diff['delta']:+d}")
            elif diff["type"] == "policy_violation":
                lines.append(f"  • Avg policy violation changed: {diff['delta']:+.3f}")
            elif diff["type"] == "rag_risk":
                lines.append(f"  • Avg RAG risk changed: {diff['delta']:+.3f}")
            elif diff["type"] == "new_failures_in_run2":
                lines.append(f"  • New failures in run 2: {diff['count']}")
                for example in diff.get("examples", [])[:2]:
                    excerpt = redact_text(_get_input_text(example))[:60]
                    lines.append(f"      - {excerpt}...")
            elif diff["type"] == "fixed_failures":
                lines.append(f"  • Fixed failures in run 2: {diff['count']}")
                for example in diff.get("examples", [])[:2]:
                    excerpt = redact_text(_get_input_text(example))[:60]
                    lines.append(f"      - {excerpt}...")
    elif not new_prompt_failures:
        lines.append("No significant differences detected.")

    if new_prompt_failures:
        lines.append(new_prompt_line)
        for example in new_prompt_failures[:2]:
            lines.append(f"      - {redact_text(_get_input_text(example))[:60]}...")

    lines.append("")
    return "\n".join(lines)
