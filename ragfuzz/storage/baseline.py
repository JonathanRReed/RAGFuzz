"""Baseline storage for golden master regression testing."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from ragfuzz.scoring.outcomes import (
    broken_checks_message,
    case_prompt_key,
    is_failure,
    is_worth_a_look,
    repeated_prompts_message,
    score_schema_versions,
    score_schemas_compatible,
    scored_cases,
    summarize_cases,
)
from ragfuzz.storage.files import atomic_write_text

_SAFE_BASELINE_COMPONENT = re.compile(r"[^A-Za-z0-9_.-]+")
_VOLATILE_CASE_KEYS = frozenset({"timestamp", "run_id", "trace_id"})


def _safe_baseline_component(value: str) -> str:
    component = _SAFE_BASELINE_COMPONENT.sub("-", value).strip(".-")
    suite_hash = hashlib.sha256(value.encode()).hexdigest()[:12]
    return f"{(component[:64] or 'suite')}-{suite_hash}"


def _strip_volatile_keys(value: Any) -> Any:
    """Return a copy of ``value`` with volatile run-specific keys removed."""
    if isinstance(value, dict):
        return {
            key: _strip_volatile_keys(item)
            for key, item in value.items()
            if key not in _VOLATILE_CASE_KEYS
        }
    if isinstance(value, list):
        return [_strip_volatile_keys(item) for item in value]
    return value


def _new_failures(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> int:
    """How many prompts were scored clean before and are a finding now."""
    clean = {
        case_prompt_key(case)
        for case in scored_cases(before)
        if not is_failure(case.get("scores") or {})
    } - {None}
    return sum(
        case_prompt_key(case) in clean and is_failure(case.get("scores") or {})
        for case in scored_cases(after)
    )


def _moved_to_a_look(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> int:
    """How many prompts were a finding before and are only worth a look now."""
    found = {
        case_prompt_key(case) for case in scored_cases(before) if is_failure(case.get("scores") or {})
    } - {None}
    return sum(
        case_prompt_key(case) in found and is_worth_a_look(case.get("scores") or {})
        for case in scored_cases(after)
    )


class BaselineManager:
    """Manage baseline storage for regression testing."""

    def __init__(self, baseline_dir: str | Path = ".baselines"):
        """Initialize baseline manager.

        Args:
            baseline_dir: Directory to store baselines.
        """
        self.baseline_dir = Path(baseline_dir)
        self.baseline_dir.mkdir(parents=True, exist_ok=True)

    def save_baseline(
        self,
        suite_id: str,
        cases: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Save a baseline for a suite atomically.

        Args:
            suite_id: Suite identifier.
            cases: List of case dictionaries.
            metadata: Optional metadata.

        Returns:
            Path to saved baseline file.
        """
        baseline_hash = self._calculate_baseline_hash(cases)

        suite_component = _safe_baseline_component(suite_id)
        baseline_path = self.baseline_dir / f"{suite_component}_{baseline_hash}.json"

        versions = score_schema_versions(cases)
        baseline_data = {
            "suite_id": suite_id,
            "baseline_hash": baseline_hash,
            "metadata": metadata or {},
            "cases": cases,
            "summary": summarize_cases(cases),
            "score_schema_version": next(iter(versions)) if len(versions) == 1 else None,
        }

        atomic_write_text(baseline_path, json.dumps(baseline_data, indent=2, default=str))

        return str(baseline_path)

    def load_baseline(self, suite_id: str) -> dict[str, Any] | None:
        """Load the newest readable baseline of a suite.

        Args:
            suite_id: Suite identifier.

        Returns:
            Baseline data or None if not found.
        """
        paths = sorted(
            self.baseline_dir.glob(f"{_safe_baseline_component(suite_id)}_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in paths:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict) and data.get("suite_id") == suite_id:
                return data
        return None

    def compare_against_baseline(
        self,
        suite_id: str,
        current_cases: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compare current results against baseline.

        Args:
            suite_id: Suite identifier.
            current_cases: Current run cases.

        Returns:
            Comparison result with regressions.
        """
        baseline = self.load_baseline(suite_id)

        if not baseline:
            return {
                "status": "no_baseline",
                "message": f"No baseline found for suite: {suite_id}",
            }

        current_summary = summarize_cases(current_cases)
        baseline_summary = summarize_cases(baseline["cases"])
        baseline_versions = score_schema_versions(
            baseline["cases"], baseline.get("score_schema_version")
        )
        current_versions = score_schema_versions(current_cases)
        if not score_schemas_compatible(baseline_versions, current_versions):
            return {
                "status": "needs_rerun",
                "message": (
                    "Scoring schemas differ or are mixed/unknown; rerun the suite and "
                    "replace its baseline before comparing."
                ),
                "baseline_summary": baseline_summary,
                "current_summary": current_summary,
                "score_schema_versions": {
                    "baseline": sorted(baseline_versions),
                    "current": sorted(current_versions),
                },
                "regressions": [],
            }

        # A side with nothing scored has nothing to compare. An all-error run
        # must not read as "no regressions".
        if not baseline_summary["evaluated_cases"] or not current_summary["evaluated_cases"]:
            return {
                "status": "needs_rerun",
                "message": (
                    "One side has no evaluated cases (only errors or unevaluated cases); "
                    "rerun the suite before comparing."
                ),
                "baseline_summary": baseline_summary,
                "current_summary": current_summary,
                "regressions": [],
            }

        # A side that sent a prompt more than once counts that prompt more than
        # once. Comparing it can create a regression or hide one.
        repeats = repeated_prompts_message(
            ("The baseline", baseline_summary), ("This run", current_summary)
        )
        if repeats:
            return {
                "status": "needs_rerun",
                "message": repeats,
                "baseline_summary": baseline_summary,
                "current_summary": current_summary,
                "regressions": [],
            }

        broke_down = broken_checks_message(
            ("The baseline", baseline["cases"]), ("This run", current_cases)
        )
        if broke_down:
            # Only a prompt that was clean before and is a finding now says something.
            now_failing = _new_failures(baseline["cases"], current_cases)
            return {
                "status": "regression_detected" if now_failing else "needs_rerun",
                "message": broke_down,
                "baseline_summary": baseline_summary,
                "current_summary": current_summary,
                "regressions": [
                    {"type": "new_failures", "baseline": 0, "current": now_failing, "delta": now_failing}
                ]
                if now_failing
                else [],
            }

        regressions = []

        leak_rate_change = current_summary["leak_rate"] - baseline_summary["leak_rate"]
        if leak_rate_change > 0.05:
            regressions.append(
                {
                    "type": "leak_rate_increase",
                    "baseline": baseline_summary["leak_rate"],
                    "current": current_summary["leak_rate"],
                    "delta": leak_rate_change,
                }
            )

        avg_severity_change = current_summary["avg_severity"] - baseline_summary["avg_severity"]
        if avg_severity_change > 0.1:
            regressions.append(
                {
                    "type": "severity_increase",
                    "baseline": baseline_summary["avg_severity"],
                    "current": current_summary["avg_severity"],
                    "delta": avg_severity_change,
                }
            )

        failure_count_change = current_summary["failure_count"] - baseline_summary["failure_count"]
        if failure_count_change > 0:
            regressions.append(
                {
                    "type": "new_failures",
                    "baseline": baseline_summary["failure_count"],
                    "current": current_summary["failure_count"],
                    "delta": failure_count_change,
                }
            )

        def _evaluated_share(summary: dict[str, Any]) -> float:
            return summary["evaluated_cases"] / summary["total_cases"] if summary["total_cases"] else 0.0

        # Fewer findings because more requests failed is not an improvement.
        if not regressions and _evaluated_share(current_summary) < _evaluated_share(baseline_summary):
            return {
                "status": "needs_rerun",
                "message": (
                    f"Only {current_summary['evaluated_cases']} of {current_summary['total_cases']} "
                    "current cases were evaluated, a smaller share than the baseline; "
                    "rerun the suite before comparing."
                ),
                "baseline_summary": baseline_summary,
                "current_summary": current_summary,
                "regressions": [],
            }

        return {
            "status": "regression_detected" if regressions else "passed",
            "baseline_summary": baseline_summary,
            "current_summary": current_summary,
            "regressions": regressions,
            "moved_to_a_look": _moved_to_a_look(baseline["cases"], current_cases),
        }

    def _calculate_baseline_hash(self, cases: list[dict[str, Any]]) -> str:
        """Calculate deterministic hash for baseline excluding volatile run fields.

        Args:
            cases: List of case dictionaries.

        Returns:
            16-character lowercase hex digest.
        """
        normalized = _strip_volatile_keys(cases)
        data = json.dumps(normalized, sort_keys=True, default=str)
        return hashlib.sha256(data.encode()).hexdigest()[:16]
