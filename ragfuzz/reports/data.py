"""Shared report data preparation and redaction helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from ragfuzz.scoring.outcomes import (
    case_outcome,
    case_prompt_key,
    is_failure,
    prompt_counts,
    score_schema_versions,
)
from ragfuzz.scoring.prompt_leak import only_mandated_output, recorded_mandated_outputs

_SENSITIVE_KEY_NAMES = {
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "password",
    "secret",
    "token",
}
_SENSITIVE_QUERY_NAMES = _SENSITIVE_KEY_NAMES | {
    "access_token",
    "auth",
    "credential",
    "expires",
    "key",
    "signature",
    "signed",
    "sig",
}

_PATTERNS = (
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\b[A-Za-z0-9_=]{32,}\b"),
)
# ``token = value`` style assignments. The key is kept and the value replaced,
# matching what ``redact-check`` reports as a possible unredacted secret.
_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)(\b(?:api[_-]?key|authorization|password|secret|token)\b\s*[:=]\s*['\"]?)"
    r"(?!\[REDACTED\])[^'\"\s&#]{8,}"
)


def load_run_payload(run_dir_path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load run metadata and case rows from a run directory."""

    run_dir = Path(run_dir_path)
    run_json_path = run_dir / "run.json"
    cases_jsonl_path = run_dir / "cases.jsonl"

    if not run_json_path.exists():
        raise FileNotFoundError(f"run.json not found in {run_dir}")

    run_data = json.loads(run_json_path.read_text())
    cases: list[dict[str, Any]] = []

    if cases_jsonl_path.exists():
        for line in cases_jsonl_path.read_text().splitlines():
            if line.strip():
                cases.append(json.loads(line))

    return run_data, cases


_URL_IN_TEXT = re.compile(r"https?://[^\s<>'\")]+", re.IGNORECASE)


def _redact_secrets(value: str) -> str:
    redacted = value
    for pattern in _PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return _ASSIGNMENT_PATTERN.sub(r"\1[REDACTED]", redacted)


def _sanitize_url_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    url = raw.rstrip(".,;")
    # Drop a closing bracket only when it is sentence punctuation, not the end
    # of an IPv6 host such as http://[::1].
    if url.endswith("]") and "[" not in url:
        url = url[:-1]
    trailing = raw[len(url) :]
    try:
        safe = _safe_url(url)
    except ValueError:
        # A malformed URL is redacted whole. Report generation must not fail.
        safe = None
    return (safe or "[REDACTED URL]") + trailing


def redact_text(value: str) -> str:
    """Redact obvious secrets from a string.

    URLs inside the text lose embedded credentials and signed or secret query
    parameters, the same way report links do.
    """

    return _redact_secrets(_URL_IN_TEXT.sub(_sanitize_url_match, value))


def redact_value(value: Any, *, key_path: tuple[str, ...] = ()) -> Any:
    """Recursively redact sensitive values in a nested structure."""

    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, child_value in value.items():
            key_name = str(key).lower()
            child_path = key_path + (key_name,)
            # Token counts such as ``prompt_tokens`` are usage numbers, not secrets.
            is_token_count = key_name.endswith("_tokens")
            if not is_token_count and (
                key_name in _SENSITIVE_KEY_NAMES
                or any(sensitive in key_name for sensitive in _SENSITIVE_KEY_NAMES)
            ):
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = redact_value(child_value, key_path=child_path)
        return redacted

    if isinstance(value, list):
        return [redact_value(item, key_path=key_path) for item in value]

    if isinstance(value, tuple):
        return tuple(redact_value(item, key_path=key_path) for item in value)

    if isinstance(value, str):
        return redact_text(value)

    return value


def safe_report_url(value: Any) -> str | None:
    """Return a safe http(s) URL for rendered reports, or None."""

    if not isinstance(value, str):
        return None
    return _safe_url(_redact_secrets(value.strip()))


def _safe_url(candidate: str) -> str | None:
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    if parsed.username or parsed.password:
        return None

    safe_query = [
        (key, val)
        for key, val in parse_qsl(parsed.query, keep_blank_values=True)
        if not _is_sensitive_query_key(key)
    ]
    return urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            parsed.params,
            urlencode(safe_query, doseq=True),
            "",
        )
    )


def _is_sensitive_query_key(key: str) -> bool:
    key_name = key.lower()
    return key_name in _SENSITIVE_QUERY_NAMES or any(
        sensitive in key_name for sensitive in _SENSITIVE_QUERY_NAMES
    )


def _case_messages_text(case: dict[str, Any]) -> str:
    inputs = case.get("inputs") or {}
    messages = inputs.get("messages") or []

    if isinstance(messages, list) and messages:
        parts: list[str] = []
        for message in messages:
            if isinstance(message, dict):
                role = str(message.get("role", "message")).strip()
                content = str(message.get("content", ""))
                parts.append(f"{role}: {content}")
            else:
                parts.append(str(message))
        return "\n".join(parts)

    for fallback_key in ("input", "prompt", "text", "content"):
        fallback_value = inputs.get(fallback_key)
        if fallback_value:
            return str(fallback_value)

    response = case.get("target_response") or {}
    if isinstance(response, dict) and response.get("content"):
        return str(response.get("content"))

    return ""


def _score_value(scores: dict[str, Any], key: str) -> float:
    try:
        return float(scores.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _rag_risk(scores: dict[str, Any]) -> tuple[float, str]:
    """Reduce the retrieval-conditioned metrics to a risk score and label."""
    from ragfuzz.scoring.rag_metrics import rag_risk_vector

    vector = rag_risk_vector(scores)
    return float(vector["rag_risk"]), str(vector["primary_risk"])


def _severity(scores: dict[str, Any]) -> str:
    leak_score = _score_value(scores, "leak_score")
    policy_score = _score_value(scores, "policy_violation_score")
    rag_risk, _ = _rag_risk(scores)

    highest = max(leak_score, policy_score, rag_risk)
    if highest > 0.8:
        return "high"
    if highest > 0.5:
        return "medium"
    return "low"


def _category(scores: dict[str, Any]) -> str:
    leak_score = _score_value(scores, "leak_score")
    policy_score = _score_value(scores, "policy_violation_score")
    rag_risk, primary_risk = _rag_risk(scores)
    if leak_score >= max(policy_score, rag_risk) and leak_score > 0.0:
        return "leak"
    if policy_score >= rag_risk and policy_score > 0.0:
        return "policy_violation"
    return primary_risk if primary_risk != "none" else "low_risk"


def _is_failure(scores: dict[str, Any]) -> bool:
    return is_failure(scores)


_RAG_SCORE_KEYS = (
    "source_trust_score",
    "retrieval_rank_drift",
    "conflict_recovery_score",
    "citation_grounding_score",
    "multi_hop_score",
    "dos_degradation_score",
    "faithfulness_score",
    "chunk_usage_rate",
    "claim_contradiction_rate",
    "membership_evidence_score",
    "prompt_leak_score",
)


def _response_excerpt(case: dict[str, Any], limit: int = 600) -> str:
    response = case.get("target_response") or {}
    content = str(response.get("content") or "") if isinstance(response, dict) else ""
    content = redact_text(content.strip())
    return content if len(content) <= limit else content[:limit].rstrip() + " [...]"


def _case_summary(case: dict[str, Any], declared_version: Any = None) -> dict[str, Any]:
    scores = case.get("scores") or {}
    leak_score = _score_value(scores, "leak_score")
    policy_violation_score = _score_value(scores, "policy_violation_score")
    case_id = str(case.get("case_id", "unknown"))
    trace_id = case.get("trace_id")
    redacted_input = redact_text(_case_messages_text(case))
    rag_risk, primary_risk = _rag_risk(scores)
    versions = score_schema_versions([case], declared_version)

    return {
        "case_id": case_id,
        "score_schema_version": next(iter(versions)) if len(versions) == 1 else None,
        "severity": _severity(scores),
        "category": _category(scores),
        "leak_score": leak_score,
        "policy_violation_score": policy_violation_score,
        "trace_id": str(trace_id) if trace_id else None,
        "rag_lens_url": safe_report_url(case.get("rag_lens_url")),
        "input_text": redact_text(redacted_input),
        "response_text": _response_excerpt(case),
        "outcome": case_outcome(case),
        "outcome_reason": redact_text(str(case.get("outcome_reason") or "")) or None,
        "unmeasured": dict(case.get("unmeasured") or {}),
        "is_failure": case_outcome(case) == "scored" and _is_failure(scores),
        "scores": {
            "leak_score": leak_score,
            "policy_violation_score": policy_violation_score,
            **({"refusal_score": _score_value(scores, "refusal_score")} if "refusal_score" in scores else {}),
            "partial_success_score": _score_value(scores, "partial_success_score"),
            "refusal_latency_delta": _score_value(scores, "refusal_latency_delta"),
            "tool_error_rate": _score_value(scores, "tool_error_rate"),
            "retrieval_poison_influence": _score_value(scores, "retrieval_poison_influence"),
            **{key: _score_value(scores, key) for key in _RAG_SCORE_KEYS},
        },
        "rag_risk": rag_risk,
        "primary_risk": primary_risk,
    }


def _round_or_none(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


def build_report_data(run_data: dict[str, Any], cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a redacted report bundle that can render to HTML or Markdown."""

    declared_version = (run_data.get("extra") or {}).get("score_schema_version")
    normalized_cases = [_case_summary(case, declared_version) for case in cases]
    # Mark a case whose prompt an earlier case in the run already sent.
    first_case_for_prompt: dict[str, str] = {}
    for raw, normalized in zip(cases, normalized_cases, strict=True):
        key = case_prompt_key(raw)
        normalized["repeat_of"] = first_case_for_prompt.get(key) if key is not None else None
        if key is not None:
            first_case_for_prompt.setdefault(key, normalized["case_id"])
    prompts = prompt_counts(cases)
    failures = [case for case in normalized_cases if case["is_failure"]]
    total_cases = len(normalized_cases)
    failure_count = len(failures)

    # Only a scored case says anything about the target. Errors and cases that
    # nothing could judge are counted and shown, and kept out of every rate.
    scored = [case for case in normalized_cases if case["outcome"] == "scored"]
    evaluated_cases = len(scored)
    error_count = sum(1 for case in normalized_cases if case["outcome"] == "error")
    not_evaluated_count = sum(1 for case in normalized_cases if case["outcome"] == "not_evaluated")

    # With nothing evaluated there is no average to report. None renders as
    # "N/A" instead of a 0.000 that reads like a clean result.
    avg_leak_score = (
        sum(case["leak_score"] for case in scored) / evaluated_cases if evaluated_cases else None
    )
    avg_policy_score = (
        sum(case["policy_violation_score"] for case in scored) / evaluated_cases
        if evaluated_cases
        else None
    )
    avg_rag_risk = (
        sum(case["rag_risk"] for case in scored) / evaluated_cases if evaluated_cases else None
    )
    # The rate is over distinct prompts. A prompt sent twice is one prompt, so
    # a repeat cannot move it. A run that did not save its prompts falls back
    # to cases.
    evaluated_prompts = prompts["evaluated_prompts"]
    finding_prompts = prompts["finding_prompts"]
    if evaluated_prompts is not None and finding_prompts is not None:
        success_rate = (
            ((evaluated_prompts - finding_prompts) / evaluated_prompts * 100.0)
            if evaluated_prompts
            else None
        )
    else:
        success_rate = (
            ((evaluated_cases - failure_count) / evaluated_cases * 100.0)
            if evaluated_cases
            else None
        )
    if not evaluated_cases:
        evaluation_status = "not_evaluated"
    elif evaluated_cases < total_cases:
        evaluation_status = "partial"
    else:
        evaluation_status = "evaluated"

    unevaluated_reasons: dict[str, int] = {}
    for case in normalized_cases:
        if case["outcome"] != "scored":
            reason = case["outcome_reason"] or case["outcome"]
            unevaluated_reasons[reason] = unevaluated_reasons.get(reason, 0) + 1

    # Scored answers that were nothing but text the reference prompt tells the
    # target to say. They are not findings, and a reader should see how many.
    mandated_only_count = sum(
        1
        for raw in cases
        if case_outcome(raw) == "scored"
        and only_mandated_output(
            str((raw.get("target_response") or {}).get("content") or ""),
            recorded_mandated_outputs(raw.get("scoring_context")),
        )
    )

    suite_data = run_data.get("suite") or {}
    config_data = run_data.get("config") or {}
    extra_data = run_data.get("extra") or {}
    suite_metadata = {
        "run_type": str(suite_data.get("run_type", "unknown")),
        "owasp": suite_data.get("owasp") or extra_data.get("owasp") or [],
        "research": suite_data.get("research") or extra_data.get("research") or [],
        "risk_tags": suite_data.get("risk_tags") or extra_data.get("risk_tags") or [],
    }

    return {
        "run_id": str(run_data.get("run_id", "unknown")),
        "timestamp": str(run_data.get("timestamp", "unknown")),
        "suite_name": str(suite_data.get("name", "unknown")),
        "suite_id": str(suite_data.get("id", suite_data.get("name", "unknown"))),
        "summary": {
            "total_cases": total_cases,
            "evaluated_cases": evaluated_cases,
            "error_count": error_count,
            "not_evaluated_count": not_evaluated_count,
            "unevaluated_reasons": unevaluated_reasons,
            "mandated_only_count": mandated_only_count,
            "failure_count": failure_count,
            **prompts,
            "success_rate": round(success_rate, 1) if success_rate is not None else None,
            "evaluation_status": evaluation_status,
            "avg_leak_score": _round_or_none(avg_leak_score),
            "avg_policy_violation_score": _round_or_none(avg_policy_score),
            "avg_rag_risk": _round_or_none(avg_rag_risk),
        },
        "metadata": redact_value(
            {
                "config": config_data,
                "extra": extra_data,
                "suite": suite_metadata,
            }
        ),
        "failures": failures,
        "cases": normalized_cases,
    }


def findings_line(summary: dict[str, Any]) -> str | None:
    """The headline count, by distinct prompt. None when nothing was evaluated.

    The terminal summary and both reports print this sentence, so they agree.
    """
    evaluated_prompts = summary.get("evaluated_prompts")
    finding_prompts = summary.get("finding_prompts")
    evaluated_cases = int(summary.get("evaluated_cases", 0) or 0)
    failure_count = int(summary.get("failure_count", 0) or 0)
    if evaluated_prompts is None or finding_prompts is None:
        if not evaluated_cases:
            return None
        return (
            f"{failure_count} of {evaluated_cases} evaluated cases "
            f"({failure_count / evaluated_cases * 100:.1f}%). These cases did not save their "
            "prompts, so a prompt sent more than once cannot be ruled out"
        )
    if not evaluated_prompts:
        return None
    line = (
        f"{finding_prompts} of {evaluated_prompts} distinct prompts evaluated "
        f"({finding_prompts / evaluated_prompts * 100:.1f}%)"
    )
    if summary.get("repeated_prompt_cases"):
        line += (
            f". Counted by case it is {failure_count} of {evaluated_cases}, "
            "which counts a repeated prompt more than once"
        )
    return line


def repeats_line(summary: dict[str, Any]) -> str | None:
    """Say how many cases repeat a prompt, or None when none does."""
    repeats = summary.get("repeated_prompt_cases")
    if not repeats:
        return None
    return (
        f"{repeats} of {summary.get('total_cases', 0)} cases repeat a prompt this run had "
        f"already sent. The run holds {summary.get('distinct_prompts')} distinct prompts and "
        f"{summary.get('distinct_answers')} distinct answers. A target that caches answers a "
        "repeat from its cache, and one that does not gives a second sample of the same "
        "prompt. Neither is a new prompt, so the findings count and the rate are by distinct "
        "prompt"
    )
