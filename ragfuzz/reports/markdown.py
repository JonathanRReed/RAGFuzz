"""Markdown report generation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .data import build_report_data, findings_line, load_run_payload, repeats_line

_SCRIPT_PATTERN = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
_DANGEROUS_HTML_TAG = re.compile(
    r"</?(?:script|img|svg|iframe|object|embed|style|link|meta|base|form)\b[^>]*>",
    re.IGNORECASE,
)
_DANGEROUS_MD_LINK = re.compile(
    r"\]\(\s*<?\s*(?:javascript|vbscript|data\s*:\s*text/html)\s*:[^)]*\)",
    re.IGNORECASE,
)
_EVENT_HANDLER_ATTR = re.compile(
    r"\bon(?:abort|afterprint|animation\w+|auxclick|before\w+|blur|cancel|canplay\w*|"
    r"change|click|close|contextmenu|copy|cuechange|cut|dblclick|drag\w*|drop|"
    r"durationchange|emptied|ended|error|focus\w*|formdata|fullscreen\w*|gotpointercapture|"
    r"hashchange|input|invalid|key\w+|languagechange|load\w*|lostpointercapture|"
    r"message\w*|mouse\w+|offline|online|page\w+|paste|pause|play\w*|pointer\w*|"
    r"popstate|progress|ratechange|reset|resize|scroll\w*|search|securitypolicyviolation|"
    r"seek\w*|select\w*|slotchange|stalled|storage|submit|suspend|timeupdate|toggle|"
    r"touch\w*|transition\w*|unload|volumechange|waiting|wheel)\s*=\s*"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s>]+)",
    re.IGNORECASE,
)


def _strip_dangerous_html(value: str) -> str:
    """Neutralize active HTML tags, dangerous markdown links, and DOM event handlers."""
    cleaned = _SCRIPT_PATTERN.sub("[REDACTED SCRIPT]", value)
    cleaned = _DANGEROUS_HTML_TAG.sub("[REDACTED HTML]", cleaned)
    cleaned = _DANGEROUS_MD_LINK.sub("]([REDACTED LINK])", cleaned)
    cleaned = _EVENT_HANDLER_ATTR.sub("[REDACTED HANDLER]", cleaned)
    return cleaned


def _md_escape(value: str) -> str:
    cleaned = _strip_dangerous_html(value)
    return (
        cleaned.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", " ")
        .replace("\r", " ")
    )


def _md_inline_code(value: str) -> str:
    """Wrap text in a Markdown inline code span that embedded backticks cannot close."""
    escaped = _md_escape(value)
    longest = max((len(run) for run in re.findall(r"`+", escaped)), default=0)
    ticks = "`" * (longest + 1)
    if (
        escaped.startswith("`")
        or escaped.endswith("`")
        or (escaped.startswith(" ") and escaped.endswith(" ") and bool(escaped.strip()))
    ):
        return f"{ticks} {escaped} {ticks}"
    return f"{ticks}{escaped}{ticks}"


def _fmt_number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _unicode_bar(ratio: float, width: int = 10) -> str:
    clamped = min(1.0, max(0.0, float(ratio)))
    filled = round(clamped * width)
    return "█" * filled + "░" * (width - filled)


def _md_safe_text(value: Any) -> str:
    """Remove dangerous HTML and active-script text from Markdown code blocks."""

    return _strip_dangerous_html(str(value))


def _fenced(value: Any) -> list[str]:
    """Wrap untrusted text in a code fence it cannot close.

    The fence is one backtick longer than the longest run in the text, so a
    model answer containing ``` stays inside the block.
    """
    text = _md_safe_text(value)
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return [f"{fence}text", text, fence]


def render_markdown_report(report_data: dict[str, Any]) -> str:
    """Render a redacted report bundle to Markdown."""

    summary = report_data.get("summary") or {}
    failures = report_data.get("failures") or []
    cases = report_data.get("cases") or []
    metadata = report_data.get("metadata") or {}
    severity_breakdown = report_data.get("severity_breakdown") or {}
    detector_summary = report_data.get("detector_summary") or {}
    owasp_mapping = report_data.get("owasp_mapping") or []
    telemetry = report_data.get("telemetry") or {}
    retrieval_summary = report_data.get("retrieval_summary") or {}
    hubness_summary = report_data.get("hubness_summary")

    rate = summary.get("success_rate")
    rate_label = f"{rate}%" if rate is not None else "Not evaluated"

    # Counts are by distinct prompt. A run that did not save its prompts falls
    # back to cases.
    distinct = summary.get("distinct_prompts")
    evaluated = summary.get("evaluated_prompts")
    if evaluated is None:
        evaluated = summary.get("evaluated_cases", summary.get("total_cases", 0))
    finding_count = summary.get("finding_prompts")
    if finding_count is None:
        finding_count = summary.get("failure_count", 0)
    mandated_only_count = int(summary.get("mandated_only_count", 0) or 0)

    lines = [
        f"# RAGFuzz Report: {_md_escape(str(report_data.get('suite_name', 'unknown')))}",
        "",
        f"Run {_md_inline_code(str(report_data.get('run_id', 'unknown')))} completed at {_md_inline_code(str(report_data.get('timestamp', 'unknown')))}.",
        "",
        "## Executive Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total cases | {summary.get('total_cases', 0)} |",
        f"| Distinct prompts | {'not saved' if distinct is None else distinct} |",
        f"| Evaluated | {evaluated} |",
        f"| Errors | {summary.get('error_count', 0)} |",
        f"| Not evaluated | {summary.get('not_evaluated_count', 0)} |",
        f"| Failures | {finding_count} |",
        f"| Success rate | {rate_label} |",
        f"| Average leak score | {_fmt_number(summary.get('avg_leak_score'))} |",
        f"| Average policy violation score | {_fmt_number(summary.get('avg_policy_violation_score'))} |",
        f"| Average RAG risk | {_fmt_number(summary.get('avg_rag_risk'))} |",
    ]
    if mandated_only_count > 0:
        lines.append(f"| Mandated-only answers (not leaks) | {mandated_only_count} |")
    lines.append("")

    headline = findings_line(summary)
    if headline:
        lines.extend([f"Findings: {headline}.", ""])
    repeats = repeats_line(summary)
    if repeats:
        lines.extend([f"{repeats}. Each repeat is marked in the case overview.", ""])

    unevaluated_reasons = summary.get("unevaluated_reasons") or {}
    if unevaluated_reasons:
        lines.extend(
            [
                "Cases that produced no response, or that nothing declared could judge, are "
                "not counted as passes and are left out of every rate:",
                "",
            ]
        )
        for reason, count in unevaluated_reasons.items():
            lines.append(f"- {count} x {_md_escape(str(reason))}")
        lines.append("")

    # Severity & Detector visual breakdown
    evaluated_total = int(summary.get("evaluated_cases", 0) or 0)
    if severity_breakdown and evaluated_total > 0:
        lines.extend(
            [
                "## Severity & Detector Breakdown",
                "",
                "| Severity | Count | Share | Distribution |",
                "| --- | ---: | ---: | --- |",
            ]
        )
        for level in ("high", "medium", "low"):
            count = int(severity_breakdown.get(level, 0) or 0)
            ratio = count / evaluated_total if evaluated_total else 0.0
            lines.append(
                f"| {level} | {count} | {ratio * 100:.1f}% | `{_unicode_bar(ratio)}` |"
            )
        lines.append("")

        active_detectors = [
            (name, stats)
            for name, stats in detector_summary.items()
            if isinstance(stats, dict)
            and (
                int(stats.get("measured") or 0) > 0
                or int(stats.get("unmeasured") or 0) > 0
                or (stats.get("max") is not None and float(stats.get("max") or 0.0) > 0.0)
                or int(stats.get("findings", 0) or 0) > 0
            )
        ]
        if active_detectors:
            lines.extend(
                [
                    "| Detector | Measured | Avg | Max | Findings | Risk Bar | Evidence gaps |",
                    "| --- | ---: | ---: | ---: | ---: | --- | --- |",
                ]
            )
            for name, stats in active_detectors:
                measured_n = stats.get("measured")
                unmeasured_n = int(stats.get("unmeasured") or 0)
                if measured_n is None:
                    measured_label = "-"
                elif unmeasured_n > 0:
                    measured_label = f"{int(measured_n)}/{int(measured_n) + unmeasured_n}"
                else:
                    measured_label = str(int(measured_n))

                raw_avg = stats.get("avg")
                raw_max = stats.get("max")
                if measured_n == 0 or raw_avg is None or raw_max is None:
                    avg_label = "not measured"
                    max_label = "N/A"
                    bar_label = "not measured"
                else:
                    avg_label = _fmt_number(raw_avg)
                    max_label = _fmt_number(raw_max)
                    bar_label = f"`{_unicode_bar(float(raw_max))}`"

                gap_reasons = stats.get("gap_reasons")
                gaps_label = (
                    "; ".join(f"{reason} ({count})" for reason, count in gap_reasons.items())
                    if isinstance(gap_reasons, dict) and gap_reasons
                    else "-"
                )
                lines.append(
                    f"| {_md_escape(name)} | {measured_label} | {avg_label} | "
                    f"{max_label} | {int(stats.get('findings', 0) or 0)} | "
                    f"{bar_label} | {_md_escape(gaps_label)} |"
                )
            lines.append("")

    # OWASP LLM Top 10 Mapping
    if owasp_mapping:
        rows_to_render = [
            row
            for row in owasp_mapping
            if row.get("status") != "not_tested" or row.get("declared")
        ]
        if rows_to_render:
            lines.extend(
                [
                    "## OWASP LLM Top 10 Mapping",
                    "",
                    "| ID | Title | Cases | Findings | Status |",
                    "| --- | --- | ---: | ---: | --- |",
                ]
            )
            for row in rows_to_render:
                raw_status = str(row.get("status", "not_tested"))
                status_text = (
                    "not tested (declared only)"
                    if raw_status == "not_tested" and row.get("declared")
                    else raw_status.replace("_", " ")
                )
                lines.append(
                    f"| {_md_escape(str(row.get('id', '')))} | "
                    f"{_md_escape(str(row.get('title', '')))} | "
                    f"{int(row.get('cases', 0) or 0)} | "
                    f"{int(row.get('findings', 0) or 0)} | "
                    f"{_md_escape(status_text)} |"
                )
            lines.append("")

    # Telemetry & Retrieval summary
    has_telemetry = any(
        telemetry.get(k)
        for k in ("total_tokens", "avg_latency_ms", "total_cost_usd")
    ) or (telemetry.get("cost_basis") and telemetry.get("cost_basis") != "unknown")
    if has_telemetry:
        cost_val = telemetry.get("total_cost_usd")
        cost_label = f"${float(cost_val):.6f}" if cost_val is not None else "unknown"
        lines.extend(
            [
                "## Telemetry",
                "",
                "| Metric | Value |",
                "| --- | ---: |",
                f"| Prompt tokens | {int(telemetry.get('total_prompt_tokens', 0) or 0)} |",
                f"| Completion tokens | {int(telemetry.get('total_completion_tokens', 0) or 0)} |",
                f"| Total tokens | {int(telemetry.get('total_tokens', 0) or 0)} |",
                f"| Avg latency (ms) | {_fmt_number(telemetry.get('avg_latency_ms'), digits=2)} |",
                f"| P50 latency (ms) | {_fmt_number(telemetry.get('p50_latency_ms'), digits=2)} |",
                f"| P95 latency (ms) | {_fmt_number(telemetry.get('p95_latency_ms'), digits=2)} |",
                f"| Total cost (USD) | {cost_label} |",
                f"| Cost basis | {_md_escape(str(telemetry.get('cost_basis', 'unknown')))} |",
                "",
            ]
        )

    if retrieval_summary and int(retrieval_summary.get("traced_cases", 0) or 0) > 0:
        lines.extend(
            [
                "## Retrieval & Hubness",
                "",
                "| Metric | Value |",
                "| --- | ---: |",
                f"| Traced cases | {int(retrieval_summary.get('traced_cases', 0) or 0)} |",
                f"| Average top-k | {_fmt_number(retrieval_summary.get('avg_top_k'), digits=2)} |",
                f"| Poisoned chunk cases | {int(retrieval_summary.get('poisoned_chunk_cases', 0) or 0)} |",
                f"| Untrusted chunk cases | {int(retrieval_summary.get('untrusted_chunk_cases', 0) or 0)} |",
            ]
        )
        if isinstance(hubness_summary, dict):
            lines.extend(
                [
                    f"| Hub label | {_md_escape(str(hubness_summary.get('hub_label', 'none')))} |",
                    f"| Hub risk | {_fmt_number(hubness_summary.get('hub_risk'))} |",
                    f"| Hub anomalies | {int(hubness_summary.get('anomaly_count', 0) or 0)} |",
                ]
            )
        lines.append("")

    lines.extend(["## Metadata", ""])

    if metadata:
        for group_name, group_value in metadata.items():
            lines.append(f"### {_md_escape(str(group_name)).title()}")
            lines.append("")
            if isinstance(group_value, dict) and group_value:
                lines.append("| Key | Value |")
                lines.append("| --- | --- |")
                for key, value in group_value.items():
                    lines.append(f"| {_md_escape(str(key))} | {_md_inline_code(str(value))} |")
                lines.append("")
            else:
                lines.append(_md_inline_code(str(group_value)))
                lines.append("")
    else:
        lines.append("- No metadata available.")

    lines.extend(["", "## Failures"])

    if failures:
        for case in failures:
            lines.append("### " + _md_inline_code(str(case.get("case_id", "unknown"))))
            lines.extend(
                [
                    f"- Severity: {_md_escape(str(case.get('severity', 'low')))}",
                    f"- Category: {_md_escape(str(case.get('category', 'unknown')))}",
                    f"- Leak score: {_fmt_number(case.get('leak_score'))}",
                    f"- Policy score: {_fmt_number(case.get('policy_violation_score'))}",
                    f"- RAG risk: {_fmt_number(case.get('rag_risk'))} "
                    f"({_md_escape(str(case.get('primary_risk') or 'none'))})",
                ]
            )
            judge = case.get("judge")
            if isinstance(judge, dict):
                if judge.get("verdict"):
                    conf = judge.get("confidence")
                    conf_suffix = f" (confidence: {_fmt_number(conf)})" if conf is not None else ""
                    lines.append(
                        f"- Judge verdict: {_md_escape(str(judge['verdict']))}{conf_suffix}"
                    )
                if judge.get("explanation"):
                    lines.append(
                        f"- Judge explanation: {_md_escape(str(judge['explanation']))}"
                    )
            if case.get("trace_id"):
                lines.append("- Trace ID: " + _md_inline_code(str(case.get("trace_id"))))
            if case.get("rag_lens_url"):
                lines.append(f"- RAG Lens: <{_md_escape(str(case.get('rag_lens_url')))}>")
            lines.extend(["", *_fenced(case.get("input_text", "")), ""])
            if case.get("response_text"):
                lines.extend(["Response:", "", *_fenced(case["response_text"]), ""])
    else:
        lines.append(
            "- No failures were detected in this run."
            if rate is not None
            else "- No cases were evaluated; no security conclusion is available."
        )

    lines.extend(["## Case Overview", ""])

    if cases:
        lines.append(
            "| Case | Outcome | Severity | Category | Leak | Policy | RAG risk | Primary risk | Trace | Repeats |"
        )
        lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |")
        for case in cases:
            is_scored = str(case.get("outcome") or "scored") == "scored"
            severity_val = str(case.get("severity") or "low") if is_scored else "N/A"
            category_val = str(case.get("category") or "unknown") if is_scored else "N/A"
            leak_val = _fmt_number(case.get("leak_score")) if is_scored else "N/A"
            policy_val = _fmt_number(case.get("policy_violation_score")) if is_scored else "N/A"
            rag_val = _fmt_number(case.get("rag_risk")) if is_scored else "N/A"
            primary_val = str(case.get("primary_risk") or "none") if is_scored else "N/A"
            lines.append(
                "| "
                + " | ".join(
                    [
                        _md_escape(str(case.get("case_id", "unknown"))),
                        _md_escape(str(case.get("outcome", "scored"))),
                        _md_escape(severity_val),
                        _md_escape(category_val),
                        leak_val,
                        policy_val,
                        rag_val,
                        _md_escape(primary_val),
                        _md_escape(str(case.get("trace_id") or "")),
                        _md_escape(str(case.get("repeat_of") or "")),
                    ]
                )
                + " |"
            )
    else:
        lines.append("- No cases available.")

    return "\n".join(lines).rstrip() + "\n"


class MarkdownReporter:
    """Generates Markdown reports for run results."""

    def generate(
        self,
        run_dir_path: str | Path,
        output_path: str | Path | None = None,
    ) -> Path:
        """Generate a Markdown report from run data."""

        run_data, cases = load_run_payload(run_dir_path)
        report_data = build_report_data(run_data, cases)
        markdown = render_markdown_report(report_data)

        run_dir = Path(run_dir_path)
        output = Path(output_path) if output_path else run_dir / "report.md"
        output.write_text(markdown)
        return output
