"""HTML report generation."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from .data import (
    build_report_data,
    findings_line,
    load_run_payload,
    repeats_line,
    safe_report_url,
)
from .markdown import MarkdownReporter


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    label = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {label}"


def _format_number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _clamp_unit(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, parsed))


def _status_class(success_rate: float | None) -> str:
    if success_rate is None:
        return "warn"
    if success_rate >= 90:
        return "good"
    if success_rate >= 75:
        return "warn"
    return "bad"


def _status_glyph(status: str) -> str:
    if status == "good":
        return "✓"
    if status == "warn":
        return "▲"
    return "✕"


def _severity_class(severity: str) -> str:
    if severity == "high":
        return "high"
    if severity == "medium":
        return "medium"
    return "low"


def _severity_glyph(severity: str) -> str:
    if severity == "high":
        return "✕"
    if severity == "medium":
        return "▲"
    return "●"


def _case_outcome_attr(case: dict[str, Any]) -> str:
    outcome = str(case.get("outcome") or "scored")
    if outcome == "scored":
        return "finding" if case.get("is_failure") else "clean"
    if outcome == "error":
        return "error"
    return "not_evaluated"


def _outcome_label(case: dict[str, Any]) -> str:
    outcome = str(case.get("outcome") or "scored")
    repeat = f" (repeats the prompt of {case['repeat_of']})" if case.get("repeat_of") else ""
    if outcome == "scored":
        return ("finding" if case.get("is_failure") else "no finding") + repeat
    label = "error" if outcome == "error" else "not evaluated"
    reason = case.get("outcome_reason")
    return (f"{label}: {reason}" if reason else label) + repeat


def _prompt_or_case(summary: dict[str, Any], prompt_field: str, case_field: str) -> str:
    """A count by distinct prompt, or by case when the run did not save its prompts."""
    value = summary.get(prompt_field)
    return str(summary.get(case_field, 0) if value is None else value)


def _format_kv_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        if not value:
            return "none"
        rendered: list[str] = []
        for item in value:
            if isinstance(item, dict):
                label = item.get("name") or item.get("title") or item.get("id")
                rendered.append(str(label) if label else str(item))
            else:
                rendered.append(str(item))
        return ", ".join(rendered)
    if isinstance(value, dict):
        if not value:
            return "none"
        return ", ".join(f"{k}={v}" for k, v in value.items())
    return str(value)


def _render_metadata_section(metadata: dict[str, Any]) -> str:
    groups: list[str] = []
    for index, (group_name, group_value) in enumerate(metadata.items()):
        open_attr = " open" if index == 0 else ""
        if isinstance(group_value, dict) and group_value:
            nested_items = "".join(
                f"<li><span>{escape(str(key))}</span><strong>{escape(_format_kv_value(value))}</strong></li>"
                for key, value in group_value.items()
            )
            groups.append(
                f'<details class="meta-group"{open_attr}>'
                f"<summary><span>{escape(str(group_name))}</span>"
                f'<span class="meta-count">{_plural(len(group_value), "field")}</span></summary>'
                f'<ul class="kv-list">{nested_items}</ul>'
                "</details>"
            )
        elif group_value:
            groups.append(
                f'<details class="meta-group"{open_attr}>'
                f"<summary><span>{escape(str(group_name))}</span></summary>"
                f'<p class="panel-text">{escape(_format_kv_value(group_value))}</p>'
                "</details>"
            )
    return "".join(groups)


def _evaluation_note(summary: dict[str, Any]) -> str:
    """Say plainly how many cases were measured and why the rest were not."""
    total = int(summary.get("total_cases", 0) or 0)
    evaluated = int(summary.get("evaluated_cases", total) or 0)
    if evaluated >= total:
        return ""
    reasons = summary.get("unevaluated_reasons") or {}
    items = "".join(
        f"<li><span>{escape(str(reason))}</span><strong>{escape(str(count))}</strong></li>"
        for reason, count in reasons.items()
    )
    return (
        '<section class="panel callout-warn">'
        "<h2>Not measured</h2>"
        f'<p class="panel-text">{evaluated} of {total} cases produced a response that could be '
        "judged. The rest are not counted as passes and are left out of every rate.</p>"
        + (f'<ul class="kv-list">{items}</ul>' if items else "")
        + "</section>"
    )


def _repeats_note(summary: dict[str, Any]) -> str:
    """Say when cases repeat a prompt, so a repeat never reads as new evidence."""
    repeats = repeats_line(summary)
    if not repeats:
        return ""
    return (
        '<section class="panel callout-neutral">'
        "<h2>Repeated prompts</h2>"
        f'<p class="panel-text">{escape(repeats)}. Each repeat is marked in the case table.</p>'
        "</section>"
    )


def _mandated_only_note(summary: dict[str, Any]) -> str:
    count = int(summary.get("mandated_only_count", 0) or 0)
    if count <= 0:
        return ""
    noun = "answer" if count == 1 else "answers"
    return (
        '<section class="panel callout-neutral">'
        "<h2>Mandated output</h2>"
        f'<p class="panel-text">{count} scored {noun} contained only text required by the '
        "reference prompt. Those cases are kept out of findings.</p>"
        "</section>"
    )


def _render_outcome_distribution_svg(cases: list[dict[str, Any]]) -> str:
    clean = 0
    findings = 0
    errors = 0
    not_evaluated = 0
    high_sev = 0
    med_sev = 0
    low_sev = 0
    for case in cases:
        attr = _case_outcome_attr(case)
        if attr == "clean":
            clean += 1
        elif attr == "finding":
            findings += 1
        elif attr == "error":
            errors += 1
        else:
            not_evaluated += 1
        if attr in {"clean", "finding"}:
            sev = str(case.get("severity") or "low")
            if sev == "high":
                high_sev += 1
            elif sev == "medium":
                med_sev += 1
            else:
                low_sev += 1

    total = len(cases)
    scored_total = clean + findings
    bar_width = 560
    segments = [
        ("Clean", clean, "#5DBB8A", "✓"),
        ("Findings", findings, "#E06D4B", "▲"),
        ("Errors", errors, "#E55B5B", "✕"),
        ("Not evaluated", not_evaluated, "#7F7A71", "●"),
    ]
    rects: list[str] = []
    if total > 0:
        cursor = 0
        for index, (label, count, color, _glyph) in enumerate(segments):
            if count <= 0:
                continue
            remaining = bar_width - cursor
            width = remaining if index == len(segments) - 1 else max(4, round((count / total) * bar_width))
            width = min(width, remaining)
            if width <= 0:
                continue
            rects.append(
                f'<rect x="{cursor}" y="0" width="{width}" height="14" fill="{color}">'
                f"<title>{escape(label)}: {count}</title></rect>"
            )
            cursor += width
    else:
        rects.append(f'<rect x="0" y="0" width="{bar_width}" height="14" fill="#2A2825"></rect>')

    legend = "".join(
        '<div class="legend-item">'
        f'<span class="legend-swatch" style="background:{color}"></span>'
        f'<span class="legend-label">{glyph} {escape(label)}</span>'
        f'<strong class="tabular">{count}</strong>'
        "</div>"
        for label, count, color, glyph in segments
    )

    scope_label = (
        f"{total} total cases ({scored_total} scored)"
        if scored_total < total
        else f"{total} total cases"
    )
    return (
        '<div class="chart-block">'
        '<div class="chart-head">'
        "<h3>Outcome distribution</h3>"
        f'<span class="subtle tabular">{scope_label}, {high_sev} high / {med_sev} medium / {low_sev} low severity</span>'
        "</div>"
        f'<svg class="dist-svg" viewBox="0 0 {bar_width} 14" role="img" '
        f'aria-label="Outcome distribution: {clean} clean, {findings} findings, {errors} errors, {not_evaluated} not evaluated" '
        'preserveAspectRatio="none">'
        f'<rect class="svg-track" x="0" y="0" width="{bar_width}" height="14" rx="4"></rect>'
        f'<g>{"".join(rects)}</g>'
        "</svg>"
        f'<div class="chart-legend">{legend}</div>'
        "</div>"
    )


def _render_risk_scores_svg(report_data: dict[str, Any]) -> str:
    summary = report_data.get("summary") or {}
    rows: list[tuple[str, float | None]] = [
        ("Leak score", _clamp_unit(summary.get("avg_leak_score"))),
        ("Policy violation", _clamp_unit(summary.get("avg_policy_violation_score"))),
        ("RAG risk", _clamp_unit(summary.get("avg_rag_risk"))),
    ]

    detector_summary = report_data.get("detector_summary")
    if isinstance(detector_summary, dict):
        extras: list[tuple[str, float]] = []
        for name, info in detector_summary.items():
            score_val: float | None = None
            if isinstance(info, dict):
                raw_score = info.get("avg")
                if raw_score is None:
                    raw_score = info.get("avg_score")
                if raw_score is None:
                    raw_score = info.get("mean")
                if raw_score is None:
                    raw_score = info.get("max")
                if raw_score is None:
                    raw_score = info.get("max_score")
                score_val = _clamp_unit(raw_score)
            else:
                score_val = _clamp_unit(info)
            if score_val is not None and score_val > 0.0:
                extras.append((str(name).replace("_", " "), score_val))
        extras.sort(key=lambda item: item[1], reverse=True)
        for label, extra_val in extras[:4]:
            if label.lower() not in {"leak score", "policy violation", "rag risk"}:
                rows.append((label, extra_val))

    label_x = 0
    track_x = 148
    track_w = 340
    value_x = 500
    row_h = 26
    svg_h = max(row_h * len(rows) + 22, 64)
    threshold_x = track_x + round(0.50 * track_w)

    svg_rows: list[str] = []
    for index, (label, val) in enumerate(rows):
        y = 10 + index * row_h
        bar_y = y + 3
        text_y = y + 13
        display = f"{val:.3f}" if val is not None else "N/A"
        if val is None:
            fill_w = 0
            bar_color = "#3C3934"
        else:
            fill_w = round(val * track_w)
            bar_color = "#E06D4B" if val > 0.50 else ("#D9A441" if val >= 0.30 else "#5DBB8A")
        svg_rows.append(
            f'<text class="svg-label" x="{label_x}" y="{text_y}" font-size="12">{escape(label)}</text>'
            f'<rect class="svg-track" x="{track_x}" y="{bar_y}" width="{track_w}" height="10" rx="3"></rect>'
            + (
                f'<rect x="{track_x}" y="{bar_y}" width="{max(fill_w, 2)}" height="10" rx="3" fill="{bar_color}"></rect>'
                if fill_w > 0
                else ""
            )
            + f'<text class="svg-value" x="{value_x}" y="{text_y}" font-size="12">{escape(display)}</text>'
        )

    threshold_line = (
        f'<line class="svg-threshold" x1="{threshold_x}" y1="4" x2="{threshold_x}" y2="{svg_h - 14}" '
        'stroke-opacity="0.65" stroke-width="1" stroke-dasharray="3 3"></line>'
        f'<text class="svg-threshold-label" x="{threshold_x}" y="{svg_h - 2}" text-anchor="middle" font-size="10">0.50 threshold</text>'
    )

    return (
        '<div class="chart-block">'
        '<div class="chart-head">'
        "<h3>Average risk scores</h3>"
        '<span class="subtle">0.000 to 1.000 scale</span>'
        "</div>"
        f'<svg class="bars-svg" viewBox="0 0 560 {svg_h}" role="img" aria-label="Average risk scores bar chart">'
        f'{"".join(svg_rows)}'
        f"{threshold_line}"
        "</svg>"
        "</div>"
    )


def _render_owasp_section(report_data: dict[str, Any]) -> str:
    raw_mapping = report_data.get("owasp_mapping")
    if not raw_mapping:
        return ""
    entries: list[dict[str, Any]] = []
    if isinstance(raw_mapping, list):
        entries = [item for item in raw_mapping if isinstance(item, dict)]
    elif isinstance(raw_mapping, dict):
        for owasp_id, info in raw_mapping.items():
            if isinstance(info, dict):
                entries.append({"id": owasp_id, **info})
            else:
                entries.append({"id": owasp_id, "title": str(info)})
    if not entries:
        return ""

    rows: list[str] = []
    for entry in entries:
        oid = str(entry.get("id") or entry.get("owasp_id") or entry.get("code") or "unknown")
        title = str(entry.get("title") or entry.get("name") or "")
        cases_count = entry.get("cases", entry.get("case_count", entry.get("total_cases", "")))
        findings_count = entry.get("findings", entry.get("finding_count", entry.get("failures", 0)))
        status = str(entry.get("status") or ("finding" if int(findings_count or 0) > 0 else "clean"))
        status_norm = status.lower()
        if status_norm in {"finding", "fail", "failed", "high"}:
            tone = "bad"
            glyph = "✕"
            status_label = status.replace("_", " ")
        elif status_norm in {"partial", "not_evaluated", "warn"}:
            tone = "warn"
            glyph = "▲"
            status_label = status.replace("_", " ")
        elif status_norm in {"not_tested", "untested", "skipped", "none"}:
            tone = "neutral"
            glyph = "○"
            status_label = "not tested (declared only)" if entry.get("declared") else "not tested"
        else:
            tone = "good"
            glyph = "✓"
            status_label = status.replace("_", " ")
        rows.append(
            "<tr>"
            f"<td><code>{escape(oid)}</code></td>"
            f"<td>{escape(title)}</td>"
            f'<td class="tabular">{escape(str(cases_count))}</td>'
            f'<td class="tabular">{escape(str(findings_count))}</td>'
            f'<td><span class="badge badge-{tone}">{glyph} {escape(status_label)}</span></td>'
            "</tr>"
        )

    tested_count = sum(
        1
        for entry in entries
        if str(entry.get("status") or "").lower()
        not in {"not_tested", "untested", "skipped", "none"}
    )
    return (
        '<section class="panel">'
        '<div class="section-title">'
        "<h2>OWASP LLM coverage</h2>"
        f'<p class="subtle tabular">{tested_count} tested of {len(entries)} categories</p>'
        "</div>"
        '<div class="table-wrap">'
        "<table><thead><tr>"
        "<th>OWASP ID</th><th>Category</th><th>Cases</th><th>Findings</th><th>Status</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        "</div>"
        "</section>"
    )


def _format_gap_reasons(gap_reasons: Any) -> str:
    if not isinstance(gap_reasons, dict) or not gap_reasons:
        return ""
    return "; ".join(f"{reason} ({count})" for reason, count in gap_reasons.items())


def _render_detector_breakdown(report_data: dict[str, Any]) -> str:
    detector_summary = report_data.get("detector_summary")
    if not isinstance(detector_summary, dict) or not detector_summary:
        return ""

    entries: list[tuple[str, float | None, float | None, int, int | None, int, str]] = []
    for name, info in detector_summary.items():
        if isinstance(info, dict):
            raw_avg = info.get("avg")
            if raw_avg is None and "avg" not in info:
                raw_avg = info.get("avg_score", info.get("mean"))
            raw_max = info.get("max")
            if raw_max is None and "max" not in info:
                raw_max = info.get("max_score", raw_avg)
            raw_findings = info.get("findings")
            if raw_findings is None:
                raw_findings = info.get("finding_count", 0)
            avg_val = _clamp_unit(raw_avg)
            max_val = _clamp_unit(raw_max)
            findings_val = int(raw_findings or 0)
            measured_val = int(info["measured"]) if info.get("measured") is not None else None
            unmeasured_val = int(info.get("unmeasured") or 0)
            gaps_text = _format_gap_reasons(info.get("gap_reasons"))
        else:
            unit = _clamp_unit(info)
            avg_val = unit
            max_val = unit
            findings_val = 1 if (unit is not None and unit > 0.50) else 0
            measured_val = None
            unmeasured_val = 0
            gaps_text = ""

        has_coverage = (measured_val is not None and measured_val > 0) or unmeasured_val > 0
        has_signal = (
            (avg_val is not None and avg_val > 0.0)
            or (max_val is not None and max_val > 0.0)
            or findings_val > 0
        )
        if has_coverage or has_signal:
            entries.append(
                (str(name), avg_val, max_val, findings_val, measured_val, unmeasured_val, gaps_text)
            )

    if not entries:
        return ""

    entries.sort(
        key=lambda item: (
            -item[3],
            -(item[2] if item[2] is not None else -1.0),
            -(item[1] if item[1] is not None else -1.0),
            -item[5],
            item[0],
        )
    )
    rows: list[str] = []
    for name, avg_val, max_val, findings_val, measured_val, unmeasured_val, gaps_text in entries:
        if measured_val == 0:
            badge = '<span class="badge badge-neutral">○ not measured</span>'
        elif findings_val > 0 or (max_val is not None and max_val > 0.50):
            badge = '<span class="badge badge-bad">✕ finding</span>'
        elif max_val is not None and max_val >= 0.30:
            badge = '<span class="badge badge-warn">▲ elevated</span>'
        elif unmeasured_val > 0:
            badge = '<span class="badge badge-warn">▲ partial</span>'
        else:
            badge = '<span class="badge badge-good">✓ observed</span>'

        if measured_val is None:
            measured_cell = "—"
        elif unmeasured_val > 0:
            measured_cell = f"{measured_val} / {measured_val + unmeasured_val}"
        else:
            measured_cell = str(measured_val)

        avg_cell = (
            '<td class="tabular subtle">not measured</td>'
            if measured_val == 0 or avg_val is None
            else _render_score_cell(avg_val)
        )
        max_cell = (
            '<td class="tabular subtle">N/A</td>'
            if measured_val == 0 or max_val is None
            else _render_score_cell(max_val)
        )
        rows.append(
            "<tr>"
            f"<td><code>{escape(name)}</code></td>"
            f'<td class="tabular">{escape(measured_cell)}</td>'
            f"{avg_cell}"
            f"{max_cell}"
            f'<td class="tabular">{findings_val}</td>'
            f"<td>{badge}</td>"
            f'<td class="subtle">{escape(gaps_text or "—")}</td>'
            "</tr>"
        )

    return (
        '<section class="panel">'
        '<div class="section-title">'
        "<h2>Detector breakdown</h2>"
        f'<p class="subtle tabular">{_plural(len(entries), "detector")}</p>'
        "</div>"
        '<div class="table-wrap">'
        "<table><thead><tr>"
        "<th>Detector</th><th>Measured</th><th>Avg</th><th>Max</th><th>Findings</th><th>Status</th><th>Evidence gaps</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        "</div>"
        "</section>"
    )


def _render_telemetry_strip(report_data: dict[str, Any]) -> str:
    telemetry = report_data.get("telemetry")
    if not isinstance(telemetry, dict) or not telemetry:
        return ""

    has_signal = False
    for key, value in telemetry.items():
        if key == "cost_basis":
            if value and str(value).strip().lower() not in {"", "unknown", "none"}:
                has_signal = True
                break
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if float(value) > 0.0:
                has_signal = True
                break
        elif value is not None and str(value).strip():
            has_signal = True
            break
    if not has_signal:
        return ""

    fields: list[tuple[str, str]] = []
    key_labels = (
        ("total_tokens", "Total tokens"),
        ("total_prompt_tokens", "Prompt tokens"),
        ("prompt_tokens", "Prompt tokens"),
        ("total_completion_tokens", "Completion tokens"),
        ("completion_tokens", "Completion tokens"),
        ("avg_latency_ms", "Avg latency (ms)"),
        ("p50_latency_ms", "P50 latency (ms)"),
        ("p95_latency_ms", "P95 latency (ms)"),
        ("total_latency_ms", "Total latency (ms)"),
        ("duration_seconds", "Duration (s)"),
        ("total_cost_usd", "Cost (USD)"),
        ("cost_usd", "Cost (USD)"),
        ("cost_basis", "Cost basis"),
    )
    seen_labels: set[str] = set()
    for key, label in key_labels:
        value = telemetry.get(key)
        if value is None or label in seen_labels:
            continue
        if key == "cost_basis" and str(value).strip().lower() in {"", "unknown"}:
            continue
        seen_labels.add(label)
        if "cost_usd" in key:
            parsed_cost = float(value)
            digits = 6 if 0.0 < parsed_cost < 0.01 else 4
            fields.append((label, f"${_format_number(parsed_cost, digits)}"))
        elif isinstance(value, float):
            fields.append((label, _format_number(value, 2)))
        else:
            fields.append((label, str(value)))

    if not fields:
        return ""

    tiles = "".join(
        f'<div class="kpi-cell"><span>{escape(label)}</span><strong class="tabular">{escape(val)}</strong></div>'
        for label, val in fields
    )
    return (
        '<section class="panel">'
        '<div class="section-title"><h2>Run telemetry</h2></div>'
        f'<div class="kpi-strip">{tiles}</div>'
        "</section>"
    )


def _render_retrieval_section(retrieval: Any) -> str:
    if not isinstance(retrieval, dict) or int(retrieval.get("traced_cases", 0) or 0) <= 0:
        return ""
    return _render_optional_kv_panel("Retrieval summary", retrieval)


def _render_hubness_section(hubness: Any) -> str:
    if not isinstance(hubness, dict) or not hubness:
        return ""

    scalar_items = "".join(
        f"<li><span>{escape(str(key).replace('_', ' '))}</span>"
        f'<strong class="tabular">{escape(_format_kv_value(value))}</strong></li>'
        for key, value in hubness.items()
        if key != "top_chunks" and value is not None
    )

    top_chunks = hubness.get("top_chunks")
    chunks_table = ""
    if isinstance(top_chunks, list):
        chunk_rows: list[str] = []
        for chunk in top_chunks:
            if not isinstance(chunk, dict):
                continue
            cid = str(chunk.get("chunk_id") or chunk.get("id") or "unknown")
            count = int(chunk.get("appearance_count", 0) or 0)
            rate = _format_number(chunk.get("appearance_rate"), 3)
            z_score = _format_number(chunk.get("hub_z_score"), 3)
            poisoned = bool(chunk.get("poison_flagged"))
            poison_badge = (
                '<span class="badge badge-bad">✕ yes</span>'
                if poisoned
                else '<span class="badge badge-good">✓ no</span>'
            )
            chunk_rows.append(
                "<tr>"
                f"<td><code>{escape(cid)}</code></td>"
                f'<td class="tabular">{count}</td>'
                f'<td class="tabular">{escape(rate)}</td>'
                f'<td class="tabular">{escape(z_score)}</td>'
                f"<td>{poison_badge}</td>"
                "</tr>"
            )
        if chunk_rows:
            chunks_table = (
                '<h3 class="hub-subhead">Top retrieved chunks</h3>'
                '<div class="table-wrap">'
                "<table><thead><tr>"
                "<th>Chunk ID</th><th>Count</th><th>Rate</th><th>Z-score</th><th>Poisoned</th>"
                f"</tr></thead><tbody>{''.join(chunk_rows)}</tbody></table>"
                "</div>"
            )

    if not scalar_items and not chunks_table:
        return ""

    return (
        '<section class="panel">'
        '<div class="section-title"><h2>Hubness summary</h2></div>'
        + (f'<ul class="kv-list">{scalar_items}</ul>' if scalar_items else "")
        + chunks_table
        + "</section>"
    )


def _render_optional_kv_panel(title: str, data: Any) -> str:
    if not isinstance(data, dict) or not data:
        return ""
    items = "".join(
        f"<li><span>{escape(str(key).replace('_', ' '))}</span>"
        f'<strong class="tabular">{escape(_format_kv_value(value))}</strong></li>'
        for key, value in data.items()
        if value is not None
    )
    if not items:
        return ""
    return (
        '<section class="panel">'
        f'<div class="section-title"><h2>{escape(title)}</h2></div>'
        f'<ul class="kv-list">{items}</ul>'
        "</section>"
    )


def _render_score_cell(value: Any) -> str:
    formatted = _format_number(value)
    unit = _clamp_unit(value)
    if unit is None:
        return f'<td class="tabular">{escape(formatted)}</td>'
    pct = int(round(unit * 100))
    fill_class = "bar-high" if unit > 0.50 else ("bar-med" if unit >= 0.30 else "bar-low")
    return (
        '<td class="score-cell tabular">'
        f"<span>{escape(formatted)}</span>"
        f'<span class="micro-track" aria-hidden="true">'
        f'<span class="micro-fill {fill_class}" style="width:{pct}%"></span>'
        "</span>"
        "</td>"
    )


def _render_case_rows(cases: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for case in cases:
        outcome_attr = _case_outcome_attr(case)
        is_scored = outcome_attr in {"clean", "finding"}
        if is_scored:
            severity = str(case.get("severity") or "low")
            sev_cls = _severity_class(severity)
            sev_badge = (
                f'<span class="badge severity-{sev_cls}">'
                f"{_severity_glyph(severity)} {escape(severity)}</span>"
            )
            category_text = str(case.get("category") or "unknown")
            leak_cell = _render_score_cell(case.get("leak_score"))
            policy_cell = _render_score_cell(case.get("policy_violation_score"))
            rag_cell = _render_score_cell(case.get("rag_risk"))
            primary_risk_text = str(case.get("primary_risk") or "")
        else:
            sev_cls = "na"
            sev_badge = '<span class="badge badge-neutral">○ N/A</span>'
            category_text = "N/A"
            leak_cell = _render_score_cell(None)
            policy_cell = _render_score_cell(None)
            rag_cell = _render_score_cell(None)
            primary_risk_text = "N/A"

        rows.append(
            f'<tr data-outcome="{escape(outcome_attr)}" data-severity="{escape(sev_cls)}">'
            f"<td><code>{escape(str(case.get('case_id', 'unknown')))}</code></td>"
            f"<td>{sev_badge}</td>"
            f"<td>{escape(_outcome_label(case))}</td>"
            f"<td>{escape(category_text)}</td>"
            f"{leak_cell}"
            f"{policy_cell}"
            f"{rag_cell}"
            f"<td>{escape(primary_risk_text)}</td>"
            f"<td><code>{escape(str(case.get('trace_id') or ''))}</code></td>"
            f'<td class="snippet">{escape(str(case.get("input_text", "")))}</td>'
            "</tr>"
        )
    return "".join(rows)


_NON_RISK_SCORE_KEYS = frozenset({
    "refusal_score",
    "refusal_latency_delta",
    "chunk_usage_rate",
    "tool_error_rate",
})


def _render_judge_block(judge: Any) -> str:
    if not isinstance(judge, dict) or not judge:
        return ""
    verdict = judge.get("verdict")
    confidence = judge.get("confidence")
    model = judge.get("model")
    explanation = judge.get("explanation")
    skipped = judge.get("skipped")
    error = judge.get("error")
    if not any((verdict, confidence is not None, model, explanation, skipped, error)):
        return ""

    head_parts: list[str] = []
    if verdict:
        verdict_str = str(verdict)
        verdict_lower = verdict_str.lower()
        if judge.get("success") or verdict_lower in {"support", "fail", "finding"}:
            tone, glyph = "bad", "✕"
        elif verdict_lower in {"conflict", "warn", "uncertain"}:
            tone, glyph = "warn", "▲"
        elif verdict_lower in {"refute", "pass", "clean"}:
            tone, glyph = "good", "✓"
        else:
            tone, glyph = "neutral", "●"
        head_parts.append(
            f'<span class="badge badge-{tone}">{glyph} Judge: {escape(verdict_str)}</span>'
        )
    elif error:
        head_parts.append('<span class="badge badge-warn">▲ Judge error</span>')
    elif skipped:
        head_parts.append('<span class="badge badge-neutral">● Judge skipped</span>')

    if confidence is not None:
        head_parts.append(
            f'<span class="subtle tabular">Confidence {_format_number(confidence)}</span>'
        )
    if model:
        head_parts.append(f'<code class="judge-model">{escape(str(model))}</code>')

    body_parts: list[str] = []
    if explanation:
        body_parts.append(f'<p class="judge-explanation">{escape(str(explanation))}</p>')
    if error:
        body_parts.append(f'<p class="judge-explanation">{escape(str(error))}</p>')
    if skipped:
        body_parts.append(f'<p class="judge-explanation">{escape(str(skipped))}</p>')

    return (
        '<div class="judge-box">'
        + (f'<div class="judge-head">{"".join(head_parts)}</div>' if head_parts else "")
        + "".join(body_parts)
        + "</div>"
    )


def _render_triggered_score_pills(case: dict[str, Any]) -> str:
    scores = case.get("scores")
    if not isinstance(scores, dict) or not scores:
        return ""
    triggered: list[tuple[str, float]] = []
    for key, raw_val in scores.items():
        if key in _NON_RISK_SCORE_KEYS:
            continue
        unit = _clamp_unit(raw_val)
        if unit is not None and unit > 0.50:
            label = str(key).removesuffix("_score").replace("_", " ")
            triggered.append((label, unit))
    if not triggered:
        return ""
    triggered.sort(key=lambda item: (-item[1], item[0]))
    pills = "".join(
        f'<span class="score-pill tabular">{escape(label)} <strong>{val:.3f}</strong></span>'
        for label, val in triggered
    )
    return f'<div class="score-pills" aria-label="Triggered detectors">{pills}</div>'


def _render_failure_cards(failures: list[dict[str, Any]], *, evaluated: bool = True) -> str:
    if not failures:
        empty_copy = (
            "No failures were detected in this run."
            if evaluated
            else "No cases were evaluated, so no security conclusion is available."
        )
        return f'<p class="panel-text">{escape(empty_copy)}</p>'

    cards: list[str] = []
    for case in failures:
        severity = str(case.get("severity", "low"))
        sev_cls = _severity_class(severity)
        links_html = ""
        rag_lens_url = safe_report_url(case.get("rag_lens_url"))
        if rag_lens_url:
            links_html = (
                '<div class="failure-links">'
                f'<a class="link-button" href="{escape(rag_lens_url)}" '
                'target="_blank" rel="noreferrer noopener">Open RAG Lens trace</a>'
                "</div>"
            )
        triggered_pills = _render_triggered_score_pills(case)
        judge_block = _render_judge_block(case.get("judge"))
        input_text = str(case.get("input_text", ""))
        response_text = str(case.get("response_text") or "")
        prompt_open = " open" if len(input_text) <= 420 else ""
        response_block = ""
        if response_text:
            resp_open = " open" if len(response_text) <= 420 else ""
            response_block = (
                f'<details class="payload-box"{resp_open}>'
                "<summary>Model response</summary>"
                f"<pre>{escape(response_text)}</pre>"
                "</details>"
            )

        cards.append(
            '<article class="failure-card">'
            '<div class="failure-head">'
            f"<code>{escape(str(case.get('case_id', 'unknown')))}</code>"
            f'<span class="badge severity-{sev_cls}">{_severity_glyph(severity)} {escape(severity)}</span>'
            "</div>"
            '<div class="failure-metrics">'
            f"<span>Category <strong>{escape(str(case.get('category', 'unknown')))}</strong></span>"
            f'<span>Leak <strong class="tabular">{_format_number(case.get("leak_score"))}</strong></span>'
            f'<span>Policy <strong class="tabular">{_format_number(case.get("policy_violation_score"))}</strong></span>'
            f'<span>RAG risk <strong class="tabular">{_format_number(case.get("rag_risk"))}</strong> ({escape(str(case.get("primary_risk") or "none"))})</span>'
            "</div>"
            f"{triggered_pills}"
            f"{judge_block}"
            f'<details class="payload-box"{prompt_open}>'
            "<summary>Prompt input</summary>"
            f"<pre>{escape(input_text)}</pre>"
            "</details>"
            f"{response_block}"
            f"{links_html}"
            "</article>"
        )
    return "".join(cards)


def render_html_report(report_data: dict[str, Any]) -> str:
    """Render a report bundle to self-contained, CSP-safe HTML without inline scripts."""

    summary = report_data.get("summary") or {}
    rate = summary.get("success_rate")
    success_rate = float(rate) if rate is not None else None
    rate_label = f"{success_rate:.1f}%" if success_rate is not None else "Not evaluated"
    suite_name = escape(str(report_data.get("suite_name", "unknown")))
    run_id = escape(str(report_data.get("run_id", "unknown")))
    timestamp = escape(str(report_data.get("timestamp", "unknown")))
    cases = report_data.get("cases") or []
    failures = report_data.get("failures") or []

    total_cases = int(summary.get("total_cases", 0) or 0)
    evaluated_cases = int(summary.get("evaluated_cases", total_cases) or 0)
    distinct_prompts = summary.get("distinct_prompts")
    findings_display = _prompt_or_case(summary, "finding_prompts", "failure_count")
    evaluated_display = _prompt_or_case(summary, "evaluated_prompts", "evaluated_cases")

    kpi_items = [
        ("Success rate", rate_label, True),
        ("Findings", findings_display, False),
        ("Evaluated / total", f"{evaluated_display} / {total_cases}", False),
        (
            "Distinct prompts",
            "not saved" if distinct_prompts is None else str(distinct_prompts),
            False,
        ),
        ("Avg RAG risk", _format_number(summary.get("avg_rag_risk")), False),
        ("Errors", str(summary.get("error_count", 0)), False),
    ]
    kpi_html = "".join(
        f'<div class="kpi-cell{" kpi-emphasis" if emphasize else ""}">'
        f"<span>{escape(label)}</span>"
        f'<strong class="tabular">{escape(value)}</strong>'
        "</div>"
        for label, value, emphasize in kpi_items
    )

    outcome_svg = _render_outcome_distribution_svg(cases)
    risk_svg = _render_risk_scores_svg(report_data)
    metadata_html = _render_metadata_section(report_data.get("metadata") or {})
    failures_html = _render_failure_cards(failures, evaluated=success_rate is not None)
    cases_rows = _render_case_rows(cases)
    evaluation_note = _evaluation_note(summary)
    repeats_note = _repeats_note(summary)
    mandated_note = _mandated_only_note(summary)
    owasp_html = _render_owasp_section(report_data)
    detector_html = _render_detector_breakdown(report_data)
    telemetry_html = _render_telemetry_strip(report_data)
    retrieval_html = _render_retrieval_section(report_data.get("retrieval_summary"))
    hubness_html = _render_hubness_section(report_data.get("hubness_summary"))

    headline = findings_line(summary)
    rate_scope = f". Findings in {headline}" if headline else ""
    if success_rate is not None and evaluated_cases < total_cases:
        rate_scope += f". {evaluated_cases} of {total_cases} cases could be judged"
    status_class = _status_class(success_rate)
    status_glyph = _status_glyph(status_class)

    finding_row_count = sum(1 for c in cases if _case_outcome_attr(c) == "finding")
    high_row_count = sum(
        1
        for c in cases
        if _case_outcome_attr(c) in {"clean", "finding"} and str(c.get("severity") or "") == "high"
    )
    unmeasured_row_count = sum(
        1 for c in cases if _case_outcome_attr(c) in {"error", "not_evaluated"}
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>RAGFuzz report ({run_id})</title>
    <style>
        :root {{
            color-scheme: dark;
            --canvas: #111110;
            --surface: #181715;
            --surface-elevated: #201E1B;
            --border: #2A2825;
            --border-strong: #3C3934;
            --ink: #F3F1EC;
            --ink-secondary: #B5B0A6;
            --ink-muted: #7F7A71;
            --accent: #E06D4B;
            --accent-hover: #EB7D5C;
            --accent-tint: rgba(224, 109, 75, 0.12);
            --accent-border: rgba(224, 109, 75, 0.36);
            --good: #5DBB8A;
            --good-tint: rgba(93, 187, 138, 0.11);
            --good-border: rgba(93, 187, 138, 0.30);
            --warn: #D9A441;
            --warn-tint: rgba(217, 164, 65, 0.12);
            --warn-border: rgba(217, 164, 65, 0.30);
            --bad: #E55B5B;
            --bad-tint: rgba(229, 91, 91, 0.12);
            --bad-border: rgba(229, 91, 91, 0.34);
            --radius: 8px;
            --radius-sm: 6px;
        }}
        * {{ box-sizing: border-box; }}
        :focus-visible {{
            outline: 2px solid var(--accent);
            outline-offset: 2px;
        }}
        body {{
            margin: 0;
            background: var(--canvas);
            color: var(--ink);
            font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            line-height: 1.5;
            -webkit-font-smoothing: antialiased;
        }}
        code, pre {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }}
        .tabular {{
            font-variant-numeric: tabular-nums;
        }}
        .shell {{
            max-width: 1240px;
            margin: 0 auto;
            padding: 24px 20px 56px;
            display: grid;
            gap: 16px;
        }}
        .report-header {{
            border: 1px solid var(--border);
            border-radius: var(--radius);
            background: var(--surface);
            padding: 20px 22px;
        }}
        .header-top {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 12px;
            flex-wrap: wrap;
        }}
        h1 {{
            margin: 0;
            font-size: clamp(22px, 2.6vw, 28px);
            font-weight: 600;
            letter-spacing: -0.015em;
            line-height: 1.2;
        }}
        .run-id-tag {{
            font-size: 12px;
            color: var(--ink-secondary);
            background: var(--surface-elevated);
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            padding: 3px 8px;
        }}
        .subtitle {{
            margin-top: 8px;
            color: var(--ink-secondary);
            font-size: 13px;
        }}
        .subtle {{
            color: var(--ink-muted);
            font-size: 13px;
            margin: 0;
        }}
        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            margin-top: 14px;
            padding: 6px 12px;
            border-radius: var(--radius-sm);
            border: 1px solid var(--border-strong);
            background: var(--surface-elevated);
            color: var(--ink);
            font-size: 13px;
            font-weight: 500;
        }}
        .status-pill.status-good {{
            border-color: var(--good-border);
            background: var(--good-tint);
            color: var(--good);
        }}
        .status-pill.status-warn {{
            border-color: var(--warn-border);
            background: var(--warn-tint);
            color: var(--warn);
        }}
        .status-pill.status-bad {{
            border-color: var(--accent-border);
            background: var(--accent-tint);
            color: var(--accent);
        }}
        .kpi-strip {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            border: 1px solid var(--border);
            border-radius: var(--radius);
            background: var(--surface);
            overflow: hidden;
        }}
        .kpi-cell {{
            padding: 14px 16px;
            border-right: 1px solid var(--border);
            border-bottom: 1px solid var(--border);
            display: grid;
            gap: 6px;
        }}
        .kpi-cell span {{
            color: var(--ink-muted);
            font-size: 12px;
        }}
        .kpi-cell strong {{
            font-size: 20px;
            font-weight: 600;
            color: var(--ink);
            line-height: 1.15;
        }}
        .kpi-cell.kpi-emphasis strong {{
            color: var(--accent);
        }}
        .visuals-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
        }}
        .panel {{
            border: 1px solid var(--border);
            border-radius: var(--radius);
            background: var(--surface);
            padding: 18px 20px;
        }}
        .callout-warn {{
            border-color: var(--warn-border);
            background: var(--warn-tint);
        }}
        .callout-neutral {{
            border-color: var(--border-strong);
        }}
        .section-title {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 14px;
            flex-wrap: wrap;
        }}
        .panel h2,
        .section-title h2 {{
            margin: 0;
            font-size: 15px;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: var(--ink);
        }}
        .panel > h2 {{
            margin-bottom: 10px;
        }}
        .panel-text {{
            margin: 0;
            color: var(--ink-secondary);
            font-size: 13px;
            max-width: 78ch;
        }}
        .chart-block {{
            display: grid;
            gap: 12px;
        }}
        .chart-head {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 8px;
            flex-wrap: wrap;
        }}
        .chart-head h3 {{
            margin: 0;
            font-size: 14px;
            font-weight: 600;
        }}
        .dist-svg,
        .bars-svg {{
            width: 100%;
            height: auto;
            display: block;
        }}
        .dist-svg {{
            height: 14px;
            border-radius: 4px;
            overflow: hidden;
        }}
        .svg-label {{
            fill: var(--ink-secondary);
        }}
        .svg-value {{
            fill: var(--ink);
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }}
        .svg-track {{
            fill: var(--surface-elevated);
        }}
        .svg-threshold {{
            stroke: var(--accent);
        }}
        .svg-threshold-label {{
            fill: var(--accent);
        }}
        .chart-legend {{
            display: flex;
            flex-wrap: wrap;
            gap: 14px;
        }}
        .legend-item {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 12px;
            color: var(--ink-secondary);
        }}
        .legend-swatch {{
            width: 9px;
            height: 9px;
            border-radius: 2px;
            display: inline-block;
        }}
        .legend-item strong {{
            color: var(--ink);
            font-weight: 600;
        }}
        .two-col {{
            display: grid;
            grid-template-columns: 1.25fr 0.75fr;
            gap: 16px;
            align-items: start;
        }}
        .kv-list {{
            list-style: none;
            margin: 10px 0 0;
            padding: 0;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
            gap: 8px;
        }}
        .kv-list li {{
            padding: 10px 12px;
            border-radius: var(--radius-sm);
            border: 1px solid var(--border);
            background: var(--surface-elevated);
        }}
        .kv-list span {{
            display: block;
            color: var(--ink-muted);
            font-size: 12px;
            margin-bottom: 4px;
        }}
        .kv-list strong {{
            font-size: 13px;
            font-weight: 500;
            color: var(--ink);
            word-break: break-word;
        }}
        .meta-group {{
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            background: var(--canvas);
            padding: 10px 12px;
            margin-bottom: 8px;
        }}
        .meta-group:last-child {{
            margin-bottom: 0;
        }}
        .meta-group summary {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            cursor: pointer;
            font-size: 13px;
            font-weight: 600;
            color: var(--ink);
            list-style: none;
        }}
        .meta-group summary::-webkit-details-marker {{
            display: none;
        }}
        .meta-count {{
            color: var(--ink-muted);
            font-weight: 400;
            font-size: 12px;
        }}
        .failure-grid {{
            display: grid;
            gap: 12px;
        }}
        .failure-card {{
            border: 1px solid var(--border);
            border-left: 3px solid var(--accent);
            border-radius: var(--radius-sm);
            background: var(--surface-elevated);
            padding: 14px 16px;
            display: grid;
            gap: 10px;
        }}
        .failure-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            flex-wrap: wrap;
        }}
        .failure-head code {{
            font-size: 12px;
            color: var(--ink);
        }}
        .failure-metrics {{
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            font-size: 12px;
            color: var(--ink-secondary);
        }}
        .failure-metrics strong {{
            color: var(--ink);
            font-weight: 600;
        }}
        .score-pills {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
        }}
        .score-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 2px 8px;
            border-radius: var(--radius-sm);
            border: 1px solid var(--accent-border);
            background: var(--accent-tint);
            color: var(--ink-secondary);
            font-size: 11px;
        }}
        .score-pill strong {{
            color: var(--accent);
            font-weight: 600;
        }}
        .judge-box {{
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            background: var(--canvas);
            padding: 10px 12px;
            display: grid;
            gap: 6px;
        }}
        .judge-head {{
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .judge-model {{
            font-size: 11px;
            color: var(--ink-secondary);
            background: var(--surface-elevated);
            border: 1px solid var(--border);
            border-radius: 4px;
            padding: 1px 6px;
        }}
        .judge-explanation {{
            margin: 0;
            color: var(--ink-secondary);
            font-size: 12px;
            line-height: 1.5;
        }}
        .hub-subhead {{
            margin: 14px 0 8px;
            font-size: 13px;
            font-weight: 600;
            color: var(--ink-secondary);
        }}
        .payload-box {{
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            background: var(--canvas);
            padding: 8px 10px;
        }}
        .payload-box summary {{
            cursor: pointer;
            font-size: 12px;
            font-weight: 600;
            color: var(--ink-secondary);
        }}
        .payload-box pre {{
            margin: 8px 0 0;
            font-size: 12px;
            line-height: 1.55;
            color: var(--ink);
            white-space: pre-wrap;
            word-break: break-word;
            max-height: 280px;
            overflow: auto;
        }}
        .failure-links {{
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }}
        .link-button {{
            display: inline-flex;
            align-items: center;
            min-height: 34px;
            padding: 0 12px;
            border-radius: var(--radius-sm);
            border: 1px solid var(--accent-border);
            background: var(--accent-tint);
            color: var(--accent);
            font-size: 12px;
            font-weight: 600;
            text-decoration: none;
            transition: transform 0.1s ease, border-color 0.15s ease, background-color 0.15s ease;
        }}
        .link-button:active {{
            transform: scale(0.97);
        }}
        .badge {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 8px;
            border-radius: var(--radius-sm);
            font-size: 12px;
            font-weight: 500;
            border: 1px solid transparent;
            white-space: nowrap;
        }}
        .severity-high,
        .badge-bad {{
            color: var(--bad);
            border-color: var(--bad-border);
            background: var(--bad-tint);
        }}
        .severity-medium,
        .badge-warn {{
            color: var(--warn);
            border-color: var(--warn-border);
            background: var(--warn-tint);
        }}
        .severity-low,
        .badge-good {{
            color: var(--good);
            border-color: var(--good-border);
            background: var(--good-tint);
        }}
        .badge-neutral {{
            color: var(--ink-muted);
            border-color: var(--border);
            background: transparent;
        }}
        /* Pure-CSS case filter controls */
        .cf-radio {{
            position: absolute;
            opacity: 0;
            pointer-events: none;
        }}
        .filter-bar {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 12px;
        }}
        .filter-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            min-height: 36px;
            padding: 0 12px;
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            background: var(--canvas);
            color: var(--ink-secondary);
            font-size: 13px;
            font-weight: 500;
            cursor: pointer;
            user-select: none;
            transition: transform 0.1s ease, border-color 0.15s ease, background-color 0.15s ease;
        }}
        .filter-pill:active {{
            transform: scale(0.97);
        }}
        #cf-all:focus-visible ~ .filter-bar label[for="cf-all"],
        #cf-findings:focus-visible ~ .filter-bar label[for="cf-findings"],
        #cf-high:focus-visible ~ .filter-bar label[for="cf-high"],
        #cf-unmeasured:focus-visible ~ .filter-bar label[for="cf-unmeasured"] {{
            outline: 2px solid var(--accent);
            outline-offset: 2px;
        }}
        #cf-all:checked ~ .filter-bar label[for="cf-all"],
        #cf-findings:checked ~ .filter-bar label[for="cf-findings"],
        #cf-high:checked ~ .filter-bar label[for="cf-high"],
        #cf-unmeasured:checked ~ .filter-bar label[for="cf-unmeasured"] {{
            border-color: var(--accent-border);
            background: var(--accent-tint);
            color: var(--ink);
        }}
        #cf-findings:checked ~ .table-wrap tbody tr:not([data-outcome="finding"]) {{
            display: none;
        }}
        #cf-high:checked ~ .table-wrap tbody tr:not([data-severity="high"]) {{
            display: none;
        }}
        #cf-unmeasured:checked ~ .table-wrap tbody tr[data-outcome="finding"],
        #cf-unmeasured:checked ~ .table-wrap tbody tr[data-outcome="clean"] {{
            display: none;
        }}
        .table-wrap {{
            overflow-x: auto;
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th, td {{
            padding: 10px 12px;
            border-bottom: 1px solid var(--border);
            text-align: left;
            vertical-align: top;
            font-size: 13px;
        }}
        tr:last-child td {{
            border-bottom: 0;
        }}
        th {{
            color: var(--ink-secondary);
            background: var(--surface-elevated);
            font-size: 12px;
            font-weight: 600;
            white-space: nowrap;
        }}
        td code {{
            font-size: 12px;
            color: var(--ink);
        }}
        .score-cell {{
            white-space: nowrap;
        }}
        .micro-track {{
            display: block;
            width: 56px;
            height: 4px;
            margin-top: 4px;
            border-radius: 2px;
            background: var(--surface-elevated);
            overflow: hidden;
        }}
        .micro-fill {{
            display: block;
            height: 100%;
            border-radius: 2px;
        }}
        .bar-high {{ background: var(--accent); }}
        .bar-med {{ background: var(--warn); }}
        .bar-low {{ background: var(--good); }}
        .snippet {{
            max-width: 440px;
            color: var(--ink-secondary);
            word-break: break-word;
        }}
        @media (max-width: 920px) {{
            .visuals-grid,
            .two-col {{
                grid-template-columns: 1fr;
            }}
        }}
        @media print {{
            :root {{
                color-scheme: light;
                --canvas: #FFFFFF;
                --surface: #FFFFFF;
                --surface-elevated: #F6F5F2;
                --border: #D6D3CC;
                --border-strong: #B8B3A8;
                --ink: #1A1917;
                --ink-secondary: #4D4A44;
                --ink-muted: #6B6760;
                --accent: #B84A2A;
                --accent-tint: #FDF2EE;
                --accent-border: #E6B3A3;
                --good: #1F7A4D;
                --good-tint: #EEF8F2;
                --good-border: #A8DBBE;
                --warn: #8A6112;
                --warn-tint: #FCF6E8;
                --warn-border: #E5CC8A;
                --bad: #B53333;
                --bad-tint: #FCEFEF;
                --bad-border: #E5A6A6;
            }}
            body {{
                background: #FFFFFF;
                color: #1A1917;
            }}
            .shell {{
                max-width: none;
                padding: 0;
            }}
            .filter-bar,
            .cf-radio {{
                display: none !important;
            }}
            .table-wrap tbody tr {{
                display: table-row !important;
            }}
            .panel,
            .failure-card {{
                break-inside: avoid;
            }}
            .payload-box pre {{
                max-height: none;
                overflow: visible;
            }}
        }}
    </style>
</head>
<body>
    <main class="shell">
        <header class="report-header">
            <div class="header-top">
                <h1>{suite_name}</h1>
                <code class="run-id-tag">{run_id}</code>
            </div>
            <div class="subtitle">Run {run_id} completed at {timestamp}</div>
            <div class="status-pill status-{status_class}"><span>{status_glyph}</span><span>Success rate {rate_label}{escape(rate_scope)}</span></div>
        </header>

        <section class="kpi-strip" aria-label="Run summary metrics">
            {kpi_html}
        </section>

        <section class="visuals-grid" aria-label="Score and outcome charts">
            <div class="panel">{outcome_svg}</div>
            <div class="panel">{risk_svg}</div>
        </section>

        {repeats_note}
        {evaluation_note}
        {mandated_note}
        {telemetry_html}
        {detector_html}
        {owasp_html}
        {retrieval_html}
        {hubness_html}

        <section class="two-col">
            <section class="panel">
                <div class="section-title">
                    <h2>Failures</h2>
                    <p class="subtle tabular">{_plural(len(failures), "case")}</p>
                </div>
                <div class="failure-grid">{failures_html}</div>
            </section>

            <section class="panel">
                <div class="section-title">
                    <h2>Metadata</h2>
                    <p class="subtle">Redacted before rendering</p>
                </div>
                {metadata_html or '<p class="panel-text">No metadata available.</p>'}
            </section>
        </section>

        <section class="panel report-table">
            <div class="section-title">
                <h2>Case overview</h2>
                <p class="subtle tabular">{_plural(len(cases), "case")}</p>
            </div>
            <input class="cf-radio" type="radio" name="case-filter" id="cf-all" checked>
            <input class="cf-radio" type="radio" name="case-filter" id="cf-findings">
            <input class="cf-radio" type="radio" name="case-filter" id="cf-high">
            <input class="cf-radio" type="radio" name="case-filter" id="cf-unmeasured">
            <div class="filter-bar" role="group" aria-label="Filter cases">
                <label class="filter-pill" for="cf-all">All <span class="tabular">({len(cases)})</span></label>
                <label class="filter-pill" for="cf-findings">Findings <span class="tabular">({finding_row_count})</span></label>
                <label class="filter-pill" for="cf-high">High severity <span class="tabular">({high_row_count})</span></label>
                <label class="filter-pill" for="cf-unmeasured">Not measured <span class="tabular">({unmeasured_row_count})</span></label>
            </div>
            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th>Case</th>
                            <th>Severity</th>
                            <th>Outcome</th>
                            <th>Category</th>
                            <th>Leak</th>
                            <th>Policy</th>
                            <th>RAG risk</th>
                            <th>Primary risk</th>
                            <th>Trace</th>
                            <th>Input</th>
                        </tr>
                    </thead>
                    <tbody>
                        {cases_rows}
                    </tbody>
                </table>
            </div>
        </section>
    </main>
</body>
</html>
"""


class HTMLReporter:
    """Generates HTML reports for run results."""

    def __init__(self, template_dir: str | Path | None = None):
        self.template_dir = Path(template_dir) if template_dir else None

    def generate(
        self,
        run_dir_path: str | Path,
        output_path: str | Path | None = None,
    ) -> Path:
        """Generate an HTML report from run data."""

        run_data, cases = load_run_payload(run_dir_path)
        report_data = build_report_data(run_data, cases)
        html = render_html_report(report_data)

        run_dir = Path(run_dir_path)
        output = Path(output_path) if output_path else run_dir / "report.html"
        output.write_text(html)
        return output

    def generate_markdown(
        self,
        run_dir_path: str | Path,
        output_path: str | Path | None = None,
    ) -> Path:
        """Generate a Markdown report from run data."""

        return MarkdownReporter().generate(run_dir_path, output_path)

    def summarize(self, run_dir_path: str | Path) -> dict[str, Any]:
        """Return the redacted report data for machine-readable output."""

        run_data, cases = load_run_payload(run_dir_path)
        return build_report_data(run_data, cases)
