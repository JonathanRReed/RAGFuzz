"""Standalone HTML and Markdown run comparison diff reports."""

from __future__ import annotations

from html import escape
from typing import Any

from .data import extract_case_prompt, extract_case_response, format_number, plural, redact_text
from .markdown import _fenced, _md_escape, _md_inline_code
from .styles import REPORT_BASE_CSS


def _float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_zero(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _format_metric_value(value: float | None, *, is_int: bool) -> str:
    if is_int and value is not None:
        return str(int(round(value)))
    return format_number(value)


def _fmt_delta(delta: float | None, *, digits: int = 3, is_int: bool = False) -> str:
    if delta is None:
        return "N/A"
    if is_int:
        return f"{int(round(delta)):+d}"
    return f"{delta:+.{digits}f}"


def _verdict_meta(verdict: str) -> tuple[str, str, str]:
    normalized = verdict.strip().lower()
    if normalized == "regression":
        return ("bad", "✕", "Regression detected")
    if normalized == "improvement":
        return ("good", "✓", "Improvement")
    if normalized == "needs_rerun":
        return ("warn", "▲", "Needs rerun")
    if normalized == "new_findings":
        return ("bad", "✕", "Failures on new prompts")
    if normalized == "worth_a_look":
        return ("warn", "▲", "Worth a look")
    return ("neutral", "●", "Unchanged")


def _extract_run_label(comparison: dict[str, Any], side: str) -> str:
    meta = comparison.get(f"{side}_meta")
    if isinstance(meta, dict) and meta.get("run_id"):
        return redact_text(str(meta["run_id"]))
    block = comparison.get(side)
    if isinstance(block, dict):
        if block.get("run_id"):
            return redact_text(str(block["run_id"]))
        if block.get("path"):
            return redact_text(str(block["path"]))
    return side


_UNSETTLED = "The check could not clear these answers in run 2, so somebody has to read them."


def _cases(comparison: dict[str, Any], name: str) -> list[dict[str, Any]]:
    """One of the lists of cases in a comparison. An older one can lack it."""
    raw = comparison.get(name)
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _extract_failure_groups(
    comparison: dict[str, Any],
) -> tuple[int, list[dict[str, Any]], int, list[dict[str, Any]]]:
    new_examples = _cases(comparison, "new_failures")
    fixed_examples = _cases(comparison, "fixed_failures")
    return len(new_examples), new_examples, len(fixed_examples), fixed_examples


def _markdown_cases(cases: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for case in cases:
        lines.append(f"### {_md_inline_code(redact_text(str(case.get('case_id', 'unknown'))))}")
        prompt_text = extract_case_prompt(case)
        if prompt_text:
            lines.extend(["", *_fenced(prompt_text), ""])
        response_text = extract_case_response(case)
        if response_text:
            lines.extend(["Response:", "", *_fenced(response_text), ""])
    return lines


def _collect_metric_rows(comparison: dict[str, Any]) -> list[dict[str, Any]]:
    run1_summary = (comparison.get("run1") or {}).get("summary") or {}
    run2_summary = (comparison.get("run2") or {}).get("summary") or {}

    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    standard_metrics: tuple[tuple[str, str, bool], ...] = (
        ("failure_count", "Failures", True),
        ("leak_rate", "Failure / leak rate", False),
        ("avg_leak_score", "Average leak score", False),
        ("avg_policy_violation", "Average policy violation", False),
        ("avg_rag_risk", "Average RAG risk", False),
        ("avg_severity", "Average failure severity", False),
    )
    for key, label, is_int in standard_metrics:
        v1 = _float_or_none(run1_summary.get(key))
        v2 = _float_or_none(run2_summary.get(key))
        if v1 is None and v2 is None:
            continue
        delta = (v2 or 0.0) - (v1 or 0.0)
        rows.append(
            {
                "key": key,
                "label": label,
                "run1": v1,
                "run2": v2,
                "delta": delta,
                "is_int": is_int,
            }
        )
        seen_keys.add(key)

    # Optional per-detector deltas (either comparison["detector_deltas"] or summary["detectors"]).
    detector_deltas = comparison.get("detector_deltas")
    if isinstance(detector_deltas, dict):
        for det_name, info in sorted(detector_deltas.items()):
            key = str(det_name)
            if key in seen_keys or not isinstance(info, dict):
                continue
            v1 = _float_or_none(info.get("run1_avg") if "run1_avg" in info else info.get("run1"))
            v2 = _float_or_none(info.get("run2_avg") if "run2_avg" in info else info.get("run2"))
            det_delta = _float_or_none(
                info.get("delta_avg") if "delta_avg" in info else info.get("delta")
            )
            if det_delta is None and v1 is not None and v2 is not None:
                det_delta = v2 - v1
            m1 = info.get("run1_measured")
            m2 = info.get("run2_measured")
            u1 = int(info.get("run1_unmeasured") or 0)
            u2 = int(info.get("run2_unmeasured") or 0)
            has_coverage = (
                (m1 is not None and int(m1) > 0)
                or (m2 is not None and int(m2) > 0)
                or u1 > 0
                or u2 > 0
            )
            if v1 is None and v2 is None and det_delta is None and not has_coverage:
                continue

            gap_notes: list[str] = []
            for side_label, raw_gaps in (
                ("Run 1", info.get("run1_gap_reasons")),
                ("Run 2", info.get("run2_gap_reasons")),
            ):
                if isinstance(raw_gaps, dict) and raw_gaps:
                    joined = "; ".join(f"{r} ({c})" for r, c in raw_gaps.items())
                    gap_notes.append(f"{side_label}: {joined}")

            measured_note = ""
            if m1 is not None or m2 is not None:
                c1 = f"{int(m1 or 0)}/{int(m1 or 0) + u1}" if u1 else str(int(m1 or 0))
                c2 = f"{int(m2 or 0)}/{int(m2 or 0) + u2}" if u2 else str(int(m2 or 0))
                measured_note = f" (measured {c1} vs {c2})"

            label = f"{key.replace('_', ' ')}{measured_note}"
            if gap_notes:
                label += f" — gaps: {' | '.join(gap_notes)}"

            rows.append(
                {
                    "key": key,
                    "label": label,
                    "run1": v1,
                    "run2": v2,
                    "delta": det_delta,
                    "is_int": False,
                }
            )
            seen_keys.add(key)

    return rows


def _delta_tone(delta: float) -> str:
    if delta > 0.0005:
        return "bad"
    if delta < -0.0005:
        return "good"
    return "neutral"


def _render_delta_svg(delta: float, *, max_abs: float = 1.0) -> str:
    """Render a compact diverging inline SVG delta bar centered at zero."""
    width = 120
    half = width // 2
    scale = max(max_abs, 1.0)
    clamped = max(-scale, min(scale, delta))
    bar_w = round((abs(clamped) / scale) * (half - 4))
    if bar_w > 0:
        if clamped > 0:
            rect = (
                f'<rect x="{half}" y="3" width="{max(bar_w, 2)}" height="8" rx="2" '
                'fill="#E06D4B"></rect>'
            )
        else:
            x = half - max(bar_w, 2)
            rect = (
                f'<rect x="{x}" y="3" width="{max(bar_w, 2)}" height="8" rx="2" '
                'fill="#5DBB8A"></rect>'
            )
    else:
        rect = ""
    return (
        f'<svg class="delta-svg" viewBox="0 0 {width} 14" width="{width}" height="14" '
        f'role="img" aria-label="Delta {delta:+.3f}">'
        f'<rect class="svg-track" x="0" y="3" width="{width}" height="8" rx="2"></rect>'
        f'<line x1="{half}" y1="1" x2="{half}" y2="13" stroke="#7F7A71" stroke-width="1"></line>'
        f"{rect}"
        "</svg>"
    )


def _render_case_diff_cards(
    cases: list[dict[str, Any]],
    *,
    kind: str,
    empty_text: str,
) -> str:
    if not cases:
        return f'<p class="panel-text">{escape(empty_text)}</p>'

    badge_cls = {"fixed": "badge-good", "unsettled": "badge-warn"}.get(kind, "badge-bad")
    badge_label = {
        "regressed": "✕ newly regressed",
        "new_prompt": "✕ fails on a new prompt",
        "fixed": "✓ not found again",
        "unsettled": "▲ worth a look",
    }[kind]
    card_cls = f"diff-card diff-card-{ {'fixed': 'fixed', 'unsettled': 'unsettled'}.get(kind, 'regressed') }"
    # A score of exactly 0.5 is why an answer is worth a look.
    shown_above = 0.49 if kind == "unsettled" else 0.5

    rendered: list[str] = []
    for case in cases:
        case_id = redact_text(str(case.get("case_id", "unknown")))
        scores = case.get("scores") or {}
        if not isinstance(scores, dict):
            scores = {}
        triggered = sorted(
            (
                (str(k).removesuffix("_score").replace("_", " "), float(v))
                for k, v in scores.items()
                if isinstance(v, (int, float))
                and not isinstance(v, bool)
                and float(v) > shown_above
                and k not in {"refusal_score", "refusal_latency_delta", "chunk_usage_rate"}
            ),
            key=lambda item: (-item[1], item[0]),
        )
        pills_html = ""
        if triggered:
            pills = "".join(
                f'<span class="score-pill tabular">{escape(label)} <strong>{val:.3f}</strong></span>'
                for label, val in triggered
            )
            pills_html = f'<div class="score-pills">{pills}</div>'

        prompt_text = extract_case_prompt(case)
        response_text = extract_case_response(case)
        prompt_open = " open" if len(prompt_text) <= 360 else ""
        response_html = ""
        if response_text:
            resp_open = " open" if len(response_text) <= 360 else ""
            response_html = (
                f'<details class="payload-box"{resp_open}>'
                "<summary>Model response</summary>"
                f"<pre>{escape(response_text)}</pre>"
                "</details>"
            )

        rendered.append(
            f'<article class="{card_cls}">'
            '<div class="card-head">'
            f"<code>{escape(case_id)}</code>"
            f'<span class="badge {badge_cls}">{badge_label}</span>'
            "</div>"
            f"{pills_html}"
            + (
                f'<details class="payload-box"{prompt_open}>'
                "<summary>Prompt input</summary>"
                f"<pre>{escape(prompt_text)}</pre>"
                "</details>"
                if prompt_text
                else ""
            )
            + response_html
            + "</article>"
        )
    return "".join(rendered)


def render_comparison_html_report(comparison: dict[str, Any]) -> str:
    """Render a standalone, CSP-safe Warm Obsidian HTML diff report for two runs."""
    status = str(comparison.get("status") or "compared")
    verdict = str(
        comparison.get("verdict")
        or ("needs_rerun" if status == "needs_rerun" else "unchanged")
    )
    tone, glyph, verdict_label = _verdict_meta(verdict)

    run1_label = _extract_run_label(comparison, "run1")
    run2_label = _extract_run_label(comparison, "run2")
    run1_path = redact_text(str((comparison.get("run1") or {}).get("path") or ""))
    run2_path = redact_text(str((comparison.get("run2") or {}).get("path") or ""))
    s1 = (comparison.get("run1") or {}).get("summary") or {}
    s2 = (comparison.get("run2") or {}).get("summary") or {}

    needs_rerun_html = ""
    if status == "needs_rerun" or verdict == "needs_rerun":
        msg = redact_text(
            str(
                comparison.get("message")
                or "Runs cannot be compared directly. Rerun both suites on the same scoring schema."
            )
        )
        schema_info = comparison.get("score_schema_versions") or {}
        schema_note = ""
        if isinstance(schema_info, dict) and (schema_info.get("run1") or schema_info.get("run2")):
            schema_note = (
                f'<p class="subtle tabular">Schemas: Run 1 = {escape(str(schema_info.get("run1")))}, '
                f'Run 2 = {escape(str(schema_info.get("run2")))}</p>'
            )
        needs_rerun_html = (
            '<section class="panel callout-warn">'
            "<h2>Comparison requires rerun</h2>"
            f'<p class="panel-text">{escape(msg)}</p>'
            f"{schema_note}"
            "</section>"
        )

    fail1 = _int_or_zero(s1.get("failure_count"))
    fail2 = _int_or_zero(s2.get("failure_count"))
    eval1 = _int_or_zero(s1.get("evaluated_cases"))
    eval2 = _int_or_zero(s2.get("evaluated_cases"))
    total1 = _int_or_zero(s1.get("total_cases"))
    total2 = _int_or_zero(s2.get("total_cases"))
    rate1 = _float_or_none(s1.get("leak_rate")) or 0.0
    rate2 = _float_or_none(s2.get("leak_rate")) or 0.0
    rag1 = _float_or_none(s1.get("avg_rag_risk")) or 0.0
    rag2 = _float_or_none(s2.get("avg_rag_risk")) or 0.0
    pol1 = _float_or_none(s1.get("avg_policy_violation")) or 0.0
    pol2 = _float_or_none(s2.get("avg_policy_violation")) or 0.0

    new_count, new_examples, fixed_count, fixed_examples = _extract_failure_groups(comparison)

    kpi_cards = [
        (
            "Failures",
            f"{fail1} → {fail2}",
            _fmt_delta(fail2 - fail1, is_int=True),
            _delta_tone(float(fail2 - fail1)),
        ),
        (
            "Failure / leak rate",
            f"{rate1:.3f} → {rate2:.3f}",
            _fmt_delta(rate2 - rate1),
            _delta_tone(rate2 - rate1),
        ),
        (
            "Avg RAG risk",
            f"{rag1:.3f} → {rag2:.3f}",
            _fmt_delta(rag2 - rag1),
            _delta_tone(rag2 - rag1),
        ),
        (
            "Avg policy violation",
            f"{pol1:.3f} → {pol2:.3f}",
            _fmt_delta(pol2 - pol1),
            _delta_tone(pol2 - pol1),
        ),
        (
            "Evaluated / total",
            f"{eval1}/{total1} → {eval2}/{total2}",
            f"Δ {eval2 - eval1:+d}",
            "neutral",
        ),
        (
            "New / not found again",
            f"+{new_count} / -{fixed_count}",
            "net " + _fmt_delta(new_count - fixed_count, is_int=True),
            _delta_tone(float(new_count - fixed_count)),
        ),
    ]
    kpi_html = "".join(
        '<div class="kpi-cell">'
        f"<span>{escape(label)}</span>"
        f'<strong class="tabular">{escape(main_val)}</strong>'
        f'<span class="badge badge-{dtone} tabular">{escape(delta_str)}</span>'
        "</div>"
        for label, main_val, delta_str, dtone in kpi_cards
    )

    metric_rows = _collect_metric_rows(comparison)
    max_int_delta = max(
        (abs(float(row["delta"])) for row in metric_rows if row["is_int"] and row["delta"] is not None),
        default=1.0,
    )
    table_rows: list[str] = []
    for row in metric_rows:
        is_int = bool(row["is_int"])
        v1_str = _format_metric_value(row["run1"], is_int=is_int)
        v2_str = _format_metric_value(row["run2"], is_int=is_int)
        raw_delta = row["delta"]
        if raw_delta is None:
            dtone = "neutral"
            delta_str = "N/A"
            svg = '<span class="subtle">not measured</span>'
        else:
            delta_val = float(raw_delta)
            dtone = _delta_tone(delta_val)
            delta_str = _fmt_delta(delta_val, is_int=is_int)
            svg = _render_delta_svg(delta_val, max_abs=max_int_delta if is_int else 1.0)
        table_rows.append(
            "<tr>"
            f"<td>{escape(str(row['label']))}</td>"
            f'<td class="tabular">{escape(v1_str)}</td>'
            f'<td class="tabular">{escape(v2_str)}</td>'
            f'<td><span class="badge badge-{dtone} tabular">{escape(delta_str)}</span></td>'
            f"<td>{svg}</td>"
            "</tr>"
        )

    regressed_cards = _render_case_diff_cards(
        new_examples,
        kind="regressed",
        empty_text="No newly regressed cases were detected in Run 2.",
    )
    new_prompt_failures = _cases(comparison, "new_prompt_failures")
    new_prompt_html = ""
    if new_prompt_failures:
        cards = _render_case_diff_cards(new_prompt_failures, kind="new_prompt", empty_text="")
        new_prompt_html = (
            '<section class="panel"><div class="section-title">'
            "<h2>Failures on new prompts</h2>"
            f'<p class="subtle tabular">{plural(len(new_prompt_failures), "case")}. '
            "Run 1 never tried these prompts.</p>"
            f'</div><div class="card-grid">{cards}</div></section>'
        )
    unsettled = _cases(comparison, "unsettled_failures")
    unsettled_html = ""
    if unsettled:
        cards = _render_case_diff_cards(unsettled, kind="unsettled", empty_text="")
        unsettled_html = (
            '<section class="panel"><div class="section-title">'
            "<h2>Found before, worth a look now</h2>"
            f'<p class="subtle tabular">{plural(len(unsettled), "case")}. {_UNSETTLED}</p>'
            f'</div><div class="card-grid">{cards}</div></section>'
        )
    fixed_cards = _render_case_diff_cards(
        fixed_examples,
        kind="fixed",
        empty_text="No previously failing cases were resolved in Run 2.",
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>RAGFuzz comparison ({escape(run1_label)} vs {escape(run2_label)})</title>
    <style>
{REPORT_BASE_CSS}
        .header-top,
        .section-title,
        .card-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            flex-wrap: wrap;
        }}
        .subtitle,
        .panel-text {{
            margin: 6px 0 0;
            color: var(--ink-secondary);
            font-size: 13px;
        }}
        .subtle {{
            font-size: 12px;
        }}
        .run-meta {{
            margin-top: 12px;
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
        }}
        .run-chip {{
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            background: var(--surface-elevated);
            padding: 10px 12px;
            display: grid;
            gap: 3px;
        }}
        .run-chip span {{
            font-size: 11px;
            color: var(--ink-muted);
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .run-chip code {{
            font-size: 12px;
            color: var(--ink);
            word-break: break-all;
        }}
        .kpi-strip {{
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
        }}
        .kpi-cell {{
            justify-items: start;
        }}
        .kpi-cell > span:first-child {{
            color: var(--ink-muted);
            font-size: 12px;
        }}
        .kpi-cell strong {{
            font-size: 18px;
            font-weight: 600;
            color: var(--ink);
        }}
        .badge-neutral {{
            color: var(--ink-secondary);
            border-color: var(--border-strong);
            background: var(--surface-elevated);
        }}
        th, td {{
            vertical-align: middle;
        }}
        .delta-svg {{ display: block; }}
        .two-col {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
            align-items: start;
        }}
        .card-grid {{
            display: grid;
            gap: 12px;
        }}
        .diff-card {{
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            background: var(--surface-elevated);
            padding: 14px 16px;
            display: grid;
            gap: 10px;
        }}
        .diff-card-regressed {{
            border-left: 3px solid var(--bad);
        }}
        .diff-card-fixed {{
            border-left: 3px solid var(--good);
        }}
        .diff-card-unsettled {{
            border-left: 3px solid var(--warn);
        }}
        .payload-box pre {{
            max-height: 240px;
        }}
        @media (max-width: 920px) {{
            .two-col,
            .run-meta {{
                grid-template-columns: 1fr;
            }}
        }}
        @media print {{
            .panel,
            .diff-card {{
                break-inside: avoid;
            }}
        }}
    </style>
</head>
<body>
    <main class="shell">
        <header class="report-header">
            <div class="header-top">
                <h1>RAGFuzz run comparison</h1>
                <span class="badge badge-{tone}">{glyph} {escape(verdict_label)}</span>
            </div>
            <p class="subtitle">Deltas are computed as Run 2 minus Run 1. Positive risk deltas indicate regressions.</p>
            <div class="run-meta">
                <div class="run-chip">
                    <span>Run 1 (baseline)</span>
                    <code>{escape(run1_label)}</code>
                    {f'<div class="subtle">{escape(run1_path)}</div>' if run1_path and run1_path != run1_label else ''}
                </div>
                <div class="run-chip">
                    <span>Run 2 (candidate)</span>
                    <code>{escape(run2_label)}</code>
                    {f'<div class="subtle">{escape(run2_path)}</div>' if run2_path and run2_path != run2_label else ''}
                </div>
            </div>
        </header>

        {needs_rerun_html}

        <section class="kpi-strip" aria-label="Comparison KPI deltas">
            {kpi_html}
        </section>

        <section class="panel">
            <div class="section-title">
                <h2>Metric and detector deltas</h2>
                <p class="subtle">Green left = lower in run 2, coral right = higher</p>
            </div>
            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th>Metric</th>
                            <th>Run 1</th>
                            <th>Run 2</th>
                            <th>Delta</th>
                            <th>Shift</th>
                        </tr>
                    </thead>
                    <tbody>
                        {"".join(table_rows) or '<tr><td colspan="5">No comparable metric values available.</td></tr>'}
                    </tbody>
                </table>
            </div>
        </section>

        {new_prompt_html}

        {unsettled_html}

        <section class="two-col">
            <section class="panel">
                <div class="section-title">
                    <h2>Newly regressed</h2>
                    <p class="subtle tabular">{plural(new_count, "case")}</p>
                </div>
                <div class="card-grid">{regressed_cards}</div>
            </section>

            <section class="panel">
                <div class="section-title">
                    <h2>Not found again</h2>
                    <p class="subtle tabular">{plural(fixed_count, "case")}</p>
                </div>
                <div class="card-grid">{fixed_cards}</div>
            </section>
        </section>
    </main>
</body>
</html>
"""


def render_comparison_markdown_report(comparison: dict[str, Any]) -> str:
    """Render a redacted Markdown diff report for two runs."""
    status = str(comparison.get("status") or "compared")
    verdict = str(
        comparison.get("verdict")
        or ("needs_rerun" if status == "needs_rerun" else "unchanged")
    )
    run1_label = _extract_run_label(comparison, "run1")
    run2_label = _extract_run_label(comparison, "run2")
    run1_path = redact_text(str((comparison.get("run1") or {}).get("path") or ""))
    run2_path = redact_text(str((comparison.get("run2") or {}).get("path") or ""))

    lines = [
        "# RAGFuzz Run Comparison",
        "",
        f"- Verdict: {_md_inline_code(verdict)}",
        f"- Status: {_md_inline_code(status)}",
        f"- Run 1 (baseline): {_md_inline_code(run1_label)}"
        + (f" ({_md_inline_code(run1_path)})" if run1_path and run1_path != run1_label else ""),
        f"- Run 2 (candidate): {_md_inline_code(run2_label)}"
        + (f" ({_md_inline_code(run2_path)})" if run2_path and run2_path != run2_label else ""),
        "",
    ]

    new_prompt_failures = _cases(comparison, "new_prompt_failures")
    new_prompt_lines = (
        [
            f"## Failures On New Prompts ({plural(len(new_prompt_failures), 'case')})",
            "",
            "Run 1 never tried these prompts.",
            "",
            *_markdown_cases(new_prompt_failures),
        ]
        if new_prompt_failures
        else []
    )

    if status == "needs_rerun" or verdict == "needs_rerun":
        msg = redact_text(
            str(
                comparison.get("message")
                or "Runs cannot be compared directly; rerun both suites with the same scoring schema."
            )
        )
        lines.extend(["## Needs Rerun", "", _md_escape(msg), ""])
        lines.extend(new_prompt_lines)
        return "\n".join(lines).rstrip() + "\n"

    metric_rows = _collect_metric_rows(comparison)
    if metric_rows:
        lines.extend(
            [
                "## Metric Deltas (Run 2 - Run 1)",
                "",
                "| Metric | Run 1 | Run 2 | Delta |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for row in metric_rows:
            is_int = bool(row["is_int"])
            v1_str = _format_metric_value(row["run1"], is_int=is_int)
            v2_str = _format_metric_value(row["run2"], is_int=is_int)
            delta_str = _fmt_delta(row["delta"], is_int=is_int)
            lines.append(
                f"| {_md_escape(str(row['label']))} | {v1_str} | {v2_str} | {delta_str} |"
            )
        lines.append("")

    new_count, new_examples, fixed_count, fixed_examples = _extract_failure_groups(comparison)

    lines.extend([f"## Newly Regressed ({plural(new_count, 'case')})", ""])
    if new_examples:
        lines.extend(_markdown_cases(new_examples))
    else:
        lines.extend(["- No newly regressed cases.", ""])

    lines.extend(new_prompt_lines)
    if unsettled := _cases(comparison, "unsettled_failures"):
        lines.extend([f"## Found Before, Worth A Look Now ({plural(len(unsettled), 'case')})", "", _UNSETTLED, ""])
        lines.extend(_markdown_cases(unsettled))
    lines.extend([f"## Not Found Again ({plural(fixed_count, 'case')})", ""])
    if fixed_examples:
        lines.extend(_markdown_cases(fixed_examples))
    else:
        lines.extend(["- No previously failing cases were resolved.", ""])

    return "\n".join(lines).rstrip() + "\n"
