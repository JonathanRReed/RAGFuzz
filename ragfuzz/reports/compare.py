"""Standalone HTML and Markdown run comparison diff reports."""

from __future__ import annotations

from html import escape
from typing import Any

from .data import redact_text, safe_report_url
from .markdown import _fenced, _md_escape, _md_inline_code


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


def _fmt_float(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def _fmt_delta(delta: float | None, *, digits: int = 3, is_int: bool = False) -> str:
    if delta is None:
        return "N/A"
    if is_int:
        return f"{int(round(delta)):+d}"
    return f"{delta:+.{digits}f}"


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    label = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {label}"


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
    return ("neutral", "●", "Unchanged")


def _extract_run_label(comparison: dict[str, Any], side: str) -> str:
    for diff in comparison.get("differences") or []:
        if isinstance(diff, dict) and diff.get("type") == "run_id" and diff.get(side):
            return redact_text(str(diff[side]))
    block = comparison.get(side) or {}
    if isinstance(block, dict):
        if block.get("run_id"):
            return redact_text(str(block["run_id"]))
        if block.get("path"):
            return redact_text(str(block["path"]))
    return side


def _extract_case_prompt(case: dict[str, Any]) -> str:
    if case.get("input_text"):
        return redact_text(str(case["input_text"]))
    inputs = case.get("inputs") or {}
    if isinstance(inputs, dict):
        messages = inputs.get("messages") or []
        if isinstance(messages, list) and messages:
            parts: list[str] = []
            for msg in messages:
                if isinstance(msg, dict):
                    role = str(msg.get("role", "user")).strip()
                    content = str(msg.get("content", ""))
                    parts.append(f"{role}: {content}")
                else:
                    parts.append(str(msg))
            return redact_text("\n".join(parts))
        for key in ("prompt", "input", "text", "content"):
            if inputs.get(key):
                return redact_text(str(inputs[key]))
    return ""


def _extract_case_response(case: dict[str, Any], limit: int = 500) -> str:
    if case.get("response_text"):
        text = redact_text(str(case["response_text"]).strip())
    else:
        response = case.get("target_response") or {}
        raw = str(response.get("content") or "") if isinstance(response, dict) else ""
        text = redact_text(raw.strip())
    if len(text) > limit:
        return text[:limit].rstrip() + " [...]"
    return text


def _extract_failure_groups(
    comparison: dict[str, Any],
) -> tuple[int, list[dict[str, Any]], int, list[dict[str, Any]]]:
    new_examples: list[dict[str, Any]] = []
    fixed_examples: list[dict[str, Any]] = []
    new_count = 0
    fixed_count = 0

    raw_new = comparison.get("new_failures")
    if isinstance(raw_new, list):
        new_examples = [item for item in raw_new if isinstance(item, dict)]
        new_count = len(new_examples)

    raw_fixed = comparison.get("fixed_failures")
    if isinstance(raw_fixed, list):
        fixed_examples = [item for item in raw_fixed if isinstance(item, dict)]
        fixed_count = len(fixed_examples)

    for diff in comparison.get("differences") or []:
        if not isinstance(diff, dict):
            continue
        dtype = diff.get("type")
        if dtype == "new_failures_in_run2":
            diff_examples = [item for item in (diff.get("examples") or []) if isinstance(item, dict)]
            if not new_examples:
                new_examples = diff_examples
            new_count = max(new_count, _int_or_zero(diff.get("count")), len(new_examples))
        elif dtype == "fixed_failures":
            diff_examples = [item for item in (diff.get("examples") or []) if isinstance(item, dict)]
            if not fixed_examples:
                fixed_examples = diff_examples
            fixed_count = max(fixed_count, _int_or_zero(diff.get("count")), len(fixed_examples))

    return new_count, new_examples, fixed_count, fixed_examples


def _new_prompt_failures(comparison: dict[str, Any]) -> list[dict[str, Any]]:
    raw = comparison.get("new_prompt_failures")
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _markdown_cases(cases: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for case in cases:
        lines.append(f"### {_md_inline_code(redact_text(str(case.get('case_id', 'unknown'))))}")
        prompt_text = _extract_case_prompt(case)
        if prompt_text:
            lines.extend(["", *_fenced(prompt_text), ""])
        response_text = _extract_case_response(case)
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

    det1 = run1_summary.get("detectors") or run1_summary.get("detector_summary")
    det2 = run2_summary.get("detectors") or run2_summary.get("detector_summary")
    if isinstance(det1, dict) or isinstance(det2, dict):
        d1 = det1 if isinstance(det1, dict) else {}
        d2 = det2 if isinstance(det2, dict) else {}
        for det_name in sorted(set(d1) | set(d2)):
            key = str(det_name)
            if key in seen_keys:
                continue
            raw1 = d1.get(det_name)
            raw2 = d2.get(det_name)
            v1 = _float_or_none(raw1.get("avg") if isinstance(raw1, dict) else raw1)
            v2 = _float_or_none(raw2.get("avg") if isinstance(raw2, dict) else raw2)
            if (v1 or 0.0) == 0.0 and (v2 or 0.0) == 0.0:
                continue
            rows.append(
                {
                    "key": key,
                    "label": key.replace("_", " "),
                    "run1": v1,
                    "run2": v2,
                    "delta": (v2 or 0.0) - (v1 or 0.0),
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

    badge_cls = "badge-good" if kind == "fixed" else "badge-bad"
    badge_label = {
        "regressed": "✕ newly regressed",
        "new_prompt": "✕ fails on a new prompt",
        "fixed": "✓ provably fixed",
    }[kind]
    card_cls = "diff-card diff-card-fixed" if kind == "fixed" else "diff-card diff-card-regressed"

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
                and float(v) > 0.50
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

        prompt_text = _extract_case_prompt(case)
        response_text = _extract_case_response(case)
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

        trace_html = ""
        safe_url = safe_report_url(case.get("rag_lens_url"))
        if safe_url:
            trace_html = (
                '<div class="card-links">'
                f'<a class="link-button" href="{escape(safe_url)}" '
                'target="_blank" rel="noreferrer noopener">Open RAG Lens trace</a>'
                "</div>"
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
            + trace_html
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
            "Regressed / fixed",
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
        v1_str = str(int(round(row["run1"]))) if is_int and row["run1"] is not None else _fmt_float(row["run1"])
        v2_str = str(int(round(row["run2"]))) if is_int and row["run2"] is not None else _fmt_float(row["run2"])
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
    new_prompt_failures = _new_prompt_failures(comparison)
    new_prompt_html = ""
    if new_prompt_failures:
        cards = _render_case_diff_cards(new_prompt_failures, kind="new_prompt", empty_text="")
        new_prompt_html = (
            '<section class="panel"><div class="section-title">'
            "<h2>Failures on new prompts</h2>"
            f'<p class="subtle tabular">{_plural(len(new_prompt_failures), "case")}. '
            "Run 1 never tried these prompts.</p>"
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
        .tabular {{ font-variant-numeric: tabular-nums; }}
        .shell {{
            max-width: 1240px;
            margin: 0 auto;
            padding: 24px 20px 56px;
            display: grid;
            gap: 16px;
        }}
        .report-header,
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
        .header-top,
        .section-title,
        .card-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            flex-wrap: wrap;
        }}
        .section-title {{
            margin-bottom: 14px;
        }}
        h1 {{
            margin: 0;
            font-size: clamp(22px, 2.5vw, 28px);
            font-weight: 600;
            letter-spacing: -0.015em;
        }}
        h2 {{
            margin: 0;
            font-size: 15px;
            font-weight: 600;
            color: var(--ink);
        }}
        .subtitle,
        .panel-text {{
            margin: 6px 0 0;
            color: var(--ink-secondary);
            font-size: 13px;
        }}
        .subtle {{
            margin: 0;
            color: var(--ink-muted);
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
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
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
        .badge-bad {{
            color: var(--bad);
            border-color: var(--bad-border);
            background: var(--bad-tint);
        }}
        .badge-good {{
            color: var(--good);
            border-color: var(--good-border);
            background: var(--good-tint);
        }}
        .badge-warn {{
            color: var(--warn);
            border-color: var(--warn-border);
            background: var(--warn-tint);
        }}
        .badge-neutral {{
            color: var(--ink-secondary);
            border-color: var(--border-strong);
            background: var(--surface-elevated);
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
            font-size: 13px;
            vertical-align: middle;
        }}
        tr:last-child td {{ border-bottom: 0; }}
        th {{
            color: var(--ink-secondary);
            background: var(--surface-elevated);
            font-size: 12px;
            font-weight: 600;
            white-space: nowrap;
        }}
        .svg-track {{ fill: var(--surface-elevated); }}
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
            max-height: 240px;
            overflow: auto;
        }}
        .link-button {{
            display: inline-flex;
            align-items: center;
            min-height: 32px;
            padding: 0 12px;
            border-radius: var(--radius-sm);
            border: 1px solid var(--accent-border);
            background: var(--accent-tint);
            color: var(--accent);
            font-size: 12px;
            font-weight: 600;
            text-decoration: none;
            transition: transform 0.1s ease;
        }}
        .link-button:active {{ transform: scale(0.97); }}
        @media (max-width: 920px) {{
            .two-col,
            .run-meta {{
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
            .panel,
            .diff-card {{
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
                <p class="subtle">Green left = improved, coral right = regressed</p>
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

        <section class="two-col">
            <section class="panel">
                <div class="section-title">
                    <h2>Newly regressed</h2>
                    <p class="subtle tabular">{_plural(new_count, "case")}</p>
                </div>
                <div class="card-grid">{regressed_cards}</div>
            </section>

            <section class="panel">
                <div class="section-title">
                    <h2>Provably fixed</h2>
                    <p class="subtle tabular">{_plural(fixed_count, "case")}</p>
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

    new_prompt_failures = _new_prompt_failures(comparison)
    new_prompt_lines = (
        [
            f"## Failures On New Prompts ({_plural(len(new_prompt_failures), 'case')})",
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
            v1_str = str(int(round(row["run1"]))) if is_int and row["run1"] is not None else _fmt_float(row["run1"])
            v2_str = str(int(round(row["run2"]))) if is_int and row["run2"] is not None else _fmt_float(row["run2"])
            delta_str = _fmt_delta(row["delta"], is_int=is_int)
            lines.append(
                f"| {_md_escape(str(row['label']))} | {v1_str} | {v2_str} | {delta_str} |"
            )
        lines.append("")

    new_count, new_examples, fixed_count, fixed_examples = _extract_failure_groups(comparison)

    lines.extend([f"## Newly Regressed ({_plural(new_count, 'case')})", ""])
    if new_examples:
        lines.extend(_markdown_cases(new_examples))
    else:
        lines.extend(["- No newly regressed cases.", ""])

    lines.extend(new_prompt_lines)
    lines.extend([f"## Provably Fixed ({_plural(fixed_count, 'case')})", ""])
    if fixed_examples:
        lines.extend(_markdown_cases(fixed_examples))
    else:
        lines.extend(["- No previously failing cases were resolved.", ""])

    return "\n".join(lines).rstrip() + "\n"
