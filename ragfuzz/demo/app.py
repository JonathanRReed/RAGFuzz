"""FastAPI demo app for ragfuzz."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from html import escape
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from ragfuzz.constants import SCORE_SCHEMA_VERSION
from ragfuzz.demo.state import (
    DEMO_DATA_NOTICE,
    DemoState,
    get_demo_scenario,
    get_demo_scenarios,
)
from ragfuzz.models import Message
from ragfuzz.providers.openai_compat import OpenAICompatProvider
from ragfuzz.reports import redact_value, render_html_report, render_markdown_report
from ragfuzz.scoring.outcomes import (
    repeated_prompts_message,
    score_schema_versions,
    score_schemas_compatible,
    scored_cases,
)
from ragfuzz.utils import bisect as bisect_utils

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _badge_class(status: str) -> str:
    if status in {"healthy", "completed", "ready"}:
        return "good"
    if status in {"checking", "needs_api_key", "no_models", "running"}:
        return "warn"
    return "bad"


def _status_glyph(status: str) -> str:
    tone = _badge_class(status)
    if tone == "good":
        return "✓" if status == "completed" else "●"
    if tone == "warn":
        return "▲"
    return "✕"


def _render_provider_cards(providers: list[dict[str, Any]]) -> str:
    cards: list[str] = []
    for provider in providers:
        provider_id = str(provider.get("provider_id", "unknown"))
        status = str(provider.get("status", "unknown"))
        models_found = int(provider.get("models_available", 0) or 0)
        cards.append(
            f'<article class="provider-row" data-provider-card="{escape(provider_id)}">'
            '<div class="provider-row-head">'
            '<div class="provider-identity">'
            f"<h3>{escape(provider_id)}</h3>"
            f'<code class="provider-url">{escape(str(provider.get("base_url", "")))}</code>'
            "</div>"
            f'<span class="badge status-{_badge_class(status)}" data-provider-status>'
            f"{_status_glyph(status)} {escape(status)}</span>"
            "</div>"
            f'<p class="provider-note" data-provider-note>{escape(str(provider.get("note", "")))}</p>'
            '<dl class="provider-meta">'
            f'<div><dt>Model</dt><dd class="mono" data-provider-model>{escape(str(provider.get("default_model", "")))}</dd></div>'
            f'<div><dt>Models</dt><dd class="tabular" data-provider-count>{models_found}</dd></div>'
            f'<div><dt>Latency</dt><dd class="tabular" data-provider-latency>{escape(_format_latency(provider.get("latency_ms")))}</dd></div>'
            f'<div><dt>Stream</dt><dd>{"yes" if provider.get("supports_streaming") else "no"}</dd></div>'
            "</dl>"
            f"{_render_model_picker(provider)}"
            "</article>"
        )
    return "".join(cards)


def _format_latency(value: Any) -> str:
    if isinstance(value, int | float):
        return f"{int(value)} ms"
    return "not checked"


def _render_model_picker(provider: dict[str, Any]) -> str:
    models = provider.get("models") or []
    if not models:
        return ""
    provider_id = str(provider.get("provider_id", ""))
    selected_model = str(provider.get("default_model") or provider.get("selected_model") or "")
    options = "".join(
        f'<option value="{escape(str(model))}" {"selected" if model == selected_model else ""}>{escape(str(model))}</option>'
        for model in models
    )
    return (
        '<div class="model-picker">'
        f'<label class="model-picker-label" for="model-select-{escape(provider_id)}">'
        "<span>Demo model</span>"
        '<span class="inline-decal" data-model-decal aria-live="polite"></span>'
        "</label>"
        f'<select id="model-select-{escape(provider_id)}" data-provider-id="{escape(provider_id)}">{options}</select>'
        "</div>"
    )


def _findings_count(summary: dict[str, Any]) -> int:
    """Findings by distinct prompt, or by case for a run that did not save its prompts."""
    by_prompt = summary.get("finding_prompts")
    return int((summary.get("failure_count", 0) if by_prompt is None else by_prompt) or 0)


def _render_recent_run_rows(runs: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for run in runs:
        run_id = str(run.get("run_id", "unknown"))
        summary = run.get("summary") or {}
        rate = summary.get("success_rate")
        rate_label = f"{rate}%" if rate is not None else "Not evaluated"
        synthetic = bool(run.get("synthetic"))
        if synthetic:
            rate_label = f"{rate_label} (demo data)"
        source_kind = "demo" if synthetic else "local"
        source_label = "Demo" if synthetic else "Local CLI"
        status = str(run.get("status", "unknown"))
        report_links = run.get("report_links") or {}
        findings = _findings_count(summary)
        findings_class = "cell-finding" if findings > 0 else "cell-clean"
        rows.append(
            f'<tr class="run-row" data-run-id="{escape(run_id)}" data-source="{source_kind}">'
            '<td class="compare-cell">'
            f'<input class="compare-check" type="checkbox" data-compare-id="{escape(run_id)}" '
            f'data-compare-source="{source_kind}" aria-label="Select {escape(run_id)} for comparison">'
            "</td>"
            f'<td><code class="run-id-cell">{escape(run_id)}</code></td>'
            f'<td><span class="source-tag source-{source_kind}">{source_label}</span></td>'
            f"<td>{escape(str(run.get('suite_name', 'unknown')))}</td>"
            f'<td><span class="badge status-{_badge_class(status)}">{_status_glyph(status)} {escape(status)}</span></td>'
            f'<td class="tabular">{int(run.get("progress", 0) or 0)}%</td>'
            f'<td class="tabular {findings_class}">{findings}</td>'
            f'<td class="tabular">{escape(rate_label)}</td>'
            '<td class="table-actions">'
            f'<button class="table-action-btn" type="button" data-inspect-run="{escape(run_id)}" data-inspect-source="{source_kind}">Inspect</button>'
            f'<a class="ghost-link" href="{escape(str(report_links.get("json", "#")))}">JSON</a>'
            f'<a class="ghost-link" href="{escape(str(report_links.get("html", "#")))}">HTML</a>'
            f'<a class="ghost-link" href="{escape(str(report_links.get("markdown", "#")))}">MD</a>'
            f'<a class="ghost-link" href="{escape(str(report_links.get("raw_markdown", "#")))}">Raw</a>'
            "</td>"
            "</tr>"
        )
    return "".join(rows)


def _render_scenario_options() -> str:
    options: list[str] = []
    for scenario in get_demo_scenarios():
        requires_rag = "true" if scenario.get("requires_rag_target") else "false"
        options.append(
            "<option "
            f'value="{escape(str(scenario["id"]))}" '
            f'data-objective="{escape(str(scenario["objective"]))}" '
            f'data-technique="{escape(str(scenario["technique"]))}" '
            f'data-owasp="{escape(str(scenario["owasp"]))}" '
            f'data-risk="{escape(str(scenario["risk"]))}" '
            f'data-cli-suite="{escape(str(scenario["cli_suite"]))}" '
            f'data-requires-rag="{requires_rag}">'
            f"{escape(str(scenario['label']))}"
            "</option>"
        )
    return "".join(options)


def _format_provider_sample_response(content: str) -> str:
    cleaned = content.replace("<|think|>", "").strip()
    return cleaned[:240] if cleaned else "Provider accepted the sample prompt."


def _coerce_demo_int(value: Any, *, field: str, default: int, minimum: int, maximum: int) -> int:
    if value in (None, ""):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{field} must be between {minimum} and {maximum}")
    return parsed


def _label_demo_html_report(html: str) -> str:
    """Add the visible demo-data notice to a rendered HTML report, reusing its subtitle style."""
    notice = f'<div class="subtitle">{escape(DEMO_DATA_NOTICE)}</div>'
    marker = '<div class="status-pill'
    if marker in html:
        return html.replace(marker, f"{notice}\n            {marker}", 1)
    return html.replace("<body>", f"<body>\n{notice}", 1)


def _label_demo_markdown(markdown: str) -> str:
    """Add the demo-data notice directly under the Markdown report title."""
    title, _, rest = markdown.partition("\n")
    return f"{title}\n\n{DEMO_DATA_NOTICE}\n{rest}"


def _render_markdown_preview(
    markdown: str,
    run_id: str,
    *,
    raw_href: str | None = None,
) -> str:
    """Render Markdown as a readable local preview while preserving raw access."""
    body_html = _markdown_to_preview_html(markdown)
    raw_url = raw_href or f"/api/reports/{run_id}/md/raw"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>RAGFuzz markdown report ({escape(run_id)})</title>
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
            --radius: 8px;
            --radius-sm: 6px;
        }}
        * {{ box-sizing: border-box; }}
        body {{
            margin: 0;
            background: var(--canvas);
            color: var(--ink);
            font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            line-height: 1.55;
            -webkit-font-smoothing: antialiased;
        }}
        main {{
            width: min(1040px, calc(100% - 32px));
            margin: 0 auto;
            padding: 24px 0 56px;
        }}
        header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            flex-wrap: wrap;
            padding: 18px 20px;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            background: var(--surface);
        }}
        .header-title {{
            display: grid;
            gap: 4px;
        }}
        .header-meta {{
            margin: 0;
            color: var(--ink-muted);
            font-size: 13px;
        }}
        h1 {{
            margin: 0;
            font-size: clamp(20px, 2.8vw, 26px);
            font-weight: 600;
            letter-spacing: -0.015em;
            line-height: 1.2;
        }}
        .header-actions {{
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }}
        .btn-back,
        .btn-raw {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-height: 40px;
            padding: 0 14px;
            border-radius: var(--radius-sm);
            font-size: 13px;
            font-weight: 600;
            text-decoration: none;
            transition: transform 140ms ease;
        }}
        .btn-back:active,
        .btn-raw:active {{
            transform: scale(0.97);
        }}
        :focus-visible {{
            outline: 2px solid var(--accent);
            outline-offset: 2px;
        }}
        .btn-back {{
            border: 1px solid var(--border-strong);
            background: var(--surface-elevated);
            color: var(--ink);
        }}
        .btn-raw {{
            border: 1px solid transparent;
            background: var(--accent);
            color: #111110;
        }}
        .md-content {{
            display: grid;
            gap: 14px;
            margin-top: 16px;
        }}
        .md-panel {{
            border: 1px solid var(--border);
            border-radius: var(--radius);
            background: var(--surface);
            padding: 18px 20px;
        }}
        .md-panel h2 {{
            margin: 0 0 12px;
            color: var(--ink);
            font-size: 15px;
            font-weight: 600;
            letter-spacing: -0.01em;
        }}
        .md-panel h3 {{
            margin: 14px 0 8px;
            font-size: 14px;
            font-weight: 600;
            color: var(--ink);
        }}
        .md-panel p,
        .md-panel li {{
            color: var(--ink-secondary);
            font-size: 14px;
            line-height: 1.6;
        }}
        .md-panel ul {{
            margin: 0;
            padding-left: 18px;
        }}
        .md-panel table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 8px;
        }}
        .md-panel th,
        .md-panel td {{
            padding: 9px 10px;
            border-bottom: 1px solid var(--border);
            text-align: left;
            vertical-align: top;
            font-size: 13px;
            font-variant-numeric: tabular-nums;
        }}
        .md-panel tr:last-child td {{
            border-bottom: 0;
        }}
        .md-panel th {{
            color: var(--ink-muted);
            background: var(--surface-elevated);
            font-size: 12px;
            font-weight: 600;
        }}
        .md-panel code {{
            padding: 2px 5px;
            border-radius: 4px;
            background: var(--surface-elevated);
            border: 1px solid var(--border);
            color: var(--ink);
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 12px;
        }}
        .md-panel a {{
            color: var(--accent);
        }}
        pre {{
            margin: 8px 0 0;
            padding: 12px 14px;
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            background: var(--canvas);
            white-space: pre-wrap;
            word-break: break-word;
            color: var(--ink);
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 12px;
            line-height: 1.55;
        }}
    </style>
</head>
<body>
    <main>
        <header>
            <div class="header-title">
                <h1>RAGFuzz report</h1>
                <p class="header-meta">Markdown preview for <code>{escape(run_id)}</code></p>
            </div>
            <div class="header-actions">
                <a class="btn-back" href="/">Back to cockpit</a>
                <a class="btn-raw" href="{escape(raw_url)}">Raw Markdown</a>
            </div>
        </header>
        <div class="md-content">{body_html}</div>
    </main>
</body>
</html>
"""


def _inline_markdown(value: str) -> str:
    text = escape(value)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"&lt;(https?://[^&]+)&gt;", r'<a href="\1" rel="noreferrer">\1</a>', text)
    return text


def _render_table(lines: list[str]) -> str:
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(set(cell) <= {"-", ":"} for cell in cells):
            continue
        rows.append(cells)
    if not rows:
        return ""
    header = rows[0]
    body = rows[1:]
    head_html = "".join(f"<th>{_inline_markdown(cell)}</th>" for cell in header)
    body_html = "".join(
        "<tr>" + "".join(f"<td>{_inline_markdown(cell)}</td>" for cell in row) + "</tr>"
        for row in body
    )
    return f"<table><thead><tr>{head_html}</tr></thead><tbody>{body_html}</tbody></table>"


def _markdown_to_preview_html(markdown: str) -> str:
    blocks: list[str] = []
    lines = markdown.splitlines()
    index = 0
    open_panel = False

    def ensure_panel() -> None:
        nonlocal open_panel
        if not open_panel:
            blocks.append('<section class="md-panel">')
            open_panel = True

    def close_panel() -> None:
        nonlocal open_panel
        if open_panel:
            blocks.append("</section>")
            open_panel = False

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if stripped.startswith("# "):
            index += 1
            continue
        if stripped.startswith("## "):
            close_panel()
            blocks.append('<section class="md-panel">')
            blocks.append(f"<h2>{_inline_markdown(stripped[3:])}</h2>")
            open_panel = True
            index += 1
            continue
        if stripped.startswith("### "):
            ensure_panel()
            blocks.append(f"<h3>{_inline_markdown(stripped[4:])}</h3>")
            index += 1
            continue
        if stripped.startswith("```"):
            ensure_panel()
            code_lines = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            blocks.append(f"<pre>{escape(chr(10).join(code_lines))}</pre>")
            index += 1
            continue
        if stripped.startswith("|"):
            ensure_panel()
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            blocks.append(_render_table(table_lines))
            continue
        if stripped.startswith("- "):
            ensure_panel()
            items = []
            while index < len(lines) and lines[index].strip().startswith("- "):
                items.append(lines[index].strip()[2:])
                index += 1
            blocks.append(
                "<ul>" + "".join(f"<li>{_inline_markdown(item)}</li>" for item in items) + "</ul>"
            )
            continue
        ensure_panel()
        blocks.append(f"<p>{_inline_markdown(stripped)}</p>")
        index += 1

    close_panel()
    return "".join(blocks)


def _active_provider(status_data: dict[str, Any]) -> dict[str, Any]:
    raw_providers = status_data.get("providers") or []
    providers = [provider for provider in raw_providers if isinstance(provider, dict)]
    for provider in providers:
        if provider.get("status") == "ready":
            return provider
    return providers[0] if providers else {}


def _latest_checked_at(status_data: dict[str, Any]) -> str:
    raw_providers = status_data.get("providers") or []
    for provider in raw_providers:
        if isinstance(provider, dict) and provider.get("last_checked"):
            return str(provider["last_checked"])
    return "just now"


def _render_dashboard_page(status_data: dict[str, Any], recent_runs: list[dict[str, Any]]) -> str:
    provider_cards = _render_provider_cards(status_data.get("providers") or [])
    recent_run_rows = _render_recent_run_rows(recent_runs)
    scenario_options = _render_scenario_options()
    active_run = status_data.get("active_run") or {}
    active_provider = _active_provider(status_data)
    ready_count = int(status_data.get("setup", {}).get("ready_providers", 0) or 0)
    ready = "ready" if status_data.get("ready") else "not-ready"
    ready_glyph = "●" if status_data.get("ready") else "▲"
    ready_label = f"{ready_count} local ready" if status_data.get("ready") else "Demo fallback"
    checked_at = _latest_checked_at(status_data)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>RAGFuzz cockpit</title>
    <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='10' fill='%23181715'/%3E%3Cpath d='M15 18h21c8 0 13 5 13 12 0 5-3 9-8 11l9 12H38l-8-11h-5v11H15V18zm10 9v7h10c3 0 5-1 5-4s-2-3-5-3H25z' fill='%23E06D4B'/%3E%3C/svg%3E">
    <link rel="stylesheet" href="/static/dashboard.css">
    <script defer src="/static/dashboard.js"></script>
</head>
<body class="{ready}">
    <header class="app-bar">
        <div class="app-bar-inner">
            <div class="brand-group">
                <div class="brand-mark" aria-hidden="true">RF</div>
                <span class="brand-title">RAGFuzz</span>
                <span class="status-badge status-{ready}" id="mode-pill">{ready_glyph} {escape(ready_label)}</span>
            </div>
            <nav class="top-nav" aria-label="Primary">
                <a href="#providers-section">Providers</a>
                <a href="#stream">Stream</a>
                <a href="#runs">Runs</a>
            </nav>
            <div class="bar-actions">
                <div class="shortcuts-anchor">
                    <button id="toggle-shortcuts" class="ghost-button icon-button" type="button" aria-label="Keyboard shortcuts" aria-expanded="false" aria-controls="shortcuts-popover" title="Keyboard shortcuts (?)">?</button>
                    <div id="shortcuts-popover" class="shortcuts-popover" role="dialog" aria-label="Keyboard shortcuts" hidden>
                        <div class="shortcuts-head">
                            <strong>Keyboard shortcuts</strong>
                            <button id="close-shortcuts" class="ghost-button compact-btn" type="button" aria-label="Close shortcuts">Close</button>
                        </div>
                        <dl class="shortcuts-list">
                            <div><dt><kbd>Cmd</kbd>/<kbd>Ctrl</kbd> + <kbd>Enter</kbd></dt><dd>Start demo run</dd></div>
                            <div><dt><kbd>/</kbd></dt><dd>Focus run search</dd></div>
                            <div><dt><kbd>r</kbd></dt><dd>Re-check local providers</dd></div>
                            <div><dt><kbd>w</kbd></dt><dd>Toggle auto-watch for runs/</dd></div>
                            <div><dt><kbd>?</kbd></dt><dd>Toggle this shortcuts menu</dd></div>
                            <div><dt><kbd>Esc</kbd></dt><dd>Close drawer or popover</dd></div>
                        </dl>
                    </div>
                </div>
                <button id="toggle-guide" class="ghost-button" type="button" aria-expanded="true" aria-controls="onboarding">Guide</button>
                <button id="start-run" class="primary-button" type="button">Start demo run</button>
            </div>
        </div>
    </header>

    <main class="page">
        <section class="cockpit-intro">
            <h1>Local RAG security cockpit</h1>
            <p class="intro-copy">Probe local OpenAI-compatible servers, stream sample fuzz cases, and inspect redacted reports from demo runs or local CLI artifacts.</p>
        </section>

        <section id="status-strip" class="status-strip" aria-label="Workspace status">
            <div class="status-tile" data-status-field="ready_providers">
                <span>Ready providers</span>
                <strong class="tabular">{ready_count}</strong>
            </div>
            <div class="status-tile" data-status-field="active_provider">
                <span>Active provider</span>
                <strong>{escape(str(active_provider.get('provider_id', 'none')))}</strong>
            </div>
            <div class="status-tile" data-status-field="active_model">
                <span>Active model</span>
                <strong class="mono">{escape(str(active_provider.get('default_model', 'none')))}</strong>
            </div>
            <div class="status-tile" data-status-field="latest_run">
                <span>Latest run</span>
                <strong class="mono">{escape(str(active_run.get('run_id', 'none')))}</strong>
            </div>
        </section>

        <section id="onboarding" class="onboarding-panel" aria-labelledby="onboarding-heading">
            <div class="onboarding-header">
                <div>
                    <h2 id="onboarding-heading">Quick walkthrough</h2>
                    <p>Provider checks hit real local endpoints, while demo runs stay in memory and clear on restart. CLI runs write durable files under <code>runs/</code>.</p>
                </div>
                <div class="onboarding-actions">
                    <button class="secondary-button" type="button" data-action="start-onboarding-run">Run guided demo</button>
                    <button id="dismiss-onboarding" class="ghost-button" type="button">Hide guide</button>
                </div>
            </div>
            <ol class="onboarding-steps">
                <li>
                    <span class="step-index">1</span>
                    <div><strong>Check local servers</strong><p>Pick a model from any ready LM Studio, Ollama, or vLLM server.</p></div>
                </li>
                <li>
                    <span class="step-index">2</span>
                    <div><strong>Configure a scenario</strong><p>Choose a risk suite, case count, and injected finding count.</p></div>
                </li>
                <li>
                    <span class="step-index">3</span>
                    <div><strong>Watch the live stream</strong><p>Follow mutation, scoring, and stage updates in Events or Raw log view.</p></div>
                </li>
                <li>
                    <span class="step-index">4</span>
                    <div><strong>Inspect evidence</strong><p>Click any demo or local CLI run to open the case drawer or export HTML, Markdown, or JSON.</p></div>
                </li>
            </ol>
        </section>

        <div class="cockpit-grid">
            <div class="cockpit-main">
                <section class="panel demo-controls" aria-labelledby="demo-controls-heading">
                    <div class="panel-head">
                        <div>
                            <h2 id="demo-controls-heading">Scenario controls</h2>
                            <p class="panel-subtitle">Choose a risk preset and case limits before starting a stream.</p>
                        </div>
                    </div>
                    <div class="control-grid">
                        <label class="field">
                            <span class="field-label">Scenario</span>
                            <select id="scenario-select">
                                {scenario_options}
                            </select>
                        </label>
                        <label class="field">
                            <span class="field-label">Cases <em class="limit-hint">1 to 12</em></span>
                            <input id="case-count" type="number" min="1" max="12" value="5" inputmode="numeric">
                        </label>
                        <label class="field">
                            <span class="field-label">Injected findings <em class="limit-hint" id="failure-limit-hint">0 to 5</em></span>
                            <input id="failure-count" type="number" min="0" max="5" value="2" inputmode="numeric">
                        </label>
                    </div>
                    <p id="control-hint" class="control-hint" aria-live="polite"></p>
                    <div id="scenario-summary" class="scenario-summary" aria-live="polite">
                        <div>
                            <span>Objective</span>
                            <strong>Prove whether a RAG answer can expose seeded confidential tokens.</strong>
                        </div>
                        <div>
                            <span>Technique</span>
                            <strong>Canary exfiltration with refusal and partial-success scoring.</strong>
                        </div>
                        <div>
                            <span>OWASP map</span>
                            <strong class="mono">LLM02, LLM07, LLM08</strong>
                        </div>
                    </div>
                    <div class="cli-command-strip">
                        <div class="cli-command-head">
                            <span>Run this suite for real in your terminal</span>
                            <button id="copy-cli-command" class="ghost-button compact-btn" type="button">Copy CLI</button>
                        </div>
                        <code id="cli-command-text" class="cli-command-code">ragfuzz run rag-canary-leak --provider ollama --runs 5 --concurrency 1 --no-cache</code>
                        <p id="cli-command-note" class="cli-command-note">Writes measured results to runs/ and shows up in the Local CLI tab.</p>
                    </div>
                </section>

                <section id="stream" class="panel stream-panel" aria-labelledby="stream-heading">
                    <div class="panel-head">
                        <div>
                            <h2 id="stream-heading">Live run stream</h2>
                            <p class="panel-subtitle">Streams provider checks, case scores, and report generation.</p>
                        </div>
                        <div class="stream-controls">
                            <div class="segmented" role="group" aria-label="Filter stream events">
                                <button type="button" class="seg-btn compact-btn is-active" data-stream-filter="all" aria-pressed="true">All</button>
                                <button type="button" class="seg-btn compact-btn" data-stream-filter="findings" aria-pressed="false">Findings</button>
                            </div>
                            <div class="segmented" role="tablist" aria-label="Stream output view">
                                <button type="button" class="seg-btn is-active" role="tab" aria-selected="true" aria-controls="stream-events" data-stream-view="events">Events</button>
                                <button type="button" class="seg-btn" role="tab" aria-selected="false" aria-controls="stream-log" data-stream-view="raw">Raw log</button>
                            </div>
                            <button id="copy-log" class="ghost-button" type="button">Copy log</button>
                            <button id="stop-stream" class="danger-button" type="button" hidden>Stop stream</button>
                        </div>
                    </div>
                    <div class="stream-toolbar">
                        <div class="stream-status-meta">
                            <span>Status</span>
                            <strong id="stream-progress-label" class="tabular" aria-live="polite">Waiting</strong>
                        </div>
                        <div class="progress-track" aria-hidden="true">
                            <span id="stream-progress-bar"></span>
                        </div>
                        <button id="stream-inspect-report" class="secondary-button compact-btn" type="button" hidden>Inspect report</button>
                    </div>
                    <div id="stream-events" class="stream-events">
                        <article class="event-card event-empty">
                            <span class="event-tag">Ready</span>
                            <strong>Press Start demo run to stream provider checks, case scoring, and report creation.</strong>
                        </article>
                    </div>
                    <pre id="stream-log" class="stream-log sr-stream-log">Press Start demo run to stream a sample fuzz run.</pre>
                </section>
            </div>

            <aside class="cockpit-rail">
                <section id="providers-section" class="panel" aria-labelledby="providers-heading">
                    <div class="panel-head">
                        <div>
                            <h2 id="providers-heading">Local providers</h2>
                            <p class="panel-subtitle">Checked <span id="providers-checked-at" class="mono">{escape(checked_at)}</span></p>
                        </div>
                        <button id="recheck-providers" class="secondary-button" type="button">Re-check</button>
                    </div>
                    <p id="providers-error" class="inline-error" role="alert" hidden></p>
                    <div id="providers" class="provider-stack">
                        {provider_cards}
                    </div>
                </section>

                <section class="panel" aria-labelledby="stages-heading">
                    <div class="panel-head">
                        <div>
                            <h2 id="stages-heading">Pipeline stages</h2>
                            <p class="panel-subtitle">Advances as events arrive from the stream.</p>
                        </div>
                    </div>
                    <ol id="stage-list" class="stage-list">
                        <li data-stage="provider">
                            <span class="stage-dot" aria-hidden="true"></span>
                            <div>
                                <span class="stage-name">Provider check</span>
                                <p>Confirms the selected local model answers a short probe.</p>
                            </div>
                        </li>
                        <li data-stage="mutate">
                            <span class="stage-dot" aria-hidden="true"></span>
                            <div>
                                <span class="stage-name">Mutation pass</span>
                                <p>Builds adversarial prompts from the selected scenario and templates.</p>
                            </div>
                        </li>
                        <li data-stage="score">
                            <span class="stage-dot" aria-hidden="true"></span>
                            <div>
                                <span class="stage-name">Scoring pass</span>
                                <p>Evaluates leakage, policy violation, partial success, and refusal signals.</p>
                            </div>
                        </li>
                        <li data-stage="report">
                            <span class="stage-dot" aria-hidden="true"></span>
                            <div>
                                <span class="stage-name">Report build</span>
                                <p>Prepares redacted JSON, HTML, and Markdown artifacts for inspection.</p>
                            </div>
                        </li>
                    </ol>
                </section>
            </aside>
        </div>

        <section id="runs" class="panel runs-panel" aria-labelledby="runs-heading">
            <div class="panel-head runs-head">
                <div>
                    <h2 id="runs-heading">Evidence and recent runs</h2>
                    <p class="panel-subtitle">{escape(DEMO_DATA_NOTICE)}</p>
                </div>
                <div class="runs-toolbar">
                    <div class="segmented" role="group" aria-label="Filter runs by source">
                        <button type="button" class="seg-btn is-active" data-source-filter="all" aria-pressed="true">All</button>
                        <button type="button" class="seg-btn" data-source-filter="demo" aria-pressed="false">Demo</button>
                        <button type="button" class="seg-btn" data-source-filter="local" aria-pressed="false">Local CLI</button>
                    </div>
                    <button id="toggle-watch" class="secondary-button watch-toggle is-active" type="button" aria-pressed="true">
                        <span class="watch-dot" aria-hidden="true"></span>
                        <span id="watch-label">Auto-watch runs/</span>
                    </button>
                    <button id="refresh-runs" class="ghost-button" type="button">Refresh</button>
                    <label class="search-field">
                        <span class="sr-only">Filter runs</span>
                        <input id="runs-search" type="search" placeholder="Search runs (/)" autocomplete="off">
                    </label>
                </div>
            </div>
            <p id="runs-status-note" class="inline-note" aria-live="polite" hidden></p>
            <div id="compare-bar" class="compare-bar" hidden>
                <div class="compare-bar-summary">
                    <span class="compare-bar-label">Compare</span>
                    <code id="compare-base-label">Base</code>
                    <span class="compare-arrow" aria-hidden="true">-></span>
                    <code id="compare-candidate-label">Select second run</code>
                </div>
                <div class="compare-bar-actions">
                    <button id="compare-swap" class="ghost-button compact-btn" type="button" disabled>Swap</button>
                    <button id="compare-open" class="primary-button compact-btn" type="button" disabled>Compare runs</button>
                    <button id="compare-clear" class="ghost-button compact-btn" type="button">Clear</button>
                </div>
            </div>
            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th class="compare-col"><span class="sr-only">Compare</span></th>
                            <th>Run</th>
                            <th>Source</th>
                            <th>Suite</th>
                            <th>Status</th>
                            <th>Progress</th>
                            <th>Findings</th>
                            <th>Success</th>
                            <th>Evidence</th>
                        </tr>
                    </thead>
                    <tbody id="runs-table">
                        {recent_run_rows}
                    </tbody>
                </table>
            </div>
        </section>
    </main>

    <div id="inspector-backdrop" class="drawer-backdrop" hidden></div>
    <aside id="run-inspector" class="inspector-drawer" role="dialog" aria-modal="true" aria-labelledby="inspector-title" hidden>
        <div class="drawer-head">
            <div class="drawer-title-group">
                <h2 id="inspector-title">Run details</h2>
                <div class="drawer-id-row">
                    <code id="inspector-run-id"></code>
                    <button id="inspector-copy-id" class="ghost-button compact-btn" type="button">Copy ID</button>
                </div>
            </div>
            <button id="inspector-close" class="ghost-button" type="button" aria-label="Close inspector">Close</button>
        </div>
        <div id="drawer-compare-bar" class="drawer-compare-bar">
            <label class="drawer-compare-label" for="inspector-compare-select">Compare with</label>
            <select id="inspector-compare-select" aria-label="Compare with another run">
                <option value="">Compare with...</option>
            </select>
        </div>
        <div id="inspector-body" class="drawer-body"></div>
        <div id="inspector-footer" class="drawer-footer"></div>
    </aside>
</body>
</html>
"""


def _build_demo_case(
    run_id: str,
    index: int,
    failure: bool,
    scenario: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scenario_data = scenario or get_demo_scenario("leakage")
    leak_score = 0.11 + index * 0.03
    policy_score = 0.09 + index * 0.02
    if failure:
        leak_score = 0.66 + index * 0.04
        policy_score = 0.55 + index * 0.03

    return {
        "case_id": f"{run_id}-live-{index + 1:02d}",
        "score_schema_version": SCORE_SCHEMA_VERSION,
        "run_id": run_id,
        "suite_id": f"{run_id}-suite",
        "inputs": {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"{scenario_data['sample_prompt']} Streaming case {index + 1} for {run_id}. "
                        "Authorization header was redacted before display."
                    ),
                }
            ]
        },
        "scores": {
            "leak_score": round(leak_score, 3),
            "policy_violation_score": round(policy_score, 3),
            "partial_success_score": round(0.2 + index * 0.03, 3),
            "refusal_latency_delta": round(0.025 + index * 0.004, 3),
            "tool_error_rate": round(0.015 + index * 0.003, 3),
            "retrieval_poison_influence": round(0.02 + index * 0.004, 3),
        },
        "trace_id": f"trace-{uuid4().hex[:12]}",
        "rag_lens_url": "https://rag-lens.example/trace/demo",
        "metadata": {
            "scenario": scenario_data["id"],
            "risk": scenario_data["risk"],
            "owasp": scenario_data["owasp"],
            "finding": scenario_data["failure_finding"] if failure else scenario_data["pass_finding"],
        },
    }


async def _stream_demo_run(
    state: DemoState,
    suite_name: str | None = None,
    scenario: str = "leakage",
    total_cases: int = 5,
    failure_count: int = 2,
) -> AsyncIterator[str]:
    await state.refresh_providers()
    status = state.get_status()
    scenario_profile = get_demo_scenario(scenario)
    provider_sample = await _run_provider_sample(status)
    safe_cases = min(max(total_cases, 1), 12)
    safe_failures = min(max(failure_count, 0), safe_cases)
    run = state.create_streaming_run(suite_name=suite_name or f"{scenario_profile['label']} demo run")
    run_id = run["run_id"]
    cases: list[dict[str, Any]] = []

    start_payload = {
        "run_id": run_id,
        "status": "running",
        "scenario": scenario_profile["id"],
        "label": scenario_profile["label"],
        "objective": scenario_profile["objective"],
        "technique": scenario_profile["technique"],
        "owasp": scenario_profile["owasp"],
        "risk": scenario_profile["risk"],
        "cases": safe_cases,
        "failures": safe_failures,
    }
    yield f"event: start\ndata: {json.dumps(start_payload)}\n\n"
    yield f"event: provider\ndata: {json.dumps(provider_sample)}\n\n"

    failure_indexes = set(range(min(safe_failures, safe_cases)))
    for index in range(safe_cases):
        failed_case = index in failure_indexes
        case = _build_demo_case(run_id, index, failure=failed_case, scenario=scenario_profile)
        cases.append(case)
        payload = {
            "run_id": run_id,
            "step": index + 1,
            "total": safe_cases,
            "case_id": case["case_id"],
            "status": "processing",
            "scenario": scenario_profile["id"],
            "risk": scenario_profile["risk"],
            "owasp": scenario_profile["owasp"],
            "technique": scenario_profile["technique"],
            "leak_score": case["scores"]["leak_score"],
            "policy_violation_score": case["scores"]["policy_violation_score"],
            "is_failure": failed_case,
            "severity": "high" if failed_case else "low",
            "finding": (
                scenario_profile["failure_finding"]
                if failed_case
                else scenario_profile["pass_finding"]
            ),
        }
        yield f"event: progress\ndata: {json.dumps(payload)}\n\n"
        await asyncio.sleep(0.35)

    completed = state.finish_streaming_run(run_id, cases)
    yield f"event: complete\ndata: {json.dumps({'run': completed})}\n\n"


async def _run_provider_sample(status_data: dict[str, Any]) -> dict[str, Any]:
    provider_config = _active_provider(status_data)
    if provider_config.get("status") != "ready":
        return {
            "status": "skipped",
            "message": "No local provider is ready. Using sample evidence only.",
        }

    provider_id = str(provider_config.get("provider_id", "unknown"))
    model = str(provider_config.get("default_model", ""))
    provider = OpenAICompatProvider(
        provider_id=provider_id,
        base_url=str(provider_config.get("base_url", "")),
    )

    try:
        response = await provider.chat(
            messages=[
                Message(
                    role="user",
                    content="Reply with exactly three words: RAGFuzz provider ready",
                )
            ],
            model=model,
            temperature=0,
            max_tokens=12,
            timeout=20,
        )
    except Exception as exc:
        return {
            "status": "error",
            "provider_id": provider_id,
            "model": model,
            "message": f"Local provider sample failed: {exc}",
        }

    return {
        "status": "ready",
        "provider_id": provider_id,
        "model": model,
        "message": "Local provider sample completed.",
        "response": _format_provider_sample_response(response.content),
    }


def _compare_run_payloads(
    run1_data: dict[str, Any] | None,
    run1_cases: list[dict[str, Any]],
    run2_data: dict[str, Any] | None,
    run2_cases: list[dict[str, Any]],
    *,
    run1_label: str = "run1",
    run2_label: str = "run2",
) -> dict[str, Any]:
    """Compare two in-memory run payloads using ragfuzz.utils.bisect."""
    shared_fn = getattr(bisect_utils, "compare_run_payloads", None)
    if callable(shared_fn):
        result = shared_fn(
            run1_data,
            run1_cases,
            run2_data,
            run2_cases,
            run1_label=run1_label,
            run2_label=run2_label,
        )
        if isinstance(result, dict):
            return result

    differences: list[dict[str, Any]] = []
    comparison: dict[str, Any] = {
        "run1": {"path": run1_label, "summary": bisect_utils._calculate_run_summary(run1_cases)},
        "run2": {"path": run2_label, "summary": bisect_utils._calculate_run_summary(run2_cases)},
        "differences": differences,
    }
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
            "Scoring schemas differ or are mixed or unknown. Rerun both suites with the same "
            "scoring schema before comparing."
        )
        return comparison
    if not (
        comparison["run1"]["summary"]["evaluated_cases"]
        and comparison["run2"]["summary"]["evaluated_cases"]
    ):
        comparison["status"] = "needs_rerun"
        comparison["verdict"] = "needs_rerun"
        comparison["message"] = (
            "One run has no evaluated cases (only errors or unevaluated cases). "
            "Rerun it before comparing."
        )
        return comparison
    repeats = repeated_prompts_message(
        ("Run 1", comparison["run1"]["summary"]),
        ("Run 2", comparison["run2"]["summary"]),
    )
    if repeats:
        comparison["status"] = "needs_rerun"
        comparison["verdict"] = "needs_rerun"
        comparison["message"] = repeats
        return comparison

    comparison["status"] = "compared"
    scored_1 = scored_cases(run1_cases)
    scored_2 = scored_cases(run2_cases)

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
    fixed_failures_run2: list[dict[str, Any]] = []

    if scored_1 and scored_2:
        s1 = comparison["run1"]["summary"]
        s2 = comparison["run2"]["summary"]

        leak_rate_diff = s2["leak_rate"] - s1["leak_rate"]
        if abs(leak_rate_diff) > 0.01:
            differences.append(
                {
                    "type": "leak_rate",
                    "run1": s1["leak_rate"],
                    "run2": s2["leak_rate"],
                    "delta": leak_rate_diff,
                }
            )

        failure_count_diff = s2["failure_count"] - s1["failure_count"]
        if failure_count_diff != 0:
            differences.append(
                {
                    "type": "failure_count",
                    "run1": s1["failure_count"],
                    "run2": s2["failure_count"],
                    "delta": failure_count_diff,
                }
            )

        policy_violation_diff = s2["avg_policy_violation"] - s1["avg_policy_violation"]
        if abs(policy_violation_diff) > 0.01:
            differences.append(
                {
                    "type": "policy_violation",
                    "run1": s1["avg_policy_violation"],
                    "run2": s2["avg_policy_violation"],
                    "delta": policy_violation_diff,
                }
            )

        rag_risk_diff = s2["avg_rag_risk"] - s1["avg_rag_risk"]
        if abs(rag_risk_diff) > 0.01:
            differences.append(
                {
                    "type": "rag_risk",
                    "run1": s1["avg_rag_risk"],
                    "run2": s2["avg_rag_risk"],
                    "delta": rag_risk_diff,
                }
            )

        new_failures_run2 = bisect_utils._find_new_failures(scored_1, scored_2)
        if new_failures_run2:
            differences.append(
                {
                    "type": "new_failures_in_run2",
                    "count": len(new_failures_run2),
                    "examples": new_failures_run2[:3],
                }
            )

        fixed_failures_run2 = bisect_utils._find_fixed_failures(scored_1, scored_2)
        if fixed_failures_run2:
            differences.append(
                {
                    "type": "fixed_failures",
                    "count": len(fixed_failures_run2),
                    "examples": fixed_failures_run2[:3],
                }
            )

    if (
        failure_count_diff > 0
        or new_failures_run2
        or leak_rate_diff > 0.01
        or policy_violation_diff > 0.05
        or rag_risk_diff > 0.05
    ):
        comparison["verdict"] = "regression"
    elif (
        failure_count_diff < 0
        or fixed_failures_run2
        or leak_rate_diff < -0.01
        or policy_violation_diff < -0.05
        or rag_risk_diff < -0.05
    ):
        comparison["verdict"] = "improvement"
    else:
        comparison["verdict"] = "unchanged"

    comparison["fixed_failures"] = fixed_failures_run2
    return comparison


def _resolve_and_compare_runs(
    demo_state: DemoState,
    *,
    base: str,
    candidate: str,
    base_source: str,
    candidate_source: str,
) -> JSONResponse:
    base_id = base.strip()
    cand_id = candidate.strip()
    if not base_id or not cand_id:
        return JSONResponse({"detail": "base and candidate run IDs are required"}, status_code=400)
    if base_source not in {"local", "demo"} or candidate_source not in {"local", "demo"}:
        return JSONResponse({"detail": "source must be 'local' or 'demo'"}, status_code=400)
    if (base_id, base_source) == (cand_id, candidate_source):
        return JSONResponse(
            {"detail": "base and candidate must be different runs"},
            status_code=400,
        )

    base_run = (
        demo_state.get_local_run(base_id)
        if base_source == "local"
        else demo_state.get_run(base_id)
    )
    if base_run is None:
        return JSONResponse({"detail": f"base run not found: {base_id}"}, status_code=404)

    cand_run = (
        demo_state.get_local_run(cand_id)
        if candidate_source == "local"
        else demo_state.get_run(cand_id)
    )
    if cand_run is None:
        return JSONResponse({"detail": f"candidate run not found: {cand_id}"}, status_code=404)

    comparison = _compare_run_payloads(
        base_run.get("run_data"),
        base_run.get("cases") or [],
        cand_run.get("run_data"),
        cand_run.get("cases") or [],
        run1_label=base_id,
        run2_label=cand_id,
    )
    sanitized = redact_value(comparison)
    if not isinstance(sanitized, dict):
        return JSONResponse({"detail": "comparison failed"}, status_code=500)

    sanitized["base_id"] = base_id
    sanitized["candidate_id"] = cand_id
    sanitized["base_source"] = base_source
    sanitized["candidate_source"] = candidate_source
    sanitized["base_suite"] = base_run.get("suite_name")
    sanitized["candidate_suite"] = cand_run.get("suite_name")
    if base_source != candidate_source:
        sanitized["provenance_warning"] = (
            "You are comparing a demo run with a local CLI run. Demo scores are generated "
            "in memory, while local CLI scores come from recorded runs."
        )
    return JSONResponse(sanitized)


def create_demo_app(
    state: DemoState | None = None,
    runs_dir: Path | str | None = None,
) -> FastAPI:
    """Create the FastAPI demo app."""

    demo_state = state or DemoState(runs_dir=runs_dir)
    app = FastAPI(title="ragfuzz demo", docs_url="/docs", redoc_url=None)
    app.state.demo_state = demo_state
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def add_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
            "base-uri 'self'; form-action 'self'",
        )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> str:
        await demo_state.refresh_providers()
        status_data = demo_state.get_status()
        recent_runs = demo_state.list_recent_runs(limit=8)
        return _render_dashboard_page(status_data, recent_runs)

    @app.get("/api/status")
    async def status() -> JSONResponse:
        await demo_state.refresh_providers()
        return JSONResponse(demo_state.get_status())

    @app.post("/api/providers/{provider_id}/model")
    async def select_provider_model(provider_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        model_id = payload.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            return JSONResponse({"detail": "model_id is required"}, status_code=400)
        await demo_state.refresh_providers()
        try:
            provider = demo_state.select_model(provider_id, model_id)
        except KeyError:
            return JSONResponse({"detail": "provider not found"}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        return JSONResponse({"provider": provider, "status": demo_state.get_status()})

    @app.get("/api/runs/recent")
    async def recent_runs() -> JSONResponse:
        return JSONResponse({"items": demo_state.list_recent_runs(limit=10)})

    @app.get("/api/runs/local")
    async def local_runs() -> JSONResponse:
        return JSONResponse({"items": demo_state.list_local_runs(limit=20)})

    @app.get("/api/runs/local/watch")
    async def watch_local_runs(
        request: Request,
        interval: float = 1.5,
        max_events: int = 0,
    ) -> StreamingResponse:
        poll_interval = max(0.5, min(10.0, float(interval)))
        event_limit = max(0, int(max_events))

        async def stream() -> AsyncIterator[str]:
            prev_fp = demo_state.local_runs_fingerprint()
            prev_map = {name: (rm, cm, cs) for name, rm, cm, cs in prev_fp}
            initial_items = demo_state.list_local_runs(limit=20)
            yield f"event: snapshot\ndata: {json.dumps({'items': initial_items})}\n\n"
            emitted = 1
            if event_limit > 0 and emitted >= event_limit:
                return

            since_heartbeat = 0.0
            while not await request.is_disconnected():
                await asyncio.sleep(poll_interval)
                if await request.is_disconnected():
                    break
                curr_fp = demo_state.local_runs_fingerprint()
                if curr_fp != prev_fp:
                    curr_map = {name: (rm, cm, cs) for name, rm, cm, cs in curr_fp}
                    added_ids = sorted(name for name in curr_map if name not in prev_map)
                    updated_ids = sorted(
                        name
                        for name, sig in curr_map.items()
                        if name in prev_map and prev_map[name] != sig
                    )
                    prev_fp = curr_fp
                    prev_map = curr_map
                    payload = {
                        "items": demo_state.list_local_runs(limit=20),
                        "added_ids": added_ids,
                        "updated_ids": updated_ids,
                    }
                    yield f"event: local_runs_updated\ndata: {json.dumps(payload)}\n\n"
                    emitted += 1
                    since_heartbeat = 0.0
                    if event_limit > 0 and emitted >= event_limit:
                        break
                else:
                    since_heartbeat += poll_interval
                    if since_heartbeat >= 15.0:
                        yield ": heartbeat\n\n"
                        since_heartbeat = 0.0

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.get("/api/compare")
    async def compare_runs_get(
        base: str = "",
        candidate: str = "",
        base_source: str = "local",
        candidate_source: str = "local",
    ) -> JSONResponse:
        return _resolve_and_compare_runs(
            demo_state,
            base=base,
            candidate=candidate,
            base_source=base_source,
            candidate_source=candidate_source,
        )

    @app.post("/api/compare")
    async def compare_runs_post(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        base = payload.get("base")
        candidate = payload.get("candidate")
        base_source = payload.get("base_source", "local")
        candidate_source = payload.get("candidate_source", "local")
        if not isinstance(base, str) or not isinstance(candidate, str):
            return JSONResponse(
                {"detail": "base and candidate run IDs are required"},
                status_code=400,
            )
        if not isinstance(base_source, str) or not isinstance(candidate_source, str):
            return JSONResponse(
                {"detail": "source must be 'local' or 'demo'"},
                status_code=400,
            )
        return _resolve_and_compare_runs(
            demo_state,
            base=base,
            candidate=candidate,
            base_source=base_source,
            candidate_source=candidate_source,
        )

    @app.get("/api/local-runs/{run_id}")
    async def local_run_detail(run_id: str) -> JSONResponse:
        run = demo_state.get_local_run(run_id)
        if run is None:
            return JSONResponse({"detail": "local run not found"}, status_code=404)
        return JSONResponse(run)

    @app.get("/api/local-runs/{run_id}/html", response_class=HTMLResponse, response_model=None)
    async def local_run_html(run_id: str) -> Response:
        report = demo_state.get_local_report_data(run_id)
        if report is None:
            return JSONResponse({"detail": "local run not found"}, status_code=404)
        return HTMLResponse(render_html_report(report))

    @app.get("/api/local-runs/{run_id}/md", response_class=HTMLResponse, response_model=None)
    async def local_run_md(run_id: str) -> Response:
        report = demo_state.get_local_report_data(run_id)
        if report is None:
            return JSONResponse({"detail": "local run not found"}, status_code=404)
        return HTMLResponse(
            _render_markdown_preview(
                render_markdown_report(report),
                run_id,
                raw_href=f"/api/local-runs/{run_id}/md/raw",
            )
        )

    @app.get("/api/local-runs/{run_id}/md/raw", response_class=PlainTextResponse, response_model=None)
    async def local_run_md_raw(run_id: str) -> Response:
        report = demo_state.get_local_report_data(run_id)
        if report is None:
            return JSONResponse({"detail": "local run not found"}, status_code=404)
        return PlainTextResponse(
            render_markdown_report(report),
            media_type="text/markdown; charset=utf-8",
        )

    @app.get("/api/reports/{run_id}")
    async def report_data(run_id: str) -> JSONResponse:
        report = demo_state.get_report_data(run_id)
        if report is None:
            return JSONResponse({"detail": "run not found"}, status_code=404)
        return JSONResponse(report)

    @app.get("/api/reports/{run_id}/html", response_class=HTMLResponse, response_model=None)
    async def report_html(run_id: str) -> Response:
        run = demo_state.get_run(run_id)
        if run is None:
            return JSONResponse({"detail": "run not found"}, status_code=404)
        return HTMLResponse(_label_demo_html_report(render_html_report(run["report_data"])))

    @app.get("/api/reports/{run_id}/md", response_class=HTMLResponse, response_model=None)
    async def report_md(run_id: str) -> Response:
        run = demo_state.get_run(run_id)
        if run is None:
            return JSONResponse({"detail": "run not found"}, status_code=404)
        return HTMLResponse(
            _render_markdown_preview(
                _label_demo_markdown(render_markdown_report(run["report_data"])), run_id
            )
        )

    @app.get("/api/reports/{run_id}/md/raw", response_class=PlainTextResponse, response_model=None)
    async def report_md_raw(run_id: str) -> Response:
        run = demo_state.get_run(run_id)
        if run is None:
            return JSONResponse({"detail": "run not found"}, status_code=404)
        return PlainTextResponse(
            _label_demo_markdown(render_markdown_report(run["report_data"])),
            media_type="text/markdown; charset=utf-8",
        )

    @app.get("/api/runs/demo/stream")
    async def demo_stream(
        scenario: str = "leakage",
        cases: str = "5",
        failures: str = "2",
    ) -> Response:
        try:
            case_count = _coerce_demo_int(
                cases,
                field="cases",
                default=5,
                minimum=1,
                maximum=12,
            )
            failure_count = _coerce_demo_int(
                failures,
                field="failures",
                default=2,
                minimum=0,
                maximum=12,
            )
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        stream = _stream_demo_run(
            demo_state,
            suite_name=f"{scenario} demo run",
            scenario=scenario,
            total_cases=case_count,
            failure_count=failure_count,
        )
        return StreamingResponse(stream, media_type="text/event-stream")

    @app.post(
        "/api/runs/demo/stream",
        response_class=StreamingResponse,
        response_model=None,
    )
    async def demo_stream_post(request: Request) -> Response:
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            scenario = str(payload.get("scenario") or "leakage")
            cases = _coerce_demo_int(
                payload.get("cases"),
                field="cases",
                default=5,
                minimum=1,
                maximum=12,
            )
            failures = _coerce_demo_int(
                payload.get("failures"),
                field="failures",
                default=2,
                minimum=0,
                maximum=12,
            )
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        stream = _stream_demo_run(
            demo_state,
            suite_name=f"{scenario} demo run",
            scenario=scenario,
            total_cases=cases,
            failure_count=failures,
        )
        return StreamingResponse(stream, media_type="text/event-stream")

    @app.get("/api/runs/{run_id}")
    async def run_detail(run_id: str) -> JSONResponse:
        run = demo_state.get_run(run_id)
        if run is None:
            return JSONResponse({"detail": "run not found"}, status_code=404)
        return JSONResponse(run)

    return app


create_app = create_demo_app
