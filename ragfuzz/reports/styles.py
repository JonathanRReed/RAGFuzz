"""Shared palette and base stylesheet for standalone HTML reports."""

from __future__ import annotations

REPORT_PALETTE_CSS = """\
        :root {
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
        }"""

REPORT_PRINT_PALETTE_CSS = """\
            :root {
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
            }"""

REPORT_BASE_CSS = f"""\
{REPORT_PALETTE_CSS}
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
        .section-title {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 14px;
            flex-wrap: wrap;
        }}
        h1 {{
            margin: 0;
            font-size: clamp(22px, 2.6vw, 28px);
            font-weight: 600;
            letter-spacing: -0.015em;
            line-height: 1.2;
        }}
        h2 {{
            margin: 0;
            font-size: 15px;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: var(--ink);
        }}
        .subtle {{
            color: var(--ink-muted);
            font-size: 13px;
            margin: 0;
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
        .svg-track {{
            fill: var(--surface-elevated);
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
            max-height: 280px;
            overflow: auto;
        }}
        @media print {{
{REPORT_PRINT_PALETTE_CSS}
            body {{
                background: #FFFFFF;
                color: #1A1917;
            }}
            .shell {{
                max-width: none;
                padding: 0;
            }}
            .payload-box pre {{
                max-height: none;
                overflow: visible;
            }}
        }}"""
