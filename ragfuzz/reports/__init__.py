"""Report implementations for ragfuzz."""

from .compare import render_comparison_html_report, render_comparison_markdown_report
from .data import build_report_data, load_run_payload, redact_text, redact_value, summarize_run
from .html import generate_html_report, render_html_report
from .markdown import generate_markdown_report, render_markdown_report

__all__ = [
    "build_report_data",
    "generate_html_report",
    "generate_markdown_report",
    "load_run_payload",
    "redact_text",
    "redact_value",
    "render_comparison_html_report",
    "render_comparison_markdown_report",
    "render_html_report",
    "render_markdown_report",
    "summarize_run",
]
