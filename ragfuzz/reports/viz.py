"""Visualization of mutation graphs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ragfuzz.reports.data import redact_text

_MERMAID_ID_UNSAFE = re.compile(r"[^A-Za-z0-9_]")
_MERMAID_LABEL_UNSAFE = re.compile(r'[\[\](){}"\'<>|;#`\r\n]+')


def _mermaid_id(value: str) -> str:
    cleaned = _MERMAID_ID_UNSAFE.sub("_", value or "unknown").strip("_")
    return cleaned or "unknown"


def _mermaid_label(value: str) -> str:
    redacted = redact_text(value or "")
    cleaned = _MERMAID_LABEL_UNSAFE.sub(" ", redacted)
    return re.sub(r"\s+", " ", cleaned).strip()


class MutationGraphViz:
    """Visualizes mutation paths as numbered text or Mermaid diagrams."""

    def __init__(self, format: str = "ascii"):
        """Initialize the visualizer.

        Args:
            format: Output format ('ascii' or 'mermaid').
        """
        self.format = format

    def visualize_case(self, case_path: str | Path) -> str:
        """Visualize the mutation graph for a case.

        Args:
            case_path: Path to the case JSON file.

        Returns:
            String representation of the mutation graph.
        """
        case_path = Path(case_path)

        if not case_path.exists():
            raise FileNotFoundError(f"Case file not found: {case_path}")

        case_data = json.loads(case_path.read_text())

        if self.format == "mermaid":
            return self._render_mermaid(case_data)
        else:
            return self._render_ascii(case_data)

    def _render_ascii(self, case_data: dict[str, Any]) -> str:
        """Render a numbered text list of mutation steps."""
        lines = []
        case_id = redact_text(str(case_data.get("case_id", "unknown")))
        mutation_path = case_data.get("mutation_path", [])

        lines.append(f"Case: {case_id}")
        lines.append("=" * 60)
        lines.append("")

        if not mutation_path:
            lines.append("(No mutation path - seed input)")
            return "\n".join(lines)

        for i, step in enumerate(mutation_path, start=1):
            node_id = redact_text(str(step.get("node_id", "unknown")))[:8]
            mutator = redact_text(str(step.get("mutator", "unknown")))
            output = redact_text(str(step.get("output", "")))
            excerpt = f"{output[:100]}..." if len(output) > 100 else output

            lines.append(f"{i}. {node_id} [{mutator}]")
            lines.append(f"   Output: {excerpt}")

        return "\n".join(lines)

    def _render_mermaid(self, case_data: dict[str, Any]) -> str:
        """Render Mermaid diagram.

        Args:
            case_data: Case data dictionary.

        Returns:
            Mermaid diagram string.
        """
        lines = []
        raw_case_id = redact_text(str(case_data.get("case_id", "unknown")))
        safe_case_id = _mermaid_id(raw_case_id)
        label_case_id = _mermaid_label(raw_case_id)
        mutation_path = case_data.get("mutation_path", [])

        lines.append("graph TD")

        if not mutation_path:
            lines.append(f'    Case_{safe_case_id}["Case: {label_case_id} - Seed Input"]')
            return "\n".join(lines)

        root_id = f"Case_{safe_case_id}"
        lines.append(f'    {root_id}["Case: {label_case_id}"]')

        prev_node_id = root_id
        for i, step in enumerate(mutation_path):
            node_id = _mermaid_id(redact_text(str(step.get("node_id", "unknown"))))[:16]
            mutator = _mermaid_label(str(step.get("mutator", "unknown")))
            output = _mermaid_label(str(step.get("output", "")))[:50]

            safe_node_id = f"Node_{i}_{node_id}"
            label = f"{mutator}: {output}" if output else mutator
            lines.append(f'    {safe_node_id}["{label}"]')
            lines.append(f"    {prev_node_id} --> {safe_node_id}")
            prev_node_id = safe_node_id

        return "\n".join(lines)
