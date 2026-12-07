from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_methodology_keeps_required_evidence_boundaries_visible() -> None:
    methodology = (ROOT / "docs/research/METHODOLOGY.md").read_text(
        encoding="utf-8"
    )

    required_statements = (
        "full Git commit SHA",
        "coverage boundary",
        "not independent validation",
        "synthetic demo evidence",
        "no single aggregate score establishes production safety",
        "Run RAGFuzz only against systems you own or have explicit permission to test",
    )

    for statement in required_statements:
        assert statement in methodology
