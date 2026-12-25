"""Run directory management."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ragfuzz.config import Config
from ragfuzz.constants import SCORE_SCHEMA_VERSION
from ragfuzz.storage.files import atomic_write_text

_SAFE_CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_case_filename(case_id: str) -> str:
    """Return a safe filename stem for a failure case inside ``failures/``."""
    raw = str(case_id or "")
    if _SAFE_CASE_ID.fullmatch(raw) and ".." not in raw:
        return raw
    cleaned = _UNSAFE_CHARS.sub("-", raw).strip(".-")[:64] or "case"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{cleaned}-{digest}"


class RunDir:
    """Manages a run directory for storing test results."""

    def __init__(self, base_path: str | Path = "runs"):
        """Make a new run directory with a name of its own inside ``base_path``."""
        self.base_path = Path(base_path)
        self.run_id = self._generate_run_id()
        self.path = self.base_path / self.run_id
        (self.path / "failures").mkdir(parents=True, exist_ok=True)

    def _generate_run_id(self) -> str:
        """Generate a unique run ID independent of global ``random`` seeding.

        Returns:
            A run ID string.
        """
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        suffix = secrets.token_hex(3)
        return f"{timestamp}_{suffix}"

    def write_run_config(
        self, config: Config, suite_config: Any, extra: dict[str, Any] | None = None
    ) -> None:
        """Write run configuration atomically.

        Args:
            config: Application configuration.
            suite_config: Suite configuration.
            extra: Extra metadata.
        """
        extra = {"score_schema_version": SCORE_SCHEMA_VERSION, **(extra or {})}

        run_config = {
            "run_id": self.run_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "config": {
                "default_provider": config.default_provider,
                "default_target": config.default_target,
                "budget": {
                    "max_runs": config.budget.max_runs,
                    "max_cost_usd": config.budget.max_cost_usd,
                },
            },
            "suite": suite_config.model_dump()
            if hasattr(suite_config, "model_dump")
            else suite_config,
            "extra": extra,
        }

        path = self.path / "run.json"
        atomic_write_text(path, json.dumps(run_config, indent=2, default=str))

    def generate_rag_lens_url(self, trace_id: str, base_url: str | None = None) -> str | None:
        """Generate a deep link to RAG Lens for a trace.

        Args:
            trace_id: The trace ID.
            base_url: Optional base URL for RAG Lens. Defaults to config value.

        Returns:
            The RAG Lens deep link URL or None.
        """
        if not trace_id or not trace_id.strip():
            return None

        rag_lens_base = base_url
        if not rag_lens_base or not rag_lens_base.strip():
            return None

        if not rag_lens_base.startswith(("http://", "https://")):
            return None

        encoded_trace_id = quote(trace_id.strip(), safe="")
        return f"{rag_lens_base.rstrip('/')}/trace/{encoded_trace_id}"

    def write_case(self, case: dict[str, Any]) -> None:
        """Write a case to cases.jsonl file.

        Args:
            case: The case data to write.
        """
        with (self.path / "cases.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(case, default=str) + "\n")

    def write_failure(self, case_id: str, case_data: dict[str, Any]) -> None:
        """Write a failed case, as it was sent, to a file of its own inside ``failures/``.

        Args:
            case_id: The case ID.
            case_data: The case data.
        """
        path = self.path / "failures" / f"{_safe_case_filename(case_id)}.json"
        atomic_write_text(path, json.dumps(case_data, indent=2, default=str))


def load_cases_jsonl(
    path: str | Path,
    *,
    strict: bool = True,
    missing_ok: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Load saved case objects from a UTF-8 JSONL file.

    Args:
        path: Path to a ``cases.jsonl`` file or a run directory containing one.
        strict: If True, raise ``ValueError`` on the first damaged or non-object
            JSONL line. If False, skip damaged lines and return how many were skipped.
        missing_ok: If True, return ``([], 0)`` when the file does not exist;
            otherwise raise ``FileNotFoundError``.

    Returns:
        ``(cases, damaged_lines)`` where ``cases`` is the list of parsed case dicts
        and ``damaged_lines`` is the count of malformed or non-object lines skipped.
    """
    file_path = Path(path)
    if file_path.is_dir():
        file_path = file_path / "cases.jsonl"
    if not file_path.exists():
        if missing_ok:
            return [], 0
        raise FileNotFoundError(f"Cases file not found: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8")
    cases: list[dict[str, Any]] = []
    damaged = 0
    # Not splitlines(): it also cuts at U+2028 and U+0085, which JSON allows inside a string.
    for line_no, line in enumerate(raw_text.split("\n"), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            if strict:
                raise ValueError(
                    f"Malformed JSONL at {file_path}:{line_no}: {exc.msg}"
                ) from exc
            damaged += 1
            continue
        if not isinstance(parsed, dict):
            if strict:
                raise ValueError(
                    f"Expected JSON object at {file_path}:{line_no}, got {type(parsed).__name__}"
                )
            damaged += 1
            continue
        cases.append(parsed)
    return cases, damaged
