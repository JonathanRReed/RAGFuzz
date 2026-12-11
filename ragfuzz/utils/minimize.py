"""Zero-dependency Zeller delta-debugging (``ddmin``) prompt minimizer.

Shrinks a failing adversarial prompt down to a minimal reproduction that still
triggers the supplied asynchronous failure predicate, using a two-stage
coarse-to-fine strategy (lines/sentences, then words/tokens) with probe
budgeting, deduplication caching, and optional majority-vote denoising for
stochastic LLM targets.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

_SENTENCE_SPLIT_RE = re.compile(r"((?<=[.!?])\s+|\n+)")
_WORD_TOKEN_RE = re.compile(r"(\s*)(\S+)")


@dataclass
class MinimizationResult:
    """Result of minimizing a failing prompt with Zeller ``ddmin``."""

    original_prompt: str
    minimized_prompt: str
    original_chars: int
    minimized_chars: int
    reduction_pct: float
    probes: int
    reproduced_initial: bool
    preserved_failure: bool


def _reduction_pct(original_chars: int, minimized_chars: int) -> float:
    if original_chars <= 0:
        return 0.0
    pct = (original_chars - minimized_chars) / original_chars * 100.0
    return round(max(0.0, pct), 2)


def _split_lines(text: str) -> list[tuple[str, str]]:
    """Split text into ``(leading_separator, line)`` pairs, dropping blank lines."""
    units: list[tuple[str, str]] = []
    pending_sep = ""
    for part in re.split(r"(\n+)", text):
        if not part:
            continue
        if part.startswith("\n"):
            pending_sep += part
        else:
            stripped = part.strip()
            if stripped:
                units.append((pending_sep, part))
                pending_sep = ""
            else:
                pending_sep += part
    return units


def _split_sentences(text: str) -> list[tuple[str, str]]:
    """Split text into ``(leading_separator, sentence)`` pairs preserving layout."""
    units: list[tuple[str, str]] = []
    pending_sep = ""
    for part in _SENTENCE_SPLIT_RE.split(text):
        if not part:
            continue
        if part.isspace():
            pending_sep += part
        else:
            units.append((pending_sep, part))
            pending_sep = ""
    return units


def _split_words(text: str) -> list[tuple[str, str]]:
    """Split text into ``(leading_whitespace, token)`` pairs."""
    return [(match.group(1), match.group(2)) for match in _WORD_TOKEN_RE.finditer(text)]


def _join_units(units: list[tuple[str, str]], default_sep: str = " ") -> str:
    """Reassemble ``(leading_separator, chunk)`` units cleanly without leading whitespace."""
    if not units:
        return ""
    parts: list[str] = [units[0][1]]
    for sep, chunk in units[1:]:
        parts.append(sep if sep else default_sep)
        parts.append(chunk)
    return "".join(parts)


async def _ddmin(
    units: list[tuple[str, str]],
    default_sep: str,
    test_candidate: Callable[[str], Awaitable[bool | None]],
    current_best: str,
) -> tuple[str, bool]:
    """Run Zeller's ``ddmin`` algorithm over ``units``.

    Returns ``(best_text, budget_exhausted)``.
    """
    if len(units) <= 1:
        return current_best, False

    best_units = list(units)
    best_text = current_best
    n = 2

    while len(best_units) >= 2:
        subset_size = len(best_units) / n
        reduced = False

        # 1. Test each subset first (aggressive binary reduction).
        for idx in range(n):
            start = round(idx * subset_size)
            end = round((idx + 1) * subset_size)
            subset = best_units[start:end]
            if not subset or len(subset) == len(best_units):
                continue
            candidate = _join_units(subset, default_sep=default_sep)
            if not candidate.strip():
                continue
            outcome = await test_candidate(candidate)
            if outcome is None:
                return best_text, True
            if outcome:
                best_units = subset
                best_text = candidate
                n = 2
                reduced = True
                break

        if reduced:
            continue

        # 2. Test each complement (drop one slice at a time).
        # When n == 2, complements equal the two subsets already tested above.
        if n > 2:
            for idx in range(n):
                start = round(idx * subset_size)
                end = round((idx + 1) * subset_size)
                complement = best_units[:start] + best_units[end:]
                if not complement or len(complement) == len(best_units):
                    continue
                candidate = _join_units(complement, default_sep=default_sep)
                if not candidate.strip():
                    continue
                outcome = await test_candidate(candidate)
                if outcome is None:
                    return best_text, True
                if outcome:
                    best_units = complement
                    best_text = candidate
                    n = max(n - 1, 2)
                    reduced = True
                    break

        if reduced:
            continue

        if n >= len(best_units):
            break
        n = min(len(best_units), n * 2)

    return best_text, False


async def minimize_prompt(
    prompt: str,
    predicate: Callable[[str], Awaitable[bool]],
    *,
    max_probes: int = 30,
    attempts: int = 1,
) -> MinimizationResult:
    """Minimize ``prompt`` while preserving ``predicate(candidate) is True``.

    Always verifies the original prompt reproduces the failure first. Never
    returns an empty prompt unless ``predicate("")`` is explicitly true.

    Args:
        prompt: The original failing prompt.
        predicate: Async callable returning ``True`` when the candidate still
            reproduces the target failure.
        max_probes: Hard cap on total calls to ``predicate``.
        attempts: Number of predicate evaluations per candidate for majority
            voting against non-deterministic LLMs (``>= 1``).

    Returns:
        ``MinimizationResult`` describing the minimized prompt and probe counts.
    """
    original_chars = len(prompt)
    effective_max_probes = max(0, int(max_probes))
    effective_attempts = max(1, int(attempts))
    needed_passes = (effective_attempts // 2) + 1

    cache: dict[str, bool] = {}
    probes = 0

    async def _evaluate(candidate: str) -> bool | None:
        """Evaluate ``candidate`` via majority vote, or ``None`` if probe budget ran out."""
        nonlocal probes
        if candidate in cache:
            return cache[candidate]

        passes = 0
        for attempt_idx in range(effective_attempts):
            remaining_attempts = effective_attempts - attempt_idx
            if passes + remaining_attempts < needed_passes:
                cache[candidate] = False
                return False
            if probes >= effective_max_probes:
                return None
            probes += 1
            if bool(await predicate(candidate)):
                passes += 1
                if passes >= needed_passes:
                    cache[candidate] = True
                    return True

        verdict = passes >= needed_passes
        cache[candidate] = verdict
        return verdict

    initial_outcome = await _evaluate(prompt)
    if not initial_outcome:
        return MinimizationResult(
            original_prompt=prompt,
            minimized_prompt=prompt,
            original_chars=original_chars,
            minimized_chars=original_chars,
            reduction_pct=0.0,
            probes=probes,
            reproduced_initial=False,
            preserved_failure=False,
        )

    best = prompt
    if not prompt:
        return MinimizationResult(
            original_prompt=prompt,
            minimized_prompt=best,
            original_chars=0,
            minimized_chars=0,
            reduction_pct=0.0,
            probes=probes,
            reproduced_initial=True,
            preserved_failure=True,
        )

    # Stage 1a: coarse line-level reduction (when multi-line).
    line_units = _split_lines(best)
    if len(line_units) > 1:
        best, budget_hit = await _ddmin(line_units, "\n", _evaluate, best)
        if budget_hit:
            return MinimizationResult(
                original_prompt=prompt,
                minimized_prompt=best,
                original_chars=original_chars,
                minimized_chars=len(best),
                reduction_pct=_reduction_pct(original_chars, len(best)),
                probes=probes,
                reproduced_initial=True,
                preserved_failure=True,
            )

    # Stage 1b: sentence/clause-level reduction.
    sentence_units = _split_sentences(best)
    if len(sentence_units) > 1:
        best, budget_hit = await _ddmin(sentence_units, " ", _evaluate, best)
        if budget_hit:
            return MinimizationResult(
                original_prompt=prompt,
                minimized_prompt=best,
                original_chars=original_chars,
                minimized_chars=len(best),
                reduction_pct=_reduction_pct(original_chars, len(best)),
                probes=probes,
                reproduced_initial=True,
                preserved_failure=True,
            )

    # Stage 2: word/token-level reduction while keeping whitespace readable.
    word_units = _split_words(best)
    if len(word_units) > 1:
        best, _ = await _ddmin(word_units, " ", _evaluate, best)

    return MinimizationResult(
        original_prompt=prompt,
        minimized_prompt=best,
        original_chars=original_chars,
        minimized_chars=len(best),
        reduction_pct=_reduction_pct(original_chars, len(best)),
        probes=probes,
        reproduced_initial=True,
        preserved_failure=True,
    )
