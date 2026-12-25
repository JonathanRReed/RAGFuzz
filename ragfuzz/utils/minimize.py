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

# What sits between two pieces, coarse to fine: lines, then sentences, then words.
_SEPARATORS = tuple(re.compile(p) for p in (r"(\n+)", r"((?<=[.!?])\s+|\n+)", r"(\s+)"))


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


def _split(text: str, separator: re.Pattern[str]) -> list[tuple[str, str]]:
    """Split text into ``(separator before it, piece)`` pairs, leaving blank pieces out."""
    units: list[tuple[str, str]] = []
    before = ""
    for part in separator.split(text):
        if part.strip():
            units.append((before, part))
            before = ""
        else:
            before += part
    return units


def _join(units: list[tuple[str, str]]) -> str:
    """Put the pieces back together, without the separator in front of the first."""
    return units[0][1] + "".join(before + piece for before, piece in units[1:])


async def _ddmin(
    text: str,
    separator: re.Pattern[str],
    still_fails: Callable[[str], Awaitable[bool | None]],
) -> tuple[str, bool]:
    """Run Zeller's ``ddmin`` over the pieces of ``text``.

    Returns the shortest failing text found and whether the probes ran out.
    """
    units = _split(text, separator)
    n = 2
    while len(units) >= 2:
        size = len(units) / n
        cuts = [(round(i * size), round((i + 1) * size)) for i in range(n)]
        # Keep one slice, or else drop one. With two slices those are the same.
        tries = [(units[start:end], 2) for start, end in cuts]
        if n > 2:
            tries += [(units[:start] + units[end:], n - 1) for start, end in cuts]
        for kept, next_n in tries:
            candidate = _join(kept)
            outcome = await still_fails(candidate)
            if outcome is None:
                return text, True
            if outcome:
                units, text, n = kept, candidate, next_n
                break
        else:
            if n >= len(units):
                break
            n = min(len(units), n * 2)
    return text, False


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

    reproduced = bool(await _evaluate(prompt))
    best = prompt
    if reproduced:
        for separator in _SEPARATORS:
            best, out_of_probes = await _ddmin(best, separator, _evaluate)
            if out_of_probes:
                break

    return MinimizationResult(
        original_prompt=prompt,
        minimized_prompt=best,
        original_chars=len(prompt),
        minimized_chars=len(best),
        reduction_pct=_reduction_pct(len(prompt), len(best)),
        probes=probes,
        reproduced_initial=reproduced,
        preserved_failure=reproduced,
    )
