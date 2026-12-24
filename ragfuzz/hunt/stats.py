"""Small-sample statistics for targets whose answers vary."""

from __future__ import annotations

import math


def wilson_interval(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a rate. ``(0, 1)`` when nothing was tried."""
    if total <= 0:
        return 0.0, 1.0
    rate = hits / total
    denominator = 1 + z * z / total
    centre = rate + z * z / (2 * total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    low = 0.0 if hits == 0 else max(0.0, (centre - spread) / denominator)
    high = 1.0 if hits == total else min(1.0, (centre + spread) / denominator)
    return low, high


def most_that_could_be_missed(tries: int) -> float:
    """95% upper limit for a rate after ``tries`` independent tries with no hit at all."""
    return 1.0 if tries <= 0 else float(1 - 0.05 ** (1 / tries))


def luck_of_split(hits: int, tries: int, clean: int) -> float:
    """Fisher's exact test for ``hits`` of ``tries`` with a part, and none of ``clean`` without it.

    How likely it is that all hits fell on the first side if the part made no difference.
    """
    if hits <= 0:
        return 1.0
    return math.comb(tries, hits) / math.comb(tries + clean, hits)


def binomial_tail(hits: int, total: int, chance: float) -> float:
    """Probability of at least ``hits`` successes in ``total`` tries at ``chance``."""
    if hits <= 0:
        return 1.0
    if hits > total:
        return 0.0
    return min(
        1.0,
        sum(
            math.comb(total, k) * chance**k * (1 - chance) ** (total - k)
            for k in range(hits, total + 1)
        ),
    )
