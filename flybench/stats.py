"""The sampling loop's stop rule and the score's aggregate (RULES D3, D7)."""

from __future__ import annotations

import math
import statistics
from typing import Sequence


class StatsError(ValueError):
    """The measurements cannot support an estimate."""


def abba(pairs: int) -> list[tuple[str, str]]:
    """Process order per pair: the bar first on even pairs, the candidate first on odd ones."""
    return [("base", "candidate") if index % 2 == 0 else ("candidate", "base") for index in range(pairs)]


def rel_err(samples: Sequence[float]) -> float:
    """The standard error of the samples' mean over the mean (GPU MODE's stop rule reads it); inf under two samples."""
    if len(samples) < 2:
        return math.inf
    mean = statistics.fmean(samples)
    if mean <= 0:
        return math.inf
    return statistics.stdev(samples) / math.sqrt(len(samples)) / mean


def geomean(values: Sequence[float]) -> float:
    """The geometric mean of positive values (a task's score over its shapes' speedups)."""
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise StatsError("a geometric mean needs positive, finite values")
    return math.exp(statistics.fmean(math.log(value) for value in values))
