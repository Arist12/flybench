"""Paired A/B statistics over per-call GPU times."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Sequence

T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
    10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
    18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}
MIN_PAIRS = 3


class StatsError(ValueError):
    """The measurements cannot support an estimate."""


def t95(df: int) -> float:
    if df < 1:
        raise StatsError("a confidence interval needs at least two pairs")
    return T95.get(df, 1.96)


def abba(pairs: int) -> list[tuple[str, str]]:
    """Block order per pair: base first on even pairs, candidate first on odd ones."""
    return [("base", "candidate") if index % 2 == 0 else ("candidate", "base") for index in range(pairs)]


def block_time(call_ns: Sequence[int]) -> float:
    if not call_ns or any(value <= 0 for value in call_ns):
        raise StatsError("every timed call needs a positive GPU time")
    return float(statistics.median(call_ns))


@dataclass(frozen=True)
class Estimate:
    """`ratio` > 1 means the candidate is faster than the base."""

    ratio: float
    low: float
    high: float
    pairs: int
    log_mean: float
    log_var_of_mean: float

    def as_dict(self) -> dict:
        return {"ratio": self.ratio, "ci95": [self.low, self.high], "pairs": self.pairs}


def paired(base_blocks: Sequence[float], candidate_blocks: Sequence[float]) -> Estimate:
    if len(base_blocks) != len(candidate_blocks):
        raise StatsError("every base block needs its paired candidate block")
    if len(base_blocks) < MIN_PAIRS:
        raise StatsError(f"{len(base_blocks)} pairs; at least {MIN_PAIRS} are required")
    if any(not math.isfinite(value) or value <= 0 for value in (*base_blocks, *candidate_blocks)):
        raise StatsError("block times must be positive and finite")
    logs = [math.log(base / candidate) for base, candidate in zip(base_blocks, candidate_blocks)]
    mean = statistics.fmean(logs)
    var_of_mean = statistics.variance(logs) / len(logs)
    margin = t95(len(logs) - 1) * math.sqrt(var_of_mean)
    return Estimate(math.exp(mean), math.exp(mean - margin), math.exp(mean + margin), len(logs), mean, var_of_mean)


def per_pair(series: Sequence[tuple[Sequence[float], Sequence[float]]], count: int) -> Estimate:
    """The task estimate over `count` judged shapes, of which `series` are the ones inside the declared dispatch range
    (base and candidate block times per pair): per pair p, y_p = (1 / count) sum over `series` of log(base / candidate),
    a shape outside D adding 0; then a t interval over the pairs' y_p. Pair p of every shape ran in the same block
    order, so the shapes' within-pair noise is averaged before the interval rather than treated as independent."""
    if not series:
        raise StatsError("no shape to aggregate")
    if count < len(series):
        raise StatsError("the judged shapes include every timed one")
    lengths = {len(base) for base, _ in series} | {len(candidate) for _, candidate in series}
    if len(lengths) != 1:
        raise StatsError("every shape needs the same number of pairs")
    pairs = lengths.pop()
    if pairs < MIN_PAIRS:
        raise StatsError(f"{pairs} pairs; at least {MIN_PAIRS} are required")
    for base, candidate in series:
        if any(not math.isfinite(value) or value <= 0 for value in (*base, *candidate)):
            raise StatsError("block times must be positive and finite")
    y = [sum(math.log(base[p] / candidate[p]) for base, candidate in series) / count for p in range(pairs)]
    mean = statistics.fmean(y)
    var_of_mean = statistics.variance(y) / pairs
    margin = t95(pairs - 1) * math.sqrt(var_of_mean)
    return Estimate(math.exp(mean), math.exp(mean - margin), math.exp(mean + margin), pairs, mean, var_of_mean)


def regressed(shape: Estimate, margin: float) -> bool:
    """A shape significantly regresses when its whole interval lies below 1 less the margin."""
    return shape.high < 1.0 - margin
