"""The per-task receipt, the compact result file, and the suite aggregate."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

RECEIPT_SCHEMA = "flybench.receipt/1"
RESULT_SCHEMA = "flybench.result/1"
#: A baseline failed a public timed shape on every evaluation the task was given: out of N, and never counted as the
#: candidate's failure.
BASELINE_BROKEN = "baseline_broken"
VERDICTS = (
    "scored",
    "unchanged",
    "refused_patch",
    "capability_violation",
    "compile_failed",
    "compile_timeout",
    "tests_failed",
    "incorrect",
    "foreign_kernels",
    "resource_exceeded",
    "unscorable",
    BASELINE_BROKEN,
)
BUILD_FAILURES = ("refused_patch", "compile_failed", "compile_timeout")


class ScoreError(ValueError):
    pass


@dataclass(frozen=True)
class Receipt:
    task: str
    verdict: str
    reason: str
    patch_sha256: str
    seeds_sha256: str | None = None
    #: candidate/bar over the judged timed shapes, aggregated per pair with every shape outside the dispatch range at
    #: 1: `{ratio, ci95, pairs}`; None unless scored.
    speedup: dict | None = None
    #: the submission is a counted win (module `flybench/evaluate.py`, scoring rules).
    counted: bool | None = None
    threshold: float | None = None
    regressions: list | None = None
    #: the declared dispatch range D (`flybench/dispatch.py`).
    dispatch: dict | None = None
    gate: dict | None = None
    hidden: dict | None = None
    bars: dict | None = None
    per_shape: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    provenance: dict | None = None
    attempts: int = 1
    baseline_failure: dict | None = None
    #: False when no held-out pool was given: the timed shapes are scored, the held-out gate is not run, the
    #: submission is never counted, and the result is marked unofficial (an official score needs the pool,
    #: `FLYBENCH_HIDDEN`). A validation run's calibration receipt is not official either.
    official: bool = True
    schema: str = RECEIPT_SCHEMA

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ScoreError(f"unknown verdict {self.verdict!r}")

    @property
    def scored(self) -> bool:
        """The candidate passed every check: its receipt was scored."""
        return self.verdict == "scored"

    @property
    def task_side(self) -> bool:
        return self.verdict == BASELINE_BROKEN

    @property
    def unscorable(self) -> bool:
        return self.verdict in ("unscorable", BASELINE_BROKEN)

    @property
    def task_score(self) -> float:
        """The task score: the speedup (exp of the mean per-pair log ratio, equal weight over the judged timed shapes,
        0 outside D) where the submission is a counted win, else 1.0 (production stands)."""
        if not self.scored or not self.counted or not self.speedup:
            return 1.0
        return float(self.speedup["ratio"])

    def shapes_in_dispatch(self) -> str | None:
        """`|D|/K`: the judged timed shapes inside D over all judged timed shapes."""
        timed = [row for row in self.per_shape or [] if row.get("kind") == "timed" and not row.get("unjudged")]
        if not timed:
            return None
        return f"{sum(1 for row in timed if row.get('in_dispatch'))}/{len(timed)}"

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["scored"] = self.scored
        payload["task_score"] = self.task_score
        return payload


UNOFFICIAL = "unofficial: held-out gate not run (no held-out pool; set FLYBENCH_HIDDEN for an official score)"


#: The advisories `result.json` carries beside the score (never gates).
ADVISORIES = ("compile_s", "code_objects", "extra_vram_mib", "host_us")


def bar_label(row: dict, bars: dict | None = None) -> str | None:
    """Who sets a receipt row's bar, as its bars entry says (`bar.set_by`: production launch, upstream dispatch,
    starting code or production kernel); the evaluation side where the entry names none."""
    side = row.get("bar_side")
    if not side:
        return None
    entry = ((bars or {}).get("shapes") or {}).get(row.get("shape")) or {}
    return row.get("bar_expected") or entry.get("set_by") or side


def result(receipt: Receipt, *, task_info: dict | None = None) -> dict:
    """The compact, analysis-ready view of a receipt: the verdict and score, the dispatch range, the held-out gate,
    the advisories, and one row per timed and timed held-out shape (held-out shapes by id only) with the candidate's
    and the bar's times, who sets the bar (`bar_side`: the bars entry's `set_by`; `launch_from` for a launch bar),
    whether the shape lies in D, and the candidate's ratio with its 95% interval (bar time over candidate time: above 1
    the candidate is faster)."""
    shapes = []
    for row in receipt.per_shape or []:
        times = row.get("t_us") or {}
        bar_side = row.get("bar_side")
        entry = ((receipt.bars or {}).get("shapes") or {}).get(row.get("shape")) or {}
        launch_from = row.get("launch_from") or entry.get("launch_from")
        shapes.append({
            "shape": row.get("shape"),
            "kind": row.get("kind"),
            "in_dispatch": row.get("in_dispatch"),
            **({"interpolated": True} if row.get("interpolated") else {}),
            "candidate_us": times.get("candidate"),
            "bar_us": times.get(bar_side) if bar_side else None,
            "bar_side": bar_label(row, receipt.bars),
            **({"launch_from": launch_from} if bar_side and launch_from else {}),
            "vs_bar": row.get("vs_bar"),
            "regressed": row.get("regressed"),
            **({"unjudged": row.get("unjudged_reason") or row.get("unjudged")} if row.get("unjudged") else {}),
        })
    checks = receipt.checks or {}
    gate = {key: value for key, value in (receipt.gate or {}).items() if key != "excluded"} or None
    return {
        "schema": RESULT_SCHEMA,
        "task": receipt.task,
        **(task_info or {}),
        "verdict": receipt.verdict,
        "official": receipt.official,
        **({"note": (receipt.gate or {}).get("why") or UNOFFICIAL} if not receipt.official else {}),
        "scored": receipt.scored,
        "counted": receipt.counted,
        "task_score": receipt.task_score,
        "speedup": receipt.speedup,
        "shapes_in_dispatch": receipt.shapes_in_dispatch(),
        "dispatch": receipt.dispatch,
        "threshold": receipt.threshold,
        "held_out_gate": gate,
        "regressions": [item.get("shape") for item in receipt.regressions or []],
        "reason": receipt.reason,
        "advisories": {key: checks[key] for key in ADVISORIES if key in checks},
        "patch_sha256": receipt.patch_sha256,
        "shapes": shapes,
    }


def write(receipt: Receipt, directory: Path, *, task_info: dict | None = None) -> tuple[Path, Path]:
    """`receipt.json` (everything the evaluator recorded) and `result.json` (`result`) into `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    full = directory / "receipt.json"
    full.write_text(json.dumps(receipt.as_dict(), indent=1, sort_keys=True) + "\n")
    compact = directory / "result.json"
    compact.write_text(json.dumps(result(receipt, task_info=task_info), indent=1) + "\n")
    return full, compact


def load(path: Path) -> Receipt:
    """A receipt from its file; fields this version does not know are left out."""
    raw = json.loads(Path(path).read_text())
    known = set(Receipt.__dataclass_fields__)
    return Receipt(**{key: value for key, value in raw.items() if key in known})


def aggregate(receipts: Iterable[Receipt], tasks: Sequence[str], origins: dict[str, str] | None = None) -> dict:
    """The suite summary over `tasks`: the number of counted wins (split by starter origin, `origins`) and the
    geometric mean of the task scores (a missing receipt scores 1.0). A task whose baseline broke or whose evaluation
    was unscorable is out of N and listed, and the summary says it is incomplete."""
    by_task: dict[str, Receipt] = {}
    for receipt in receipts:
        if receipt.task not in tasks:
            raise ScoreError(f"{receipt.task} is not a task of this suite")
        if receipt.task in by_task:
            raise ScoreError(f"{receipt.task} has two receipts; one submission per task per run")
        by_task[receipt.task] = receipt
    out_of_n = sorted(name for name, item in by_task.items() if item.unscorable)
    counted = [name for name in tasks if name not in set(out_of_n)]
    if not counted:
        raise ScoreError("no task to score")
    values = [by_task[name].task_score if name in by_task else 1.0 for name in counted]
    wins = [name for name in counted if name in by_task and by_task[name].scored and by_task[name].counted]
    split: dict[str, int] = {}
    for name in wins:
        origin = (origins or {}).get(name, "unknown")
        split[origin] = split.get(origin, 0) + 1
    return {
        "n": len(counted),
        "submitted": len(by_task),
        "wins": len(wins),
        "wins_by_origin": split,
        "score": math.exp(sum(math.log(value) for value in values) / len(values)),
        "scored": sum(1 for name in counted if name in by_task and by_task[name].scored),
        "out_of_n": out_of_n,
        "complete": not out_of_n,
        "official": all(item.official for item in by_task.values()),
        "verdicts": {verdict: sum(item.verdict == verdict for item in by_task.values()) for verdict in VERDICTS},
        "per_task": {name: (by_task[name].task_score if name in by_task else None) for name in tasks},
    }
