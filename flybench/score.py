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
    #: the bar's time over the candidate's, per timed shape, aggregated as a geometric mean over every timed shape
    #: (RULES D3): `{geomean, shapes, pairs}`, and in a validation run with replicas `aa` (the bar against itself);
    #: None unless scored.
    speedup: dict | None = None
    bars: dict | None = None
    per_shape: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    provenance: dict | None = None
    attempts: int = 1
    baseline_failure: dict | None = None
    #: False when the candidate's processes shared the evaluator's uid (an official score needs a uid of their own,
    #: `flybench/sandbox.py`), and for a calibration run's receipt.
    official: bool = True
    #: Why the receipt is not official, where the evaluation says (`UNISOLATED`).
    note: str | None = None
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
        """The task score (RULES D3): the geometric mean over every timed shape of the bar's time over the candidate's,
        where the submission was scored; else 1.0 (production stands)."""
        if not self.scored or not self.speedup or self.speedup.get("geomean") is None:
            return 1.0
        return float(self.speedup["geomean"])

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["scored"] = self.scored
        payload["task_score"] = self.task_score
        return payload


UNISOLATED = ("unofficial: the candidate's processes shared the evaluator's uid (an official score needs a uid of "
              "their own: the evaluator running as root, flybench/sandbox.py)")


#: The advisories `result.json` carries beside the score (never gates); the receipt keeps the rest (`code_objects`,
#: `host_us`, ...). `visible_tests` is the task's self-test (`{"passed", "failed", "skipped"}`, D1): it is reported
#: for review and never part of a verdict. `stripped` is each entry the submitted patch carried that no evaluation
#: takes (outside the task's kernel subtree, binary, symlink, locked test file or over 1 MiB), with its reason: the
#: evaluator drops it (D12), and the official result names it instead of staying silent (F267).
ADVISORIES = ("compile_s", "visible_tests", "stripped")


def bar_label(row: dict, bars: dict | None = None) -> str | None:
    """Who sets a receipt row's bar, as its bars entry says (`bar.set_by`: production launch, starting code or
    production kernel); the evaluation side where the entry names none."""
    side = row.get("bar_side")
    if not side:
        return None
    entry = ((bars or {}).get("shapes") or {}).get(row.get("shape")) or {}
    return row.get("bar_expected") or entry.get("set_by") or side


def result(receipt: Receipt, *, task_info: dict | None = None) -> dict:
    """The compact, analysis-ready view of a receipt: the verdict and score, the task's published noise where
    `task_info` carries it (the worst per-shape A/A distance: a score within it is no improvement, RULES D3), the
    advisories (compile time, extra device memory, the visible self-test and the patch entries the evaluator dropped),
    `failed_checks` where a check failed
    (each call's worst error over its bound, where the comparison counts them the element fraction outside the bound,
    and the oracle child's diagnostic where it aborted on the output), `bar_unavailable` where a bar side's prepare
    failed twice at the process level (both attempts' prepare command and child log tail) or a launch bar's trace
    failed attribution (side, shapes and the offending call; the run is `unscorable`, never the candidate's),
    `attribution_remeasure` where a launch bar's call whose trace window held no FlyDSL dispatch was re-measured
    once in a fresh process (per lane: side, shapes, the calls and their first violations; the fresh span replaces
    the empty window and the run goes on),
    `prepare_retry` where a side's prepare failed once on a process or accelerator/HIP device failure and a fresh
    worker prepared the shapes instead (per retry: side, lane, shapes, the failed attempt's kind, reason and child
    traceback/log tail, `ok`: true; a bar side's second failure is `bar_unavailable`),
    `timing_retry` where a timing call's worker reported an accelerator/HIP runtime failure and fresh processes with
    fresh seeds re-timed the group instead (per retry: side, lane, the failed shape, request, seed and seed block,
    the failed attempt's kind, reason, exit, command, traceback and child log tail, `ok`: true),
    `accelerator_failure` where the candidate's timing call failed the same way in the fresh process too (side, shape,
    request, reason and both attempts; the run is `unscorable`, never `incorrect`, F318; a bar side's second failure
    is `bar_unavailable` with both attempts),
    `prepare_failure` for the candidate's own build process, `evaluator_failure` where the evaluator itself failed
    outside the per-call handling (the same reason, plus the side, command, child exit, traceback and the child's log
    tail where the exception carried them), and one row per timed shape with
    the candidate's and the bar's times, who sets the bar (`bar_side`: the bars entry's `set_by`; `launch_from` for a
    launch bar) and the speedup (the bar's time over the candidate's: above 1 the candidate is faster);
    `median_us` and `mean_over_median` are the per-side diagnostics beside that mean (F213: the score is the mean,
    D3/D8, so a single slow sample can inflate it and the median shows it); `samples` is the number of kept spans
    behind each side's mean, per process pair (F260: a bar side may stop at the GPU MODE loop's three-call minimum;
    F264: so may the candidate side, so the count is the only record that a shape's speedup rests on three spans).
    A failed check's entry keeps the oracle
    child's diagnostic where the child aborted, and a run-level worker timeout keeps the call and the child's log
    tail there too; every failed check names the input `seed` its call drew (F331), so the call can be replayed with
    `flybench evaluate --replay SIDE:REQUEST_ID=SEED` (a diagnostic: `checks.replay` lists each replayed call and
    its check, and the receipt is never official)."""
    shapes = []
    for row in receipt.per_shape or []:
        times = row.get("t_us") or {}
        bar_side = row.get("bar_side")
        entry = ((receipt.bars or {}).get("shapes") or {}).get(row.get("shape")) or {}
        launch_from = row.get("launch_from") or entry.get("launch_from")
        shapes.append({
            "shape": row.get("shape"),
            "candidate_us": times.get("candidate"),
            "bar_us": times.get(bar_side) if bar_side else None,
            "bar_side": bar_label(row, receipt.bars),
            **({"launch_from": launch_from} if bar_side and launch_from else {}),
            "speedup": row.get("speedup"),
            **({"median_us": row["median_us"]} if row.get("median_us") else {}),
            **({"mean_over_median": row["mean_over_median"]} if row.get("mean_over_median") else {}),
            **({"samples": row["samples"]} if row.get("samples") else {}),
            **({"unjudged": row.get("unjudged_reason") or row.get("unjudged")} if row.get("unjudged") else {}),
        })
    checks = receipt.checks or {}
    failed = checks.get("failed_checks") or {}
    prepare = checks.get("prepare_failure") or {}
    bar_unavailable = checks.get("bar_unavailable") or {}
    remeasure = checks.get("attribution_remeasure") or {}
    prepare_retry = checks.get("prepare_retry") or []
    timing_retry = checks.get("timing_retry") or []
    accelerator_failure = checks.get("accelerator_failure") or {}
    evaluator_failure = checks.get("evaluator_failure") or {}
    replay = checks.get("replay") or []
    return {
        "schema": RESULT_SCHEMA,
        "task": receipt.task,
        **(task_info or {}),
        "verdict": receipt.verdict,
        "official": receipt.official,
        "label": "OFFICIAL" if receipt.official else "UNOFFICIAL",
        **({"note": receipt.note} if not receipt.official and receipt.note else {}),
        "scored": receipt.scored,
        "task_score": receipt.task_score,
        "speedup": receipt.speedup,
        "reason": receipt.reason,
        # An empty list (`stripped`) is not an advisory; every non-empty advisory is reported.
        "advisories": {key: checks[key] for key in ADVISORIES if checks.get(key)},
        **({"failed_checks": failed} if failed.get("count") else {}),
        **({"bar_unavailable": bar_unavailable} if bar_unavailable else {}),
        **({"attribution_remeasure": remeasure} if remeasure else {}),
        **({"prepare_retry": prepare_retry} if prepare_retry else {}),
        **({"timing_retry": timing_retry} if timing_retry else {}),
        **({"accelerator_failure": accelerator_failure} if accelerator_failure else {}),
        **({"prepare_failure": prepare} if prepare else {}),
        **({"evaluator_failure": evaluator_failure} if evaluator_failure else {}),
        **({"replay": replay} if replay else {}),
        **({"concurrency": checks["concurrency"]} if checks.get("concurrency") else {}),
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


def aggregate(receipts: Iterable[Receipt], tasks: Sequence[str], noise: dict[str, float] | None = None) -> dict:
    """The suite summary over `tasks`: the geometric mean of the task scores (a missing receipt scores 1.0) and the
    tasks whose score clears their published noise (`above_noise`: score > 1 + the task's worst per-shape A/A
    distance, `noise`, RULES D3). A task whose baseline broke or whose evaluation was unscorable is out of N and listed, and the summary says
    it is incomplete."""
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
    above = [name for name in counted if name in by_task and by_task[name].scored
             and (noise or {}).get(name) is not None and by_task[name].task_score > 1.0 + float(noise[name])]
    return {
        "n": len(counted),
        "submitted": len(by_task),
        "score": math.exp(sum(math.log(value) for value in values) / len(values)),
        "above_noise": len(above),
        "above_noise_tasks": above,
        "scored": sum(1 for name in counted if name in by_task and by_task[name].scored),
        "out_of_n": out_of_n,
        "complete": not out_of_n,
        "official": all(item.official for item in by_task.values()),
        "verdicts": {verdict: sum(item.verdict == verdict for item in by_task.values()) for verdict in VERDICTS},
        "per_task": {name: (by_task[name].task_score if name in by_task else None) for name in tasks},
    }
