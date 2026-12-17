"""The pre-freeze comparison of the published bars with the pool's live readings (F304).

`times.json` publishes each shape's bar from one validation run on one card. Every evaluation times the bar live on
its own card (RULES D4), so a stale reference changes no score; it does print the wrong speedup in the brief and
makes `--time`'s NODE CHECK fire on a clean card (topk.f32.prefill.deepseek-v4.1-flash c1-m16384, F304: a 1910.61 us
reference against 1693-1717 us live, 12.9% high). Before a release is frozen this diagnostic compares each published
bar with the pool's live readings of that shape:

- the pool's live bar is the median of the shape's fresh readings (owner decision 29): a reading older than
  `max_age_s` (6 h, the pool parity gate's fresh-witness bound) is reported but kept out of the median;
- the tolerance is the larger of 10% and the task's rerun spread: its published noise (`times.json` `aa.noise`, the
  worst per-shape A/A distance, RULES D3), or the pool's own same-diff re-scored spread where the document carries a
  larger one;
- a bar outside it is reported to be re-measured as a whole process pair on another card before the freeze:
  `flybench validate TASK --scenario aa --scenario correct --out DIR`, then
  `flybench freeze TASK DIR/aa/receipt.json --write`.

It is a release diagnostic, not a scoring gate: no score, bar, shape, tolerance, stop rule or gate reads it, and a
shape with no live reading is reported unchecked, never flagged.

The readings are a `flybench.live-bars/1` JSON document::

    {"schema": "flybench.live-bars/1",
     "rerun_spread": {"<task>": 0.0299},
     "readings": [{"task": "<task>", "shape": "<shape>", "node": "<node>", "bar_us": 1692.9864,
                   "measured_at": "2026-12-15T21:32:00Z", "measured_at_epoch": 1797370320.0,
                   "card": "4", "mode": "fast"}, ...]}

`rerun_spread` is optional (a task's same-diff re-scored spread where the pool measured one); `measured_at`,
`measured_at_epoch`, `card` and `mode` are optional labels kept in the row. `pool_disagrees` in a row marks readings
that themselves span more than the tolerance (a split or bimodal pool, so the median is not a mode).
"""

from __future__ import annotations

import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from . import brief
from .catalog import Task

SCHEMA = "flybench.live-bars/1"
#: A published bar this far or further from the pool's live median is re-measured before the freeze.
FLOOR = 0.10
#: A reading older than this is not a live reading of the pool (the parity gate's fresh-witness bound).
DEFAULT_MAX_AGE_S = 6 * 3600
_DOC_FIELDS = frozenset({"schema", "rerun_spread", "readings"})
_READING_FIELDS = frozenset({"task", "shape", "node", "bar_us", "measured_at", "measured_at_epoch", "card", "mode"})


class LiveBarsError(ValueError):
    """A `flybench.live-bars/1` document is malformed."""


def _positive(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def load(path: Path | str) -> dict:
    """The pool's live readings document at `path`, checked: its schema, its fields and its positive finite times."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise LiveBarsError(f"{path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise LiveBarsError(f"{path}: not a {SCHEMA} object")
    if doc.get("schema") != SCHEMA:
        raise LiveBarsError(f"{path}: schema {doc.get('schema')!r} is not {SCHEMA}")
    unknown = sorted(set(doc) - _DOC_FIELDS)
    if unknown:
        raise LiveBarsError(f"{path}: unknown field(s) {', '.join(unknown)}")
    readings = doc.get("readings")
    if not isinstance(readings, list):
        raise LiveBarsError(f"{path}: readings is not a list")
    rows = []
    for index, row in enumerate(readings):
        where = f"{path}: readings[{index}]"
        if not isinstance(row, dict):
            raise LiveBarsError(f"{where}: not an object")
        unknown = sorted(set(row) - _READING_FIELDS)
        if unknown:
            raise LiveBarsError(f"{where}: unknown field(s) {', '.join(unknown)}")
        for name in ("task", "shape", "node"):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise LiveBarsError(f"{where}: {name} must be a non-empty string")
        if not _positive(row.get("bar_us")):
            raise LiveBarsError(f"{where}: bar_us must be a positive number")
        rows.append(dict(row))
    spreads = doc.get("rerun_spread") or {}
    if not isinstance(spreads, dict):
        raise LiveBarsError(f"{path}: rerun_spread must be an object")
    clean = {}
    for task, value in spreads.items():
        if not isinstance(task, str) or isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value < 0:
            raise LiveBarsError(f"{path}: rerun_spread[{task}] must be a non-negative number")
        clean[task] = float(value)
    return {"readings": rows, "rerun_spread": clean}


def tolerance(noise: float | None, rerun_spread: float | None = None) -> float:
    """The deviation from the pool's live median above which a published bar is re-measured.

    The larger of 10% and the task's rerun spread: its published noise (the worst per-shape A/A distance) and, where
    the pool measured one, its same-diff re-scored spread (owner decisions 4 and 76).
    """
    return max(FLOOR, float(noise or 0.0), float(rerun_spread or 0.0))


def _epoch(row: dict) -> float | None:
    """A reading's measurement time (seconds), from `measured_at_epoch` or an ISO-8601 `measured_at`, or None."""
    value = row.get("measured_at_epoch")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        return float(value)
    text = row.get("measured_at")
    if isinstance(text, str) and text.strip():
        try:
            moment = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.timestamp()
    return None


def _times(task: Task) -> dict:
    path = task.directory / "times.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def compare(tasks: list[Task], live: dict, *, max_age_s: float | None = DEFAULT_MAX_AGE_S,
            now: float | None = None) -> tuple[list[dict], list[str]]:
    """One row per timed shape and the problems, comparing every published bar with the pool's live readings.

    A row carries the published bar, the task's noise and rerun spread, the tolerance, the shape's fresh readings
    (each with its deviation), the live median and the published bar's deviation from it, the pool's own spread and
    whether it exceeds the tolerance (`pool_disagrees`), and `flagged` when the published bar must be re-measured.
    A shape with no fresh reading is `unchecked` (a reading without a time counts as fresh); a reading naming a task
    or a shape that does not exist is a problem. `max_age_s=None` or 0 keeps every reading.
    """
    by_key: dict[tuple[str, str], list[dict]] = {}
    problems: list[str] = []
    known = {task.task_id for task in tasks}
    timed = {task.task_id: set(task.timed_shapes) for task in tasks}
    for index, row in enumerate(live.get("readings") or []):
        key = (row["task"], row["shape"])
        if row["task"] not in known:
            problems.append(f"live bars: readings[{index}] names task {row['task']}, which is not a task")
        elif row["shape"] not in timed[row["task"]]:
            problems.append(f"live bars: readings[{index}] names {row['task']} shape {row['shape']}, "
                            f"which is not a timed shape")
        else:
            by_key.setdefault(key, []).append(row)
    spreads = live.get("rerun_spread") or {}
    now = time.time() if now is None else float(now)
    rows: list[dict] = []
    for task in tasks:
        noise = brief.noise(task) or 0.0
        rerun = spreads.get(task.task_id)
        tol = tolerance(noise, rerun)
        times = _times(task).get("shapes") or {}
        for shape in task.timed_shapes:
            published = (times.get(shape) or {}).get("bar_us")
            readings = by_key.get((task.task_id, shape)) or []
            fresh, stale = [], 0
            for item in readings:
                epoch = _epoch(item)
                if max_age_s and epoch is not None and now - epoch > float(max_age_s):
                    stale += 1
                else:
                    fresh.append(item)
            row = {"task": task.task_id, "shape": shape, "published_us": published, "noise": noise,
                   "rerun_spread": rerun, "tol": tol, "stale": stale}
            if not fresh or not published:
                row.update({"unchecked": True, "readings": [], "live_median_us": None, "dev": None,
                            "pool_spread": None, "pool_disagrees": False, "flagged": False})
                rows.append(row)
                continue
            values = [float(item["bar_us"]) for item in fresh]
            median = statistics.median(values)
            dev = abs(float(published) - median) / median
            kept = [{"node": item["node"], "bar_us": float(item["bar_us"]),
                     "dev": round(abs(float(published) - float(item["bar_us"])) / float(item["bar_us"]), 6),
                     **{name: item[name] for name in ("measured_at", "measured_at_epoch", "card", "mode")
                        if name in item}} for item in fresh]
            pool_spread = (max(values) - min(values)) / median
            row.update({
                "unchecked": False, "readings": kept, "live_median_us": median, "dev": round(dev, 6),
                "pool_spread": round(pool_spread, 6), "pool_disagrees": pool_spread > tol,
                "flagged": dev > tol,
            })
            rows.append(row)
            if row["flagged"]:
                problems.append(problem(row))
    return rows, problems


def problem(row: dict) -> str:
    """The one-line report of a published bar outside the tolerance of the pool's live median."""
    direction = "above" if row["published_us"] > row["live_median_us"] else "below"
    count = len(row["readings"])
    return (f"{row['task']} {row['shape']}: published bar {row['published_us']:.4f} us is "
            f"{row['dev'] * 100:.1f}% {direction} the pool's live median {row['live_median_us']:.4f} us "
            f"({count} reading{'s' * (count != 1)}, tol {row['tol'] * 100:.1f}% = max(10%, task noise "
            f"{row['noise'] * 100:.2f}%)); re-measure it as a whole pair on another card before freeze: "
            f"flybench validate {row['task']} --scenario aa --scenario correct --out DIR, then "
            f"flybench freeze {row['task']} DIR/aa/receipt.json --write")


def summary(rows: list[dict]) -> str:
    """One line counting the compared, flagged and unchecked shapes (and pools that disagree with themselves)."""
    checked = [row for row in rows if not row.get("unchecked")]
    flagged = [row for row in checked if row.get("flagged")]
    split = [row for row in checked if row.get("pool_disagrees")]
    stale = sum(int(row.get("stale") or 0) for row in rows)
    text = (f"live bars: {len(checked)} timed shapes compared with the pool's live readings "
            f"({len(rows) - len(checked)} with no live reading); {len(flagged)} flagged for re-measure")
    if stale:
        text += f"; {stale} stale reading(s) left out"
    if split:
        text += f"; {len(split)} where the pool's own readings disagree by more than the tolerance"
    return text
