"""Held-out shapes: production shapes of a task's scenario that the agent never sees.

A task's timed shapes are points of the ranges production serves; production dispatches by range (tuned-table buckets,
padding, heuristics), so a win must hold between and around the timed points too. Each release has one
evaluator-only file per task (`<FLYBENCH_HIDDEN>/<task_id>.json`, schema `flybench.hidden/1`, distributed apart from
this repository) listing the task's other production shapes (captured shapes not chosen for timing, production's rows
at other token counts and draws on production's token grid), each row `{params, bar}` with its bar frozen offline
like a timed shape's (`flybench/bars.py`: the faster of production's dispatch there and the starting code at its
default launch).

Every held-out shape is checked for correctness. The held-out shapes inside the submission's dispatch range are timed
against their bars, up to `timing.hidden_timed` of them in an order drawn from the evaluation's secret seed; the gate
reads them (`Evaluation._gate`). Without the file nothing is held out, the receipt says the gate was not evaluated,
and the submission is unofficial and never counts.

Interpolation. Where fewer than `WANT_INSIDE` real held-out shapes lie inside D, `interpolate` adds shapes along the
task's own token-like dimension (`shapes.interpolate` in `task.json`, `catalog.interpolation`: by default `M`, with
`T` moving by the same amount where a prefill's keys extend its tokens; a task whose family has no `M` and that names
no axis interpolates nothing): at each timed shape in D, its configuration (every other parameter) with the axis moved
to the geometric mean between it and its next timed neighbour of the same configuration, or to 3/4 and 4/3 of it,
rounded to the axis's grid where the task states a `step`, inside D and the task's family. An interpolated shape
takes the frozen bar of the nearest real held-out row of the same configuration (nearest along the axis in log
distance, the smaller value on a tie), never a timed shape's: a real row's bar is the faster of production and the
starting code at a point production serves. A proposal with no such row is dropped, so a configuration production
serves at a single value of the axis is never interpolated.

Calibration (`flybench validate TASK --scenario calibrate`) times every row of the file, or the rows whose index in
the file is I modulo N (`shard`), against their bars with the starting code as the candidate.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from . import paths

SCHEMA = "flybench.hidden/1"


class HiddenError(ValueError):
    """The held-out file is malformed."""


def pool_path(task_id: str, directory: Path | None = None) -> Path | None:
    base = directory or paths.hidden()
    return None if base is None else Path(base) / f"{task_id}.json"


def _rows(task, directory: Path | None, shard: tuple[int, int] | None) -> tuple[list[tuple[int, dict]], bytes] | None:
    """The file's rows with their index in it, inside `shard` (index % N == I), and the file's bytes; None without
    a file."""
    path = pool_path(task.task_id, directory)
    if path is None or not path.is_file():
        return None
    raw = path.read_bytes()
    document = json.loads(raw)
    if document.get("schema") != SCHEMA or document.get("task") != task.task_id:
        raise HiddenError(f"{path}: schema {SCHEMA!r} for task {task.task_id}")
    rows = list(enumerate(document.get("shapes") or []))
    if any(not isinstance(row, dict) or not isinstance(row.get("params"), dict) for _, row in rows):
        raise HiddenError(f"{path}: every row is an object with its `params`")
    if shard is not None:
        index, modulus = shard
        rows = [(position, row) for position, row in rows if position % modulus == index]
    return rows, raw


def check_shard(shard: tuple[int, int] | None) -> tuple[int, int] | None:
    if shard is not None and not (len(shard) == 2 and 0 <= shard[0] < shard[1]):
        raise HiddenError(f"a shard of the pool is I:N with 0 <= I < N, not {shard}")
    return shard


def pool(task, secrets, *, directory: Path | None = None, shard: tuple[int, int] | None = None
         ) -> tuple[list[dict], dict[str, Any]]:
    """The evaluation's held-out rows in the order this evaluation's seed draws, each `{id, index, params, bar}`
    (`id` is `h<i>`; `index` the row's position in the file; `bar` None where the row has none), and what the
    receipt records about the file (its sha256 and count, never a shape). A row equal to a public shape is skipped;
    `shard` keeps the rows whose index is I modulo N."""
    found = _rows(task, directory, check_shard(shard))
    if found is None:
        return [], {"evaluated": False,
                    "why": "no held-out file for this task (FLYBENCH_HIDDEN is unset or has no file for it)"}
    rows, raw = found
    public = {_key(shape.params) for shape in task.visible_shapes}
    rows = [(index, row) for index, row in rows if _key(row["params"]) not in public]
    rows.sort(key=lambda item: secrets.seed("held-out order", _key(item[1]["params"])))
    out = [{"id": f"h{number}", "index": index, "params": dict(row["params"]),
            "bar": dict(row["bar"]) if row.get("bar") else None} for number, (index, row) in enumerate(rows)]
    info = {"evaluated": True, "sha256": hashlib.sha256(raw).hexdigest(), "shapes": len(out),
            **({"rows": f"{shard[0]}:{shard[1]}"} if shard is not None else {})}
    return out, info


def file_rows(task, *, directory: Path | None = None, shard: tuple[int, int] | None = None
              ) -> list[tuple[int, dict]]:
    """The file's rows inside `shard`, each with its index in the file, public shapes included: [] without a file."""
    found = _rows(task, directory, check_shard(shard))
    return found[0] if found else []


def count(task, *, directory: Path | None = None, shard: tuple[int, int] | None = None) -> int:
    """How many rows of the file `shard` holds (public shapes included): 0 without a file."""
    return len(file_rows(task, directory=directory, shard=shard))


def load(task, secrets, *, directory: Path | None = None, shard: tuple[int, int] | None = None
         ) -> tuple[dict[str, dict], dict[str, dict], dict[str, Any]]:
    """The evaluation's held-out shapes by id (`h<i>`, in the order this evaluation's seed draws), their bar entries,
    and what the receipt records about the file (`pool`)."""
    rows, info = pool(task, secrets, directory=directory, shard=shard)
    return ({row["id"]: row["params"] for row in rows}, {row["id"]: row["bar"] for row in rows if row["bar"]},
            info)


def workload(params: Mapping[str, Any]) -> dict[str, Any]:
    """A held-out row's parameters: what the worker builds."""
    return dict(params)


#: The real held-out shapes a dispatch range needs inside it before none is interpolated.
WANT_INSIDE = 2


def _key(params: Mapping[str, Any]) -> str:
    return json.dumps(dict(params), sort_keys=True)


def _nearest(value: int, axis: str, config: str, rows: Mapping[str, Mapping[str, Any]],
             bars: Mapping[str, Mapping[str, Any]], moving: tuple[str, ...]) -> str | None:
    """The real held-out row of configuration `config` with a bar nearest to `value` along `axis` (log distance, the
    smaller value on a tie), or None."""
    best: tuple[float, int, str] | None = None
    for name, params in rows.items():
        bar = bars.get(name) or {}
        if not bar or bar.get("unjudged") or axis not in params or _config(params, axis, moving) != config:
            continue
        there = int(params[axis])
        if there < 1:
            continue
        rank = (abs(math.log(there) - math.log(value)), there, name)
        if best is None or rank < best:
            best = rank
    return best[2] if best else None


def _config(params: Mapping[str, Any], axis: str, moving: tuple[str, ...]) -> str:
    return _key({key: value for key, value in params.items() if key != axis and key not in moving})


def interpolate(task, real: Mapping[str, Mapping[str, Any]], bars: Mapping[str, Mapping[str, Any]], claimed,
                secrets) -> tuple[dict[str, dict], dict[str, dict]]:
    """Held-out shapes interpolated inside D (`i<n>`) when fewer than `WANT_INSIDE` of the real ones (`real`, their
    bar entries `bars`) lie there; the module docstring says where and with which bar. Each entry records the timed
    shape it was moved from (`interpolated_from`) and the real row whose bar it takes (`bar_from`)."""
    have = sum(1 for params in real.values() if claimed.contains(params))
    need = WANT_INSIDE - have
    found = task.interpolation
    if need <= 0 or found is None:
        return {}, {}
    axis, moving = found.axis, found.moving
    seen = {_key(params) for params in real.values()} | {_key(shape.params) for shape in task.visible_shapes}
    groups: dict[str, list[tuple[int, str]]] = {}
    for shape in task.timed_shapes:
        params = task.params(shape)
        if axis not in params or not claimed.contains(params):
            continue
        groups.setdefault(_config(params, axis, moving), []).append((int(params[axis]), shape))
    proposals: list[tuple[int, str]] = []
    for members in groups.values():
        members.sort()
        for (low, first), (high, second) in zip(members, members[1:]):
            middle = round(math.sqrt(low * high))
            if low < middle < high:
                proposals.append((middle, first if middle - low <= high - middle else second))
        for value, shape in members:
            proposals.extend((moved, shape) for moved in ((3 * value) // 4, (4 * value + 2) // 3) if moved >= 1)
    proposals.sort(key=lambda item: secrets.seed("interpolate", item[1], item[0]))
    params_out: dict[str, dict] = {}
    bars_out: dict[str, dict] = {}
    for value, shape in proposals:
        params = task.params(shape)
        if found.step is not None:
            # the axis keeps to its grid (a multiple of an integer, or of another dimension's value)
            step = found.step if isinstance(found.step, int) else int(params.get(found.step) or 1)
            value = max(step, round(value / step) * step)
        moved = dict(params, **{axis: value})
        for key in moving:
            if key in params:
                moved[key] = int(params[key]) + value - int(params[axis])
        bounds = task.shape_rules.bounds(params.get("dtype"))
        if any(key in bounds and not bounds[key][0] <= int(moved[key]) <= bounds[key][1]
               for key in (axis, *moving) if key in moved):
            continue
        if any(key in moved and int(moved[key]) < 1 for key in moving):
            continue
        if not claimed.contains(moved) or _key(moved) in seen:
            continue
        source = _nearest(value, axis, _config(params, axis, moving), real, bars, moving)
        if source is None:
            continue
        seen.add(_key(moved))
        name = f"i{len(params_out)}"
        params_out[name] = moved
        bars_out[name] = {**copy.deepcopy(dict(bars[source])), "interpolated_from": shape, "bar_from": source}
        if len(params_out) == need:
            break
    return params_out, bars_out
