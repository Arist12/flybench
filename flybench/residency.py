"""Starter-calibrated residency levels (owner decision 95, flybench 0.2.2).

At freeze each gate shape's residency level is measured on the starter — the unchanged starting code, through the
concurrency gate at the task's gate shapes — and stored with the task in `residency.json`:

- `strict`: the background leaves a free candidate slot on every XCD and fewer free slots in total than the
  candidate's grid, so a grid barrier that needs every CTA resident cannot pass while a kernel without one runs in
  waves.
- `relaxed`: the one-wave room the starter itself needs (a grid no larger than the device is placed in one pass, so
  squeezing it below its wave hangs a kernel with no barrier at all). A shape whose starter hangs at strict is
  stored relaxed: a candidate may rely on co-residency no more than the production kernel it replaces, and one that
  hangs at the level the starter survives is `incorrect`.

The evaluation applies the stored level to the candidate in the 3-stream, graph and stress tests
(`flybench/concurrency.py::background_blocks`). Unknown resources (no occupancy or no kernel block threads) never
mean zero free CUs: the background stays at the fraction of the CUs with at least one free CU, and the record says
`level="relaxed"`, `level_source="unknown_resources"`.

`flybench check` holds every task to a residency record that is present and current: a level for every gate shape,
the same protocol, and a fingerprint of the task's gate inputs (its shapes and dispatch rows, editable subtree and
stock patches, the concurrency protocol and the suite's FlyDSL pin). A changed task or protocol makes the record
stale until the next freeze re-measures it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import concurrency

SCHEMA = "flybench.residency/1"
FILENAME = "residency.json"
LEVELS = concurrency.RESIDENCY_LEVELS


def path(directory: str | Path) -> Path:
    return Path(directory) / FILENAME


def load(directory: str | Path) -> dict:
    """The task's stored residency record, or {} when it has none (or the file is unreadable)."""
    source = path(directory)
    if not source.is_file():
        return {}
    try:
        found = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def protocol(task) -> dict:
    """The concurrency protocol the levels were measured under (the task's settings over the suite's defaults, plus
    the task's recorded gate exceptions: a task that turns the pool-wrap probe off has a different protocol)."""
    settings = dict(task.settings.get("concurrency") or {})
    out = {key: settings.get(key, value) for key, value in concurrency.DEFAULTS.items()}
    reason = (getattr(task, "concurrency", None) or {}).get("pool_wrap")
    if reason:
        out["pool_wrap"] = "not run: the task records that the starting code wraps a per-call workspace pool"
    return out


def fingerprint(task) -> str:
    """sha256 of the task's gate inputs: a changed shape, dispatch row, editable file set, stock patch, concurrency
    protocol or FlyDSL pin makes the stored levels stale."""
    raw = task.raw or {}
    payload = {
        "task": task.task_id,
        "shapes": raw.get("shapes"),
        "editable": list(task.editable),
        "subtree": list(task.subtree),
        "stock_patches": list(task.stock_patches),
        "protocol": protocol(task),
        "flydsl": task.suite.flydsl,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def levels(record: dict | None) -> dict[str, str]:
    """The stored level per shape (`{shape: "strict"|"relaxed"}`); malformed entries are left out."""
    shapes = (record or {}).get("shapes") if isinstance(record, dict) else None
    found: dict[str, str] = {}
    for shape, entry in (shapes or {}).items():
        if isinstance(entry, dict) and entry.get("level") in LEVELS:
            found[str(shape)] = str(entry["level"])
    return found


def level(task, shape: str) -> str | None:
    """The stored residency level of one gate shape, or None."""
    return levels(getattr(task, "residency", None)).get(shape)


def for_shape(record: dict | None, shape: str, cus: int = concurrency.DEFAULT_CUS) -> tuple[str, str]:
    """The level a gate shape runs at, and where it came from.

    The stored level when the task measured this shape (`source="task"`). A candidate can shift the gate selection
    onto a timed shape the starter's freeze did not pick. That shape is resolved from the **starter's** grid (the
    record's `grids`, never the candidate's launch geometry): a measured shape with the same starter grid first
    (`source="same_grid"`, relaxed when any such shape is relaxed); else, only when the task's starter does need the
    one-wave room somewhere (a measured relaxed shape) and the starter grid is one-wave (`G <= CUs`), the relaxed
    level (`source="unmeasured_one_wave"`); else `strict` (`source="unmeasured"`). An all-strict task therefore stays
    strict on unmeasured shapes, and a candidate that collapses its grid below the device on an unmeasured shape
    does not buy itself a relaxed background."""
    stored = levels(record)
    if shape in stored:
        return stored[shape], "task"
    entries = (record or {}).get("shapes") if isinstance(record, dict) else None
    grids = (record or {}).get("grids") if isinstance(record, dict) else None
    starter_grid = None
    if isinstance(grids, dict) and shape in grids and grids[shape] is not None:
        starter_grid = grids[shape]
    if starter_grid is not None:
        if isinstance(entries, dict):
            same = {item.get("level") for item in entries.values()
                    if isinstance(item, dict) and item.get("grid") == starter_grid and item.get("level") in LEVELS}
            if same:
                return ("relaxed" if "relaxed" in same else "strict"), "same_grid"
        if int(starter_grid) <= int(cus) and "relaxed" in set(stored.values()):
            return "relaxed", "unmeasured_one_wave"
    return "strict", "unmeasured"


def from_receipt(receipt, task) -> dict:
    """The residency record a validation/residency receipt measured on the starter.

    `receipt` is a `flybench.score.Receipt` or its dict: `checks.concurrency.residency` holds the per-gate-shape
    measurement (the level plus the strict/relaxed backgrounds), `checks.concurrency.all_grids` the CTA grids the
    gate selection used. Raises ValueError naming what is missing: `freeze` must not write a partial record."""
    checks = receipt.get("checks") if isinstance(receipt, dict) else getattr(receipt, "checks", None)
    gate = ((checks or {}).get("concurrency") or {}) if isinstance(checks, dict) else {}
    measured = gate.get("residency") if isinstance(gate.get("residency"), dict) else {}
    if not measured:  # older receipts keep the measurement on the candidate side record
        side = ((gate.get("sides") or {}).get("candidate") or {}) if isinstance(gate.get("sides"), dict) else {}
        measured = side.get("residency") if isinstance(side.get("residency"), dict) else {}
    shapes = list(gate.get("shapes") or [])
    if not measured:
        raise ValueError("the receipt carries no starter residency measurement (run `flybench validate --scenario "
                         "aa` or `flybench residency TASK --write` with the concurrency gate)")
    if not shapes:
        raise ValueError("the receipt names no gate shape")
    out: dict[str, dict] = {}
    for shape in shapes:
        entry = measured.get(shape)
        if not isinstance(entry, dict) or entry.get("level") not in LEVELS:
            raise ValueError(f"the receipt measured no residency level for gate shape {shape}")
        level = entry["level"]
        why = entry.get("why")
        level_source = entry.get("level_source")
        # The stored level is the applied background's level: a strict attempt that could not build a strict
        # background (a grid <= XCDs, unknown resources) applied the relaxed one, and the record says relaxed.
        for attempt in LEVELS:
            results = entry.get(attempt)
            if not isinstance(results, dict) or not results:
                continue
            if all(isinstance(item, dict) and item.get("ok") for item in results.values()):
                background = next((item.get("background") for item in results.values()
                                   if isinstance(item, dict) and isinstance(item.get("background"), dict)), None)
                applied = (background or {}).get("level")
                if applied in LEVELS:
                    level = applied
                    level_source = (background or {}).get("level_source") or level_source
                    if applied != entry["level"]:
                        why = (f"strict is unavailable for grid {entry.get('grid')} (a free slot on every XCD "
                               f"already costs {concurrency.DEFAULT_XCDS} slots; applied the relaxed background, "
                               f"{level_source}); the starter passed the relaxed level")
                break
        out[shape] = {**{key: entry[key] for key in
                         ("grid", "occupancy", "blocks", "free_slots", "free_per_xcd", "free_cus",
                          "fit_one_background", "xcds") if key in entry},
                      "level": level, **({"why": why} if why else {}),
                      **({"level_source": level_source} if level_source else {})}
    grids = gate.get("all_grids") if isinstance(gate.get("all_grids"), dict) else {}
    return {
        "schema": SCHEMA,
        "task": task.task_id,
        "measured": f"validation run, FlyDSL {task.suite.flydsl['version']}",
        "protocol": protocol(task),
        "fingerprint": fingerprint(task),
        "gate_shapes": shapes,
        # Every measured CTA grid the gate selection read (not just the picked shapes): `check` re-runs the selection
        # with these and requires the picks to be covered.
        "grids": {str(shape): int(value) for shape, value in grids.items()
                  if isinstance(value, (int, float)) and not isinstance(value, bool)},
        "shapes": out,
    }


def write(record: dict, directory: str | Path) -> Path:
    """Write a residency record with the same stable JSON layout as `times.json`."""
    target = path(directory)
    target.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return target


def problems(task) -> list[str]:
    """What `flybench check` reports about one task's residency record: missing, stale or inconsistent."""
    name = task.task_id
    record = load(task.directory)
    if not record:
        return [f"{name}: residency.json is missing (freeze measures each gate shape's residency level on the starter)"]
    found: list[str] = []
    if record.get("schema") != SCHEMA:
        found.append(f"{name}: residency.json schema {record.get('schema')!r} is not {SCHEMA!r}")
    if record.get("task") != task.task_id:
        found.append(f"{name}: residency.json names task {record.get('task')!r}")
    if record.get("protocol") != protocol(task):
        found.append(f"{name}: residency.json protocol is stale (the concurrency protocol changed); re-measure at "
                     f"freeze")
    if record.get("fingerprint") != fingerprint(task):
        found.append(f"{name}: residency.json is stale (the task's gate inputs changed); re-measure at freeze")
    shapes = record.get("shapes") if isinstance(record.get("shapes"), dict) else {}
    if not shapes:
        found.append(f"{name}: residency.json holds no shape levels")
        return found
    timed = set(task.timed_shapes)
    for shape, entry in sorted(shapes.items()):
        where = f"{name}.{shape}"
        if shape not in timed:
            found.append(f"{where}: residency.json names a shape that is not timed")
            continue
        if not isinstance(entry, dict) or entry.get("level") not in LEVELS:
            found.append(f"{where}: residency level {entry.get('level') if isinstance(entry, dict) else entry!r} "
                         f"is not one of {list(LEVELS)}")
            continue
        entry_level = entry["level"]
        grid = entry.get("grid")
        if entry_level == "strict" and isinstance(grid, (int, float)) and int(grid) > 0:
            free = entry.get("free_slots")
            per_xcd = entry.get("free_per_xcd")
            if isinstance(free, (int, float)) and not int(free) < int(grid):
                found.append(f"{where}: strict level leaves {free} free slots, not fewer than the grid {grid}")
            if isinstance(per_xcd, (int, float)) and int(per_xcd) < 1:
                found.append(f"{where}: strict level leaves no free slot on some XCD")
    # The record must cover the gate selection the stored grids select today (a changed selection or a changed
    # max_shapes is stale even when the task fingerprint happened to match).
    try:
        grids = {shape: int(value) for shape, value in (record.get("grids") or {}).items()
                 if isinstance(value, (int, float))}
        selection = concurrency.gate_selection(task, grids, max_shapes=int(protocol(task).get("max_shapes",
                                                                                         concurrency.DEFAULTS["max_shapes"])))
        missing = [item["shape"] for item in selection["shapes"] if item["shape"] not in shapes]
        if missing:
            found.append(f"{name}: residency.json lacks the current gate selection's {', '.join(missing)}")
    except Exception as exc:  # noqa: BLE001 - a record that cannot be checked is reported
        found.append(f"{name}: residency gate selection could not be checked: {type(exc).__name__}: {exc}")
    return found
