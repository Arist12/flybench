"""Record a task's reference times from its validation run (`flybench validate TASK --scenario aa`).

The bars themselves (per shape the faster of production's dispatch and the starting code, picked in a calibration
run) are frozen offline in `bars.json`; nothing here picks a side. `times.json` records, per timed shape, the bar's
time in the run (`bar_us`) and, for the agent's information only, the starting code's (`starter_us`: the run's
candidate was the starting code); the task's A/A reading (`aa`: the geometric mean over the timed shapes of the bar's
time over its fresh-process replica's) and the task's published noise: the **largest per-shape distance from 1** among
those readings, not the distance of their geometric mean (RULES D3). A geometric mean can sit close to 1 while one
shape's bar and replica differ by several percent; the task's noise must cover the worst shape so a shape-level win or
regression inside the rerun spread is not called. `worst_shape` and `worst_shape_aa` name the reading that sets it.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import catalog, reach, score


def worst_reading(times: dict) -> tuple[str, float] | None:
    """The shape whose bar-over-replica A/A reading is furthest from 1, and that reading, or None."""
    readings = [(shape, float(row["aa"])) for shape, row in times.items() if row.get("aa") is not None]
    return max(readings, key=lambda item: abs(item[1] - 1.0)) if readings else None


def freeze(task: catalog.Task, receipt_path: Path, *, write: bool = False) -> dict:
    """The times the validation receipt gives `task` (and writes, with `write`).

    The published noise is the largest per-shape distance from 1 among the A/A readings, so it does not shrink when
    the per-shape deviations happen to cancel in their geometric mean.
    """
    reach.assert_ok(task)
    receipt = score.load(receipt_path)
    if receipt.verdict != "scored":
        raise ValueError(f"{receipt_path}: the validation run was {receipt.verdict}, not scored")
    aa = (receipt.speedup or {}).get("aa")
    if aa is None:
        raise ValueError(f"{receipt_path}: no A/A reading (run `flybench validate --scenario aa`)")
    rows = {row["shape"]: row for row in receipt.per_shape}
    times, missing = {}, []
    for shape in task.timed_shapes:
        row = rows.get(shape) or {}
        side, measured = row.get("bar_side"), row.get("t_us") or {}
        if not side or side not in measured:
            missing.append(shape)
            continue
        times[shape] = {"bar_us": measured[side], "starter_us": measured.get("candidate"),
                        **({"aa": round(row["aa"], 5)} if row.get("aa") else {})}
    pairs = (receipt.speedup or {}).get("pairs")
    worst = worst_reading(times)
    worst_shape, worst_aa = worst if worst else (None, None)
    noise = abs(worst_aa - 1.0) if worst_aa is not None else abs(aa - 1.0)
    if write:
        record = {"measured": f"validation run, FlyDSL {task.suite.flydsl['version']}",
                  "aa": {"geomean": round(aa, 5), "noise": round(noise, 5), "pairs": pairs,
                         **({"worst_shape": worst_shape, "worst_shape_aa": round(worst_aa, 5)}
                            if worst_shape is not None else {})},
                  "shapes": times}
        (task.directory / "times.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return {"task": task.task_id, "timed": len(times), "missing": missing, "aa": aa, "pairs": pairs,
            "noise": round(noise, 5), "worst_shape": worst_shape}
