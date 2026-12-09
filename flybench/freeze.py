"""Record a task's reference times from its validation run (`flybench validate TASK --scenario aa`).

The bars themselves (per shape the faster of production's dispatch and the starting code, picked in a calibration
run) are frozen offline in `bars.json`; nothing here picks a side. `times.json` records, per timed shape, the bar's
time in the run (`bar_us`) and, for the agent's information only, the starting code's (`starter_us`: the run's
candidate was the starting code); the task's A/A reading (`aa`: the geometric mean over the timed shapes of the bar's
time over its fresh-process replica's, and `noise`, its distance from 1: the task's published noise, RULES D3).
"""

from __future__ import annotations

import json
from pathlib import Path

from . import catalog, score


def freeze(task: catalog.Task, receipt_path: Path, *, write: bool = False) -> dict:
    """The times the validation receipt gives `task` (and writes, with `write`)."""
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
    if write:
        record = {"measured": f"validation run, FlyDSL {task.suite.flydsl['version']}",
                  "aa": {"geomean": round(aa, 5), "noise": round(abs(aa - 1.0), 5), "pairs": pairs},
                  "shapes": times}
        (task.directory / "times.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return {"task": task.task_id, "timed": len(times), "missing": missing, "aa": aa, "pairs": pairs}
