"""Record a task's reference times from its release validation run (`flybench validate TASK --scenario aa`).

The bars themselves (per shape the faster of production's dispatch and the starting code, picked in a calibration
run) are frozen offline in `bars.json`; nothing here picks a side. `times.json` records, per timed shape, the bar's
median time over the run's pairs (`bar_us`), its time in the run's correctness pass (`check_us`: the node-health
gate's reference; never copied from another side) and, for the agent's information only, the starting
code's (`starter_us`: the run's candidate was the starting code), and the shapes where the starting code allocates
more than a candidate may (`starter_over_cap`), which the brief states as a fact.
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
    rows = {row["shape"]: row for row in receipt.per_shape}
    check_us = (receipt.checks or {}).get("bar_check_us") or {}
    times, missing = {}, []
    for shape in task.timed_shapes:
        row = rows.get(shape) or {}
        side, measured = row.get("bar_side"), row.get("t_us") or {}
        if not side or side not in measured:
            missing.append(shape)
            continue
        times[shape] = {"bar_us": measured[side], "check_us": check_us.get(shape),
                        "starter_us": measured.get("candidate")}
    over = (receipt.checks or {}).get("starter_over_cap") or {}
    if write:
        record = {"measured": f"release validation, FlyDSL {task.suite.flydsl['version']}", "shapes": times}
        if over:
            record["starter_over_cap"] = over
        (task.directory / "times.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return {"task": task.task_id, "timed": len(times), "missing": missing}
