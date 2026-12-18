"""Record a task's reference times from its validation run (`flybench validate TASK --scenario aa`).

The bars themselves (per shape the faster of production's dispatch and the starting code, picked in a calibration run)
are frozen offline in `bars.json`; nothing here picks a side, but `freeze` refuses a validation run whose unchanged
starting code already beats the bars production sets (its own kernels, and its own launch of the task's FlyDSL kernel)
by more than the task's published noise (`starting_code_gain`, `starting_code_violations`, RULES D4). `times.json`
records, per timed shape, the bar's time in the run (`bar_us`) and, for the agent's information only, the starting
code's (`starter_us`: the run's candidate was the starting code); the task's A/A reading (`aa`: the geometric mean
over the timed shapes of the bar's time over its fresh-process replica's) and the task's published noise: the
**largest per-shape distance from 1** among those readings, not the distance of their geometric mean (RULES D3). A
geometric mean can sit close to 1 while one shape's bar and replica differ by several percent; the task's noise must
cover the worst shape so a shape-level win or regression inside the rerun spread is not called. `worst_shape` and
`worst_shape_aa` name the reading that sets it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

from . import catalog, reach, residency, score


def worst_reading(times: dict) -> tuple[str, float] | None:
    """The shape whose bar-over-replica A/A reading is furthest from 1, and that reading, or None."""
    readings = [(shape, float(row["aa"])) for shape, row in times.items() if row.get("aa") is not None]
    return max(readings, key=lambda item: abs(item[1] - 1.0)) if readings else None


def starting_code_gain(pairs: Iterable[tuple[float, float]]) -> float | None:
    """The unchanged starting code's score over the bars production sets (RULES D4).

    `pairs` are `(bar time, starting code time)` on the task's shapes whose bar is one production sets (see
    `production_bar`): its own kernel (`external`: CK, asm, HIP, Triton, hipBLASLt, TileLang or production's FlyDSL
    at its version), or its own launch of the task's FlyDSL kernel (`launch_from: production`: a tuned row or the
    default launch, owner decision 92). RULES D4: the bar is the faster of production's dispatch and the starting
    code at its default launch, so a geometric mean above 1 means the starting code already beats the bars production
    sets. A `launch_from: starter` bar is left out: it is the starting code itself (and a launch found by a sweep is
    never a bar), so its quotient is not a bar choice. None where no shape's bar is one production sets.
    """
    ratios = [float(bar) / float(starter) for bar, starter in pairs if bar and starter]
    return math.exp(sum(math.log(ratio) for ratio in ratios) / len(ratios)) if ratios else None


def production_bar(entry: dict | None) -> bool:
    """Whether a shape's bar is one production sets: its own kernel (`external`), or its own launch of the task's
    FlyDSL kernel (`launch` with `launch_from: production`, owner decision 92: a tuned launch row, or the default
    launch `{}` - the owner decision names the 3 `topk.f32.prefill.deepseek-v4.1-flash` shapes whose bar is
    production's default launch, the same code as the starter, so their re-pick is provenance-only). A
    `launch_from: starter` bar is the starting code itself and is not a production bar. `entry` is a bars.json entry
    (`bar.side`) or a receipt's bars summary row (`side`, `Bars.summary`)."""
    entry = entry or {}
    side = (entry.get("bar") or {}).get("side") or entry.get("side")
    return side == "external" or (side == "launch" and entry.get("launch_from") == "production")


def starting_code_violations(pairs: Iterable[tuple[str, float, float]], noise: float) -> list[tuple[str, float]]:
    """The production-bar shapes whose unchanged starting code already beats the bar by more than `noise` (RULES D4).

    `pairs` are `(shape, bar time, starting code time)` and `noise` is the task's published noise. The geometric mean
    `starting_code_gain` can hide a fast-starter shape in a task whose other production bars are much faster than the
    starting code (v0.2.0 `gemm.bf16.kimi-k3.1-pro`: two shapes at 1.14-1.16x lost in a 0.49x mean), so both checks
    run: the task score and every production-bar shape. A launch bar frozen at production's launch is a production
    bar (owner decision 92: `indexer.fp8.prefill.kimi-k3.1-pro` c1-m16384 1.0905x, `topk.f32.prefill.deepseek-v4.1-
    flash` 3 shapes); a `launch_from: starter` bar is the starting code itself and is left out. Sorted worst first.
    """
    return sorted(((shape, float(bar) / float(starter)) for shape, bar, starter in pairs
                   if bar and starter and float(bar) / float(starter) > 1.0 + float(noise)), key=lambda item: -item[1])


def freeze(task: catalog.Task, receipt_path: Path, *, write: bool = False) -> dict:
    """The times the validation receipt gives `task` (and writes, with `write`), and the starter-calibrated residency
    levels the receipt measured for every gate shape (owner decision 95: written beside `times.json` as
    `residency.json`; a receipt without the measurement refuses the freeze).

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
    bars = (receipt.bars or {}).get("shapes") or {}
    times, missing, production = {}, [], []  # production: (shape, bar time, starting code time), production bars
    for shape in task.timed_shapes:
        row = rows.get(shape) or {}
        side, measured = row.get("bar_side"), row.get("t_us") or {}
        if not side or side not in measured:
            missing.append(shape)
            continue
        times[shape] = {"bar_us": measured[side], "starter_us": measured.get("candidate"),
                        **({"aa": round(row["aa"], 5)} if row.get("aa") else {})}
        if production_bar(bars.get(shape)):
            production.append((shape, measured[side], measured.get("candidate")))
    pairs = (receipt.speedup or {}).get("pairs")
    worst = worst_reading(times)
    worst_shape, worst_aa = worst if worst else (None, None)
    noise = abs(worst_aa - 1.0) if worst_aa is not None else abs(aa - 1.0)
    published = round(noise, 5)
    gain = starting_code_gain([(bar, starter) for _, bar, starter in production])
    over = starting_code_violations(production, published)
    if over or (gain is not None and gain > 1 + published):
        detail = (f"; {len(over)} shape(s) over 1 + noise, worst {over[0][0]} {over[0][1]:.4f}"
                  if over else "")
        raise ValueError(f"{task.task_id}: the unchanged starting code already scores {gain:.4f} over the bars "
                         f"production sets (task noise {published:.2%}){detail}; the bar must be the faster of "
                         f"production's dispatch and the starting code at its default launch (RULES D4) - re-pick "
                         f"those shapes' bars as the starting code before freezing")
    # Owner decision 95: the freeze also stores each gate shape's residency level, measured on the starter by the
    # concurrency gate in this validation run. A receipt without it is not a freeze.
    residency_record = residency.from_receipt(receipt, task)
    if write:
        record = {"measured": f"validation run, FlyDSL {task.suite.flydsl['version']}",
                  "aa": {"geomean": round(aa, 5), "noise": round(noise, 5), "pairs": pairs,
                         **({"worst_shape": worst_shape, "worst_shape_aa": round(worst_aa, 5)}
                            if worst_shape is not None else {})},
                  "shapes": times}
        (task.directory / "times.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        residency.write(residency_record, task.directory)
    return {"task": task.task_id, "timed": len(times), "missing": missing, "aa": aa, "pairs": pairs,
            "noise": round(noise, 5), "worst_shape": worst_shape,
            **({"starting_code_gain": round(gain, 5)} if gain is not None else {}),
            "residency": {shape: entry["level"] for shape, entry in residency_record["shapes"].items()}}
