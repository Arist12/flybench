"""Owner decision 95: starter-calibrated residency levels stored with the task (`flybench/residency.py`)."""

from __future__ import annotations

import json

from flybench import residency, score
from fixtures import write_task


def _measured(task, level="strict"):
    shapes = {shape: {"level": level, "grid": 640, "occupancy": 4, "blocks": 353, "free_slots": 636,
                      "free_per_xcd": 76, "free_cus": 0, "fit_one_background": 4, "xcds": 8,
                      "why": f"the starter passed {level}"} for shape in task.timed_shapes}
    return {"concurrency": {"shapes": list(shapes), "residency": shapes,
                            "all_grids": {shape: 640 for shape in shapes}}}


def test_from_receipt_stores_a_level_for_every_gate_shape(tmp_path):
    task = write_task(tmp_path, residency_levels=False)
    receipt = score.Receipt(task=task.task_id, verdict="scored", reason="", patch_sha256="0",
                            checks=_measured(task))
    record = residency.from_receipt(receipt, task)
    assert record["schema"] == residency.SCHEMA and record["task"] == task.task_id
    assert record["fingerprint"] == residency.fingerprint(task)
    assert record["protocol"] == residency.protocol(task)
    assert set(record["shapes"]) == set(task.timed_shapes)
    assert residency.levels(record) == {shape: "strict" for shape in task.timed_shapes}


def test_from_receipt_refuses_a_partial_measurement(tmp_path):
    import pytest

    task = write_task(tmp_path, residency_levels=False)
    partial = _measured(task)
    partial["concurrency"]["residency"].pop(task.timed_shapes[0])
    with pytest.raises(ValueError, match="no residency level for gate shape"):
        residency.from_receipt({"checks": partial}, task)


def test_check_holds_a_task_to_a_present_and_current_record(tmp_path):
    task = write_task(tmp_path, residency_levels=False)
    assert any("residency.json is missing" in item for item in residency.problems(task))
    record = residency.from_receipt({"checks": _measured(task)}, task)
    residency.write(record, task.directory)
    task = write_task.load(tmp_path, task.task_id) if hasattr(write_task, "load") else task
    assert residency.problems(task) == []
    # A changed protocol makes the stored levels stale.
    changed = dict(record)
    changed["protocol"] = {**record["protocol"], "hang_s": 12.0}
    residency.write(changed, task.directory)
    from flybench import catalog
    fresh = catalog.load_task(task.task_id, root=tmp_path / "tasks")
    assert any("protocol is stale" in item for item in residency.problems(fresh))
    # A changed fingerprint (task gate inputs) is stale too.
    changed = {**record, "fingerprint": "0" * 64}
    residency.write(changed, task.directory)
    fresh = catalog.load_task(task.task_id, root=tmp_path / "tasks")
    assert any("is stale" in item for item in residency.problems(fresh))


def test_a_strict_level_must_leave_fewer_slots_than_the_grid_on_every_xcd(tmp_path):
    task = write_task(tmp_path, residency_levels=False)
    record = residency.from_receipt({"checks": _measured(task)}, task)
    for entry in record["shapes"].values():
        entry["grid"] = 640
        entry["free_slots"] = 640  # not fewer than the grid
        entry["free_per_xcd"] = 0  # no free slot on some XCD
    residency.write(record, task.directory)
    from flybench import catalog
    fresh = catalog.load_task(task.task_id, root=tmp_path / "tasks")
    found = residency.problems(fresh)
    assert any("not fewer than the grid" in item for item in found)
    assert any("no free slot on some XCD" in item for item in found)


def test_the_record_is_stored_as_json_beside_the_task(tmp_path):
    task = write_task(tmp_path)
    raw = json.loads((task.directory / "residency.json").read_text())
    assert raw["schema"] == residency.SCHEMA and raw["task"] == task.task_id
    assert residency.level(task, task.timed_shapes[0]) == "strict"
    assert residency.level(task, "no-such-shape") is None


def test_for_shape_follows_the_starter_grid_for_unmeasured_shapes():
    """A candidate can shift the gate selection onto a timed shape the starter's freeze did not pick: the level
    follows the *starter's* grid (the record's `grids`, never the candidate's launch geometry): a measured shape of
    the same grid first, then the one-wave room only on a task whose starter needs it, else strict."""
    record = {
        "grids": {"a": 1940, "b": 64, "c": 9, "d": 100, "e": 300, "g": 64, "h": 1940},
        "shapes": {
            "a": {"level": "strict", "grid": 1940},
            "b": {"level": "relaxed", "grid": 64},
            "c": {"level": "relaxed", "grid": 9},
        },
    }
    assert residency.for_shape(record, "a") == ("strict", "task")
    assert residency.for_shape(record, "b") == ("relaxed", "task")
    # The starter traced the shape but the freeze did not gate it: its starter grid finds a measured level.
    assert residency.for_shape(record, "g") == ("relaxed", "same_grid")
    assert residency.for_shape(record, "h") == ("strict", "same_grid")
    # No measured shape of that starter grid: the one-wave room only where the starter needs it, else strict.
    assert residency.for_shape(record, "d") == ("relaxed", "unmeasured_one_wave")
    assert residency.for_shape(record, "e") == ("strict", "unmeasured")
    # The grid is the starter's: a shape the starter never traced cannot borrow a candidate grid.
    assert residency.for_shape(record, "unknown-shape") == ("strict", "unmeasured")
    # An all-strict task never downgrades an unmeasured shape to relaxed, even for a one-wave starter grid.
    all_strict = {"grids": {"x": 64, "a": 1940}, "shapes": {"a": {"level": "strict", "grid": 1940}}}
    assert residency.for_shape(all_strict, "x") == ("strict", "unmeasured")
    # No record at all: strict (background_blocks still falls back to relaxed when strict is unavailable).
    assert residency.for_shape(None, "x") == ("strict", "unmeasured")


def test_from_receipt_refuses_a_shape_the_starter_failed_at_both_levels(tmp_path):
    """A starter that hangs at strict and relaxed leaves no measured level: freeze must refuse the receipt rather
    than store `strict` (Neon round 3, defect 1)."""
    import pytest

    task = write_task(tmp_path, residency_levels=False)
    measured = _measured(task)
    entry = measured["concurrency"]["residency"][task.timed_shapes[0]]
    entry["level"] = None
    entry["why"] = "the starter failed strict (streams) and relaxed (streams)"
    with pytest.raises(ValueError, match="no residency level for gate shape"):
        residency.from_receipt({"checks": measured}, task)
