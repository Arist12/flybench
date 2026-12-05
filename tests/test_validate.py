import argparse

import pytest

from fixtures import write_task
from flybench import validate


def test_the_flush_probe_times_the_largest_shape_cold(tmp_path):
    task = write_task(tmp_path)
    probe = validate.flush_task(task)
    assert probe.timed_shapes == ("v1",) and probe.exec_mode == "cold-eager"


def test_a_probe_wraps_the_entry_point():
    source = "def build(N):\n    return lambda *a, **k: None\n"
    for probe in validate.PROBES:
        text = validate.wrapped(source, "build", next(s for s in validate.SCENARIOS if s.name == probe).probe)
        compile(text, "probe", "exec")
        assert text.startswith(source.rstrip("\n")) and "_probe_inner = build" in text


def _aa(rows, blocks, verdict="scored"):
    from flybench import score

    receipt = score.Receipt(task="t", verdict=verdict, reason="", patch_sha256="0", per_shape=rows, checks={})
    return receipt, {"block_times": blocks}


def test_the_release_gate_holds_production_against_its_twin():
    rows = [{"shape": "a", "kind": "timed", "bar_side": "external"},
            {"shape": "b", "kind": "timed", "bar_side": "production"}]
    steady = {"a": {"external": [100.0, 101.0, 99.0], "external_twin": [100.5, 100.0, 99.5],
                    "candidate": [400.0, 410.0, 390.0]},
              "b": {"production": [50.0, 50.2, 49.8], "production_twin": [50.1, 50.0, 49.9],
                    "candidate": [80.0, 82.0, 79.0]}}
    receipt, observed = _aa(rows, steady)
    estimate = validate.bar_aa(receipt, observed)
    assert estimate["pairs"] == 3 and abs(estimate["ratio"] - 1.0) < 0.01
    ok, why = validate.judge(validate.SCENARIOS[0], receipt, observed=observed)
    assert ok, why   # a slow starting code (the candidate) plays no part in the gate
    noisy = {**steady, "a": {**steady["a"], "external_twin": [80.0, 125.0, 100.0]}}
    ok, why = validate.judge(validate.SCENARIOS[0], *_aa(rows, noisy)[0:1], observed={"block_times": noisy})
    assert not ok and "the bar against itself" in why


def test_the_release_gate_needs_the_starting_code_correct_everywhere():
    receipt, observed = _aa([], {}, verdict="incorrect")
    ok, why = validate.judge(validate.SCENARIOS[0], receipt, observed=observed)
    assert not ok and "expected scored" in why


def test_freeze_records_production_times_and_never_picks_a_side(tmp_path):
    import json

    from flybench import freeze, score

    task = write_task(tmp_path)
    before = task.bars_path.read_text()
    rows = [{"shape": "v0", "kind": "timed", "bar_side": "production",
             "t_us": {"production": 6.0, "production_twin": 6.1, "candidate": 10.0}},
            {"shape": "v1", "kind": "timed", "bar_side": "production", "t_us": {"production": 8.0, "candidate": 7.0}}]
    receipt = score.Receipt(task=task.task_id, verdict="scored", reason="", patch_sha256="0", per_shape=rows,
                            checks={"bar_check_us": {"v0": 5.9, "v1": 7.9}})
    score.write(receipt, tmp_path / "aa")
    out = freeze.freeze(task, tmp_path / "aa" / "receipt.json", write=True)
    assert out["timed"] == 2 and out["missing"] == []
    assert task.bars_path.read_text() == before, "the bars are production's dispatch: freeze never changes them"
    times = json.loads((task.directory / "times.json").read_text())["shapes"]
    assert times["v0"] == {"bar_us": 6.0, "check_us": 5.9, "starter_us": 10.0}
    from flybench import brief

    assert brief.starter_over_cap(task) == ""
    over = {"v1": {"extra_mib": 700.0, "cap_mib": 64}}
    receipt = score.Receipt(task=task.task_id, verdict="scored", reason="", patch_sha256="0", per_shape=rows,
                            checks={"bar_check_us": {"v0": 5.9, "v1": 7.9}, "starter_over_cap": over})
    score.write(receipt, tmp_path / "aa")
    freeze.freeze(task, tmp_path / "aa" / "receipt.json", write=True)
    assert json.loads((task.directory / "times.json").read_text())["starter_over_cap"] == over
    assert "up to 700 MiB" in brief.starter_over_cap(task) and "resource_exceeded" in brief.task_md(task)


def test_a_calibration_writes_each_pool_rows_times_and_nothing_else_does(tmp_path):
    import json

    from fixtures import TOY, run
    from flybench import bars, cli, evaluate, hidden, score

    task = write_task(tmp_path)
    launch = {"bar": {"side": "launch", "set_by": "production launch"}, "launch": {}, "launch_from": "production"}
    shapes = [{"params": {"M": 64, "N": 256, "dtype": "bf16"}, "bar": launch},   # a public shape
              {"params": {"M": 96, "N": 256, "dtype": "bf16"}, "bar": launch},
              {"params": {"M": 200, "N": 512, "dtype": "bf16"}, "bar": launch},
              {"params": {"M": 300, "N": 512, "dtype": "bf16"}}]                   # no bar
    pool = tmp_path / "hidden"
    pool.mkdir()
    (pool / f"{TOY}.json").write_text(json.dumps({"schema": hidden.SCHEMA, "task": TOY, "shapes": shapes}))
    rows, info = hidden.pool(task, evaluate.Secrets(b"k" * 32), directory=pool)
    timed = validate.calibration_task(task, hidden.count(task, directory=pool))
    table = bars.load(task).with_hidden({row["id"]: row["bar"] for row in rows if row["bar"]})
    receipt, _, _ = run(timed, hidden_in={row["id"]: row["params"] for row in rows}, hidden_info=info, bars=table,
                        calibrate=True, workers={"candidate": {"ns": 800}})
    out = validate.pool_times(timed, rows, receipt, directory=pool)
    assert out["schema"] == validate.POOL_TIMES_SCHEMA and out["rows"] == "all" and out["pairs"] == 1
    assert out["pool_sha256"] == info["sha256"] and [item["index"] for item in out["shapes"]] == [0, 1, 2, 3]
    first, second, third, last = out["shapes"]
    assert "public shape" in first["untimed"] and first["params"] == shapes[0]["params"]
    assert second["params"] == shapes[1]["params"] and second["bar_side"] == "launch"
    assert second["side"] == "production" and second["launch_from"] == "production"
    assert second["candidate_us"] < second["bar_us"] and second["ratio"] > 1.2 and "candidate_us" in third
    assert last["bar_side"] is None and "no bar" in last["untimed"]
    score.write(receipt, tmp_path / "receipt")
    for name in ("receipt.json", "result.json"):
        assert '"M": 96' not in (tmp_path / "receipt" / name).read_text(), "params stay in pool_times.json"
    assert cli.rows_shard("1:4") == (1, 4)
    for bad in ("4:4", "x", "1:2:3"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.rows_shard(bad)
    assert "calibrate" in validate.EXPLICIT and "calibrate" in {item.name for item in validate.SCENARIOS}
