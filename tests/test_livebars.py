import json
import re

import pytest

from fixtures import write_task
from flybench import livebars


def _task(tmp_path, bars, noise=0.00849, rerun=None):
    task = write_task(tmp_path)
    rows = {shape: {"bar_us": value} for shape, value in bars.items()}
    record = {"aa": {"geomean": 1.0, "noise": noise, "pairs": 3}, "shapes": rows}
    (task.directory / "times.json").write_text(json.dumps(record))
    live = {"readings": []}
    if rerun is not None:
        live["rerun_spread"] = {task.task_id: rerun}
    return task, live


def _reading(task, shape, node, bar_us, **extra):
    return {"task": task.task_id, "shape": shape, "node": node, "bar_us": bar_us, **extra}


def test_a_published_bar_more_than_ten_percent_from_the_pool_is_flagged_for_remeasure(tmp_path):
    """F304: topk.f32.prefill.deepseek-v4.1-flash c1-m16384 published 1910.6127 us while the pool's fresh readings
    were 1692.99 (g13) and 1717.00 (v3-099) us: 12.0% above the live median and far outside the 0.85% task noise."""
    task, live = _task(tmp_path, {"v0": 1910.6127, "v1": 100.0})
    live["readings"] = [_reading(task, "v0", "pit2-p03-g13", 1692.9864, card="4", mode="fast"),
                        _reading(task, "v0", "htl-crusoe-crsuse2-m2m-v3-099", 1717.002047, card="6", mode="fast")]
    rows, problems = livebars.compare([task], live)
    row = next(item for item in rows if item["shape"] == "v0")
    assert row["flagged"] and row["dev"] == pytest.approx(0.1206, abs=1e-4)
    assert row["live_median_us"] == pytest.approx(1704.9942, abs=1e-4)
    assert row["tol"] == 0.10 and row["noise"] == 0.00849
    assert [item["node"] for item in row["readings"]] == ["pit2-p03-g13", "htl-crusoe-crsuse2-m2m-v3-099"]
    assert len(problems) == 1
    line = problems[0]
    assert line.startswith(f"{task.task_id} v0: published bar 1910.6127 us is 12.1% above the pool's live median "
                           f"1704.9942 us (2 readings, tol 10.0%")
    assert f"re-measure it as a whole pair on another card before freeze: flybench validate {task.task_id} " \
           f"--scenario aa --scenario correct --out DIR, then flybench freeze {task.task_id} " \
           f"DIR/aa/receipt.json --write" in line
    assert next(item for item in rows if item["shape"] == "v1")["unchecked"]


def test_the_remeasured_bar_is_clean_against_the_same_pool_readings(tmp_path):
    """c362c6c froze 1709.8627 us for c1-m16384; the same two pool readings are within 0.3% of it."""
    task, live = _task(tmp_path, {"v0": 1709.8627, "v1": 100.0})
    live["readings"] = [_reading(task, "v0", "pit2-p03-g13", 1692.9864),
                        _reading(task, "v0", "htl-crusoe-crsuse2-m2m-v3-099", 1717.002047)]
    rows, problems = livebars.compare([task], live)
    row = next(item for item in rows if item["shape"] == "v0")
    assert not row["flagged"] and row["dev"] == pytest.approx(0.0029, abs=1e-4)
    assert problems == []


def test_the_task_noise_is_the_rerun_spread_floor(tmp_path):
    """A task whose published noise is 14.3% (add-rmsnorm.bf16.kimi-k3.1-pro) is not flagged at 12%: the bar is
    inside its own rerun spread; a 15% deviation is outside both the noise and the 10% floor."""
    task, live = _task(tmp_path, {"v0": 100.0, "v1": 100.0}, noise=0.14298)
    live["readings"] = [_reading(task, "v0", "node-a", 88.0), _reading(task, "v0", "node-b", 88.0),
                        _reading(task, "v1", "node-a", 85.0), _reading(task, "v1", "node-b", 85.0)]
    rows, problems = livebars.compare([task], live)
    by_shape = {row["shape"]: row for row in rows}
    assert by_shape["v0"]["tol"] == 0.14298 and not by_shape["v0"]["flagged"]
    assert by_shape["v1"]["flagged"] and len(problems) == 1 and "17.6% above" in problems[0]


def test_the_pools_own_rerun_spread_raises_the_tolerance(tmp_path):
    task, live = _task(tmp_path, {"v0": 100.0, "v1": 100.0}, noise=0.01, rerun=0.15)
    live["readings"] = [_reading(task, "v0", "node-a", 88.0), _reading(task, "v1", "node-a", 85.0)]
    rows, problems = livebars.compare([task], live)
    by_shape = {row["shape"]: row for row in rows}
    assert by_shape["v0"]["tol"] == 0.15 and not by_shape["v0"]["flagged"]
    assert by_shape["v1"]["flagged"] and len(problems) == 1


def test_the_ten_percent_boundary_is_exclusive(tmp_path):
    task, live = _task(tmp_path, {"v0": 110.0, "v1": 110.1})
    live["readings"] = [_reading(task, "v0", "node-a", 100.0), _reading(task, "v1", "node-a", 100.0)]
    rows, problems = livebars.compare([task], live)
    by_shape = {row["shape"]: row for row in rows}
    assert by_shape["v0"]["dev"] == pytest.approx(0.10) and not by_shape["v0"]["flagged"]
    assert by_shape["v1"]["flagged"] and len(problems) == 1


def test_a_bimodal_pool_is_reported_as_disagreeing_not_flagged_against_the_median(tmp_path):
    """When the pool's own readings span more than the tolerance, the median is not a mode: the row says so."""
    task, live = _task(tmp_path, {"v0": 1800.0, "v1": 100.0})
    live["readings"] = [_reading(task, "v0", "node-a", 1700.0), _reading(task, "v0", "node-b", 1900.0),
                        _reading(task, "v0", "node-c", 1700.0), _reading(task, "v0", "node-d", 1900.0)]
    rows, problems = livebars.compare([task], live)
    row = next(item for item in rows if item["shape"] == "v0")
    assert not row["flagged"] and row["pool_disagrees"] and row["pool_spread"] == pytest.approx(200 / 1800)
    assert problems == []
    assert "1 where the pool's own readings disagree" in livebars.summary(rows)


def test_stale_readings_are_left_out_of_the_pool_median(tmp_path):
    """The F304 witness store: v3-099 1717.59 us is fresh, the slow-mode g42 1878.87 / g38 1917.41 and the g13
    1693.91 readings are from earlier runs. With the 6 h bound the published 1910.61 us is 11.2% above the fresh
    median; the unfiltered four-reading median (1798.23 us) sits between the modes and hides the stale reference."""
    task, live = _task(tmp_path, {"v0": 1910.6127, "v1": 100.0})
    now = 1797371000.0
    live["readings"] = [
        _reading(task, "v0", "htl-crusoe-crsuse2-m2m-v3-099", 1717.5852, measured_at="2026-12-15T21:37:43Z",
                 measured_at_epoch=now - 60),
        _reading(task, "v0", "pit2-p03-g42", 1878.8724, measured_at_epoch=now - 11 * 3600),
        _reading(task, "v0", "pit2-p03-g13", 1693.91, measured_at_epoch=now - 39 * 3600),
        _reading(task, "v0", "pit2-p03-g38", 1917.4096, measured_at_epoch=now - 39 * 3600),
    ]
    rows, problems = livebars.compare([task], live, now=now)
    row = next(item for item in rows if item["shape"] == "v0")
    assert row["stale"] == 3 and len(row["readings"]) == 1
    assert row["live_median_us"] == pytest.approx(1717.5852)
    assert row["flagged"] and row["dev"] == pytest.approx(0.1124, abs=1e-3) and len(problems) == 1
    assert "3 stale reading(s) left out" in livebars.summary(rows)
    # with no age bound the four readings' median is 1798.23 us: the split pool hides the stale reference
    rows, problems = livebars.compare([task], live, now=now, max_age_s=None)
    row = next(item for item in rows if item["shape"] == "v0")
    assert row["stale"] == 0 and row["live_median_us"] == pytest.approx(1798.2288, abs=1e-3)
    assert not row["flagged"] and row["pool_disagrees"] and problems == []


def test_a_reading_falls_back_to_its_iso_time_when_no_epoch_is_given(tmp_path):
    task, live = _task(tmp_path, {"v0": 100.0, "v1": 100.0})
    live["readings"] = [_reading(task, "v0", "node-a", 100.0, measured_at="2026-12-15T21:37:43Z")]
    now = 1797371000.0
    rows, _ = livebars.compare([task], live, now=now)
    assert next(item for item in rows if item["shape"] == "v0")["unchecked"] is False
    rows, _ = livebars.compare([task], live, now=now + 7 * 3600)
    assert next(item for item in rows if item["shape"] == "v0")["unchecked"] is True


def test_a_reading_for_an_unknown_task_or_shape_is_a_problem(tmp_path):
    task, live = _task(tmp_path, {"v0": 100.0, "v1": 100.0})
    live["readings"] = [{"task": "no.such.task", "shape": "v0", "node": "n", "bar_us": 1.0},
                        _reading(task, "v9", "node-a", 1.0),
                        _reading(task, "v0", "node-a", 100.0)]
    rows, problems = livebars.compare([task], live)
    assert problems == ["live bars: readings[0] names task no.such.task, which is not a task",
                        f"live bars: readings[1] names {task.task_id} shape v9, which is not a timed shape"]
    assert next(item for item in rows if item["shape"] == "v0")["flagged"] is False


def test_the_live_bars_document_is_checked(tmp_path):
    good = {"schema": "flybench.live-bars/1",
            "readings": [{"task": "t.a.b", "shape": "v0", "node": "n", "bar_us": 1.0}]}
    path = tmp_path / "live.json"
    path.write_text(json.dumps(good))
    assert livebars.load(path)["readings"][0]["bar_us"] == 1.0
    bad_payloads = [
        ({**good, "schema": "flybench.live-bars/2"}, "is not flybench.live-bars/1"),
        ({**good, "extra": 1}, "unknown field(s) extra"),
        ({"schema": "flybench.live-bars/1"}, "readings is not a list"),
        ({"schema": "flybench.live-bars/1", "readings": [{"task": "t", "shape": "v0", "node": "n"}]},
         "bar_us must be a positive number"),
        ({"schema": "flybench.live-bars/1", "readings": [{"task": "t", "shape": "v0", "bar_us": 1.0}]},
         "node must be a non-empty string"),
        ({"schema": "flybench.live-bars/1", "readings": [], "rerun_spread": {"t": -1}}, "must be a non-negative"),
        ({"schema": "flybench.live-bars/1", "readings": [{"task": "t", "shape": "v0", "node": "n", "bar_us": 1.0,
                                                          "us": 2.0}]}, "unknown field(s) us"),
    ]
    for payload, message in bad_payloads:
        path.write_text(json.dumps(payload))
        with pytest.raises(livebars.LiveBarsError, match=re.escape(message)):
            livebars.load(path)
    with pytest.raises(livebars.LiveBarsError, match="not found"):
        livebars.load(tmp_path / "not found.json")


def test_the_check_command_compares_published_bars_with_the_live_readings(tmp_path, monkeypatch, capsys):
    from flybench import cli, report

    task = write_task(tmp_path)
    _task(tmp_path, {"v0": 1910.6127, "v1": 100.0})
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "environments.json").write_text(json.dumps({"environments": {}}))
    (tmp_path / "docker" / "base-environments.json").write_text(json.dumps(
        {"schema": "flybench.base-environments/1", "image": None, "environments": {}}))
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "validation.json").write_text(json.dumps(
        {"aa": {"rows": [{"task": task.task_id, "timed": len(task.timed_shapes), "result": "pass"}]}}))
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(report, "check", lambda root=None: [])
    live = tmp_path / "live.json"
    live.write_text(json.dumps({"schema": "flybench.live-bars/1", "readings": [
        {"task": task.task_id, "shape": "v0", "node": "pit2-p03-g13", "bar_us": 1692.9864}]}))
    assert cli.main(["check", "--live-bars", str(live)]) == 1
    out = capsys.readouterr().out
    assert f"{task.task_id} v0: published bar 1910.6127 us is 12.9% above the pool's live median 1692.9864 us" in out
    assert "re-measure it as a whole pair on another card before freeze" in out
    assert "live bars: 1 timed shapes compared with the pool's live readings (1 with no live reading); " \
           "1 flagged for re-measure" in out

    live.write_text(json.dumps({"schema": "flybench.live-bars/1", "readings": [
        {"task": task.task_id, "shape": "v0", "node": "pit2-p03-g13", "bar_us": 1900.0}]}))
    assert cli.main(["check", "--live-bars", str(live)]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "release ok"
    assert "live bars: 1 timed shapes compared with the pool's live readings (1 with no live reading); " \
           "0 flagged for re-measure" in out

    live.write_text(json.dumps({"schema": "flybench.live-bars/9", "readings": []}))
    assert cli.main(["check", "--live-bars", str(live)]) == 1
    assert "is not flybench.live-bars/1" in capsys.readouterr().out
