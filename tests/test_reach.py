"""The 0.2.0 freeze-time reach check (owner decision 80): recorded served configs, production dispatch and commits
per shape agree with the frozen bars; freeze refuses a task whose bar or shape no longer matches."""

import copy
import json

import pytest

from fixtures import task_json, write_task
from flybench import bars, catalog, freeze, reach, score


def _entry(shape, launch=None):
    production = {
        "config": "sglang-toy", "engine": "SGLang", "engine_commit": "a" * 40,
        "aiter_commit": "b" * 40, "library": "flydsl", "kernel": "flydsl_toy",
        "table": "model_configs/toy.csv", "row": {"key": [64, 256, 1], "level": "exact"},
        "launch": dict(launch or {"block_m": 64}),
    }
    return {
        "bar": {"side": "launch", "set_by": "production launch", "library": "flydsl", "kernel": "flydsl_toy"},
        "launch": dict(launch or {"block_m": 64}), "launch_from": "production",
        "production": production,
        "production_kernel": {"kernel": "flydsl_toy", "library": "flydsl", "commit": "b" * 40},
    }


def _raw():
    raw = task_json()
    raw["starter"] = {
        "origin": "upstream", "repo": "ROCm/aiter", "path": "aiter/ops/flydsl/kernels/toy.py",
        "commit": "c" * 40, "win": "direct-upstream-diff",
        "production_reach": {"v0": "production", "v1": "production"},
    }
    raw["shapes"]["served"] = {
        "v0": [{"config": "sglang-toy", "engine": "SGLang", "engine_commit": "a" * 40,
                "aiter_commit": "b" * 40, "tp": 1, "ep": 1, "recipe": "toy-recipe", "m_range": [64, 64]}],
        "v1": [{"config": "sglang-toy", "engine": "SGLang", "engine_commit": "a" * 40,
                "aiter_commit": "b" * 40, "tp": 1, "ep": 1, "recipe": "toy-recipe", "m_range": [128, 128]}],
    }
    raw["shapes"]["dispatch"] = {shape: copy.deepcopy(_entry(shape)["production"]) for shape in ("v0", "v1")}
    return raw


def _task(tmp_path, **changes):
    raw = _raw()
    raw.update(changes)
    return write_task(tmp_path, raw, bars={shape: _entry(shape) for shape in ("v0", "v1")})


def test_a_realigned_task_with_matching_bars_has_no_reach_problem(tmp_path):
    task = _task(tmp_path)
    assert reach.problems(task) == []


def test_a_bar_whose_production_kernel_drifted_is_refused(tmp_path):
    task = _task(tmp_path)
    table = bars.load(task)
    table.entries["v0"]["production"]["kernel"] = "flydsl_other"
    problems = reach.problems(task, table)
    assert any("bar production.kernel" in item and "flydsl_toy" in item for item in problems)


def test_a_bar_whose_launch_drifted_is_refused(tmp_path):
    task = _task(tmp_path)
    table = bars.load(task)
    table.entries["v1"]["launch"] = {"block_m": 128}
    problems = reach.problems(task, table)
    assert any("production launch" in item for item in problems)


def test_a_timed_shape_without_a_served_configuration_or_dispatch_is_refused(tmp_path):
    raw = _raw()
    del raw["shapes"]["served"]["v1"]
    del raw["shapes"]["dispatch"]["v1"]
    task = write_task(tmp_path, raw, bars={shape: _entry(shape) for shape in ("v0", "v1")})
    problems = reach.problems(task)
    assert any("timed shape v1 has no shapes.served" in item for item in problems)
    assert any("timed shape v1 has no shapes.dispatch" in item for item in problems)


def test_a_served_or_dispatch_shape_that_is_not_timed_is_refused(tmp_path):
    raw = _raw()
    raw["shapes"]["served"]["v2"] = copy.deepcopy(raw["shapes"]["served"]["v0"])
    raw["shapes"]["dispatch"]["v2"] = copy.deepcopy(raw["shapes"]["dispatch"]["v0"])
    task = write_task(tmp_path, raw, bars={shape: _entry(shape) for shape in ("v0", "v1")})
    problems = reach.problems(task)
    assert any("shapes.served names v2, which is not a timed shape" in item for item in problems)
    assert any("shapes.dispatch names v2, which is not a timed shape" in item for item in problems)


def test_a_dispatch_whose_config_or_commits_are_not_one_of_the_served_configs_is_refused(tmp_path):
    raw = _raw()
    raw["shapes"]["dispatch"]["v0"]["engine_commit"] = "d" * 40
    task = write_task(tmp_path, raw, bars={shape: _entry(shape) for shape in ("v0", "v1")})
    problems = reach.problems(task)
    assert any("dispatch engine_commit" in item and "served configuration" in item for item in problems)


def test_a_launch_bar_from_production_must_run_the_recorded_flydsl_dispatch(tmp_path):
    raw = _raw()
    raw["shapes"]["dispatch"]["v0"].update(library="hipblaslt", kernel="F.linear (hipBLASLt)", launch={})
    raw["starter"]["production_reach"]["v0"] = "other-backend"
    entries = {shape: _entry(shape) for shape in ("v0", "v1")}
    entries["v0"]["production"].update(library="hipblaslt", kernel="F.linear (hipBLASLt)", launch={})
    entries["v0"]["production_kernel"] = {"kernel": "F.linear (hipBLASLt)", "library": "hipblaslt",
                                          "commit": "b" * 40}
    task = write_task(tmp_path, raw, bars=entries)
    problems = reach.problems(task, bars.Bars.build(task.task_id, entries))
    assert any("launch_from production needs production's dispatch to be the task's FlyDSL kernel" in item
               for item in problems)


def test_a_moved_shape_must_not_be_timed_against_a_production_kernel(tmp_path):
    raw = _raw()
    raw["starter"]["production_reach"]["v0"] = "moved"
    raw["shapes"]["dispatch"]["v0"].update(kernel=None, library="flydsl", launch=None)
    entries = {shape: _entry(shape) for shape in ("v0", "v1")}
    entries["v0"]["production"].update(kernel=None, launch=None)
    entries["v0"]["production_kernel"] = {"kernel": None, "library": "flydsl"}
    task = write_task(tmp_path, raw, bars=entries)
    problems = reach.problems(task, bars.Bars.build(task.task_id, entries))
    assert any("reach is moved, so the bar must be the starting code" in item for item in problems)
    assert any("reach is moved but the dispatch names kernel" not in item for item in problems)


def test_a_direct_upstream_win_needs_a_production_reach_and_a_commit(tmp_path):
    raw = _raw()
    raw["starter"].update(win="direct-upstream-diff", commit=None,
                          production_reach={"v0": "other-backend", "v1": "other-backend"})
    task = write_task(tmp_path, raw, bars={shape: _entry(shape) for shape in ("v0", "v1")})
    problems = reach.problems(task)
    assert any("direct-upstream-diff without a starter commit" in item for item in problems)
    assert any("no shape records production reach" in item for item in problems)


def test_the_suite_realignment_scope_requires_the_records(tmp_path):
    raw = task_json()
    task = write_task(tmp_path, raw, realignment={"version": "0.2.0", "models": ["M1"]})
    problems = reach.problems(task)
    assert any("0.2.0 catalog requires starter, shapes.served and shapes.dispatch" in item for item in problems)


def test_catalog_refuses_a_malformed_served_or_dispatch_record(tmp_path):
    raw = _raw()
    raw["shapes"]["served"]["v0"][0]["m_range"] = [64]
    with pytest.raises(catalog.CatalogError, match="m_range"):
        write_task(tmp_path, raw, bars={shape: _entry(shape) for shape in ("v0", "v1")})
    raw = _raw()
    raw["shapes"]["dispatch"]["v0"]["engine_commit"] = "short"
    with pytest.raises(catalog.CatalogError, match="engine_commit"):
        write_task(tmp_path, raw, bars={shape: _entry(shape) for shape in ("v0", "v1")})
    raw = _raw()
    raw["shapes"]["dispatch"]["v0"]["notes"] = "not in the allowlist"
    with pytest.raises(catalog.CatalogError, match="outside the allowlist"):
        write_task(tmp_path, raw, bars={shape: _entry(shape) for shape in ("v0", "v1")})


def test_freeze_refuses_to_write_times_when_the_records_and_bars_disagree(tmp_path):
    task = _task(tmp_path)
    document = json.loads(task.bars_path.read_text())
    document["shapes"]["v0"]["production"]["kernel"] = "drifted"
    task.bars_path.write_text(json.dumps(document))
    rows = [{"shape": "v0", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 6.0, "production_replica": 6.0, "candidate": 7.0}},
            {"shape": "v1", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 8.0, "production_replica": 8.0, "candidate": 9.0}}]
    receipt = score.Receipt(task=task.task_id, verdict="scored", reason="", patch_sha256="0", per_shape=rows,
                            speedup={"geomean": 1.0, "shapes": 2, "pairs": 1, "aa": 1.0})
    score.write(receipt, tmp_path / "aa")
    with pytest.raises(ValueError, match="reach check failed"):
        freeze.freeze(task, tmp_path / "aa" / "receipt.json", write=True)
    assert not (task.directory / "times.json").exists()

def test_production_kernel_commit_drift_is_reported(tmp_path):
    task = _task(tmp_path)
    table = bars.load(task)
    table.entries["v0"]["production_kernel"]["commit"] = "0" * 40
    assert any("production_kernel.commit" in item for item in reach.problems(task, table))



def _bar_receipt(task, bars, rows, aa=1.0):
    receipt = score.Receipt(task=task.task_id, verdict="scored", reason="", patch_sha256="0", per_shape=rows,
                            bars={"sha256": "0" * 64, "shapes": bars},
                            speedup={"geomean": 1.0, "shapes": len(rows), "pairs": 1, "aa": aa})
    score.write(receipt, task.directory.parent.parent / "receipt")
    return task.directory.parent.parent / "receipt" / "receipt.json"


def _external_bars():
    return {shape: {**_entry(shape), "bar": {"side": "external", "set_by": "production kernel", "library": "hip"},
                    "launch": None, "launch_from": None,
                    "external": {"callable": "external_toy", "library": "hip"}}
            for shape in ("v0", "v1")}


def _external_task(tmp_path):
    raw = _raw()
    raw["starter"].update(win="adoption", production_reach={"v0": "other-backend", "v1": "other-backend"})
    entries = _external_bars()
    for shape in ("v0", "v1"):
        raw["shapes"]["dispatch"][shape].update(library="hip", kernel="toy_hip", launch={})
        entries[shape]["production"].update(library="hip", kernel="toy_hip", launch={})
        entries[shape]["production_kernel"].update(library="hip", kernel="toy_hip")
    return write_task(tmp_path, raw, bars=entries)


def test_freeze_refuses_a_receipt_where_the_starting_code_already_beats_production_s_kernel(tmp_path):
    """RULES D4: the bar is the faster of production's kernel and the starting code at its default launch. A
    validation run whose unchanged starting code already scores above the noise over an external bar must not
    freeze."""
    task = _external_task(tmp_path)
    rows = [{"shape": "v0", "kind": "timed", "bar_side": "external", "aa": 1.0,
             "t_us": {"external": 8.0, "external_replica": 8.0, "candidate": 4.0}},
            {"shape": "v1", "kind": "timed", "bar_side": "external", "aa": 1.0,
             "t_us": {"external": 9.0, "external_replica": 9.0, "candidate": 9.0}}]
    receipt = _bar_receipt(task, {shape: {"side": "external", "set_by": "production kernel"}
                                  for shape in ("v0", "v1")}, rows)
    with pytest.raises(ValueError, match="the unchanged starting code already scores"):
        freeze.freeze(task, receipt, write=True)
    assert not (task.directory / "times.json").exists()


def test_freeze_accepts_a_bar_that_is_the_starting_code_itself(tmp_path):
    """A launch bar runs the task's own FlyDSL code, so the bar and the candidate can differ by process noise even
    when they are the same launch: it is not a bar the starting code beat."""
    entries = {shape: {**_entry(shape), "bar": {"side": "launch", "set_by": "starting code", "library": "flydsl"},
                       "launch": {}, "launch_from": "starter"} for shape in ("v0", "v1")}
    task = write_task(tmp_path, _raw(), bars=entries)
    rows = [{"shape": "v0", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 4.0, "production_replica": 4.0, "candidate": 3.5}},
            {"shape": "v1", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 8.0, "production_replica": 8.0, "candidate": 7.5}}]
    receipt = _bar_receipt(task, {shape: {"side": "launch", "set_by": "starting code", "launch_from": "starter"}
                                  for shape in ("v0", "v1")}, rows)
    out = freeze.freeze(task, receipt, write=True)
    assert "starting_code_gain" not in out
    assert (task.directory / "times.json").is_file()


def test_the_release_check_reports_a_starting_code_that_already_beats_production_s_kernel(tmp_path, monkeypatch,
                                                                                         capsys):
    from flybench import cli, report

    task = _external_task(tmp_path)
    (task.directory / "times.json").write_text(json.dumps({
        "aa": {"geomean": 1.3, "noise": 0.01, "pairs": 1, "worst_shape": "v0", "worst_shape_aa": 1.01},
        "shapes": {"v0": {"bar_us": 8.0, "starter_us": 4.0, "aa": 1.01},
                   "v1": {"bar_us": 9.0, "starter_us": 9.5, "aa": 1.0}}}))
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "environments.json").write_text(json.dumps({"environments": {}}))
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(report, "check", lambda root=None: [])
    assert cli.main(["check"]) == 1
    out = capsys.readouterr().out
    assert f"{task.task_id}: the unchanged starting code already scores" in out
    assert "RULES D4" in out


def test_freeze_refuses_a_receipt_where_one_external_shape_beats_the_bar_even_if_the_task_mean_does_not(tmp_path):
    """RULES D4 is per shape: a fast starting code on one external bar must be re-picked even when the other external
    bars keep the geometric mean below 1 + noise (v0.2.0 gemm.bf16.kimi-k3.1-pro: 2 shapes at 1.14-1.16x lost in a
    0.49x mean)."""
    task = _external_task(tmp_path)
    rows = [{"shape": "v0", "kind": "timed", "bar_side": "external", "aa": 1.0,
             "t_us": {"external": 12.0, "external_replica": 12.0, "candidate": 10.0}},
            {"shape": "v1", "kind": "timed", "bar_side": "external", "aa": 1.0,
             "t_us": {"external": 5.0, "external_replica": 5.0, "candidate": 100.0}}]
    receipt = _bar_receipt(task, {shape: {"side": "external", "set_by": "production kernel"}
                                  for shape in ("v0", "v1")}, rows)
    with pytest.raises(ValueError, match="1 shape\\(s\\) over 1 \\+ noise, worst v0 1.2000"):
        freeze.freeze(task, receipt, write=True)
    assert not (task.directory / "times.json").exists()


def test_the_release_check_reports_one_external_shape_that_beats_the_bar(tmp_path, monkeypatch, capsys):
    from flybench import cli, report

    task = _external_task(tmp_path)
    (task.directory / "times.json").write_text(json.dumps({
        "aa": {"geomean": 0.25, "noise": 0.01, "pairs": 1, "worst_shape": "v0", "worst_shape_aa": 1.01},
        "shapes": {"v0": {"bar_us": 12.0, "starter_us": 10.0, "aa": 1.01},
                   "v1": {"bar_us": 5.0, "starter_us": 100.0, "aa": 1.0}}}))
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "environments.json").write_text(json.dumps({"environments": {}}))
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(report, "check", lambda root=None: [])
    assert cli.main(["check"]) == 1
    out = capsys.readouterr().out
    assert f"{task.task_id}: the unchanged starting code already scores" in out
    assert "worst v0 1.2000" in out


def test_freeze_refuses_a_receipt_where_a_production_launch_bar_is_slower_than_the_starting_code(tmp_path):
    """Owner decision 92: D4 holds per shape for launch bars frozen at production's launch too (indexer.fp8.prefill
    c1-m16384 1.0905x; topk.f32.prefill 3 shapes): a launch bar production sets whose unchanged starting code at its
    default launch is faster by more than the published noise must be re-picked before freezing."""
    task = _task(tmp_path)
    rows = [{"shape": "v0", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 12.0, "production_replica": 12.0, "candidate": 10.0}},
            {"shape": "v1", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 9.0, "production_replica": 9.0, "candidate": 9.0}}]
    receipt = _bar_receipt(task, {shape: {"side": "launch", "set_by": "production launch",
                                          "launch_from": "production"} for shape in ("v0", "v1")}, rows)
    with pytest.raises(ValueError, match="1 shape\\(s\\) over 1 \\+ noise, worst v0 1.2000"):
        freeze.freeze(task, receipt, write=True)
    assert not (task.directory / "times.json").exists()


def test_freeze_accepts_a_production_launch_bar_the_starting_code_does_not_beat(tmp_path):
    task = _task(tmp_path)
    rows = [{"shape": "v0", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 10.0, "production_replica": 10.0, "candidate": 10.02}},
            {"shape": "v1", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 9.0, "production_replica": 9.0, "candidate": 9.5}}]
    receipt = _bar_receipt(task, {shape: {"side": "launch", "set_by": "production launch",
                                          "launch_from": "production"} for shape in ("v0", "v1")}, rows)
    out = freeze.freeze(task, receipt, write=True)
    assert out["starting_code_gain"] == pytest.approx((10.0 / 10.02 * 9.0 / 9.5) ** 0.5, rel=1e-4)
    assert (task.directory / "times.json").is_file()


def test_the_release_check_reports_a_production_launch_bar_that_beats_the_bar(tmp_path, monkeypatch, capsys):
    from flybench import cli, report

    task = _task(tmp_path)
    (task.directory / "times.json").write_text(json.dumps({
        "aa": {"geomean": 0.95, "noise": 0.01, "pairs": 1, "worst_shape": "v1", "worst_shape_aa": 1.01},
        "shapes": {"v0": {"bar_us": 12.0, "starter_us": 10.0, "aa": 1.0},
                   "v1": {"bar_us": 8.0, "starter_us": 100.0, "aa": 1.01}}}))
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "environments.json").write_text(json.dumps({"environments": {}}))
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(report, "check", lambda root=None: [])
    assert cli.main(["check"]) == 1
    out = capsys.readouterr().out
    assert f"{task.task_id}: the unchanged starting code already scores" in out
    assert "worst v0 1.2000" in out
    assert "RULES D4" in out


def test_production_bar_covers_external_and_production_launch_bars_only():
    """A production bar is production's own kernel (external) or its own launch of the task's FlyDSL kernel
    (launch_from: production, with a tuned launch or the default {}); a launch_from: starter bar is the starting code
    itself and is not a production bar (owner decision 92)."""
    assert freeze.production_bar({"bar": {"side": "external"}})
    assert freeze.production_bar({"bar": {"side": "launch"}, "launch_from": "production", "launch": {"block_m": 64}})
    assert freeze.production_bar({"bar": {"side": "launch"}, "launch_from": "production", "launch": {}})
    assert not freeze.production_bar({"bar": {"side": "launch"}, "launch_from": "starter", "launch": {}})
    assert freeze.production_bar({"side": "launch", "launch_from": "production"})   # receipt bars summary row
    assert not freeze.production_bar({"side": "launch", "launch_from": "starter"})
    assert not freeze.production_bar({})


def test_freeze_reads_launch_from_from_the_receipt_bars_summary(tmp_path):
    """The receipt's bars summary (Bars.summary) carries launch_from for a launch bar, so freeze.freeze's
    production-bar check sees a launch_from=production bar and refuses a receipt where the starting code beats it
    (v0.2.0 gemm.bf16.kimi-k3.1-pro: the launch bars were left out before owner decision 92)."""
    task = _task(tmp_path)
    summary = bars.load(task).summary()["shapes"]
    assert summary["v0"]["launch_from"] == "production"
    rows = [{"shape": "v0", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 12.0, "production_replica": 12.0, "candidate": 10.0}},
            {"shape": "v1", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 9.0, "production_replica": 9.0, "candidate": 9.0}}]
    receipt = _bar_receipt(task, summary, rows)
    with pytest.raises(ValueError, match="1 shape\\(s\\) over 1 \\+ noise, worst v0 1.2000"):
        freeze.freeze(task, receipt, write=True)
    assert not (task.directory / "times.json").exists()
