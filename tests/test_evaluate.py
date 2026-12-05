import math

import pytest

from fixtures import LAUNCH, run, task_json, write_task
from flybench import bars as bars_module
from flybench import dispatch, score

HIDDEN = {"h0": {"M": 96, "N": 256, "dtype": "bf16"},
          "h1": {"M": 200, "N": 512, "dtype": "bf16"}}


def external(side="external"):
    return {"source": "external", "R": 1, "launch": None,
            "external": {"callable": "external_toy", "library": "hip", "production": {"call": "toy"}},
            "bar": {"set_by": "production kernel", "library": "hip", **({"side": side} if side else {})}}


def test_an_empty_patch_is_unchanged_and_not_timed(tmp_path):
    receipt, log, _ = run(write_task(tmp_path), patch=b"\n")
    assert receipt.verdict == "unchanged" and receipt.counted is False and log == []
    assert receipt.task_score == 1.0


def test_a_candidate_as_fast_as_production_scores_one_and_does_not_count(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), hidden_in=HIDDEN)
    assert receipt.verdict == "scored" and receipt.scored
    assert receipt.speedup["ratio"] == pytest.approx(1.0) and receipt.counted is False
    assert [row["shape"] for row in receipt.per_shape if row["kind"] == "timed"] == ["v0", "v1"]
    assert receipt.checks["determinism"]["mode"] == "bitwise"
    assert receipt.dispatch == {"rules": [], "whole_task": True}


def test_a_faster_candidate_counts_when_the_held_out_shapes_agree(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 800}}, hidden_in=HIDDEN)
    assert receipt.speedup["ratio"] == pytest.approx(1.25, rel=0.02)
    assert receipt.gate["evaluated"] and receipt.gate["passed"]
    assert receipt.counted is True and receipt.task_score == pytest.approx(1.25, rel=0.02)


def test_the_timed_shapes_weigh_equally(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 1000, "per_shape": {"v0": 500}}},
                        hidden_in=HIDDEN)
    assert receipt.speedup["ratio"] == pytest.approx(2 ** 0.5, rel=0.02)


def test_without_a_held_out_pool_the_score_is_unofficial_and_never_counts(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 800}})
    assert receipt.verdict == "scored" and receipt.speedup["ratio"] > 1.2
    assert receipt.gate["evaluated"] is False and receipt.official is False and receipt.counted is False
    assert receipt.task_score == 1.0 and "unofficial: held-out gate not run" in receipt.reason
    from flybench import score

    result = score.result(receipt)
    assert result["note"].startswith("unofficial") and result["official"] is False and result["counted"] is False
    summary = score.aggregate([receipt], [receipt.task])
    assert summary["official"] is False and summary["wins"] == 0 and summary["score"] == 1.0


def test_with_a_held_out_pool_the_score_is_official(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 800}}, hidden_in=HIDDEN)
    assert receipt.official is True and receipt.gate["evaluated"] is True


def test_a_table_fast_only_on_the_public_shapes_fails_the_gate(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 1000, "per_shape": {"v0": 500, "v1": 500}}},
                        hidden_in=HIDDEN)
    assert receipt.speedup["ratio"] == pytest.approx(2.0, rel=0.02)
    assert receipt.gate["passed"] is False and receipt.counted is False


def test_a_shape_in_range_slower_than_its_bar_voids_the_win(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 600, "per_shape": {"v1": 1300}}},
                        hidden_in=HIDDEN)
    assert [item["shape"] for item in receipt.regressions] == ["v1"] and receipt.counted is False


def test_a_declared_range_scores_only_its_shapes(tmp_path):
    hidden = {"h0": {"M": 32, "N": 256, "dtype": "bf16"}, "h1": {"M": 200, "N": 512, "dtype": "bf16"}}
    claimed = dispatch.parse({"rules": [{"M": [1, 64]}]})
    receipt, _, evaluation = run(write_task(tmp_path), hidden_in=hidden, dispatch=claimed,
                                 workers={"candidate": {"ns": 1000, "per_shape": {"v0": 700, "h0": 700,
                                                                                  "v1": 2000, "h1": 2000}}})
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert rows["v0"]["in_dispatch"] and not rows["v1"]["in_dispatch"] and "t_us" not in rows["v1"]
    assert not any(step.split(":")[2] == "v1" for step in evaluation.order
                   if step.split(":")[1] == "timed"), "a timed shape outside D is not timed"
    assert not receipt.regressions, "a slower shape outside D is not a regression"
    assert receipt.speedup["ratio"] == pytest.approx((1 / 0.7) ** 0.5, rel=0.02)   # 1/K over both timed shapes
    assert receipt.checks["hidden_timing"]["timed"] == ["h0"], "only held-out shapes in D are timed"
    assert receipt.gate["passed"] and receipt.counted is True


def test_a_range_with_no_held_out_shape_fails_closed(tmp_path):
    claimed = dispatch.parse({"rules": [{"M": [1, 64]}]})
    receipt, _, _ = run(write_task(tmp_path), hidden_in=HIDDEN, dispatch=claimed,
                        workers={"candidate": {"ns": 700}})
    assert receipt.gate["evaluated"] is False and "no held-out shape lies in D" in receipt.gate["why"]
    assert receipt.counted is False


def test_dispatch_rules_are_limited_and_checked():
    with pytest.raises(dispatch.DispatchError):
        dispatch.parse({"rules": [{"M": [1, 2]}] * 4})
    with pytest.raises(dispatch.DispatchError):
        dispatch.parse({"rules": [{"Q": [1, 2]}]}, {"M", "N"})
    rule = dispatch.parse({"rules": [{"M": [1, 64], "dtype": "bf16"}]})
    assert rule.contains({"M": 64, "dtype": "bf16"}) and not rule.contains({"M": 65, "dtype": "bf16"})


def test_the_frozen_bar_side_is_the_bar_and_only_it_runs(tmp_path):
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, log, evaluation = run(task, workers={"external": {"ns": 800}}, hidden_in=HIDDEN)
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert rows["v0"]["bar_side"] == "external" and rows["v1"]["bar_side"] == "production"
    assert rows["v0"]["vs_bar"]["ratio"] == pytest.approx(0.8, rel=0.02)
    assert receipt.speedup["ratio"] == pytest.approx(0.8 ** 0.5, rel=0.02)
    assert receipt.counted is False
    assert {entry[1] for entry in log if entry[0] == "call"} == {"candidate", "external", "production"}, \
        "only the candidate and production's sides run: never the starting code"


def test_a_bar_is_production_and_names_how(tmp_path):
    entry = {**external(), "launch": {"block": 64}, "bar": {"set_by": "production kernel", "side": "launch"}}
    with pytest.raises(bars_module.BarsError):
        bars_module.Bars.build("t", {"v0": {**entry, "bar": {"side": "launch", "set_by": "production launch"}}})
    loaded = bars_module.Bars.build("t", {"v0": {**entry, "launch_from": "production",
                                                  "bar": {"side": "launch", "set_by": "production launch"}}})
    assert loaded.launches == {"v0": {"block": 64}} and not loaded.externals, "only the frozen side runs"
    with pytest.raises(bars_module.BarsError):
        bars_module.Bars.build("t", {"v0": {"R": 1, "launch": None, "bar": {"set_by": "starter", "side": "starter"}}})
    with pytest.raises(bars_module.BarsError):
        bars_module.Bars.build("t", {"v0": {"R": 1, "launch": {}, "launch_from": "upstream",
                                            "bar": {"side": "launch", "set_by": "upstream dispatch"}}})


def test_a_public_timed_shape_whose_bar_cannot_run_is_unscorable(tmp_path):
    entry = external()
    entry["external"]["environment"] = {"name": "env-a", "manifest": "a" * 64}
    task = write_task(tmp_path, bars={"v0": entry, "v1": LAUNCH})
    receipt, log, _ = run(task, hidden_in=HIDDEN, unavailable={"v0": "environment: missing"},
                          workers={"candidate": {"ns": 500}})
    assert receipt.verdict == "unscorable" and "v0" in receipt.reason and "cannot run here" in receipt.reason
    assert receipt.task_score == 1.0 and receipt.unscorable and not [entry for entry in log if entry[0] == "call"]


def _hidden_bars(task, **entries):
    return bars_module.Bars.build(task.task_id, {"v0": LAUNCH, "v1": LAUNCH, "h0": LAUNCH, "h1": LAUNCH, **entries})


@pytest.mark.parametrize("call", ["trial:v0", "timed:v0", "determinism:v0"])
def test_a_bar_that_fails_a_public_timed_shape_breaks_the_baseline_and_never_shrinks_k(tmp_path, call):
    from flybench import evaluate

    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, _ = run(task, hidden_in=HIDDEN, workers={"candidate": {"ns": 500}},
                        wrong=lambda side, request: side == "external" and request.request_id.startswith(call))
    assert receipt.verdict == "unscorable" and receipt.speedup is None and receipt.counted is None
    failure = receipt.checks["baseline_failure"]
    assert failure["side"] == "external" and failure["shape"] == "v0" and failure["public"] is True
    assert evaluate.broken_baseline(receipt, task)["shape"] == "v0", "the runner makes it baseline_broken"


def test_a_held_out_shape_whose_bar_fails_is_unjudged_and_the_rest_scored(tmp_path):
    task = write_task(tmp_path)
    receipt, _, _ = run(task, hidden_in=HIDDEN, bars=_hidden_bars(task, h0=external()),
                        workers={"candidate": {"ns": 800}},
                        wrong=lambda side, request: side == "external" and request.shape == "h0")
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert receipt.verdict == "scored" and "baseline_failure" not in receipt.checks
    assert rows["h0"]["unjudged"] == "bar_dropped" and "h0" in receipt.bars["dropped"]
    assert receipt.gate["n"] == 1 and receipt.gate["excluded"] == ["h0"]
    environment = external()
    environment["external"]["environment"] = {"name": "env-a", "manifest": "a" * 64}
    degraded, _, _ = run(task, hidden_in=HIDDEN, bars=_hidden_bars(task, h0=environment),
                         unavailable={"h0": "environment: missing"}, workers={"candidate": {"ns": 800}})
    assert degraded.verdict == "scored" and degraded.bars["degraded"] == {"h0": "environment: missing"}


def test_wrong_outputs_are_incorrect(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), wrong=lambda side, request: side == "candidate"
                        and request.request_id.startswith("trial:v1"))
    assert receipt.verdict == "incorrect" and receipt.task_score == 1.0


def test_extra_workspace_is_capped_against_the_bar(tmp_path):
    # the bar's calls allocate 10 MiB beyond their inputs and outputs: the cap is 64 MiB more
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 800, "workspace": 80.0},
                                                       "production": {"workspace": 10.0}}, hidden_in=HIDDEN)
    assert receipt.verdict == "resource_exceeded" and receipt.task_score == 1.0
    assert receipt.checks["extra_vram_mib"]["v0"] == 70.0 and "the bar's call" in receipt.reason
    within, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 800, "workspace": 70.0},
                                                      "production": {"workspace": 10.0}}, hidden_in=HIDDEN)
    assert within.verdict == "scored"
    assert within.checks["extra_vram_mib"] == {"v0": 60.0, "v1": 60.0, "h0": 60.0, "h1": 60.0}
    assert within.checks["compile_s"] == {"candidate": 1.0}


def test_the_workspace_cap_holds_on_held_out_shapes_inside_the_range(tmp_path):
    over = {"candidate": {"ns": 800, "workspace_by_shape": {"h1": 300.0}}}
    receipt, _, _ = run(write_task(tmp_path), workers=over, hidden_in=HIDDEN)
    assert receipt.verdict == "resource_exceeded" and "held-out shape h1" in receipt.reason
    # h1 (M 200) lies outside D: it is checked for correctness only, and its allocation is not capped
    claimed = dispatch.parse({"rules": [{"M": [1, 100]}]})
    outside, _, _ = run(write_task(tmp_path), workers=over, hidden_in=HIDDEN, dispatch=claimed)
    assert outside.verdict == "scored" and "h1" not in outside.checks["extra_vram_mib"]


def test_the_workspace_cap_is_measured_against_whichever_side_sets_the_bar(tmp_path):
    # v0's bar is production's own kernel, whose call takes 50 MiB: the candidate's 100 MiB is 50 MiB more
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, _ = run(task, hidden_in=HIDDEN, workers={
        "candidate": {"ns": 800, "workspace_by_shape": {"v0": 100.0}}, "external": {"workspace": 50.0},
        "production": {"workspace": 1.0}})
    assert receipt.verdict == "scored" and receipt.checks["extra_vram_mib"]["v0"] == 50.0
    against_launch, _, _ = run(write_task(tmp_path), hidden_in=HIDDEN, workers={
        "candidate": {"ns": 800, "workspace_by_shape": {"v0": 100.0}}, "production": {"workspace": 1.0}})
    assert against_launch.verdict == "resource_exceeded" and "v0" in against_launch.reason


def test_a_release_run_records_the_starting_codes_overrun_and_times_on(tmp_path):
    # the starting code only has to be correct: in a release run (twins on) its overrun is recorded, not refused
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 800, "workspace": 80.0},
                                                       "production": {"workspace": 10.0}}, hidden_in=HIDDEN, twins=True)
    assert receipt.verdict == "scored" and receipt.checks["starter_over_cap"]["v0"] == {"extra_mib": 70.0, "cap_mib": 64}


def test_a_torch_kernel_inside_the_call_is_foreign(tmp_path):
    from flybench import attribution as at

    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {
        "extra": lambda at_ns: at.Dispatch("kernel", "elementwise_kernel", at_ns, at_ns + 5, code_object_id=2)}},
        hidden_in=HIDDEN)
    assert receipt.verdict == "foreign_kernels"


def test_the_result_file_has_one_row_per_shape(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 800}}, hidden_in=HIDDEN)
    full, compact = score.write(receipt, tmp_path / "out")
    import json

    result = json.loads(compact.read_text())
    assert result["schema"] == "flybench.result/1" and result["counted"] is True and result["task_score"] > 1.2
    assert result["shapes_in_dispatch"] == "2/2" and "speedup_vs_stock" not in result
    assert all("params" not in row for row in result["shapes"]), "held-out shapes never leave the evaluator"
    timed = [row for row in result["shapes"] if row["kind"] == "timed"]
    assert [row["shape"] for row in timed] == ["v0", "v1"] and timed[0]["in_dispatch"] is True
    assert timed[0]["candidate_us"] == pytest.approx(0.8, rel=0.05) and timed[0]["bar_side"] == "production launch"
    assert "starter_us" not in timed[0] and "vs_starter" not in timed[0]
    assert score.load(full).verdict == "scored"


def test_the_result_names_who_sets_each_bar(tmp_path):
    starter = {"bar": {"side": "launch", "set_by": "starting code"}, "launch": {}, "launch_from": "starter",
               "external": external()["external"]}
    task = write_task(tmp_path, bars={"v0": starter, "v1": external()})
    receipt, _, _ = run(task, hidden_in=HIDDEN)
    rows = {row["shape"]: row for row in score.result(receipt)["shapes"]}
    assert rows["v0"]["bar_side"] == "starting code" and rows["v0"]["launch_from"] == "starter"
    assert rows["v1"]["bar_side"] == "production kernel" and "launch_from" not in rows["v1"]
    assert receipt.bars["shapes"]["v0"] == {"side": "launch", "set_by": "starting code", "launch_from": "starter"}, \
        "a launch bar's leftover external entry is provenance, not logged as its bar"
    assert receipt.bars["shapes"]["v1"]["external"] == "external_toy"


def test_bars_never_scale_a_time():
    entry = {**external(), "external": {**external()["external"], "toolchain": {"scale": 1.1}}}
    with pytest.raises(bars_module.BarsError, match="toolchain.scale"):
        bars_module.Bars.build("t", {"v0": entry})


def test_the_host_side_time_of_eager_calls_is_an_advisory(tmp_path):
    workers = {"candidate": {"ns": 800, "host_us": 40.0}, "production": {"host_us": 6.0}}
    receipt, _, _ = run(write_task(tmp_path), workers=workers, hidden_in=HIDDEN)
    assert receipt.checks["host_us"] == {"v0": {"candidate": 40.0, "bar": 6.0}, "v1": {"candidate": 40.0, "bar": 6.0}}
    assert receipt.counted is True, "never a gate"
    assert score.result(receipt)["advisories"]["host_us"]["v0"]["candidate"] == 40.0
    graph, _, _ = run(write_task(tmp_path, task_json(exec_mode="cold-graph")), workers=workers, hidden_in=HIDDEN)
    assert graph.verdict == "scored" and "host_us" not in graph.checks, "a graph replay has no host launch to time"


def test_a_calibration_times_every_held_out_shape_and_scores_nothing(tmp_path):
    from flybench import validate

    pool = {**HIDDEN, "h2": {"M": 300, "N": 512, "dtype": "bf16"}}
    task = validate.calibration_task(write_task(tmp_path), len(pool))
    assert task.timing["pairs"] == 1 and task.settings["timing"]["hidden_timed"] == 3
    receipt, _, evaluation = run(task, hidden_in=pool, calibrate=True,
                                 workers={"candidate": {"ns": 800, "workspace_by_shape": {"h2": 900.0}}},
                                 wrong=lambda side, request: side == "candidate" and request.shape == "h1")
    assert receipt.verdict == "scored" and receipt.counted is False and receipt.official is False
    assert receipt.speedup is None and receipt.task_score == 1.0 and "calibration" in receipt.reason
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert set(rows) == {"v0", "v1", "h0", "h2"} and rows["h0"]["bar_side"] == "production"
    assert rows["h0"]["t_us"]["candidate"] < rows["h0"]["t_us"]["production"]
    # the starting code failing a held-out row sets it aside; over the cap on one, it is recorded, not refused
    assert receipt.checks["set_aside"]["h1"].startswith("the starting code fails trial:h1")
    assert receipt.checks["starter_over_cap_held_out"]["h2"]["extra_mib"] == 899.0
    assert "starter_over_cap" not in receipt.checks
    assert all(len(block["candidate"]) == 1 for block in evaluation.block_times.values())
    assert score.result(receipt)["note"].startswith("calibration")


def test_the_exec_mode_decides_the_flush(tmp_path, monkeypatch):
    from fixtures import FakeWorker

    seen = []
    original = FakeWorker.call

    def call(self, request):
        if request.request_id.startswith("timed"):
            seen.append(request.flush)
        return original(self, request)

    monkeypatch.setattr(FakeWorker, "call", call)
    run(write_task(tmp_path, task_json(exec_mode="cold-eager")), hidden_in=HIDDEN)
    assert seen and all(seen)
    seen.clear()
    run(write_task(tmp_path), hidden_in=HIDDEN)
    assert seen and not any(seen)


def test_the_suite_summary_counts_wins_and_takes_the_geomean():
    def receipt(task, ratio, counted):
        return score.Receipt(task=task, verdict="scored", reason="", patch_sha256="0", counted=counted,
                             speedup={"ratio": ratio, "ci95": [ratio, ratio], "pairs": 6})

    summary = score.aggregate([receipt("a", 2.0, True), receipt("b", 4.0, False)], ["a", "b"])
    assert summary["wins"] == 1 and summary["score"] == pytest.approx(math.sqrt(2.0))


STARTER = {"bar": {"side": "launch", "set_by": "starting code"}, "launch": {}, "launch_from": "starter"}


def test_held_out_shapes_are_interpolated_in_a_narrow_range_with_a_real_rows_bar(tmp_path):
    from flybench import evaluate, hidden

    task = write_task(tmp_path)
    claimed = dispatch.parse({"rules": [{"M": [40, 100]}]})
    real = {"h0": STARTER, "h1": external()}
    params, bars = hidden.interpolate(task, HIDDEN, real, claimed, evaluate.Secrets(b"k" * 32))
    # h0 (M 96) is the one real held-out shape in D: one more is interpolated from v0 (M 64), with the bar of the
    # nearest real row of v0's configuration (h0, N 256: the starting code there), never v0's own entry
    assert list(params) == ["i0"] and params["i0"]["N"] == 256 and params["i0"]["M"] in (48, 85)
    assert bars["i0"]["interpolated_from"] == "v0" and bars["i0"]["bar_from"] == "h0"
    assert bars["i0"]["bar"] == STARTER["bar"] and bars["i0"]["launch_from"] == "starter"
    enough, _ = hidden.interpolate(task, {**HIDDEN, "h2": {"M": 50, "N": 256, "dtype": "bf16"}},
                                   {**real, "h2": LAUNCH}, claimed, evaluate.Secrets(b"k" * 32))
    assert enough == {}
    # no real row of v0's configuration (N 256) has a bar: nothing is interpolated rather than a timed shape's bar
    lonely, _ = hidden.interpolate(task, {"h1": HIDDEN["h1"]}, {"h1": external()}, claimed,
                                   evaluate.Secrets(b"k" * 32))
    assert lonely == {}


def test_the_interpolation_axis_is_the_tasks_own(tmp_path):
    from flybench import catalog, evaluate, hidden

    raw = task_json()
    raw["shapes"]["interpolate"] = "N"
    task = write_task(tmp_path, raw)
    assert task.interpolation == catalog.Interpolation("N")
    real = {"hA": {"M": 64, "N": 1024, "dtype": "bf16"}, "hB": {"M": 64, "N": 2048, "dtype": "bf16"}}
    claimed = dispatch.parse({"rules": [{"M": [1, 64]}]})
    params, bars = hidden.interpolate(task, {"hB": real["hB"]}, {"hB": external()}, claimed,
                                      evaluate.Secrets(b"k" * 32))
    # one real row (hB) lies in D: v0 (M 64, N 256) moves along N, keeps M, and takes hB's bar
    assert list(params) == ["i0"] and params["i0"]["M"] == 64 and params["i0"]["N"] in (192, 341)
    assert bars["i0"]["bar_from"] == "hB" and bars["i0"]["bar"]["side"] == "external"
    params, bars = hidden.interpolate(task, real, {"hA": LAUNCH, "hB": external()},
                                      dispatch.parse({"rules": [{"M": [1, 64], "N": [1, 300]}]}),
                                      evaluate.Secrets(b"k" * 32))
    assert params and all(bars[name]["bar_from"] == "hA" for name in params), "the nearest real row along N"
    raw["shapes"]["interpolate"] = None
    assert write_task(tmp_path, raw).interpolation is None
    for bad in ("Q", {"axis": "M", "with": ["Z"]}, {"axis": "M", "with": ["M"]}, {"axis": "M", "step": 0},
                {"axis": "M", "step": "M"}, {"axis": "M", "every": 2}):
        raw["shapes"]["interpolate"] = bad
        with pytest.raises(catalog.CatalogError, match="interpolate"):
            write_task(tmp_path, raw)
    # by default `M`, with `T` moving by the same amount where a shape extends it
    raw = task_json()
    for shape in raw["shapes"]["visible"]:
        shape["T"] = shape["M"] + 100
    task = write_task(tmp_path, raw)
    assert task.interpolation == catalog.Interpolation("M", ("T",))
    params, bars = hidden.interpolate(task, {"h0": {"M": 96, "N": 256, "T": 400, "dtype": "bf16"}}, {"h0": LAUNCH},
                                      dispatch.parse({"rules": [{"M": [40, 100]}]}), evaluate.Secrets(b"k" * 32))
    assert list(params) == ["i0"] and params["i0"]["T"] == params["i0"]["M"] + 100 and bars["i0"]["bar_from"] == "h0"
    # a `step` keeps the axis on its grid: here multiples of 16 (48 or 80 rather than 48 or 85)
    raw = task_json()
    raw["shapes"]["interpolate"] = {"axis": "M", "step": 16}
    task = write_task(tmp_path, raw)
    params, _ = hidden.interpolate(task, {"h0": HIDDEN["h0"]}, {"h0": LAUNCH},
                                   dispatch.parse({"rules": [{"M": [40, 100]}]}), evaluate.Secrets(b"k" * 32))
    assert list(params) == ["i0"] and params["i0"]["M"] in (48, 80)


def test_the_dispatch_range_travels_in_the_patch():
    patch = (b"diff --git a/kernels/norm/dispatch.json b/kernels/norm/dispatch.json\nnew file mode 100644\n"
             b"--- /dev/null\n+++ b/kernels/norm/dispatch.json\n@@ -0,0 +1 @@\n+{\"rules\": [{\"M\": [1, 64]}]}\n")
    claimed = dispatch.from_patch(patch, "kernels/norm/dispatch.json", {"M", "N"})
    assert claimed.contains({"M": 64}) and not claimed.contains({"M": 65})
    assert dispatch.from_patch(b"diff --git a/x b/x\n", "kernels/norm/dispatch.json").whole
    with pytest.raises(dispatch.DispatchError):
        dispatch.from_patch(patch.replace(b"1, 64", b"1, 64, 9"), "kernels/norm/dispatch.json", {"M"})


def test_the_oracle_fingerprint_sees_a_written_input():
    """The oracle refuses a reference that writes its inputs: its fingerprint changes with one byte."""
    torch = pytest.importorskip("torch")

    from flybench.oracle import fingerprint

    inputs = {"x": torch.zeros(4, 8, dtype=torch.bfloat16), "n": 3}
    before = fingerprint(torch, inputs)
    assert fingerprint(torch, inputs) == before
    inputs["x"][1, 2] = 1.0
    assert fingerprint(torch, inputs)["x"] != before["x"] and fingerprint(torch, inputs)["n"] == before["n"]
