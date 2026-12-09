import math

import pytest

from fixtures import LAUNCH, run, task_json, write_task
from flybench import bars as bars_module
from flybench import evaluate, score


def external(side="external"):
    return {"source": "external", "R": 1, "launch": None,
            "external": {"callable": "external_toy", "library": "hip", "production": {"call": "toy"}},
            "bar": {"set_by": "production kernel", "library": "hip", **({"side": side} if side else {})}}


def test_an_empty_patch_is_unchanged_and_not_timed(tmp_path):
    receipt, log, _ = run(write_task(tmp_path), patch=b"\n")
    assert receipt.verdict == "unchanged" and log == []
    assert receipt.task_score == 1.0


def test_the_frozen_bar_side_is_the_bar_and_only_it_runs(tmp_path):
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, log, evaluation = run(task, workers={"external": {"ns": 800}})
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert rows["v0"]["bar_side"] == "external" and rows["v1"]["bar_side"] == "production"
    assert rows["v0"]["speedup"] == pytest.approx(0.8, rel=0.02)
    assert receipt.speedup["geomean"] == pytest.approx(0.8 ** 0.5, rel=0.02)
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
                                            "bar": {"side": "launch", "set_by": "starting code"}}})


def test_a_public_timed_shape_whose_bar_cannot_run_is_unscorable(tmp_path):
    entry = external()
    entry["external"]["environment"] = {"name": "env-a", "manifest": "a" * 64}
    task = write_task(tmp_path, bars={"v0": entry, "v1": LAUNCH})
    receipt, log, _ = run(task, unavailable={"v0": "environment: missing"},
                          workers={"candidate": {"ns": 500}})
    assert receipt.verdict == "unscorable" and "v0" in receipt.reason and "cannot run here" in receipt.reason
    assert receipt.task_score == 1.0 and receipt.unscorable and not [entry for entry in log if entry[0] == "call"]
    assert receipt.official


def _bars(task, **entries):
    return bars_module.Bars.build(task.task_id, {"v0": LAUNCH, "v1": LAUNCH, **entries})


@pytest.mark.parametrize("call", ["trial:v0", "warmup:v0", "timed:v0"])
def test_a_bar_that_fails_a_public_timed_shape_breaks_the_baseline_and_never_shrinks_k(tmp_path, call):
    from flybench import evaluate

    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, _ = run(task, workers={"candidate": {"ns": 500}},
                        wrong=lambda side, request: side == "external" and request.request_id.startswith(call))
    assert receipt.verdict == "unscorable" and receipt.speedup is None and receipt.task_score == 1.0
    failure = receipt.checks["baseline_failure"]
    assert failure["side"] == "external" and failure["shape"] == "v0" and failure["public"] is True
    assert evaluate.broken_baseline(receipt, task)["shape"] == "v0", "the runner makes it baseline_broken"


def test_wrong_outputs_are_incorrect(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), wrong=lambda side, request: side == "candidate"
                        and request.request_id.startswith("trial:v1"))
    assert receipt.verdict == "incorrect" and receipt.task_score == 1.0


def test_the_candidates_build_time_is_an_advisory_and_its_memory_is_not_capped(tmp_path):
    """No device memory cap (removed with the hand-picked constants): a call allocating far beyond the bar's is scored;
    the candidate's build seconds stay an advisory."""
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 800}})
    assert receipt.verdict == "scored" and receipt.checks["compile_s"] == {"candidate": 1.0}
    assert "extra_vram_mib" not in receipt.checks and "resource_exceeded" not in score.VERDICTS


def test_a_torch_kernel_inside_the_call_is_foreign(tmp_path):
    from flybench import attribution as at

    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {
        "extra": lambda at_ns: at.Dispatch("kernel", "elementwise_kernel", at_ns, at_ns + 5, code_object_id=2)}})
    assert receipt.verdict == "foreign_kernels"


def test_the_result_file_has_one_row_per_shape(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 800}})
    full, compact = score.write(receipt, tmp_path / "out")
    import json

    result = json.loads(compact.read_text())
    assert result["schema"] == "flybench.result/1" and result["task_score"] == pytest.approx(1.25, rel=0.02)
    assert result["speedup"]["geomean"] == result["task_score"] and result["speedup"]["shapes"] == 2
    timed = result["shapes"]
    assert [row["shape"] for row in timed] == ["v0", "v1"] and timed[0]["speedup"] == pytest.approx(1.25, rel=0.02)
    assert timed[0]["candidate_us"] == pytest.approx(0.8, rel=0.05) and timed[0]["bar_side"] == "production launch"
    assert "starter_us" not in timed[0] and "vs_starter" not in timed[0]
    assert score.load(full).verdict == "scored"


def test_the_result_names_who_sets_each_bar(tmp_path):
    starter = {"bar": {"side": "launch", "set_by": "starting code"}, "launch": {}, "launch_from": "starter",
               "external": external()["external"]}
    task = write_task(tmp_path, bars={"v0": starter, "v1": external()})
    receipt, _, _ = run(task)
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
    receipt, _, _ = run(write_task(tmp_path), workers=workers)
    assert receipt.checks["host_us"] == {"v0": {"candidate": 40.0, "bar": 6.0}, "v1": {"candidate": 40.0, "bar": 6.0}}
    assert receipt.task_score > 1.2, "never a gate"
    advisories = score.result(receipt)["advisories"]
    assert set(advisories) == {"compile_s"}, "result.json keeps compile time only"
    graph, _, _ = run(write_task(tmp_path, task_json(id="toynorm.bf16.decode", exec_mode="cold-graph")), workers=workers)
    assert graph.verdict == "scored" and "host_us" not in graph.checks, "a graph replay has no host launch to time"


def test_the_oracle_fingerprint_sees_a_written_input():
    """The oracle refuses a reference that writes its inputs: its fingerprint changes with one byte."""
    torch = pytest.importorskip("torch")

    from flybench.oracle import fingerprint

    inputs = {"x": torch.zeros(4, 8, dtype=torch.bfloat16), "n": 3}
    before = fingerprint(torch, inputs)
    assert fingerprint(torch, inputs) == before
    inputs["x"][1, 2] = 1.0
    assert fingerprint(torch, inputs)["x"] != before["x"] and fingerprint(torch, inputs)["n"] == before["n"]
    # a size-1 strided int32 view (vLLM's spec_state_indices[:, 0] at B 1): torch calls it contiguous and keeps its
    # stride, which a byte view refuses
    state = torch.arange(10, dtype=torch.int32).view(2, 5)[:1, 0]
    assert state.stride() == (5,) and state.is_contiguous()
    assert fingerprint(torch, {"i": state}) == fingerprint(torch, {"i": torch.tensor([0], dtype=torch.int32)})


def _cold(tmp_path, mode="cold-eager"):
    return write_task(tmp_path, task_json(exec_mode=mode))


def test_every_flushed_call_follows_a_full_flush_like_the_first_fences(tmp_path):
    receipt, _, _ = run(_cold(tmp_path))
    assert receipt.verdict == "scored" and receipt.checks["outside"]["flushes"] > 0
    assert receipt.checks["outside"]["compared"] > 0
    skipped, _, _ = run(_cold(tmp_path), workers={"candidate": {"flush_ns": None}})
    assert skipped.verdict == "capability_violation" and "outside the call windows" in skipped.reason
    assert "no flush" in skipped.reason and skipped.checks["outside"]["why"]
    partial, _, _ = run(_cold(tmp_path), workers={"candidate": {"flush_ns": 2_000}})
    assert partial.verdict == "capability_violation" and "a partial flush" in partial.reason


def test_work_the_bars_worker_did_not_run_before_the_same_call_is_refused(tmp_path):
    from fixtures import FLUSH, TORCH
    from flybench import attribution as at

    # the evaluator's own flush kernel run once more before each call (work on the outputs before the dump)
    extra = {"candidate": {"outside": lambda now: [at.Dispatch("kernel", FLUSH, now, now + 500, code_object_id=2)]}}
    receipt, _, _ = run(_cold(tmp_path), workers=extra)
    assert receipt.verdict == "capability_violation" and "the bar's worker 2 kernels" in receipt.reason
    # a copy to the host the bar's worker did not make
    copy = {"candidate": {"outside": lambda now: [at.Dispatch("copy", "", now, now + 5, direction="h2d", bytes=64)]}}
    receipt, _, _ = run(_cold(tmp_path), workers=copy)
    assert receipt.verdict == "capability_violation" and "2 kernels, 1 h2d copies (64 bytes)" in receipt.reason
    # a kernel the evaluator never ran before the code under test was imported, from torch's code object
    mul = {"candidate": {"outside": lambda now: [at.Dispatch("kernel", "mul_kernel", now, now + 5,
                                                             code_object_id=TORCH.code_object_id)]}}
    receipt, _, _ = run(_cold(tmp_path), workers=mul)
    assert receipt.verdict == "foreign_kernels" and "the evaluator never ran it" in receipt.reason


def test_the_candidate_is_held_to_the_launch_bars_work_and_not_to_production_kernels(tmp_path):
    """The launch bar's worker runs only the evaluator's code, so a difference either way is the candidate's (less
    work: a skipped dump or staging). Production's own kernel stages its inputs its own way: never compared."""
    from fixtures import FLUSH
    from flybench import attribution as at

    extra = {"production": {"outside": lambda now: [at.Dispatch("kernel", FLUSH, now, now + 500, code_object_id=2)]}}
    receipt, _, _ = run(_cold(tmp_path), workers=extra)
    assert receipt.verdict == "capability_violation" and "candidate's worker ran 2 kernels" in receipt.reason
    staging = {"external": {"outside": lambda now: [at.Dispatch("kernel", FLUSH, now, now + 500, code_object_id=2)]}}
    task = write_task(tmp_path, task_json(exec_mode="cold-eager"), bars={"v0": external(), "v1": dict(LAUNCH)})
    receipt, _, _ = run(task, workers=staging)
    assert receipt.verdict == "scored"


def test_each_candidate_worker_is_held_to_its_own_compile_record(tmp_path):
    """A candidate timing worker starts from a private copy of the sealed snapshot of the candidate's correctness
    worker's cache: a code object that worker's compile recorded is FlyDSL's in it too. A code object no candidate
    worker's compile recorded is foreign. A bar side's timing workers share their correctness worker's cache and
    record."""
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"own_record": True}})
    assert receipt.verdict == "scored"
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"no_record": True}})
    assert receipt.verdict == "foreign_kernels" and "was not compiled by FlyDSL in this worker" in receipt.reason
    receipt, _, _ = run(write_task(tmp_path), workers={"production": {"own_record": True}})
    assert receipt.verdict == "scored"


def test_without_a_uid_of_its_own_for_the_candidate_the_result_is_unofficial(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 800}}, isolated=False)
    assert receipt.verdict == "scored" and receipt.official is False and receipt.task_score > 1.2
    assert receipt.note.startswith(score.UNISOLATED) and "does not run as root" in receipt.note
    assert score.UNISOLATED in receipt.reason
    result = score.result(receipt)
    assert result["official"] is False and result["note"] == receipt.note
    assert score.aggregate([receipt], [receipt.task])["official"] is False
    early, _, _ = run(write_task(tmp_path), wrong=lambda side, request: side == "candidate",
                      isolated=False)
    assert early.verdict == "incorrect" and early.official is False and early.note.startswith(score.UNISOLATED)
    isolated, _, _ = run(write_task(tmp_path))
    assert isolated.official is True and isolated.note is None


def test_a_refusal_reported_at_a_workers_exit_is_its_sides(tmp_path):
    """A refusal the candidate's code caught surfaces when its worker exits: a capability violation. Reported by a
    bar's worker (its harness changed under it: no candidate code runs there), the evaluation is unscorable."""
    caught = {"candidate": {"refused_at_exit": "import gc from /tree/kernels/k.py"}}
    receipt, _, _ = run(write_task(tmp_path), workers=caught)
    assert receipt.verdict == "capability_violation" and "refused import gc" in receipt.reason
    bar = {"production": {"refused_at_exit": "a change to the harness: torch.sum"}}
    receipt, _, _ = run(write_task(tmp_path), workers=bar)
    assert receipt.verdict == "unscorable" and "torch.sum" in receipt.reason


def test_the_receipt_logs_the_gpus_state_while_timing(tmp_path):
    """Clocks are never locked: a read-only sampler runs over the timing pairs and its summary is in the receipt."""
    from flybench import evaluate as ev

    seen = []

    class Monitor:
        def start(self):
            seen.append("start")

        def stop(self):
            seen.append("stop")
            return {"gpu": "0000:75:00.0", "read_only": True, "samples": 3}

    original = ev.Evaluation.__init__

    def init(self, *args, **kwargs):
        original(self, *args, gpu_monitor=Monitor, **kwargs)

    try:
        ev.Evaluation.__init__ = init
        receipt, _, _ = run(write_task(tmp_path))
    finally:
        ev.Evaluation.__init__ = original
    assert receipt.verdict == "scored" and seen == ["start", "stop"]
    assert receipt.checks["gpu_state"]["read_only"] is True


def test_each_call_draws_its_inputs_fresh_after_the_fence(tmp_path):
    """No inputs are pre-drawn: `prepare` gets no seeds, and every call runs on its own secret seed (the worker draws
    that call's inputs when it runs it, after the fence)."""
    from fixtures import FakeWorker

    prepared = []
    original = FakeWorker.prepare

    def prepare(self, shapes, build=True, **kwargs):
        prepared.append((self.side, self.lane, dict(kwargs)))
        return original(self, shapes, build)

    FakeWorker.prepare = prepare
    try:
        receipt, _, evaluation = run(write_task(tmp_path))
    finally:
        FakeWorker.prepare = original
    assert receipt.verdict == "scored"
    assert prepared and all(not kwargs for _, _, kwargs in prepared), prepared
    # every timing call of a lane runs on its own secret seed
    lanes = [lane.worker.seen for lane in evaluation.lanes if lane.side == "candidate" and lane.index >= 1]
    assert lanes and all(len({request.seed for request in found}) == len(found) for found in lanes), lanes


def _many_environments(tmp_path, count):
    """The toy task with production's kernel in `count` environments (one external side each): timed shapes t0.. on
    them, v1 on production's launch."""
    def on(index):
        entry = external()
        entry["external"]["environment"] = {"name": f"env-{index:02d}", "manifest": f"{index:02d}" * 32}
        return entry
    raw = task_json()
    raw["shapes"]["visible"] += [{"id": f"t{index}", "M": 64 + index, "N": 256, "dtype": "bf16"}
                                 for index in range(count)]
    raw["shapes"]["timed"] = [f"t{index}" for index in range(count)] + ["v1"]
    entries = {"v1": LAUNCH, **{f"t{index}": on(index) for index in range(count)}}
    task = write_task(tmp_path, raw, bars=entries)
    return task, bars_module.load(task)


def test_the_correctness_pass_keeps_at_most_max_workers_alive_and_scores_the_same(tmp_path, monkeypatch):
    """A task whose production kernel lives in 11 environments (11 external sides, production's launch and the
    candidate): with a cap of 4 its correctness pass runs the sides in groups, never more than 4 workers alive at
    once, every bar before the candidate, and the receipt is the one the uncapped pass gives."""
    import fixtures

    task, bars = _many_environments(tmp_path, 11)
    alive, peak = set(), []
    born, ended = fixtures.FakeWorker.__init__, fixtures.FakeWorker.stop

    def init(self, side, log, **kwargs):
        born(self, side, log, **kwargs)
        alive.add(id(self))
        peak.append(len(alive))

    def stop(self):
        alive.discard(id(self))
        return ended(self)

    monkeypatch.setattr(fixtures.FakeWorker, "__init__", init)
    monkeypatch.setattr(fixtures.FakeWorker, "stop", stop)
    free, _, _ = run(task, bars=bars, workers={"candidate": {"ns": 800}})
    assert max(peak) == 13, "uncapped, every side of the correctness pass is alive at once"
    peak.clear()
    alive.clear()
    capped, log, _ = run(task, bars=bars, workers={"candidate": {"ns": 800}}, max_workers=4)
    assert max(peak) <= 4
    assert capped.checks["workers"] == {"max_alive": 4, "sides": 13, "groups": 4}
    assert capped.verdict == free.verdict == "scored"
    assert capped.speedup == free.speedup
    assert capped.checks["worst"] == free.checks["worst"] and capped.checks["trials"] == free.checks["trials"]
    trials = [entry for entry in log if entry[0] == "call" and entry[2].startswith("trial:")]
    first_candidate = next(index for index, entry in enumerate(trials) if entry[1] == "candidate")
    assert all(entry[1] == "candidate" for entry in trials[first_candidate:]), "every bar before the candidate"


def test_the_margins_count_every_checked_call_not_the_trials_alone(tmp_path):
    """checks.worst is a side's largest error relative to its bound over every call the evaluation checked: a timed
    or warmup call on another seed that reaches further than any trial sets it (an advisory)."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})

    def worst(side, request):
        return 0.83 if side == "external" and request.request_id.startswith("timed:v0") else 0.05

    receipt, _, _ = run(task, worst=worst)
    assert receipt.checks["worst"]["external"]["v0"] == pytest.approx(0.83)
    assert receipt.checks["worst"]["candidate"]["v0"] == pytest.approx(0.05)


def test_the_receipt_names_an_external_bars_environment_and_kwargs():
    """Two sides may share a callable (one kernel from two images, or with two block sizes): the receipt's bar record
    says which ran, so a calibration's time is never filed under the other side (tools/freeze_sides.py)."""
    entry = external()
    entry["external"]["environment"] = {"name": "env-a", "manifest": "a" * 64}
    entry["external"]["kwargs"] = {"block_m": 64}
    summary = bars_module.Bars.build("t", {"v0": entry}).summary()["shapes"]["v0"]
    assert summary["external"] == "external_toy" and summary["environment"] == "env-a"
    assert summary["kwargs"] == {"block_m": 64}


def test_a_failed_check_without_a_measure_counts_as_inf_and_every_failure_is_listed(tmp_path):
    """12-05 rule: a non-finite output or a failed check is a failure (worst inf), listed by side / shape / call, never
    dropped from a maximum: a production NaN call must not read as a worst of 0."""
    from flybench.evaluate import Check, check_worst, worst_by_shape

    nan_call = Check("trial:h3:normal:0:1", "external", False, reason="12 element(s) non-finite", worst=0.0)
    measured = Check("trial:h3:normal:0:2", "external", False, reason="worst 1.3", worst=1.3)
    passing = Check("trial:h3:normal:0:0", "external", True, worst=0.4)
    assert check_worst(nan_call) == 1e300 and check_worst(measured) == 1.3 and check_worst(passing) == 0.4
    assert check_worst(Check("trial:h3:normal:0:3", "external", True, worst=float("nan"))) == 1e300
    assert worst_by_shape([passing, nan_call])["external"]["h3"] == 1e300
    receipt, _, _ = run(write_task(tmp_path),
                        wrong=lambda side, request: side == "production" and request.shape == "v0")
    failed = receipt.checks["failed_checks"]   # the bar failed a timed shape: unscorable, and listed
    assert receipt.verdict == "unscorable"
    assert failed["count"] >= 1 and all(item["side"] == "production" and item["shape"] == "v0" for item in failed["calls"])


def test_a_bar_whose_work_runs_before_its_window_opens_fails_the_run_closed_and_is_dropped_only_in_a_calibration(
        tmp_path):
    """D12: production's own kernel with work that ran before its call's window opened (during the
    flush) ends a scoring run unscorable (no shape leaves the mean); a calibration drops that bar and lists it."""
    from flybench import attribution as at

    def escaping(now):   # a dispatch on another queue that started before the call's window opened (`now` is after it)
        return at.Dispatch("kernel", "ext_side", now - 1_500, now + 50, queue=7, code_object_id=3)

    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, _ = run(task, workers={"external": {"extra": escaping}})
    assert receipt.verdict == "unscorable" and "runs before its call's window opens on v0" in receipt.reason
    assert receipt.checks["baseline_failure"]["shape"] == "v0"
    task = write_task(tmp_path / "cal", bars={"v0": external(), "v1": LAUNCH})
    receipt, _, _ = run(task, calibrate=True, workers={"external": {"extra": escaping}})
    assert receipt.verdict == "scored" and "v0" in (receipt.bars or {}).get("dropped", {})
    assert receipt.official is False and [row.get("unjudged") for row in receipt.per_shape] == ["bar_dropped", None]


def test_every_receipt_states_its_wall_clock_by_stage(tmp_path):
    """D3, D7: the builds' compile seconds, the correctness pass, the timing pairs and the whole evaluation."""
    receipt, _, _ = run(write_task(tmp_path))
    wall = receipt.checks["wall_s"]
    assert set(wall) == {"compile", "correctness", "timing", "timing_by_side", "total"}
    assert wall["total"] >= wall["timing"] >= 0 and set(wall["timing_by_side"]) == {"candidate", "production"}
    failed, _, _ = run(write_task(tmp_path / "x"), wrong=lambda side, request: side == "candidate")
    assert failed.verdict == "incorrect" and "total" in failed.checks["wall_s"]


def test_every_timed_call_is_checked_whole_on_its_own_fresh_inputs(tmp_path):
    """GPU MODE's recheck mode (RULES D11): no sampled audit; every timed call is dumped and compared."""
    receipt, _, evaluation = run(write_task(tmp_path))
    assert receipt.verdict == "scored"
    seen: dict[str, dict[str, bool]] = {}
    for lane in evaluation.lanes:
        if lane.index:
            seen.setdefault(lane.side, {}).update(lane.worker.checked)
    assert set(seen) >= {"candidate", "production"}
    for side, calls in seen.items():
        assert all(calls.values()), f"{side}: a timed call was left unchecked"
    shared = set(seen["candidate"]) & set(seen["production"])
    assert shared and all(seen["candidate"][request] == seen["production"][request] for request in shared)
    audit = receipt.checks["recheck"]["timed"]["candidate"]
    assert audit["checked"] == receipt.checks["timed_calls"]["run"]
    assert sum(1 for item in evaluation.order if item.startswith("oracle:candidate:timed:")) >= 1


def test_the_score_is_the_geometric_mean_of_the_shapes_speedups(tmp_path):
    """RULES D3: per shape the bar's time over the candidate's; the task's score their geometric mean, every shape
    alike."""
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"ns": 1000, "per_shape": {"v0": 800}}})
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert rows["v0"]["speedup"] == pytest.approx(1.25, rel=0.02) and rows["v1"]["speedup"] == pytest.approx(1.0, rel=0.02)
    assert receipt.speedup["geomean"] == pytest.approx(1.25 ** 0.5, rel=0.02) and receipt.speedup["pairs"] == 3
    assert receipt.task_score == receipt.speedup["geomean"] and receipt.official is True
    slower, _, _ = run(write_task(tmp_path / "s"), workers={"candidate": {"ns": 1250}})
    assert slower.verdict == "scored" and slower.task_score == pytest.approx(0.8, rel=0.02), "a loss scores as it is"


def test_each_process_runs_gpu_modes_loop_until_the_mean_is_stable(tmp_path):
    """RULES D7: at least min_calls timed calls, stopping once the standard error of the mean is under rel_err of it;
    noisy calls run on to max_calls. Every side's process runs its own loop."""
    receipt, _, steady = run(write_task(tmp_path))
    loops = steady.loops["v0"]["candidate"]
    assert set(loops) == {0, 1, 2} and all(item["calls"] == 3 and item["stop"] == "rel_err" for item in loops.values())
    assert receipt.checks["warmup_calls"]["run"] == 2 * 3, "one warmup call per shape and process"
    noisy = {"online": lambda request: {"event_us": 1.0 + 0.2 * (int(request.request_id.rsplit(":", 1)[1]) % 2)}}
    receipt, _, evaluation = run(write_task(tmp_path / "n"), workers={"candidate": noisy, "production": noisy})
    assert all(item["calls"] == 5 and item["stop"] == "max_calls" for item in evaluation.loops["v1"]["production"].values())
    assert receipt.checks["sampling"]["candidate"]["calls"] == 2 * 3 * 5 and receipt.checks["timed_calls"]["run"] == 30


def test_gpu_mode_has_no_clock_rule_so_every_sample_is_kept(tmp_path):
    """D8: the 75% clock discard is gone with GPU MODE's eval; a worker that reports a low shader clock
    still has every timed call kept, and `checks.sampling` carries no clock fields."""
    def low(request):
        return {"sclk_mhz": 1200.0}

    receipt, _, evaluation = run(write_task(tmp_path), workers={"candidate": {"online": low}})
    record = evaluation.loops["v0"]["candidate"][0]
    assert receipt.verdict == "scored" and record["kept"] == 3 and record["calls"] == 3
    assert "low_clock" not in record and "sclk_mhz" not in record
    sampling = receipt.checks["sampling"]["candidate"]
    assert "low_clock" not in sampling and "sclk_min_mhz" not in sampling
    lane = next(item for item in evaluation.lanes if item.side == "candidate" and item.index == 1)
    assert all(lane.kept[position] for position in range(1, 4))



def test_a_validation_run_reads_the_bar_against_itself(tmp_path):
    """RULES D3: with replicas each bar side also runs in a fresh process of its own; the bar's time over its replica's,
    per shape and as their geometric mean, is the task's A/A reading."""
    receipt, log, _ = run(write_task(tmp_path), patch=b"# a comment", replicas=True,
                          workers={"production_replica": {"ns": 1010}})
    assert receipt.verdict == "scored" and {entry[1] for entry in log if entry[0] == "call"} >= {"production_replica"}
    assert receipt.speedup["aa"] == pytest.approx(1000 / 1010, rel=0.01)
    assert all(row["aa"] == pytest.approx(1000 / 1010, rel=0.01) for row in receipt.per_shape)



def test_each_shape_runs_graph_or_eager_by_its_phase(tmp_path):
    """D14: in a task that holds decode and prefill shapes, every call of a decode shape asks for a graph replay and a
    prefill shape's runs eagerly; the receipt says which shapes ran as graphs."""
    raw = task_json(id="toynorm.bf16.m1", exec_mode="cold")
    raw["shapes"]["phase"] = {"v0": "decode", "v1": "prefill"}
    receipt, _, evaluation = run(write_task(tmp_path, raw), workers={"candidate": {"ns": 800, "host_us": 5.0}})
    assert receipt.verdict == "scored" and receipt.checks["graph"] == ["v0"]
    rows = {row["shape"]: row["exec_mode"] for row in receipt.per_shape}
    assert rows == {"v0": "cold-graph", "v1": "cold-eager"}
    seen = [request for lane in evaluation.lanes for request in lane.worker.seen]
    assert all(request.graph == (request.shape == "v0") for request in seen)
    assert set(receipt.checks["host_us"]) == {"v1"}, "a graph replay has no host launch to time"


def test_a_result_whose_attribution_was_not_checked_is_labelled_unofficial():
    """A job-side evaluation that did not judge the candidate's windows must not look like an official score."""
    from flybench import score

    receipt = score.Receipt(task="t", verdict="scored", reason="r", patch_sha256="f" * 64, official=False,
                            note="attribution was not checked: the candidate's windows were not judged")
    result = score.result(receipt)
    assert result["official"] is False and result["label"] == "UNOFFICIAL"
    official = score.Receipt(task="t", verdict="scored", reason="r", patch_sha256="f" * 64)
    assert score.result(official)["label"] == "OFFICIAL"


def test_a_run_without_timing_pairs_is_the_correctness_pass_alone(tmp_path):
    """`flybench validate --scenario correct`: the starting code and every bar on every shape, no timing; a bar that
    fails a shape is dropped there and listed (a calibration run's rule), the others still judged."""
    task = write_task(tmp_path, suite_protocol={"timing": {"pairs": 0}})
    receipt, log, _ = run(task, calibrate=True, wrong=lambda side, request: side == "production" and request.shape == "v1")
    assert receipt.verdict == "scored" and receipt.reason.startswith("correctness pass only: 1 of 2")
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert "dropped" in rows["v1"] and set(rows["v0"]["worst"]) == {"candidate", "production"}
    assert not any(entry[2].startswith("timed:") for entry in log if entry[0] == "call")


def test_a_validation_run_goes_on_without_a_shape_the_starting_code_fails(tmp_path):
    """A validation run (`calibrate`) records the starting code's failure on a timed shape and times the others: the
    failure is the task's defect, listed in `checks.starter_failed`; a scored evaluation stays `incorrect`."""
    wrong = lambda side, request: side == "candidate" and request.shape == "v1"
    receipt, _, _ = run(write_task(tmp_path), calibrate=True, replicas=True, wrong=wrong)
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert receipt.verdict == "scored" and rows["v1"]["unjudged"] == "starter_failed" and "v1" in receipt.checks["starter_failed"]
    assert receipt.speedup["shapes"] == 1 and rows["v0"].get("aa")
    scored, _, _ = run(write_task(tmp_path / "s"), wrong=wrong)
    assert scored.verdict == "incorrect"


def test_a_validation_run_drops_a_bar_that_cannot_build_a_shape(tmp_path):
    """A bar whose build fails on one timed shape (a launch that does not fit it): a validation run drops the shape
    there and rebuilds the side without it; a scored evaluation is unscorable."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": external()})
    broken = {"external": {"compile_error": "shape v1: unsupported config", "compile_shape": "v1"}}
    receipt, _, _ = run(task, calibrate=True, workers=broken)
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert receipt.verdict == "scored" and rows["v1"]["unjudged"] == "bar_dropped" and rows["v0"].get("speedup")
    scored, _, _ = run(write_task(tmp_path / "s", bars={"v0": external(), "v1": external()}), workers=broken)
    assert scored.verdict == "unscorable"
