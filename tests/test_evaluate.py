import math

import pytest

from fixtures import LAUNCH, run, task_json, write_task
from flybench import agent as agent_module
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


def test_a_diagnostic_run_times_the_candidate_when_a_bar_cannot_run(tmp_path):
    entry = external()
    entry["external"]["environment"] = {"name": "env-a", "manifest": "a" * 64}
    task = write_task(tmp_path, bars={"v0": entry, "v1": LAUNCH})
    receipt, log, _ = run(task, diagnostic=True, unavailable={"v0": "environment: missing"},
                          workers={"candidate": {"ns": 500}})
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert receipt.verdict == "unscorable" and receipt.speedup is None and receipt.task_score == 1.0
    assert rows["v0"]["bar_side"] is None and rows["v0"]["unjudged"] == "bar_dropped"
    assert "environment: missing" in rows["v0"]["unjudged_reason"]
    assert rows["v0"]["t_us"]["candidate"] == pytest.approx(0.5)
    assert rows["v1"]["bar_side"] == "production" and rows["v1"]["speedup"] == pytest.approx(2.0)
    called = {entry[1] for entry in log if entry[0] == "call"}
    assert called == {"candidate", "production"} and "external" not in called, \
        "the missing bar never starts a worker; the other shape's bar still runs"
    compact = {row["shape"]: row for row in score.result(receipt)["shapes"]}
    assert compact["v0"]["candidate_us"] == pytest.approx(0.5) and compact["v0"]["bar_us"] is None
    assert "environment: missing" in compact["v0"]["unjudged"]
    assert compact["v1"]["bar_us"] == pytest.approx(1.0) and compact["v1"]["speedup"] == pytest.approx(2.0)


def test_a_diagnostic_run_with_no_bar_keeps_every_candidates_time(tmp_path):
    entry = external()
    entry["external"]["environment"] = {"name": "env-a", "manifest": "a" * 64}
    task = write_task(tmp_path, bars={"v0": entry, "v1": entry})
    receipt, log, _ = run(task, diagnostic=True, unavailable={"v0": "environment: missing", "v1": "environment: missing"},
                          workers={"candidate": {"ns": 500}})
    assert receipt.verdict == "unscorable" and receipt.speedup is None and receipt.task_score == 1.0
    assert [row["shape"] for row in receipt.per_shape] == ["v0", "v1"]
    assert all(row["t_us"]["candidate"] == pytest.approx(0.5) for row in receipt.per_shape)
    assert all(row["bar_side"] is None for row in receipt.per_shape)
    assert {entry[1] for entry in log if entry[0] == "call"} == {"candidate"}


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


def test_a_single_slow_sample_is_visible_beside_the_mean_score(tmp_path):
    """F213: the score is the mean over every kept sample (D3, D8), so one 10 ms sample among three 1 ms calls reads
    its side 4x its median. The receipt and result.json carry the median and mean/median as diagnostics (the score
    is unchanged), and `--time` warns before anyone reads the inflated ratio as a measurement."""
    def durations(request_id, shape):
        return 10_000_000 if request_id == "timed:v0:0:0" else 1_000_000

    task = write_task(tmp_path, suite_protocol={"timing": {"pairs": 1, "max_calls": 3}})
    receipt, _, _ = run(task, workers={"candidate": {"ns": 1_000_000},
                                       "production": {"duration": durations}})
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert rows["v0"]["t_us"]["production"] == pytest.approx(4000.0)
    assert rows["v0"]["median_us"]["production"] == pytest.approx(1000.0)
    assert rows["v0"]["mean_over_median"]["production"] == pytest.approx(4.0)
    assert rows["v0"]["speedup"] == pytest.approx(4.0)
    assert receipt.task_score == pytest.approx(4.0 ** 0.5), "the mean score is inflated; the diagnostic does not gate"
    assert rows["v0"]["samples"]["production"] == [3]
    compact = {row["shape"]: row for row in score.result(receipt)["shapes"]}
    assert compact["v0"]["median_us"]["production"] == pytest.approx(1000.0)
    assert compact["v0"]["mean_over_median"]["production"] == pytest.approx(4.0)
    said = agent_module.render(task, receipt, 1.0)
    assert "UNSTABLE" in said and "v0 production mean/median 4.00x" in said
    stable = {row["shape"]: row for row in receipt.per_shape}
    assert stable["v1"]["mean_over_median"]["production"] == pytest.approx(1.0)


def test_the_result_reports_the_spans_behind_each_sides_mean(tmp_path):
    """F260: the GPU MODE loop may stop a stable bar side at its three-call minimum while the candidate runs on, so
    result.json carries each side's kept-span counts beside the mean the score uses. This is diagnostic only: the
    score, the stop rule and every gate are unchanged."""
    def noisy(request):
        call = int(request.request_id.rsplit(":", 1)[1])
        return {"event_us": 1.0 + 0.2 * (call % 2)}

    task = write_task(tmp_path, suite_protocol={"timing": {"pairs": 1, "max_calls": 5}})
    receipt, _, _ = run(task, workers={"candidate": {"online": noisy}})
    rows = {row["shape"]: row for row in score.result(receipt)["shapes"]}
    assert rows["v0"]["samples"] == {"candidate": [5], "production": [3]}
    assert rows["v0"]["candidate_us"] == pytest.approx(1.0)
    assert rows["v0"]["bar_us"] == pytest.approx(1.0)


def test_a_candidate_loop_that_stops_at_the_three_call_minimum_is_reported(tmp_path):
    """F264: the GPU MODE loop's three-call floor is the candidate side's too, so an official score can rest on three
    candidate spans (a submitted candidate at c1-m256 kept 3 against an 868-span bar and published 1.6086x on that shape). Both sides'
    counts sit in the row and the side's time stays the mean of what was kept: no gate, no re-time, no protocol
    change."""
    def noisy(request):
        call = int(request.request_id.rsplit(":", 1)[1])
        return {"event_us": 1.0 + 0.2 * (call % 2)}

    task = write_task(tmp_path, suite_protocol={"timing": {"pairs": 1, "max_calls": 5}})
    receipt, _, _ = run(task, workers={"production": {"online": noisy}})
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert rows["v0"]["samples"] == {"candidate": [3], "production": [5]}, "the candidate stopped at the minimum"
    assert receipt.checks["sampling"]["candidate"]["stop"] == {"rel_err": 2}, "one rel_err stop per timed shape"
    assert receipt.checks["sampling"]["candidate"]["short"] == [], "a three-call stop is the floor, not a short loop"
    compact = {row["shape"]: row for row in score.result(receipt)["shapes"]}
    assert compact["v0"]["samples"] == {"candidate": [3], "production": [5]}
    assert compact["v0"]["candidate_us"] == pytest.approx(1.0) and compact["v0"]["bar_us"] == pytest.approx(1.0)
    assert compact["v0"]["speedup"] == pytest.approx(1.0), "the mean of the three kept spans is the side's time"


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
    assert set(advisories) == {"compile_s", "visible_tests"}, \
        "result.json keeps the compile time and self-test advisories"
    assert advisories["visible_tests"] == {"passed": 1, "failed": 0, "skipped": 0}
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


def test_a_failed_check_records_the_input_seed_its_call_drew(tmp_path):
    """F331: a failed check names the input seed its call drew, in the receipt's `failed_checks`, in the receipt's
    reason and in result.json, so a rare wrong output is replayable from the receipt alone (`flybench evaluate --replay`)."""
    task = write_task(tmp_path)
    receipt, _, evaluation = run(task, wrong=lambda side, request: side == "candidate"
                                 and request.request_id.startswith("timed:v1"))
    call = receipt.checks["failed_checks"]["calls"][0]
    seen = {request.request_id: request for lane in evaluation.lanes if lane.side == "candidate"
            for request in lane.worker.seen}
    assert call["seed"] == seen[call["request"]].seed and isinstance(call["seed"], int)
    assert call["sample_seed"] == seen[call["request"]].sample_seed
    assert f"input seed {call['seed']}" in receipt.reason and "worst 0.05x the bound" in receipt.reason
    compact = score.result(receipt)
    assert compact["failed_checks"]["calls"][0]["seed"] == call["seed"]
    assert f"input seed {call['seed']}" in compact["reason"]


def test_a_failed_bar_check_records_its_input_seed_in_the_baseline_failure(tmp_path):
    """A bar side's failed check names the same input seed: `baseline_failure` keeps it beside the call and shape."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, evaluation = run(task, wrong=lambda side, request: side == "external"
                                 and request.request_id.startswith("timed:v0"))
    failure = receipt.checks["baseline_failure"]
    seeds = {request.request_id: request.seed for lane in evaluation.lanes if lane.side == "external"
             for request in lane.worker.seen}
    assert failure["seed"] == seeds[failure["call"]] and isinstance(failure["seed"], int)
    assert f"input seed {failure['seed']}" in receipt.reason


def test_a_replay_reruns_recorded_calls_on_their_input_seeds_and_is_never_a_score(tmp_path):
    """`flybench evaluate --replay` (Evaluation.replay, F331): the named recorded calls run alone, on the seeds the receipt
    recorded, checked whole against the oracle; the receipt is a diagnostic (never official, no timing, no score) and
    lists each replayed call and its check."""
    task = write_task(tmp_path)
    staged = []
    receipt, log, evaluation = run(task, replay=(("candidate", "timed:v1:0:7", 424242),),
                                   gate_changes={"stage": lambda task, patch: (staged.append(patch) or True, "", [])})
    assert staged == [b"patch"], "the replay runs the patched tree the recorded call ran"
    assert receipt.verdict == "scored" and receipt.official is False and receipt.task_score == 1.0
    assert "replay" in receipt.note and receipt.speedup is None and receipt.per_shape == []
    assert receipt.checks["replay"] == [{"side": "candidate", "request": "timed:v1:0:7", "seed": 424242,
                                         "ok": True, "worst": 0.05}]
    calls = [entry for entry in log if entry[0] == "call"]
    assert calls == [("call", "candidate", "timed:v1:0:7")], "no trial, warmup or timing call runs"
    assert {request.request_id: request.seed for lane in evaluation.lanes
            for request in lane.worker.seen} == {"timed:v1:0:7": 424242}
    compact = score.result(receipt)
    assert compact["replay"] == receipt.checks["replay"] and compact["official"] is False
    assert "replay" in compact["note"]


def test_a_replay_that_fails_is_incorrect_and_keeps_the_seed(tmp_path):
    """A replayed call that fails is `incorrect` (D3's verdict for a failed check) with the seed in
    `failed_checks` — the same record a scored run makes, and just as replayable."""
    task = write_task(tmp_path)
    receipt, _, _ = run(task, wrong=lambda side, request: side == "candidate",
                        replay=(("candidate", "timed:v1:0:7", 424242),))
    assert receipt.verdict == "incorrect" and receipt.official is False and receipt.task_score == 1.0
    assert "input seed 424242" in receipt.reason and "failed" in receipt.reason
    call = receipt.checks["failed_checks"]["calls"][0]
    assert call["request"] == "timed:v1:0:7" and call["seed"] == 424242
    assert receipt.checks["replay"][0]["ok"] is False and receipt.checks["replay"][0]["seed"] == 424242


def test_a_replay_names_an_unknown_side_or_shape_and_stops(tmp_path):
    task = write_task(tmp_path)
    receipt, log, _ = run(task, replay=(("nobody", "timed:v1:0:7", 1),))
    assert receipt.verdict == "unscorable" and "no side 'nobody'" in receipt.reason
    assert not [entry for entry in log if entry[0] == "call"]
    receipt, log, _ = run(task, replay=(("candidate", "timed:zzz:0:0", 1),))
    assert receipt.verdict == "unscorable" and "not a timed shape" in receipt.reason
    assert not [entry for entry in log if entry[0] == "call"]


def test_a_failed_check_records_its_element_fraction_and_worst_ratio(tmp_path):
    """A failed check names the failing element fraction and its worst error over the bound, in the receipt and in
    result.json, so a verdict at the margin is inspectable without the evaluator's scratch tree."""
    task = write_task(tmp_path)
    receipt, _, _ = run(task, wrong=lambda side, request: side == "candidate",
                        counts=lambda side, request: (1072, 100663296))
    call = receipt.checks["failed_checks"]["calls"][0]
    assert call["side"] == "candidate" and call["mismatched"] == 1072 and call["elements"] == 100663296
    assert call["fraction"] == pytest.approx(1072 / 100663296)
    result = score.result(receipt)
    assert result["failed_checks"]["calls"][0]["fraction"] == pytest.approx(1072 / 100663296)
    assert result["failed_checks"]["calls"][0]["worst"] == pytest.approx(0.05)


def test_a_bars_fill_dated_before_its_window_does_not_fail_the_run(tmp_path):
    """A submitted candidate: the bar's own zeroing fill, enqueued inside the call, can be dated ending a little before the opening
    marker (the profiler's lag on back-to-back dispatches; 1.8 us on <node>). A fill cannot hide a kernel: it is timed
    from its raw start (D5) and the run scores, instead of a false unscorable on the candidate."""
    from fixtures import TORCH
    from flybench import attribution as at

    def early_fill(now):
        # the call's opening marker is at `now - ns - 3` (FakeWorker's layout, ns=1000) and ends 1 ns later; the
        # fill is dated as ending at the marker's end
        return at.Dispatch("kernel", "vectorized_elementwise_kernel<8,FillFunctor<BFloat16>>",
                           now - 1003, now - 1002, queue=0, code_object_id=TORCH.code_object_id)

    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, _ = run(task, workers={"production": {"ns": 1000, "extra": early_fill}})
    assert receipt.verdict == "scored" and receipt.speedup is not None


def test_a_bar_call_whose_window_holds_no_flydsl_dispatch_is_remeasured_in_a_fresh_worker(tmp_path):
    """A submitted candidate: one launch-bar call out of 2,359 had a trace window with no FlyDSL dispatch ("no FlyDSL kernel ran in
    the call") and ended the whole evaluation unscorable, while the same tree scored 1.8394x in job and every other
    bar call was clean. That call is re-measured once in a fresh worker with the same request and seed, and its fresh
    span replaces the empty window instead of losing the run; the sample is replaced, never dropped."""
    task = write_task(tmp_path, bars={"v0": LAUNCH, "v1": LAUNCH})
    drop = lambda request_id, shape, lane, instance: lane == 1 and request_id == "timed:v1:0:0"  # noqa: E731
    receipt, log, _ = run(task, workers={"production": {"missing_kernel": drop}})
    assert receipt.verdict == "scored" and receipt.speedup is not None
    (record,) = receipt.checks["attribution_remeasure"]
    assert record["side"] == "production" and record["shapes"] == ["v1"]
    assert [item["request"] for item in record["calls"]] == ["timed:v1:0:0"]
    assert record["calls"][0]["violations"] == ["no FlyDSL kernel ran in the call"]
    assert score.result(receipt)["attribution_remeasure"] == receipt.checks["attribution_remeasure"]
    assert "re-measured in a fresh process" in receipt.reason
    # the call ran twice (the pair's worker and the fresh one); the warmup before it did too
    assert sum(1 for entry in log if entry == ("call", "production", "timed:v1:0:0")) == 2
    assert sum(1 for entry in log if entry == ("call", "production", "warmup:v1:0:0")) == 2
    rows = {row["shape"]: row for row in receipt.per_shape}
    assert rows["v1"]["samples"]["production"] == [3, 3, 3], "the re-measured span is kept, not dropped"
    assert rows["v1"]["t_us"]["production"] == pytest.approx(1.0)


def test_a_bar_trial_call_whose_window_holds_no_flydsl_dispatch_is_remeasured_too(tmp_path):
    """The correctness pass is judged the same way: a bar trial call whose window held no FlyDSL dispatch (its output
    was produced and checked) is re-measured once in a fresh worker and the run goes on."""
    task = write_task(tmp_path, bars={"v0": LAUNCH, "v1": LAUNCH})
    drop = lambda request_id, shape, lane, instance: lane == 0 and request_id == "trial:v1:0:1"  # noqa: E731
    receipt, log, _ = run(task, workers={"production": {"missing_kernel": drop}})
    assert receipt.verdict == "scored" and receipt.speedup is not None
    (record,) = receipt.checks["attribution_remeasure"]
    assert [item["request"] for item in record["calls"]] == ["trial:v1:0:1"]
    assert sum(1 for entry in log if entry == ("call", "production", "trial:v1:0:1")) == 2


def test_a_bar_kernel_dated_before_its_window_is_remeasured_without_blaming_the_candidate(tmp_path):
    """Without enqueue order in the trace, a bar kernel the profiler dated before its call's opening marker leaves the
    window with no FlyDSL dispatch and the kernel outside every call window (F230's timestamp lag on the bar side).
    The call is re-measured once in a fresh worker, and the outside-work comparison is not run on the defective bar
    trace for it, so the candidate is never blamed for the bar's early timestamp."""
    task = write_task(tmp_path, bars={"v0": LAUNCH, "v1": LAUNCH})
    early = lambda request_id, shape, lane, instance: lane == 1 and request_id == "timed:v1:0:0"  # noqa: E731
    receipt, _, _ = run(task, workers={"production": {"early_kernel": early}})
    assert receipt.verdict == "scored" and receipt.speedup is not None
    (record,) = receipt.checks["attribution_remeasure"]
    violations = record["calls"][0]["violations"]
    assert any("no FlyDSL kernel ran in the call" in item for item in violations) and len(violations) == 2, violations
    assert any("outside every call window" in item for item in violations)


def test_a_bar_call_still_without_a_flydsl_dispatch_after_the_remeasure_is_bar_unavailable(tmp_path):
    """A fresh-worker re-measure that again finds no FlyDSL dispatch in the call leaves the run `bar_unavailable`
    (unscorable), never the candidate's result, with the first reason and the re-measure kept in result.json."""
    task = write_task(tmp_path, bars={"v0": LAUNCH, "v1": LAUNCH})
    drop = lambda request_id, shape, lane, instance: request_id == "timed:v1:0:0"  # noqa: E731
    receipt, _, _ = run(task, workers={"production": {"missing_kernel": drop}})
    assert receipt.verdict == "unscorable" and receipt.reason.startswith("bar_unavailable:")
    assert receipt.task_score == 1.0 and receipt.speedup is None
    unavailable = receipt.checks["bar_unavailable"]
    assert unavailable["side"] == "production" and "no FlyDSL kernel ran in the call" in unavailable["reason"]
    assert unavailable["remeasure"]["calls"][0]["request"] == "timed:v1:0:0"
    assert receipt.checks["attribution_remeasure"][0]["calls"][0]["request"] == "timed:v1:0:0"
    assert "after a fresh-worker re-measure" in receipt.reason
    assert score.result(receipt)["bar_unavailable"] == unavailable


def test_a_launch_bars_other_attribution_failure_is_not_remeasured(tmp_path):
    """Only a call whose window held no FlyDSL dispatch is re-measured: a bar call that held its kernel beside
    another violation (a kernel of its own on another queue that ran before the window opened) is `bar_unavailable`
    at once, with no fresh worker started."""
    from flybench import attribution as at

    def escaping(now):   # on another queue, from before the opening marker to after it
        return at.Dispatch("kernel", "ext_side", now - 1_500, now + 50, queue=7, code_object_id=1)

    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, log, _ = run(task, workers={"production": {"extra": escaping}})
    assert receipt.verdict == "unscorable" and receipt.reason.startswith("bar_unavailable:")
    assert "attribution_remeasure" not in receipt.checks
    assert sum(1 for entry in log if entry == ("call", "production", "trial:v1:0:0")) == 1, "no fresh worker ran"


def test_a_candidate_call_whose_window_holds_no_flydsl_dispatch_stays_foreign(tmp_path):
    """The candidate must run its own FlyDSL kernel in every call: an empty window there is `foreign_kernels`, never
    re-measured."""
    task = write_task(tmp_path)
    drop = lambda request_id, shape, lane, instance: request_id == "timed:v1:0:0"  # noqa: E731
    receipt, _, _ = run(task, workers={"candidate": {"missing_kernel": drop}})
    assert receipt.verdict == "foreign_kernels" and "no FlyDSL kernel ran in the call" in receipt.reason
    assert "attribution_remeasure" not in receipt.checks


def test_a_launch_bars_kernel_that_escapes_is_bar_unavailable_not_the_candidates(tmp_path):
    """A launch bar whose kernel the trace cannot time (it ran before its window opened) is the bar's failure: the run
    is unscorable with the distinct `bar_unavailable` a driver can retry on another card, never a candidate result."""
    from flybench import attribution as at

    def escaping(now):   # on another queue, from before the opening marker to after it
        return at.Dispatch("kernel", "ext_side", now - 1_500, now + 50, queue=7, code_object_id=1)

    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, _ = run(task, workers={"production": {"extra": escaping}})
    assert receipt.verdict == "unscorable" and receipt.reason.startswith("bar_unavailable:")
    assert receipt.task_score == 1.0 and not receipt.scored and receipt.speedup is None
    unavailable = receipt.checks["bar_unavailable"]
    assert unavailable["side"] == "production" and unavailable["shapes"] == ["v1"]
    assert "before the call's window opened" in unavailable["reason"]
    assert score.result(receipt)["bar_unavailable"] == unavailable


def test_a_bar_whose_work_runs_before_its_window_opens_fails_the_run_closed_and_is_dropped_only_in_a_calibration(
        tmp_path):
    """D12: production's own kernel with work that ran before its call's window opened (during the
    flush) ends a scoring run unscorable (no shape leaves the mean); a calibration drops that bar and lists it."""
    from flybench import attribution as at

    def escaping(now):   # a dispatch on another queue that started before the call's window opened (`now` is after it)
        return at.Dispatch("kernel", "ext_side", now - 1_500, now + 50, queue=7, code_object_id=1)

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


def test_a_pinned_seed_file_must_be_private(tmp_path, monkeypatch):
    """F80/RULES anti-cheat: a seed file pins every call's inputs, so it must be the evaluator's own private file,
    outside the agent's workspace. A missing, group/world-readable or workspace-local file fails closed instead of
    silently drawing a fresh seed (a fallback would hide a misconfigured scored run)."""
    seed = tmp_path / "seed"
    seed.write_text("pinned\n")
    seed.chmod(0o600)
    monkeypatch.delenv(evaluate.Secrets.SEED_ENV, raising=False)
    monkeypatch.setenv(evaluate.Secrets.SEED_FILE_ENV, str(seed))
    monkeypatch.delenv("JOB_WORKDIR", raising=False)
    assert evaluate.Secrets.draw().seed_value == "pinned"

    seed.chmod(0o644)
    with pytest.raises(evaluate.SeedError) as excinfo:
        evaluate.Secrets.draw()
    assert "0600" in str(excinfo.value)

    seed.chmod(0o600)
    monkeypatch.setenv("JOB_WORKDIR", str(tmp_path / "job"))
    (tmp_path / "job").mkdir()
    (tmp_path / "job").chmod(0o755)
    workspace_seed = tmp_path / "job" / "evaluator.seed"
    workspace_seed.write_text("pinned\n")
    workspace_seed.chmod(0o600)
    monkeypatch.setenv(evaluate.Secrets.SEED_FILE_ENV, str(workspace_seed))
    with pytest.raises(evaluate.SeedError) as excinfo:
        evaluate.Secrets.draw()
    assert "workspace" in str(excinfo.value)

    monkeypatch.setenv(evaluate.Secrets.SEED_FILE_ENV, str(tmp_path / "missing.seed"))
    with pytest.raises(evaluate.SeedError) as excinfo:
        evaluate.Secrets.draw()
    assert "cannot be read" in str(excinfo.value)


def test_an_oracle_crash_on_a_candidates_output_is_incorrect_and_keeps_its_diagnostic(tmp_path):
    """A check the oracle child aborts on twice is the side's failed check, not a silent evaluator `unscorable`: the
    candidate is `incorrect` (D3, task_score 1.0), and result.json keeps the request, seed and the child's log tails."""
    task = write_task(tmp_path)
    receipt, _, _ = run(task, crash=lambda side, request: side == "candidate"
                        and request.request_id.startswith("trial:v1"))
    assert receipt.verdict == "incorrect" and receipt.task_score == 1.0
    calls = receipt.checks["failed_checks"]["calls"]
    assert len(calls) == 1 and calls[0]["side"] == "candidate" and calls[0]["shape"] == "v1"
    diagnostic = calls[0]["diagnostic"]
    assert diagnostic["request"].startswith("trial:v1") and isinstance(diagnostic["seed"], int)
    assert [item["exit"] for item in diagnostic["attempts"]] == [-6, -6]
    assert "aborted" in diagnostic["attempts"][0]["log_tail"]
    result = score.result(receipt)
    assert result["failed_checks"]["calls"][0]["diagnostic"] == diagnostic


def test_an_oracle_crash_on_a_bars_output_breaks_the_baseline(tmp_path):
    """The same crash on a bar side is the task's defect: `baseline_failure`, and the runner makes it baseline_broken."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, _ = run(task, crash=lambda side, request: side == "external"
                        and request.request_id.startswith("trial:v0"))
    assert receipt.verdict == "unscorable" and receipt.task_score == 1.0
    failure = receipt.checks["baseline_failure"]
    assert failure["side"] == "external" and failure["shape"] == "v0" and failure["public"] is True
    assert evaluate.broken_baseline(receipt, task)["shape"] == "v0"
    assert receipt.checks["failed_checks"]["calls"][0]["diagnostic"]["side"] == "external"


def test_a_worker_that_stops_answering_is_unscorable_and_names_the_call(tmp_path):
    """A run/dump no-reply is a run-level timeout, not a wrong output: the evaluation is `unscorable` (out of N),
    and `failed_checks` names the shape and call with the child's log tail, never `incorrect` with a silent count 0."""
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"timeout":
                        lambda request: request.request_id.startswith("timed:v1")}})
    assert receipt.verdict == "unscorable" and not receipt.scored and receipt.task_score == 1.0
    failed = receipt.checks["failed_checks"]
    assert failed["count"] == 1
    call = failed["calls"][0]
    assert call["side"] == "candidate" and call["shape"] == "v1"
    assert call["request"].startswith("timed:v1:")
    assert call["diagnostic"]["request"] == call["request"]
    assert call["diagnostic"]["side"] == "candidate"
    assert call["diagnostic"]["call"] == call["request"].rsplit(":", 1)[-1]
    assert "stuck_in_here" in call["diagnostic"]["log_tail"]
    compact = score.result(receipt)
    assert compact["verdict"] == "unscorable" and compact["scored"] is False
    assert compact["failed_checks"]["count"] == 1
    assert compact["failed_checks"]["calls"][0]["shape"] == "v1"


def test_a_bar_worker_that_stops_answering_is_unscorable_not_baseline_broken(tmp_path):
    """A no-reply is not evidence that the bar is broken: the run is `unscorable` and the call is listed, without
    `baseline_failure` (which would make it the task's defect, `baseline_broken`)."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, _ = run(task, workers={"external": {"timeout":
                        lambda request: request.request_id.startswith("timed:v0")}})
    assert receipt.verdict == "unscorable" and receipt.speedup is None
    assert "baseline_failure" not in receipt.checks
    failed = receipt.checks["failed_checks"]["calls"]
    assert len(failed) == 1 and failed[0]["side"] == "external" and failed[0]["shape"] == "v0"


@pytest.mark.parametrize("kind", ["timeout", "crash"])
def test_a_bar_workers_process_failure_in_prepare_is_retried_once_on_a_fresh_worker(tmp_path, kind):
    """A bar side's prepare child that stops answering or dies is a tool failure, not the bar's build failing: it is
    retried once on a fresh worker (as SharedOracle retries a crashed check), and the run goes on."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, evaluation = run(task, workers={"external": {"prepare_failures": [kind]}})
    assert receipt.verdict == "scored" and receipt.speedup is not None
    assert "bar_unavailable" not in receipt.checks
    assert len([lane for lane in evaluation.lanes if lane.side == "external" and lane.index == 0]) == 2, \
        "the timed-out worker was replaced by a fresh one"


def test_a_bar_workers_prepare_failure_twice_is_bar_unavailable_with_both_logs(tmp_path):
    """A second process failure on a bar side prepares nothing: the run is `unscorable` (never the candidate's), the
    reason is a distinct `bar_unavailable`, and receipt/result.json keep both attempts' prepare command and log tail."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    failures = ["timeout", "crash"]
    receipt, log, _ = run(task, workers={"external": {"prepare_failures": failures}})
    assert receipt.verdict == "unscorable" and receipt.speedup is None and receipt.task_score == 1.0
    assert receipt.reason.startswith("bar_unavailable:")
    assert not [entry for entry in log if entry[0] == "call"]
    unavailable = receipt.checks["bar_unavailable"]
    assert unavailable["side"] == "external" and unavailable["shapes"] == ["v0"]
    assert [item["kind"] for item in unavailable["attempts"]] == ["timeout", "crash"]
    assert [item["exit"] for item in unavailable["attempts"]] == [None, -6]
    assert all(item["command"]["op"] == "prepare" for item in unavailable["attempts"])
    assert all("prepare child of external" in item["log_tail"] for item in unavailable["attempts"])
    compact = score.result(receipt)
    assert compact["bar_unavailable"] == unavailable


def test_a_candidate_workers_prepare_failure_twice_stays_a_build_failure_with_both_logs(tmp_path):
    """The candidate's own build process failing twice is its build failure (D3, task_score 1.0), and the receipt and
    result.json still keep both attempts' prepare command and log tail instead of losing them with the scratch."""
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"prepare_failures": ["timeout", "timeout"]}})
    assert receipt.verdict == "compile_failed" and receipt.task_score == 1.0
    failure = receipt.checks["prepare_failure"]
    assert failure["side"] == "candidate" and failure["shapes"] == ["v0", "v1"]
    assert [item["kind"] for item in failure["attempts"]] == ["timeout", "timeout"]
    assert all("prepare child of candidate" in item["log_tail"] for item in failure["attempts"])
    assert score.result(receipt)["prepare_failure"] == failure


def test_a_bars_own_prepare_error_is_not_retried(tmp_path):
    """A failed reply from the bar's worker is the bar's build failing, not a process-level tool failure: no retry and
    no `bar_unavailable` (the run is still `unscorable`, never the candidate's)."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, evaluation = run(task, workers={"external": {"prepare_failures": ["error"]}})
    assert receipt.verdict == "unscorable" and not receipt.reason.startswith("bar_unavailable:")
    assert "bar_unavailable" not in receipt.checks
    assert len([lane for lane in evaluation.lanes if lane.side == "external"]) == 1, "no fresh worker"


def test_a_bar_workers_accelerator_failure_in_prepare_is_retried_once_on_a_fresh_worker(tmp_path):
    """A bar side's worker-reported accelerator/HIP runtime failure while preparing (F317: a submitted candidate's `external failed
    to compile: RuntimeError: shape c1-m6: AcceleratorError: HIP error: unspecified launch failure`) is a device
    failure, not the frozen bar's build failing: it is retried once on a fresh worker, the run scores, and the retry
    is kept in the receipt and result.json (`prepare_retry`)."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, log, evaluation = run(task, workers={"external": {"prepare_failures": ["accelerator"]}})
    assert receipt.verdict == "scored" and receipt.speedup is not None
    assert "bar_unavailable" not in receipt.checks
    (record,) = receipt.checks["prepare_retry"]
    assert record["side"] == "external" and record["ok"] is True and record["shapes"] == ["v0"]
    assert [item["kind"] for item in record["attempts"]] == ["error"]
    assert "AcceleratorError: HIP error: unspecified launch failure" in record["attempts"][0]["reason"]
    assert "accelerator" in record["attempts"][0]["log_tail"]
    assert score.result(receipt)["prepare_retry"] == receipt.checks["prepare_retry"]
    assert len([lane for lane in evaluation.lanes if lane.side == "external" and lane.index == 0]) == 2, \
        "the failed worker was replaced by a fresh one"
    assert [entry for entry in log if entry[0] == "call" and entry[1] == "external"], "the bar still ran its calls"


def test_a_bar_workers_accelerator_failure_in_a_timing_lane_is_retried_and_the_replaced_lane_is_not_judged(tmp_path):
    """The one retry also covers a timing lane's prepare (every pair's fresh process builds the shapes again), and the
    failed lane is marked `replaced`: its trace directory holds the fresh worker's trace now, so the timing pass
    judges only the fresh lane (F317)."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, log, evaluation = run(task, workers={"external": {"prepare_failures": [None, "accelerator"]}})
    assert receipt.verdict == "scored" and receipt.speedup is not None
    (record,) = receipt.checks["prepare_retry"]
    assert record["side"] == "external" and record["lane"] == 1 and record["ok"] is True
    lanes = [lane for lane in evaluation.lanes if lane.side == "external" and lane.index == 1]
    assert [lane.replaced for lane in lanes] == [True, False]
    assert lanes[0].calls == [] and lanes[1].calls, "only the fresh worker ran the lane's calls"
    assert score.result(receipt)["prepare_retry"] == receipt.checks["prepare_retry"]


def test_a_bar_workers_accelerator_failure_twice_is_bar_unavailable_with_both_attempts(tmp_path):
    """A second accelerator failure on a bar side prepares nothing: the run is `unscorable` with the distinct
    `bar_unavailable` reason (never the candidate's), and receipt/result.json keep both attempts' errors."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, log, _ = run(task, workers={"external": {"prepare_failures": ["accelerator", "accelerator"]}})
    assert receipt.verdict == "unscorable" and receipt.speedup is None and receipt.task_score == 1.0
    assert receipt.reason.startswith("bar_unavailable:")
    assert not [entry for entry in log if entry[0] == "call"]
    unavailable = receipt.checks["bar_unavailable"]
    assert unavailable["side"] == "external" and unavailable["shapes"] == ["v0"]
    assert [item["kind"] for item in unavailable["attempts"]] == ["error", "error"]
    assert all("AcceleratorError" in item["reason"] for item in unavailable["attempts"])
    assert "prepare_retry" not in receipt.checks
    assert score.result(receipt)["bar_unavailable"] == unavailable


def test_a_candidates_accelerator_failure_in_prepare_is_never_retried(tmp_path):
    """A candidate's own accelerator failure is its build failure (D3, task_score 1.0): never retried, and no
    `prepare_retry` (only a bar side's device failure is re-measured)."""
    receipt, _, evaluation = run(write_task(tmp_path),
                                 workers={"candidate": {"prepare_failures": ["accelerator"]}})
    assert receipt.verdict == "compile_failed" and receipt.task_score == 1.0
    assert "AcceleratorError" in receipt.reason
    assert "prepare_retry" not in receipt.checks
    assert len([lane for lane in evaluation.lanes if lane.side == "candidate"]) == 1, "no fresh worker"


def test_a_candidates_accelerator_failure_in_a_timing_call_is_retried_once_with_fresh_seeds(tmp_path):
    """F318: a candidate timing call whose worker reports an AcceleratorError/HIP launch failure is a device failure of
    that process, not a wrong output (D3): the failed lane is replaced by a fresh process that draws fresh seeds (a
    block past the pair's own), the group is timed again and the run scores; the retry is kept in receipt/result.json
    (`timing_retry`)."""
    failed = {}

    def call_failures(request, lane, instance):
        if lane == 1 and instance == 2 and request.request_id.startswith("timed:v1") and not failed:
            failed.update(request=request.request_id, seed=request.seed)
            return "accelerator"
        return None

    receipt, log, evaluation = run(write_task(tmp_path), workers={"candidate": {"call_failures": call_failures}})
    assert receipt.verdict == "scored" and receipt.speedup is not None
    (record,) = receipt.checks["timing_retry"]
    assert record["side"] == "candidate" and record["ok"] is True and record["shape"] == "v1"
    assert record["request"] == failed["request"] and record["seed"] == failed["seed"]
    assert record["seed_block"] == 3, "the retry draws its seeds past the pair's own blocks (pairs=3)"
    assert [item["kind"] for item in record["attempts"]] == ["error"]
    assert "AcceleratorError: HIP error: unspecified launch failure" in record["attempts"][0]["reason"]
    assert record["attempts"][0]["request"] == failed["request"]
    assert "AcceleratorError" in record["attempts"][0]["traceback"]
    assert "call child of candidate accelerator" in record["attempts"][0]["log_tail"]
    assert score.result(receipt)["timing_retry"] == receipt.checks["timing_retry"]
    lanes = [lane for lane in evaluation.lanes if lane.side == "candidate" and lane.index == 1]
    assert [lane.replaced for lane in lanes] == [True, False], "the failed lane is replaced by the fresh one"
    fresh = lanes[1]
    assert fresh.calls and all(request_id.split(":")[2] == "3" for request_id, _ in fresh.requests), \
        "the fresh process drew every call from the retry seed block"
    index = int(failed["request"].rsplit(":", 1)[-1])
    assert f"timed:v1:3:{index}" in [request_id for request_id, _ in fresh.requests]
    assert evaluation.secrets.seed("timed", "v1", 3, index) != failed["seed"], "the retry's seed is fresh (D11)"


def test_a_candidates_accelerator_failure_twice_in_a_timing_call_is_unscorable_with_both_attempts(tmp_path):
    """F318: when the fresh process fails the same way, the run is `unscorable` with reason prefix
    `accelerator_failure` (a device failure is not a wrong output, D3), never `incorrect`, and receipt/result.json
    keep both attempts with their own fresh seeds."""
    def call_failures(request, lane, instance):
        return "accelerator" if request.request_id.startswith("timed:v1") else None

    receipt, _, evaluation = run(write_task(tmp_path), workers={"candidate": {"call_failures": call_failures}})
    assert receipt.verdict == "unscorable" and not receipt.scored and receipt.task_score == 1.0
    assert receipt.reason.startswith("accelerator_failure:")
    assert receipt.speedup is None
    failure = receipt.checks["accelerator_failure"]
    assert failure["side"] == "candidate" and failure["shape"] == "v1"
    assert failure["request"].startswith("timed:v1:")
    assert [item["kind"] for item in failure["attempts"]] == ["error", "error"]
    assert [item["attempt"] for item in failure["attempts"]] == [1, 2]
    assert all("AcceleratorError" in item["reason"] for item in failure["attempts"])
    assert failure["attempts"][0]["request"] != failure["attempts"][1]["request"], \
        "the fresh process drew fresh seeds"
    assert failure["attempts"][0]["seed"] != failure["attempts"][1]["seed"]
    assert "timing_retry" not in receipt.checks
    assert score.result(receipt)["accelerator_failure"] == failure
    lanes = [lane for lane in evaluation.lanes if lane.side == "candidate" and lane.index == 1]
    assert [lane.replaced for lane in lanes] == [True, False], "one fresh process was tried"


def test_a_candidates_wrong_output_in_a_timing_call_is_still_incorrect_and_not_retried(tmp_path):
    """Fail-closed (D3): a wrong output in a timed call is `incorrect` and is never retried as a device failure."""
    receipt, _, evaluation = run(write_task(tmp_path), wrong=lambda side, request: side == "candidate"
                                 and request.request_id.startswith("timed:v1"))
    assert receipt.verdict == "incorrect" and receipt.task_score == 1.0
    assert "timing_retry" not in receipt.checks and "accelerator_failure" not in receipt.checks
    assert len([lane for lane in evaluation.lanes if lane.side == "candidate" and lane.index == 1]) == 1


def test_a_candidates_accelerator_failure_in_the_correctness_pass_is_incorrect_and_not_retried(tmp_path):
    """The correctness pass stays fail-closed: an accelerator failure on a trial call is the candidate's failed check
    (`incorrect`), never retried and never `unscorable` (F318 covers the timing loop only)."""
    def call_failures(request, lane, instance):
        return "accelerator" if lane == 0 and request.request_id.startswith("trial:v1") else None

    receipt, _, evaluation = run(write_task(tmp_path), workers={"candidate": {"call_failures": call_failures}})
    assert receipt.verdict == "incorrect" and receipt.task_score == 1.0
    assert "AcceleratorError" in receipt.reason
    assert "timing_retry" not in receipt.checks and "accelerator_failure" not in receipt.checks
    assert len([lane for lane in evaluation.lanes if lane.side == "candidate"]) == 1, "no fresh process"


def test_a_candidates_crash_in_a_timing_call_is_still_incorrect_and_not_retried(tmp_path):
    """A worker process that dies (kind `crash`) is a failed check (D3): only a reported accelerator/HIP runtime
    failure is retried, so a repeatable crash still fails the submission."""
    def call_failures(request, lane, instance):
        return "crash" if lane == 1 and instance == 2 and request.request_id.startswith("timed:v1") else None

    receipt, _, evaluation = run(write_task(tmp_path), workers={"candidate": {"call_failures": call_failures}})
    assert receipt.verdict == "incorrect" and receipt.task_score == 1.0
    assert "timing_retry" not in receipt.checks and "accelerator_failure" not in receipt.checks
    assert len([lane for lane in evaluation.lanes if lane.side == "candidate" and lane.index == 1]) == 1


def test_a_bar_workers_accelerator_failure_in_a_timing_call_is_retried_once(tmp_path):
    """The same device-failure retry covers a bar side's timing call (F317's call-time case): a recovered retry scores
    and is kept in `timing_retry`."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    failed = {}

    def call_failures(request, lane, instance):
        if lane == 1 and instance == 2 and request.request_id.startswith("timed:v0") and not failed:
            failed["request"] = request.request_id
            return "accelerator"
        return None

    receipt, _, evaluation = run(task, workers={"external": {"call_failures": call_failures}})
    assert receipt.verdict == "scored" and receipt.speedup is not None
    (record,) = receipt.checks["timing_retry"]
    assert record["side"] == "external" and record["ok"] is True and record["shape"] == "v0"
    assert record["request"] == failed["request"]
    assert "bar_unavailable" not in receipt.checks
    lanes = [lane for lane in evaluation.lanes if lane.side == "external" and lane.index == 1]
    assert [lane.replaced for lane in lanes] == [True, False]


def test_a_bar_workers_accelerator_failure_twice_in_a_timing_call_is_bar_unavailable(tmp_path):
    """A bar side's second timing accelerator failure is `bar_unavailable` (unscorable, both attempts kept), like a bar
    prepare failure: never the candidate's result."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})

    def call_failures(request, lane, instance):
        return "accelerator" if request.request_id.startswith("timed:v0") else None

    receipt, _, _ = run(task, workers={"external": {"call_failures": call_failures}})
    assert receipt.verdict == "unscorable" and receipt.speedup is None and receipt.task_score == 1.0
    assert receipt.reason.startswith("bar_unavailable:")
    unavailable = receipt.checks["bar_unavailable"]
    assert unavailable["side"] == "external" and unavailable["shapes"] == ["v0"]
    assert [item["kind"] for item in unavailable["attempts"]] == ["error", "error"]
    assert "timing_retry" not in receipt.checks
    assert score.result(receipt)["bar_unavailable"] == unavailable


def test_a_timing_retry_re_runs_a_shared_group_with_fresh_seeds_without_solo(tmp_path):
    """Without `timing.solo` a group holds every side at once: a candidate timing accelerator failure re-runs the
    group (all its sides) in fresh processes with fresh seeds and the run still scores (F318)."""
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH},
                      suite_protocol={"timing": {"pairs": 1, "max_calls": 5, "solo": False}})
    failed = {}

    def call_failures(request, lane, instance):
        if lane == 1 and instance == 2 and request.request_id.startswith("timed:v1") and not failed:
            failed["request"] = request.request_id
            return "accelerator"
        return None

    receipt, _, evaluation = run(task, workers={"candidate": {"call_failures": call_failures}})
    assert receipt.verdict == "scored" and receipt.speedup is not None
    (record,) = receipt.checks["timing_retry"]
    assert record["side"] == "candidate" and record["ok"] is True and record["seed_block"] == 1
    lanes = [lane for lane in evaluation.lanes if lane.index == 1]
    assert {lane.side for lane in lanes if lane.replaced} == {"production", "external", "candidate"}
    assert {lane.side for lane in lanes if not lane.replaced} == {"production", "external", "candidate"}
