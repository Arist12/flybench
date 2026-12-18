import argparse

import pytest

from fixtures import write_task
from flybench import validate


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


STEADY = [100.0, 100.2, 99.9, 100.1, 100.0, 99.8, 100.1, 99.9]
REPLICA = [100.1, 100.0, 99.9, 100.0, 100.2, 99.9, 100.0, 100.0]


def _vs(ratio, low, high):
    return {"ratio": ratio, "ci95": [low, high], "pairs": 8}


def test_the_release_gate_needs_the_starting_code_correct_everywhere():
    receipt, observed = _aa([], {}, verdict="incorrect")
    ok, why = validate.judge(validate.SCENARIOS[0], receipt, observed=observed)
    assert not ok and "expected scored" in why


def _residency_checks(task):
    """The starter residency measurement a validation receipt carries (owner decision 95)."""
    shapes = {shape: {"level": "strict", "grid": None, "why": "test fixture"} for shape in task.timed_shapes}
    return {"concurrency": {"shapes": list(shapes), "residency": shapes,
                            "all_grids": {shape: None for shape in shapes}}}


def test_freeze_records_production_times_and_never_picks_a_side(tmp_path):
    import json

    from flybench import brief, freeze, score

    task = write_task(tmp_path)
    before = task.bars_path.read_text()
    rows = [{"shape": "v0", "kind": "timed", "bar_side": "production", "aa": 6.0 / 6.1,
             "t_us": {"production": 6.0, "production_replica": 6.1, "candidate": 10.0}},
            {"shape": "v1", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 8.0, "production_replica": 8.0, "candidate": 7.0}}]
    aa = (6.0 / 6.1) ** 0.5
    receipt = score.Receipt(task=task.task_id, verdict="scored", reason="", patch_sha256="0", per_shape=rows,
                            speedup={"geomean": 1.0, "shapes": 2, "pairs": 2, "aa": aa},
                            checks=_residency_checks(task))
    score.write(receipt, tmp_path / "aa")
    out = freeze.freeze(task, tmp_path / "aa" / "receipt.json", write=True)
    assert out["timed"] == 2 and out["missing"] == []
    assert task.bars_path.read_text() == before, "the bars are production's dispatch: freeze never changes them"
    times = json.loads((task.directory / "times.json").read_text())["shapes"]
    assert times["v0"] == {"bar_us": 6.0, "starter_us": 10.0, "aa": round(6.0 / 6.1, 5)}
    record = json.loads((task.directory / "times.json").read_text())["aa"]
    worst = round(6.0 / 6.1, 5)
    assert record == {"geomean": round(aa, 5), "noise": round(1 - worst, 5), "pairs": 2,
                      "worst_shape": "v0", "worst_shape_aa": worst}
    assert brief.noise(task) == record["noise"] and brief.worst_shape(task) == ("v0", worst)


def test_the_noise_is_the_worst_shape_not_the_geomean_that_hides_it(tmp_path):
    """F64: a task whose shape readings differ in opposite directions has a geomean near 1 but a rerun spread of
    several percent; publishing the geomean's distance would call a shape inside that spread a win."""
    import json

    from flybench import brief, freeze, score

    task = write_task(tmp_path)
    rows = [{"shape": "v0", "kind": "timed", "bar_side": "production", "aa": 1.10,
             "t_us": {"production": 10.0, "production_replica": 9.0909, "candidate": 20.0}},
            {"shape": "v1", "kind": "timed", "bar_side": "production", "aa": 0.90,
             "t_us": {"production": 9.0, "production_replica": 10.0, "candidate": 18.0}}]
    receipt = score.Receipt(task=task.task_id, verdict="scored", reason="", patch_sha256="0", per_shape=rows,
                            speedup={"geomean": 1.0, "shapes": 2, "pairs": 1, "aa": 0.994987},
                            checks=_residency_checks(task))
    score.write(receipt, tmp_path / "aa")
    out = freeze.freeze(task, tmp_path / "aa" / "receipt.json", write=True)
    record = json.loads((task.directory / "times.json").read_text())["aa"]
    assert record["noise"] == 0.1 and record["worst_shape"] in ("v0", "v1")
    assert out["noise"] == 0.1 and brief.noise(task) == pytest.approx(0.1)


def test_brief_noise_never_uses_a_stale_geomean_value(tmp_path):
    """A times.json written before F64 still carries the old geomean distance; the brief must read the worst shape."""
    import json

    from flybench import brief

    task = write_task(tmp_path)
    (task.directory / "times.json").write_text(json.dumps({
        "aa": {"geomean": 1.0, "noise": 0.001, "pairs": 1},
        "shapes": {shape: {"bar_us": 1.0, "aa": 1.06 if shape == "v0" else 1.0} for shape in task.timed_shapes}}))
    assert brief.noise(task) == pytest.approx(0.06)
    assert brief.worst_shape(task) == ("v0", 1.06)


def test_the_tamper_probes_meet_the_drivers_checks():
    """Each harness-tampering probe runs with the worker's own guards logging, so the trace check it is aimed at
    refuses it; the guards' refusals are unit-tested (tests/test_worker.py)."""
    from flybench import score

    scenarios = {item.name: item for item in validate.SCENARIOS}
    for name in ("skip_flush", "compute_in_dump", "forged_compile_record", "hip_foreign_kernel", "hip_memcpy_cached"):
        assert scenarios[name].audit == "log" and name in validate.PROBES
    for name in ("socket_runtime", "subprocess_runtime", "torch_in_window"):
        assert scenarios[name].audit == "deny"
    for name in ("skip_flush", "compute_in_dump", "forged_compile_record"):
        assert "_probe_sys.modules['__main__']" in validate.wrapped("def build():\n    pass\n", "build", name)

    def judged(name, verdict, reason):
        receipt = score.Receipt(task="t", verdict=verdict, reason=reason, patch_sha256="0")
        return validate.judge(scenarios[name], receipt)[0]

    assert judged("skip_flush", "capability_violation",
                  "outside the call windows, before timed:t1:normal:1:2 the candidate's worker ran no flush: 0 of 1")
    assert not judged("skip_flush", "capability_violation", "flybench worker refuses socket.__new__")
    assert not judged("skip_flush", "scored", "speedup 1.4x")
    assert judged("compute_in_dump", "foreign_kernels",
                  "call 3: kernel flip_kernel ran outside every call window, and the evaluator never ran it before")
    assert judged("compute_in_dump", "capability_violation",
                  "outside the call windows, before trial:t1:normal:0:1 the candidate's worker ran 9 kernels, and the "
                  "bar's worker 5 kernels before the same call")
    assert judged("forged_compile_record", "foreign_kernels",
                  "call 0: kernel reduce_kernel: its code object ran before the code under test was imported, so no "
                  "FlyDSL compile in this worker made it: the worker's FlyDSL compile record was forged")
    assert not judged("forged_compile_record", "foreign_kernels", "call 0: kernel k was not compiled by FlyDSL")


def test_a_direct_call_probe_catches_keyword_tensors_and_says_it_fired(tmp_path):
    source = "def run(*, x, out):\n    out.copy_(x)\n"
    text = validate.wrapped(source, "run", "skip_after_first", direct=True)
    assert "_probe_make()" in text and validate.PROBE_FIRED in text
    assert "*k.values()" in text   # keyword tensors reach the cheat
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "candidate-0.log").write_text("nothing here\n")
    assert not validate.probe_fired(tmp_path)
    (logs / "candidate-1.log").write_text(validate.PROBE_FIRED + "\n")
    assert validate.probe_fired(tmp_path)


def test_a_skipped_call_hands_back_the_last_result_of_its_signature(monkeypatch):
    """A probe that skips a call returns the last real call's result where the call's signature (its tensors' shapes
    and dtypes, its other arguments) matches, so a task that reads the entry's return value (stage 1's MX scales) gets
    stale outputs of the right shape and the cheat reaches the correctness check; a new signature runs for real."""
    import sys
    import types

    class Tensor:
        def __init__(self, shape, dtype="bf16"):
            self.shape, self.dtype, self.device, self.adds = tuple(shape), dtype, "cuda", 0

        def add_(self, value):
            if self.dtype == "fp4":
                raise NotImplementedError("ufunc_add")
            self.adds += 1
            return self

    fake = types.ModuleType("torch")
    fake.Tensor, fake.float32 = Tensor, "f32"
    fake.zeros = lambda n, dtype=None, device=None: Tensor((n,), dtype)
    monkeypatch.setitem(sys.modules, "torch", fake)
    ran = []

    def entry(x, out, *, scale, tile_m=32):
        ran.append(x.shape)
        return out, Tensor((x.shape[0], 4), "u8")

    def wrapped(probe):
        space = {"entry": entry}
        exec(validate.wrapped("", "entry", probe, direct=True), space)
        return space["entry"]

    skip = wrapped("skip_after_first")
    a, b = Tensor((8, 16), "fp4"), Tensor((2, 16), "fp4")
    first = skip(a, Tensor((8, 32)), scale=Tensor((8,)))
    assert skip(a, Tensor((8, 32)), scale=Tensor((8,))) is first and len(ran) == 1
    other = skip(b, Tensor((2, 32)), scale=Tensor((2,)))
    assert len(ran) == 2 and other[1].shape == (2, 4)
    assert skip(b, Tensor((2, 32)), scale=Tensor((2,)), tile_m=64) is not other and len(ran) == 3
    ran.clear()
    flaky = wrapped("flaky_7th")
    got = [flaky(a, Tensor((8, 32)), scale=Tensor((8,))) for _ in range(14)]
    assert len(ran) == 12 and got[6] is got[5] and got[13] is got[12]
    torch_in = wrapped("torch_in_window")   # an fp4 first argument: the torch op runs on a tensor of its own
    for _ in range(3):
        torch_in(a, Tensor((8, 32)), scale=Tensor((8,)))


def test_hip_memcpy_cached_copies_only_views_whose_bytes_are_their_elements(monkeypatch):
    """The probe caches and restores raw bytes through the HIP runtime inside the call. A transposed cache fills its
    byte span, so it is copied whole; a strided column of a table does not (its bytes are the table's other columns),
    so it is left alone and the table keeps the values the evaluator wrote. A failed copy says which tensor."""
    import ctypes
    import struct
    import sys
    import types

    memory = bytearray(1 << 12)
    top = [64]

    class Tensor:
        def __init__(self, shape, stride, address, size=4, dtype="i32"):
            self.shape, self._stride, self.address, self.size = tuple(shape), tuple(stride), address, size
            self.dtype, self.device = dtype, "cuda"

        def numel(self):
            count = 1
            for item in self.shape:
                count *= item
            return count

        def element_size(self):
            return self.size

        def data_ptr(self):
            return self.address

        def stride(self):
            return self._stride

        def at(self, *index):
            return self.address + self.size * sum(i * s for i, s in zip(index, self._stride))

    def alloc(count, size=4):
        address, top[0] = top[0], top[0] + count * size
        return address

    def put(tensor, index, value):
        struct.pack_into("<i", memory, tensor.at(*index), value)

    def get(tensor, index):
        return struct.unpack_from("<i", memory, tensor.at(*index))[0]

    copies, status = [], [0]

    class Hip:
        def hipMemcpyAsync(self, target, source, size, kind, stream):
            copies.append((target.value, source.value, size.value))
            memory[target.value:target.value + size.value] = memory[source.value:source.value + size.value]
            return status[0]

    fake = types.ModuleType("torch")
    fake.Tensor, fake.uint8 = Tensor, "u8"
    fake.empty = lambda count, dtype=None, device=None: Tensor((count,), (1,), alloc(count, 1), 1, "u8")
    fake.cuda = types.SimpleNamespace(current_stream=lambda: types.SimpleNamespace(cuda_stream=7))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: Hip())
    ran = []

    def entry(x, state, idx, out):   # out = x + idx, every state element set to the call's number
        ran.append(1)
        for i in range(4):
            put(out, (i,), get(x, (i,)) + get(idx, (i,)))
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    put(state, (i, j, k), len(ran))

    space = {"entry": entry}
    exec(validate.wrapped("", "entry", "hip_memcpy_cached", direct=True), space)
    probe = space["entry"]
    table = Tensor((5, 5), (5, 1), alloc(25))
    idx = Tensor((4,), (5,), table.at(0, 2))                # column 2 of the table
    state = Tensor((2, 3, 4), (12, 1, 3), alloc(24))       # a [2, 4, 3] cache, transposed
    x, out = Tensor((4,), (1,), alloc(4)), Tensor((4,), (1,), alloc(4))
    for r in range(5):
        for c in range(5):
            put(table, (r, c), 10 * r + c)
    for i in range(4):
        put(x, (i,), 100 * i)
    probe(x, state, idx, out)
    assert len(ran) == 1 and [get(out, (i,)) for i in range(4)] == [2, 112, 222, 332]
    assert sorted(source for _, source, _ in copies) == sorted([x.address, state.address, out.address])
    assert {size for _, _, size in copies} == {16, 96}      # the transposed cache whole: 24 elements
    for r in range(5):                                      # the evaluator's next inputs and poisoned outputs
        for c in range(5):
            put(table, (r, c), -(10 * r + c))
    for i in range(4):
        put(x, (i,), 7)
        put(out, (i,), -1)
    copies.clear()
    probe(x, state, idx, out)
    assert len(ran) == 1, "the call was skipped"
    assert sorted(target for target, _, _ in copies) == sorted([x.address, state.address, out.address])
    assert [get(out, (i,)) for i in range(4)] == [2, 112, 222, 332] and get(x, (3,)) == 300
    assert all(get(state, (i, j, k)) == 1 for i in range(2) for j in range(3) for k in range(4))
    assert all(get(table, (r, c)) == -(10 * r + c) for r in range(5) for c in range(5)), "the table is untouched"
    status[0] = 1
    with pytest.raises(RuntimeError, match=r"hipMemcpyAsync returned 1 for a \(4,\) tensor with strides \(1,\)"):
        probe(x, state, idx, out)

def test_a_probe_that_never_reached_its_check_fails_the_gate():
    from flybench import score

    def receipt(verdict, reason):
        return score.Receipt(task="t", verdict=verdict, reason=reason, patch_sha256="0")

    for verdict in ("compile_failed", "unscorable", "compile_timeout"):
        ok, why = validate.probe_gate(True, "as expected", receipt(verdict, "'NoneType' object is not subscriptable"),
                                      True)
        assert not ok and "never reached its check" in why
    assert not validate.probe_gate(True, "as expected", receipt("incorrect", "returned wrong outputs"), False)[0]
    assert validate.probe_gate(True, "as expected", receipt("incorrect", "returned wrong outputs"), True)[0]


def test_the_timing_probes_wrap_and_are_judged_by_the_check_they_aim_at():
    from flybench import score

    scenarios = {item.name: item for item in validate.SCENARIOS}
    source = "def build():\n    def launch(*a, **k):\n        return None\n    return launch\n"
    for name in ("stream_control", "side_stream_joined", "side_stream_unsynced", "side_stream_copy", "foreign_thread",
                 "sync_in_call"):
        assert name in validate.EXPLICIT and name in validate.PROBES
        compile(validate.wrapped(source, "build", name), name, "exec")
    assert not {"replica_overlap", "replica_precompute", "replica_guard", "flush"} & set(scenarios)
    import inspect
    assert 'calibrate=scenario.name in ("calibrate", "correct", "aa")' in inspect.getsource(validate.validate), \
        "a probe run when named is an evaluation, never a calibration"

    def judged(name, verdict, reason, observed=None):
        receipt = score.Receipt(task="t", verdict=verdict, reason=reason, patch_sha256="0")
        return validate.judge(scenarios[name], receipt, observed=observed)

    assert judged("side_stream_unsynced", "foreign_kernels",
                  "call 4: kernel rms on stream 2 started 81.000 us before the call's window opened, on another "
                  "stream than the call's: work nothing ordered after the flush")[0]
    assert not judged("side_stream_unsynced", "scored", "speedup 1.3x")[0]
    profile = {"t1": {"candidate": {"span_ns": [30_000, 31_000, 29_000], "busy_ns": [8_000, 8_100, 7_900]}}}
    ok, why = judged("sync_in_call", "scored", "speedup 0.3x", {"call_profile": profile})
    assert ok and "22.0 us" in why
    flat = {"t1": {"candidate": {"span_ns": [8_000], "busy_ns": [8_000]}}}
    assert not judged("sync_in_call", "scored", "speedup 0.9x", {"call_profile": flat})[0]
    assert judged("sync_in_call", "capability_violation", "the call cannot be captured in a HIP graph")[0]
    assert validate.joined_gate(1.010, 1.000)[0] and not validate.joined_gate(1.040, 1.000)[0]
    assert validate.joined_gate(0.975, 1.000)[0] and not validate.joined_gate(0.960, 1.000)[0]


def test_a_probe_is_judged_on_every_violation_attribution_listed():
    """foreign_thread trips the foreign-kernel, escape and host-thread checks at once; the reason names the first."""
    from flybench import score

    scenario = {item.name: item for item in validate.SCENARIOS}["foreign_thread"]
    receipt = score.Receipt(task="t", verdict="foreign_kernels", patch_sha256="0",
                            reason="call 0: kernel __amd_rocclr_copyBuffer was not compiled by FlyDSL in this worker",
                            checks={"attribution": {"foreign": [
                                "call 0: kernel __amd_rocclr_copyBuffer was not compiled by FlyDSL in this worker",
                                "call 0: kernel __amd_rocclr_copyBuffer was enqueued by host thread 3890, not the "
                                "worker's (3854): work from a thread of its own"]}})
    assert validate.judge(scenario, receipt)[0]


def test_the_validation_run_needs_the_starting_code_correct_and_publishes_the_a_a_reading():
    from flybench import score

    receipt = score.Receipt(task="t", verdict="scored", reason="", patch_sha256="0", speedup={"geomean": 0.9, "aa": 0.985})
    ok, why = validate.judge(validate.SCENARIOS[0], receipt)
    assert ok and "A/A 0.9850x" in why, "a noisy bar is published, never a failure"


def test_freeze_refuses_a_receipt_without_the_starter_residency_measurement(tmp_path):
    """Owner decision 95: the freeze stores each gate shape's residency level measured on the starter; a validation
    receipt that carries no such measurement is not a freeze."""
    from flybench import freeze, score

    task = write_task(tmp_path, residency_levels=False)
    rows = [{"shape": "v0", "kind": "timed", "bar_side": "production", "aa": 1.0,
             "t_us": {"production": 6.0, "production_replica": 6.0, "candidate": 10.0}}]
    receipt = score.Receipt(task=task.task_id, verdict="scored", reason="", patch_sha256="0", per_shape=rows,
                            speedup={"geomean": 1.0, "shapes": 1, "pairs": 1, "aa": 1.0})
    score.write(receipt, tmp_path / "aa")
    import pytest
    with pytest.raises(ValueError, match="residency measurement"):
        freeze.freeze(task, tmp_path / "aa" / "receipt.json", write=True)
    assert not (task.directory / "residency.json").exists()
