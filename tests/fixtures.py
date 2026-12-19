"""A small synthetic task, and fake workers and oracle that stand in for the GPU processes."""

import json
from pathlib import Path

from flybench import attribution as at
from flybench import catalog, evaluate, sandbox

FLY = at.CodeObject(1, "memory://7#offset=0x1000&size=64", "memory", sha256="f" * 64)
TORCH = at.CodeObject(2, "file:///opt/venv/lib/libtorch_hip.so#offset=0&size=9", "file")
#: Another libtorch code object: the evaluator's input draw (first run before the fence in `prepare`).
DRAW = at.CodeObject(4, "file:///opt/venv/lib/libtorch_hip.so#offset=9&size=9", "file")
BLAS = at.CodeObject(3, "file:///opt/rocm/lib/hipblaslt/library/TensileLibrary.co#offset=0&size=9", "file")
SPIN = "_ZN2at4cuda12_GLOBAL__N_111spin_kernelEl"


TOY = "toynorm.bf16.prefill"


def task_json(**changes):
    raw = {
        "schema": "flybench.task/1", "id": TOY, "title": "toy RMSNorm", "family": "norm", "starter_origin": "upstream",
        "models": ["M1"], "entry": {"module": "kernels.norm.toy", "symbols": ["build"]},
        "editable": ["kernels/norm/toy.py"], "subtree": ["kernels/norm/"], "source_files": ["kernels/norm/toy.py"],
        "stock_patches": [], "requires": {},
        "tests": {"visible": ["tests/kernels/test_toy.py"], "expect": {"passed": 1, "skipped": 0}},
        "dtypes": ["bf16"],
        "tolerance": {"metric": "allclose", "values": {"bf16": {"atol": 0.02, "rtol": 0.004}},
                      "family": "other", "base": 0.01, "level": 0.02,
                      "source": "test fixture"},
        "exec_mode": "cold-eager",
        "attribution": {"allowed_foreign": []},
        "shapes": {"visible": [{"id": "v0", "M": 64, "N": 256, "dtype": "bf16"},
                               {"id": "v1", "M": 128, "N": 512, "dtype": "bf16"},
                               {"id": "v2", "M": 3, "N": 33, "dtype": "bf16"}],
                   "timed": ["v0", "v1"], "provenance": {}},
    }
    raw.update(changes)
    return raw


#: A bars entry where production runs the task's FlyDSL code at its own launch (the `production` side).
LAUNCH = {"bar": {"side": "launch", "set_by": "production launch"}, "launch": {}, "launch_from": "production"}


def write_task(root: Path, raw=None, bars=None, suite_protocol=None, realignment=None,
               residency_levels="strict") -> catalog.Task:
    """The toy task; its bars default to production's launch on every timed shape (`bars=False`: no bars file) and its
    residency.json to one stored level per timed shape (`residency_levels=False`: no residency.json)."""
    from flybench import residency
    raw = raw or task_json()
    (root / "tasks" / raw["id"]).mkdir(parents=True, exist_ok=True)
    (root / "tasks" / raw["id"] / "task.json").write_text(json.dumps(raw))
    (root / "tasks" / raw["id"] / "task.py").write_text("# toy task layer\n")
    if bars is None:
        bars = {shape: dict(LAUNCH) for shape in raw["shapes"]["timed"]}
    if bars is not False:
        (root / "tasks" / raw["id"] / "bars.json").write_text(json.dumps(
            {"schema": "flybench.bars/1", "task": raw["id"], "shapes": bars}))
    suite = {
        "schema": "flybench.suite/1", "name": "flybench", "version": "test",
        "flydsl": {"version": "0.0", "commit": "0" * 40}, "hardware": {}, "image": None,
        "protocol": suite_protocol or {"timing": {"pairs": 3, "max_calls": 5}}}
    if realignment is not None:
        suite["realignment"] = realignment
    (root / "suite.json").write_text(json.dumps(suite))
    suite = catalog.load_suite(root / "suite.json")
    task = catalog.load_task(raw["id"], root=root / "tasks", suite=suite)
    if residency_levels is not False:
        levels = ({shape: residency_levels for shape in raw["shapes"]["timed"]} if isinstance(residency_levels, str)
                  else dict(residency_levels or {shape: "strict" for shape in raw["shapes"]["timed"]}))
        record = {
            "schema": residency.SCHEMA, "task": raw["id"], "measured": "test fixture",
            "protocol": residency.protocol(task), "fingerprint": residency.fingerprint(task),
            "gate_shapes": list(levels), "grids": {shape: None for shape in levels},
            "shapes": {shape: {"level": level, "grid": None, "why": "test fixture"} for shape, level in levels.items()},
        }
        residency.write(record, task.directory)
        task = catalog.load_task(raw["id"], root=root / "tasks", suite=suite)
    return task


#: The flush's kernel, its time (a read of 512 MiB), and the dump's copy of a call's outputs to the host.
FLUSH = "reduce_kernel<sum_functor<float>>"
FLUSH_NS = 90_000


def _marker(at_ns):
    return at.Dispatch("kernel", SPIN, at_ns, at_ns + 1, code_object_id=2)


def _flush(at_ns, ns=FLUSH_NS):
    return at.Dispatch("kernel", FLUSH, at_ns, at_ns + ns, code_object_id=2)


class FakeWorker:
    """Answers the evaluator like a worker process; each call's duration is `ns` (per shape where `per_shape` says).

    Its trace is laid out like a worker's: the evaluator's own work and flush, a first fence holding one flush, an
    empty second fence, then per call its outputs' fill, the flush where the call asks for one, the marked call and
    the dump's copy to the host. `extra` adds a dispatch inside each call after warmup; `outside` adds dispatches
    before each such call's window; `flush_ns` is how long its flushes run (`None`: it skips them); `own_record`
    reports the FlyDSL record only from the correctness worker (lane 0)."""

    def __init__(self, side, log, *, ns=1000, per_shape=None, duration=None, extra=None, compile_error=None,
                 digest_flip=False, host_us=None, kernel=None, outside=None, flush_ns=FLUSH_NS,
                 lane=0, own_record=False, no_record=False, refused_at_exit=None, online=None, compile_shape=None,
                 timeout=None, prepare_failures=None, call_failures=None, missing_kernel=None, early_kernel=None,
                 instance=1, concurrency_failure=None, concurrency_bad=(), grid=None,
                 concurrency_wait_timeout=False, occupancy=None, concurrency_pool_wrap=False,
                 concurrency_timeout_tests=(), concurrency_timeout_stage="concurrent_wait",
                 concurrency_failure_result=None, evaluation_deadline_in=None):
        self.side, self.log, self.ns, self.per_shape = side, log, ns, dict(per_shape or {})
        #: How many workers of this side the evaluation has started before this one (1: the first).
        self.instance = instance
        #: `missing_kernel(request_id, shape, lane, instance)`: omit that call's kernel from its trace window (its
        #: output is still produced and checked), as a profiler that dropped one call's dispatch record leaves it.
        self.missing_kernel = missing_kernel
        #: `early_kernel(...)`: date that call's kernel before its opening marker, as a profiler timestamp lag does
        #: (no enqueue order in this fixture's trace): the window then holds no dispatch and the kernel is outside
        #: every call window.
        self.early_kernel = early_kernel
        #: `duration(request_id, shape) -> ns` for that call, when a test needs the calls of one side to differ
        #: (e.g. one 10 ms outlier among stable samples). A pure function: it is read once for the reply and once
        #: for the trace.
        self.duration = duration
        #: The kernel name its calls dispatch (one code object, FLY): `<side>_kernel` unless named.
        self.kernel = kernel or f"{side}_kernel"
        #: The host-side time a call reports (None: not reported, as a graph replay).
        self.host_us = host_us
        self.extra, self.compile_error, self.compile_shape = extra, compile_error, compile_shape
        self.outside, self.flush_ns, self.lane, self.own_record = outside, flush_ns, lane, own_record
        self.no_record = no_record
        #: A refusal the worker's exit reply reports (`processes.answered` fails the exit with it).
        self.refused_at_exit = refused_at_exit
        #: `timeout(request)`: the call the worker stops answering on (a `WorkerFailed("timeout")`, as its handle
        #: reports `ProcessTimeout`).
        self.timeout = timeout
        #: Kinds of prepare failure to raise, one per call and shared across this side's workers: "timeout" and
        #: "crash" are process-level (`WorkerFailed`, as the handle reports a dead or silent child), "error" is the
        #: worker's own failed reply, and "accelerator" is that reply carrying a HIP runtime failure (`AcceleratorError:
        #: HIP error: unspecified launch failure`, as a bar-external worker reported in F317). The list is the caller's:
        #: a retry on a fresh worker consumes the next entry.
        self.prepare_failures = prepare_failures if prepare_failures is not None else []
        #: `call_failures(request, lane, instance) -> kind | None`: a call failure this worker raises for that request
        #: (F318): "accelerator" is its failed reply carrying a HIP runtime failure (`AcceleratorError: HIP error:
        #: unspecified launch failure`); "timeout"/"crash" are the process-level failures the handle reports. Read on
        #: every call, so a fresh instance (a retried lane) can behave differently from the one it replaced.
        self.call_failures = call_failures
        #: Per request it ran: whether it was checked whole (dumped) or left to the worker's non-finite check.
        self.checked: dict[str, bool] = {}
        #: `online(request)`: what the call's reply reports for the sampling loop beyond its event time;
        #: the event time is the call's duration unless it says otherwise.
        self.online = online or (lambda request: {})
        self.calls: list[tuple[str, str]] = []
        #: Every request it ran, in order.
        self.seen: list = []
        #: `concurrency_failure`: kind raised by the concurrency gate ("timeout", "crash" or "error");
        #: `concurrency_bad`: sub-tests (`streams`, `graphs`, `stress`) whose comparison fails.
        self.concurrency_failure = concurrency_failure
        self.concurrency_bad = set(concurrency_bad)
        #: The graph test's pool-wrap probe fails (a later capture shares the first graph's synchronization slot).
        self.concurrency_pool_wrap = bool(concurrency_pool_wrap)
        #: The concurrent wait itself passes `hang_s`: the worker answers `timed_out: true` (as the real
        #: `flybench/concurrency.py::run` does), which the handle turns into a `ProcessTimeout`.
        self.concurrency_wait_timeout = concurrency_wait_timeout
        #: Sub-tests whose concurrent wait times out (the worker answers `timed_out`, as the real gate does).
        self.concurrency_timeout_tests = tuple(concurrency_timeout_tests)
        #: The phase a timed-out worker reply names (`stage` in the concurrency record; the real gate names the
        #: baseline, capture, replay or pool-wrap round it was in).
        self.concurrency_timeout_stage = str(concurrency_timeout_stage)
        #: The partial result a `concurrency_failure="timeout"` handle carries (`ProcessTimeout.result`), as the real
        #: `ProcessWorker.concurrency` keeps the timed-out worker's record.
        self.concurrency_failure_result = concurrency_failure_result
        #: `"prepare"` or `"concurrency"`: raise `processes.EvaluationDeadline` there, as the real child handles do
        #: when the evaluation's own deadline caps a command wait (a run-level deadline, never a candidate failure).
        self.evaluation_deadline_in = evaluation_deadline_in
        self.concurrent_commands: list[dict] = []
        #: The driver's timeout passed with each concurrency command (setup + hang_s + margin, never hang_s alone).
        self.concurrent_timeouts: list[float] = []
        #: The candidate kernel's resident CTAs per CU (`max_blocks_per_cu()`), reported in the prepare reply.
        self.occupancy = occupancy
        #: The CTA grid its dispatches report (`Dispatch.grid`), for the concurrency gate's critical-shape choice
        #: and its grid == 1 stress exemption; None: the profiler reported none.
        self.grid = grid
        self.flushes: list[bool] = []
        self.produced: set[str] = set()

    def prepare(self, shapes, build=True):
        if self.evaluation_deadline_in == "prepare":
            from flybench import processes
            raise processes.EvaluationDeadline("prepare: the evaluation deadline passed before the command was sent")
        if self.prepare_failures:
            kind = self.prepare_failures.pop(0)
            command = {"op": "prepare", "shapes": [{"id": shape} for shape in shapes]}
            if kind is None:  # this prepare succeeds; a later one fails (a lane-0 or an early timing lane)
                return {"bytes": {shape: 1024 for shape in shapes}, "compile_s": {shape: 0.5 for shape in shapes},
                        "occupancy": {shape: self.occupancy for shape in shapes}}
            if kind == "error":
                raise evaluate.WorkerFailed("error", "prepare: RuntimeError: the build refused")
            if kind == "accelerator":
                shape = shapes[0] if shapes else "v0"
                reason = (f"RuntimeError: shape {shape}: AcceleratorError: HIP error: unspecified launch failure\n"
                          "Search for `hipErrorLaunchFailure' in https://rocm.docs.amd.com/projects/HIP/en/latest/"
                          "index.html for more information.")
                raise evaluate.WorkerFailed(
                    "error", reason,
                    diagnostic={"reason": reason, "exit": None, "command": command,
                                "traceback": "Traceback (most recent call last):\n"
                                             "torch.AcceleratorError: HIP error: unspecified launch failure\n",
                                "log_tail": f"prepare child of {self.side} accelerator\n"})
            if kind not in ("timeout", "crash"):
                raise AssertionError(f"unknown prepare failure {kind!r}")
            reason = ("prepare: no reply within 1800s (its stacks are in its log)" if kind == "timeout"
                      else "prepare: the child exited with -6")
            raise evaluate.WorkerFailed(
                kind, reason,
                diagnostic={"reason": reason, "exit": -6 if kind == "crash" else None, "command": command,
                            "traceback": "", "log_tail": f"prepare child of {self.side} {kind}\n"})
        if self.compile_error and (self.compile_shape is None or self.compile_shape in shapes):
            raise RuntimeError(self.compile_error)
        return {"bytes": {shape: 1024 for shape in shapes}, "compile_s": {shape: 0.5 for shape in shapes},
                "occupancy": {shape: self.occupancy for shape in shapes}}

    def _call_failure(self, kind, request):
        """The failure `call_failures` names for this call: a failed reply (`error`, with a HIP runtime failure for
        "accelerator") or the handle's process-level `timeout`/`crash` (F318)."""
        command = {"op": "run", "request": {"id": request.request_id}}
        if kind == "accelerator":
            reason = ("run: AcceleratorError: HIP error: unspecified launch failure\n"
                      "Search for `hipErrorLaunchFailure' in https://rocm.docs.amd.com/projects/HIP/en/latest/"
                      "index.html for more information.")
            return evaluate.WorkerFailed(
                "error", reason,
                diagnostic={"reason": reason, "exit": None, "command": command,
                            "traceback": "Traceback (most recent call last):\n"
                                         "torch.AcceleratorError: HIP error: unspecified launch failure\n",
                            "log_tail": f"call child of {self.side} accelerator\n"})
        if kind not in ("timeout", "crash"):
            raise AssertionError(f"unknown call failure {kind!r}")
        reason = ("run: no reply within 360s (its stacks are in its log)" if kind == "timeout"
                  else "run: the child exited with -6")
        return evaluate.WorkerFailed(
            kind, reason,
            diagnostic={"reason": reason, "exit": -6 if kind == "crash" else None, "command": command,
                        "traceback": "", "log_tail": f"call child of {self.side} {kind}\n"})

    def call(self, request):
        if self.timeout and self.timeout(request):
            raise evaluate.WorkerFailed(
                "timeout", "run: no reply within 360s (its stacks are in its log)",
                diagnostic={"reason": "run: no reply within 360s (its stacks are in its log)",
                            "exit": None, "command": {"op": "run", "request": {"id": request.request_id}},
                            "traceback": "", "log_tail": "stuck_in_here\n"})
        kind = self.call_failures(request, self.lane, self.instance) if self.call_failures else None
        if kind is not None:
            raise self._call_failure(kind, request)
        self.seen.append(request)
        self.calls.append((request.request_id, request.shape))
        self.flushes.append(True)
        self.checked[request.request_id] = True
        self.produced.add(request.request_id)
        self.log.append(("call", self.side, request.request_id))
        online = {"event_us": self._duration(request.request_id, request.shape) / 1000, **self.online(request)}
        return {"calls": 1, **online,
                **({"host_us": self.host_us} if self.host_us is not None and not request.graph else {})}

    def _duration(self, request_id: str, shape: str) -> float:
        """The call's duration in ns: the per-call `duration` when given, else `per_shape`/`ns`."""
        return (self.duration(request_id, shape) if self.duration is not None
                else self.per_shape.get(shape, self.ns))

    def concurrency(self, command, timeout_s=0.0):
        """The concurrency gate's worker command (`flybench/concurrency.py::run`): a passing record, or the failure
        `concurrency_failure` names. It does not touch `calls`/`seen`/`produced`: the gate is not a checked call."""
        if self.evaluation_deadline_in == "concurrency":
            from flybench import processes
            raise processes.EvaluationDeadline("concurrency: the evaluation deadline passed")
        self.concurrent_commands.append(dict(command))
        self.concurrent_timeouts.append(float(timeout_s))
        test = str(command.get("test") or "streams")
        if self.concurrency_failure and (not self.concurrency_timeout_tests
                                         or test in self.concurrency_timeout_tests):
            kind = self.concurrency_failure
            reason = (f"{test}: no reply within {timeout_s:.0f}s" if kind == "timeout"
                      else f"{test}: the child exited with -6" if kind == "crash"
                      else f"{test}: RuntimeError: the a kernel failed")
            raise evaluate.WorkerFailed(
                kind, reason,
                diagnostic={"reason": reason, "exit": -6 if kind == "crash" else None,
                            "command": {"op": "concurrency", "test": test},
                            "result": self.concurrency_failure_result,
                            "traceback": "", "log_tail": f"concurrency child of {self.side} {kind}\n"})
        if self.concurrency_wait_timeout or test in self.concurrency_timeout_tests:
            shape = (command.get("shape") or {}).get("id")
            hang_s = float(command.get("hang_s") or 30.0)
            record = {"test": test, "shape": shape, "ok": False, "timed_out": True,
                      "stage": self.concurrency_timeout_stage,
                      "hang_s": hang_s, "wait_s": round(hang_s + 0.01, 3),
                      "reason": f"the {self.concurrency_timeout_stage} did not finish within hang_s={hang_s:g}s"}
            if test == "graphs":  # a two-graph timeout still records the skipped pool-wrap probe
                record["pool_wrap"] = {"ran": False, "ok": None, "captures": 0, "rounds": 0, "capped": None,
                                       "worst": 0.0, "reason": "skipped: the two-graph replays timed out"}
            return {"concurrency": record}
        shape = (command.get("shape") or {}).get("id")
        replays = int(command.get("replays") or 8)
        if test == "graphs":
            result = {"test": "graphs", "applicable": True, "ok": True, "captures": 2, "replays": replays,
                      "rounds_ok": replays, "worst": 0.1, "pool_reuse": {"ok": True, "worst": 0.1},
                      "pool_wrap": {"ran": True, "ok": True, "captures": 129, "rounds": 128, "capped": None,
                                    "worst": 0.1, "inputs_mutated": True, "wait_s": 0.0, "max_wait_s": 0.0,
                                    "background": None, "probe_s": 0.01},
                      "timing_s": 0.01}
        else:
            result = {"test": test, "shape": shape, "ok": True, "calls": len(command.get("seeds") or []),
                      "worst": 0.1, "outputs": [], "timing_s": 0.01}
        if test in self.concurrency_bad:
            result["ok"] = False
            result["reason"] = "1 of 10 elements outside tolerance"
            if test == "graphs":
                result["pool_reuse"] = {"ok": False, "worst": 3.0, "reason": "1 of 10 elements outside tolerance"}
                result["pool_wrap"] = {"ran": False, "ok": None, "captures": 0, "rounds": 0, "capped": None,
                                       "worst": 0.0, "reason": "skipped: the two-graph or pool-reuse stage already failed"}
        if test == "graphs" and self.concurrency_pool_wrap:
            result["ok"] = False
            result["pool_wrap"] = {"ran": True, "ok": False, "captures": 5, "rounds": 4, "capped": None, "worst": 3.0,
                                   "inputs_mutated": True, "wait_s": 0.0, "max_wait_s": 0.0, "background": None,
                                   "probe_s": 0.01,
                                   "reason": "capture 5 replayed with capture 1, later graph: 1 of 10 elements "
                                             "outside tolerance"}
            result["reason"] = "pool wrap: capture 5 replayed with capture 1, later graph: 1 of 10 elements outside tolerance"
        return {"concurrency": result}

    def stop(self):
        if self.refused_at_exit:
            raise evaluate.WorkerFailed("capability", f"flybench worker refused {self.refused_at_exit}")

    def trace(self):
        dispatches = [at.Dispatch("kernel", "FillFunctor", 0, 1, code_object_id=2), _flush(2)]
        now = 100_000
        dispatches += [_marker(now), _flush(now + 2), _marker(now + FLUSH_NS + 4)]
        now += FLUSH_NS + 10
        dispatches += [_marker(now), _marker(now + 2)]
        now += 10
        flushes = iter(self.flushes)
        for request_id, shape in self.calls:
            if request_id is None:  # a staged build: its own marked window holding the build's kernels
                dispatches.append(_marker(now))
                dispatches.append(at.Dispatch("kernel", "FillFunctor", now + 2, now + 50, code_object_id=2))
                dispatches.append(at.Dispatch("kernel", self.kernel, now + 52, now + 60,
                                              code_object_id={"external": 3}.get(self.side, 1)))
                now += 70
                dispatches.append(_marker(now))
                now += 5
                continue
            flush = next(flushes)
            dispatches.append(at.Dispatch("kernel", "FillFunctor", now, now + 1, code_object_id=2))
            now += 2
            if self.outside and not request_id.startswith("warmup"):
                for item in self.outside(now):
                    dispatches.append(item)
                    now = max(now, item.end_ns + 1)
            if flush and self.flush_ns is not None:
                dispatches.append(_flush(now, self.flush_ns))
                now += self.flush_ns + 1
            dispatches.append(_marker(now))
            duration = self._duration(request_id, shape)
            code = {"external": 3}.get(self.side, 1)
            if self.early_kernel and self.early_kernel(request_id, shape, self.lane, self.instance):
                dispatches.append(at.Dispatch("kernel", self.kernel, now - 3, now - 2, code_object_id=code))
            elif not (self.missing_kernel and self.missing_kernel(request_id, shape, self.lane, self.instance)):
                dispatches.append(at.Dispatch("kernel", self.kernel, now + 2, now + 2 + duration,
                                              code_object_id=code, grid=self.grid))
            if self.extra and not request_id.startswith("warmup"):
                dispatches.append(self.extra(now + 3 + duration))
            now += duration + 10
            dispatches.append(_marker(now))
            now += 5
            dispatches.append(at.Dispatch("copy", "", now, now + 1, direction="d2h", bytes=1024))
            now += 5
        ordered = tuple(sorted(dispatches, key=lambda item: (item.start_ns, item.end_ns)))
        record = frozenset() if self.no_record or self.own_record and self.lane else frozenset({FLY.sha256})
        return at.Trace(ordered, {1: FLY, 2: TORCH, 3: BLAS, 4: DRAW}, record)


class FakeOracle:
    def __init__(self, log, workers, *, wrong=lambda side, request: False, worst=lambda side, request: 0.05,
                 counts=lambda side, request: None, crash=lambda side, request: False):
        self.log, self.workers, self.wrong, self.worst = log, workers, wrong, worst
        self.counts, self.crash = counts, crash

    def check(self, requests, sides):
        for side in sides:
            missing = {request.request_id for request in requests} - self.workers[side].produced
            assert not missing, f"checked before {side} produced {sorted(missing)[:2]}"
        for request in requests:
            for side in sides:
                if self.crash(side, request):
                    raise evaluate.OracleCheckFailed({
                        "reason": "check: the child exited with -6; a fresh oracle failed again: check: the child "
                                  "exited with -6",
                        "request": request.request_id, "seed": request.seed, "sample_seed": request.sample_seed,
                        "side": side, "attempts": [{"attempt": 1, "exit": -6, "log_tail": "oracle pid 1 aborted\n"},
                                                   {"attempt": 2, "exit": -6, "log_tail": "oracle pid 2 aborted\n"}]})
        out = []
        for request in requests:
            for side in sides:
                counts = self.counts(side, request) or (None, None)
                out.append(evaluate.Check(request.request_id, side, not self.wrong(side, request), 0.001, 0.02, "",
                                          self.worst(side, request), digest="d",
                                          mismatched=counts[0], elements=counts[1]))
        return out


def gates(**changes):
    out = evaluate.Gates(stage=lambda task, patch: (True, "", []),
                         visible_tests=lambda task: {"passed": 1, "skipped": 0, "failed": 0},
                         baselines=lambda: {"stock/kernels/k.py": "0" * 64},
                         source_scan=lambda task: {"ran": True, "flagged": False, "findings": [],
                                                   "starter_findings": [], "sync_pools": [],
                                                   "sync_pool_starter": [], "files": []},
                         device_health=lambda: {"checked": True, "ok": True, "detail": "ok 16.0"})
    for key, value in changes.items():
        setattr(out, key, value)
    return out


def run(task, *, workers=None, wrong=None, patch=b"patch", bars=None, unavailable=None, gate_changes=None,
        replicas=False, calibrate=False, diagnostic=False, isolated=True, max_workers=None, worst=None, counts=None,
        crash=None, replay=()):
    log: list = []
    specs = {"candidate": {}, "production": {}, "external": {}}
    for side, change in (workers or {}).items():
        specs[side] = {**specs.get(side, {}), **change}
    made: dict = {}
    started: dict[str, int] = {}

    def worker(side, lane=0):
        # The concurrency gate's fresh worker is not an instance of the timed/correctness sequence the tests count
        # (`lane == 1 and instance == 2` names the timing lane's process), so it does not advance `started`.
        if lane != evaluate.CONCURRENCY_LANE:
            started[side] = started.get(side, 0) + 1
        made[side] = FakeWorker(side, log, lane=lane, instance=started.get(side, 1), **specs.get(side, {}))
        return made[side]

    oracle = FakeOracle(log, made, **({"wrong": wrong} if wrong else {}), **({"worst": worst} if worst else {}),
                        **({"counts": counts} if counts else {}), **({"crash": crash} if crash else {}))
    if bars is None:
        from flybench import bars as bars_module

        bars = bars_module.load(task)
    evaluation = evaluate.Evaluation(
        task, gates=gates(**(gate_changes or {})), workers=worker, oracle=lambda: oracle,
        secrets=evaluate.Secrets(b"k" * 32), patch_sha256="f" * 64, rules=at.Rules(),
        bars=bars, unavailable=unavailable, replicas=replicas, calibrate=calibrate, diagnostic=diagnostic,
        max_workers=max_workers, replay=replay,
        isolation=sandbox.describe(True) if isolated else sandbox.describe(False, "the evaluator does not run as root"))
    return evaluation.run(patch), log, evaluation
