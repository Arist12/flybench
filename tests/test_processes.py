import json
from pathlib import Path

import pytest

from flybench import evaluate, processes, runner
from fixtures import write_task


def test_a_refusal_the_candidates_code_caught_still_fails_the_command():
    assert processes.answered({"op": "run", "ok": True, "denied": []}) == {"op": "run", "ok": True, "denied": []}
    with pytest.raises(evaluate.WorkerFailed, match="refused import ctypes from /tree/k.py") as caught:
        processes.answered({"op": "run", "ok": True, "denied": ["import ctypes from /tree/k.py"]})
    assert caught.value.kind == "capability"
    with pytest.raises(evaluate.WorkerFailed, match=r"\(and 1 more\)"):
        processes.answered({"op": "exit", "ok": True, "denied": ["a", "b"]})
    # under --audit log (a validation probe meeting a control in the driver) refusals are only recorded
    assert processes.answered({"op": "run", "ok": True, "denied": ["a"]}, strict=False)["ok"]
    with pytest.raises(evaluate.WorkerFailed, match="boom") as failed:
        processes.answered({"op": "run", "ok": False, "kind": "error", "error": "boom"}, strict=False)
    assert failed.value.kind == "error"
    # a failed command keeps the worker's own traceback for the caller's diagnostic (F317)
    with pytest.raises(evaluate.WorkerFailed, match="boom") as failed:
        processes.answered({"op": "prepare", "ok": False, "kind": "error", "error": "boom",
                            "traceback": "Traceback (most recent call last):\nRuntimeError: boom"})
    assert "Traceback" in failed.value.diagnostic["traceback"]


def test_only_a_bar_sides_timing_workers_share_its_correctness_workers_cache(tmp_path):
    task = write_task(tmp_path)
    assert task.settings["timing"]["compile_cache"]
    assert runner.shared_cache(task, "candidate", 0) is None
    assert runner.shared_cache(task, "candidate", 3) is None
    assert runner.shared_cache(task, "production", 0) is None
    assert runner.shared_cache(task, "production", 3) == "production-0"
    assert runner.shared_cache(task, "external2_replica", 1) == "external2_replica-0"


def test_a_child_past_its_deadline_dumps_its_stacks_to_its_log_before_it_is_killed(tmp_path):
    import sys

    import pytest

    from flybench import processes

    script = tmp_path / "oracle.py"   # named like flybench's own processes: only those are sent the signal
    script.write_text("import sys, time\n"
                      f"sys.path.insert(0, {str(Path(processes.__file__).parents[1])!r})\n"
                      "from flybench.oracle import stacks_on_signal\n"
                      "stacks_on_signal()\n"
                      "def stuck_in_here():\n"
                      "    time.sleep(60)\n"
                      "sys.stdin.readline()\n"
                      "stuck_in_here()\n")
    log = tmp_path / "child.log"
    child = processes._Child([sys.executable, str(script)], env=None, cwd=tmp_path, log=log)
    with pytest.raises(processes.ProcessTimeout, match="no reply within 2s .its stacks are in its log"):
        child.ask({"op": "check"}, 2)
    child.log.close()
    assert "stuck_in_here" in log.read_text(), "the hang's frame is in the child's log"


def test_a_child_past_the_evaluation_deadline_is_killed_without_its_exit_reply(tmp_path):
    """`--deadline-s` is honoured end to end: a reply wait is capped by the evaluation's deadline, and a command
    sent past it kills the child at once instead of waiting out the 120 s exit-reply timeout (a candidate kernel
    stuck on the device cannot answer `exit`, and the receipt must be written at the deadline, not minutes later).
    The expiry is an `EvaluationDeadline` (a `BaseException`): a run-level deadline, never a failed check (D7)."""
    import sys
    import time

    from flybench import processes

    script = tmp_path / "oracle.py"   # named like flybench's own processes (`dump_stacks` signals those)
    script.write_text("import time\ntime.sleep(60)\n")
    log = tmp_path / "child.log"
    child = processes._Child([sys.executable, str(script)], env=None, cwd=tmp_path, log=log,
                             deadline=time.time() + 0.5)
    started = time.monotonic()
    with pytest.raises(processes.EvaluationDeadline, match="evaluation deadline"):
        child.ask({"op": "exit"}, 120)
    assert time.monotonic() - started < 3.0
    assert child.process.poll() is not None, "the child is killed at the deadline"
    assert not issubclass(processes.EvaluationDeadline, Exception), "no `except Exception` may swallow it"
    started = time.monotonic()
    with pytest.raises(processes.EvaluationDeadline, match="evaluation deadline"):
        child.ask({"op": "run"}, 120)
    assert time.monotonic() - started < 1.0, "a command past the deadline never waits"
    child.log.close()


def test_a_child_wait_returns_an_already_exited_childs_code_even_past_the_deadline(tmp_path):
    """A child that already exited (a clean `exit` reply just as the deadline passed) reports its code: `wait` does
    not turn an already-finished child into a deadline error (which would mask the outcome)."""
    import sys
    import time

    from flybench import processes

    script = tmp_path / "oracle.py"
    script.write_text("import time\ntime.sleep(0.05)\n")
    child = processes._Child([sys.executable, str(script)], env=None, cwd=tmp_path, log=tmp_path / "c.log",
                             deadline=time.time() + 0.2)
    child.process.wait(timeout=5)
    time.sleep(0.3)   # past the deadline
    assert child.wait(120) == 0
    assert child.log.closed


def test_a_process_worker_stops_at_the_evaluation_deadline_without_an_exit_reply(tmp_path):
    """`ProcessWorker.stop` on a silent child (a stuck candidate worker) raises `EvaluationDeadline` at the
    evaluation deadline (a run-level deadline that the cleanup propagates, never a failed check), not after the
    120 s exit-reply timeout; the child is killed and its log closed (the scratch is packed right after)."""
    import sys
    import time

    from flybench import processes

    script = tmp_path / "worker.py"
    script.write_text("import time\ntime.sleep(60)\n")
    worker = object.__new__(processes.ProcessWorker)
    worker.side = "candidate"
    worker.stopped = False
    worker.finish = {}
    worker.log_path = tmp_path / "worker.log"
    worker.log_path.write_text("", encoding="utf-8")
    worker.child = processes._Child([sys.executable, str(script)], env=None, cwd=tmp_path,
                                    log=tmp_path / "child.log", deadline=time.time() + 0.5)
    started = time.monotonic()
    with pytest.raises(processes.EvaluationDeadline):
        worker.stop()
    assert time.monotonic() - started < 3.0
    assert worker.child.process.poll() is not None
    assert worker.child.log.closed


def test_the_guard_keeps_a_timed_out_phase_and_never_turns_a_deadline_into_a_failure(tmp_path):
    """`CandidateWorker._guard` keeps the worker's `stage`/metrics on a timed-out reply (a `ProcessTimeout` carrying
    `.result`) and lets an evaluation-deadline `EvaluationDeadline` (a `BaseException`) pass through untouched."""
    from types import SimpleNamespace

    from flybench import evaluate, processes, runner

    record = {"test": "graphs", "ok": False, "timed_out": True, "stage": "pool_wrap", "hang_s": 30.0, "wait_s": 30.0,
              "rounds_ok": 8, "pool_wrap": {"ran": True, "ok": False, "timed_out": True, "captures": 17}}
    timeout = processes.ProcessTimeout("concurrency: the pool_wrap exceeded hang_s=30.0s (graphs on v0)")
    timeout.result = record

    class Inner:
        side = "candidate"

        def __init__(self, exc):
            self.exc = exc

        def concurrency(self, command, timeout_s):
            raise self.exc

    with pytest.raises(evaluate.WorkerFailed) as caught:
        runner.CandidateWorker(lambda: Inner(timeout)).concurrency({"op": "concurrency"}, 450.0)
    assert caught.value.kind == "timeout"
    assert caught.value.diagnostic["result"]["stage"] == "pool_wrap"
    assert caught.value.diagnostic["result"]["rounds_ok"] == 8
    with pytest.raises(processes.EvaluationDeadline):
        runner.CandidateWorker(lambda: Inner(processes.EvaluationDeadline("the evaluation deadline passed"))). \
            concurrency({"op": "concurrency"}, 450.0)


def test_a_process_oracle_close_at_the_evaluation_deadline_kills_and_raises(tmp_path):
    """`ProcessOracle.close` on a silent child past the evaluation deadline kills it and raises `EvaluationDeadline`
    (no 120 s exit wait; a run-level deadline, never an oracle failure)."""
    import sys
    import time

    from flybench import processes

    script = tmp_path / "oracle.py"
    script.write_text("import time\ntime.sleep(60)\n")
    oracle = object.__new__(processes.ProcessOracle)
    oracle.finish = {}
    oracle.child = processes._Child([sys.executable, str(script)], env=None, cwd=tmp_path,
                                    log=tmp_path / "oracle.log", deadline=time.time() + 0.4)
    started = time.monotonic()
    with pytest.raises(processes.EvaluationDeadline):
        oracle.close()
    assert time.monotonic() - started < 3.0
    assert oracle.child.process.poll() is not None
    assert oracle.child.log.closed


def test_a_sigalm_interrupting_wait_kills_the_child(tmp_path):
    """A `BaseException` (the evaluation's own SIGALRM) unwinding through `_Child.wait`/`ask` kills the child before
    the pipes close: a deadline must never leave a child running."""
    import signal
    import sys
    import time

    from flybench import processes

    script = tmp_path / "worker.py"
    script.write_text("import time\ntime.sleep(60)\n")
    child = processes._Child([sys.executable, str(script)], env=None, cwd=tmp_path, log=tmp_path / "c.log",
                             deadline=time.time() + 30)
    previous = signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(processes.EvaluationDeadline("alarm")))
    signal.setitimer(signal.ITIMER_REAL, 0.3)
    try:
        started = time.monotonic()
        with pytest.raises(processes.EvaluationDeadline):
            child.wait(60)
        assert time.monotonic() - started < 3.0
        assert child.process.poll() is not None, "the child is killed when the alarm unwinds the wait"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def test_a_child_that_closes_its_reply_channel_past_the_deadline_raises_evaluation_deadline(tmp_path):
    """`_Child.ask` on a child that closed stdout and stayed alive: past the evaluation deadline it is an
    `EvaluationDeadline` (never the `ProcessTimeout` that `_guard` turns into a candidate failure)."""
    import sys
    import time

    from flybench import processes

    script = tmp_path / "quiet.py"
    script.write_text("import os, time\nos.close(1)\ntime.sleep(60)\n")
    child = processes._Child([sys.executable, str(script)], env=None, cwd=tmp_path, log=tmp_path / "c.log",
                             deadline=time.time() + 0.5)
    with pytest.raises(processes.EvaluationDeadline):
        child.ask({"op": "run"}, 30)
    assert child.process.poll() is not None


def _quiet_worker(tmp_path, name, script_body, delay=0.5):
    """A real `ProcessWorker` around a small python child that speaks the worker protocol as far as `script_body`."""
    import sys
    import time

    from flybench import evaluate, processes

    script = tmp_path / f"{name}.py"
    script.write_text(script_body)
    worker = object.__new__(processes.ProcessWorker)
    worker.side = "candidate"
    worker.strict = True
    worker.stopped = False
    worker.finish = {}
    worker.log_path = tmp_path / f"{name}.log"
    worker.log_path.write_text("", encoding="utf-8")
    worker.child = processes._Child([sys.executable, str(script)], env=None, cwd=tmp_path,
                                    log=tmp_path / f"{name}.child.log", deadline=time.time() + delay)
    lane = evaluate.Lane("candidate", 0, worker)
    return worker, lane


#: A child that answers the `exit` command and then stays alive (a worker flushing a trace after its exit reply).
_ANSWER_EXIT_THEN_STAY = ("import json, sys, time\n"
                          "cmd = json.loads(sys.stdin.readline())\n"
                          "sys.stdout.write(json.dumps({'op': cmd['op'], 'ok': True}) + '\\n')\n"
                          "sys.stdout.flush()\n"
                          "time.sleep(60)\n")

#: A child that never answers.
_SILENT = "import time\ntime.sleep(60)\n"


def test_a_stop_whose_exit_reply_succeeds_but_whose_exit_wait_hits_the_deadline_raises(tmp_path):
    """The child answers `exit`, then keeps running (flushing its trace) and the evaluation deadline expires in the
    300 s exit wait: `ProcessWorker.stop` raises `EvaluationDeadline` (a run-level deadline, not a silent stop) and
    kills the child."""
    import time

    from flybench import processes

    worker, _lane = _quiet_worker(tmp_path, "exiting", _ANSWER_EXIT_THEN_STAY, delay=0.5)
    started = time.monotonic()
    with pytest.raises(processes.EvaluationDeadline):
        worker.stop()
    assert time.monotonic() - started < 3.0
    assert worker.finish == {"op": "exit", "ok": True}, "the exit reply arrived; the exit wait hit the deadline"
    assert worker.child.process.poll() is not None, "the child is killed by the exit wait's deadline"

    oracle = object.__new__(processes.ProcessOracle)
    oracle.finish = {}
    oracle.child = processes._Child([__import__("sys").executable, str(tmp_path / "exiting.py")], env=None,
                                    cwd=tmp_path, log=tmp_path / "oracle.child.log", deadline=time.time() + 0.5)
    with pytest.raises(processes.EvaluationDeadline):
        oracle.close()
    assert oracle.finish == {"op": "exit", "ok": True}
    assert oracle.child.process.poll() is not None


def test_evaluation_end_propagates_a_real_deadline_even_though_its_context_is_queue_empty(tmp_path):
    """A real `ProcessWorker` deadline raised from `_Child.ask` keeps `queue.Empty` as `__context__` (`raise ...
    from None` does not clear it): `Evaluation._end` and `_stop` must still propagate it (a normal teardown, nothing
    unwinding) instead of mistaking it for an unwinding exception; and must not replace an unwinding verdict."""
    from flybench import evaluate, processes

    worker, lane = _quiet_worker(tmp_path, "silent", _SILENT, delay=0.4)
    with pytest.raises(processes.EvaluationDeadline):
        evaluate.Evaluation._end(lane)

    worker2, lane2 = _quiet_worker(tmp_path, "silent2", _SILENT, delay=0.4)
    with pytest.raises(processes.EvaluationDeadline):
        evaluate.Evaluation._stop([lane2])

    worker3, lane3 = _quiet_worker(tmp_path, "silent3", _SILENT, delay=0.4)

    def finish():
        try:
            raise RuntimeError("verdict")
        finally:
            evaluate.Evaluation._end(lane3)

    with pytest.raises(RuntimeError, match="verdict"):
        finish()
    assert worker3.child.process.poll() is not None


def test_a_bar_sides_failed_call_keeps_its_outputs_and_request_for_a_repeat(tmp_path):
    from types import SimpleNamespace

    from flybench import evaluate, runner, validate
    from flybench.worker import dump_name

    dump = tmp_path / "dump"
    requests = [evaluate.Request("timed:v0:7", "v0", 7, 11, 1 << 20)]
    for side in ("external", "candidate"):
        (dump / side).mkdir(parents=True)
        (dump / side / dump_name(requests[0].request_id)).write_bytes(b"outputs of " + side.encode())

    class Inner:
        def check(self, requests, sides):
            return [evaluate.Check(request.request_id, side, False, 1.0, 0.1, "row L2 0.46", 4.6)
                    for request in requests for side in sides]

    oracle = runner.SharedOracle(lambda: Inner(), dump)()
    oracle.check(requests, ["external", "candidate"])
    kept = sorted(path.name for path in (tmp_path / "kept").iterdir())
    assert kept == ["external-timed_v0_7.json", "external-timed_v0_7.pt"], "a bar's, never the candidate's"
    assert not any(any((dump / side).iterdir()) for side in ("external", "candidate")), "the dumps are still deleted"
    record = json.loads((tmp_path / "kept" / "external-timed_v0_7.json").read_text())
    assert record["seed"] == 7 and record["outputs"].endswith(".pt")

    task = SimpleNamespace(timed_shapes=("v0", "v1"))
    failure = {"baseline_failure": {"side": "external", "shape": "v0", "public": True}}
    validate.keep_baseline_failure(task, SimpleNamespace(checks=failure), tmp_path, tmp_path / "out")
    assert sorted(path.name for path in (tmp_path / "out" / "baseline_failure").iterdir()) == kept
    baseline_failure = {"baseline_failure": {"side": "external", "shape": "h0", "public": False}}
    validate.keep_baseline_failure(task, SimpleNamespace(checks=baseline_failure), tmp_path, tmp_path / "out2")
    assert not (tmp_path / "out2").exists(), "a non-public shape's artifacts are never copied"


def test_the_profiler_runs_quiet_so_a_childs_merged_output_carries_no_tool_lines(tmp_path):
    """The worker runs under rocprofv3, which every child inherits; at its default level each child prints glog
    lines on stderr that a merged-output parse misreads (TileLang's `which hipcc` took one for ROCm's path and built
    gfx900 code). The worker command (and the agent's profile run) sets the error level."""
    import shutil
    import subprocess

    import pytest

    from flybench import evaluate

    command = evaluate.worker_command(python="python3", script="worker.py", side="candidate", task=tmp_path / "t.py",
                                      dump=tmp_path, trace_dir=tmp_path / "tr", path="")
    assert command[1:3] == list(evaluate.PROFILER_QUIET) == ["--log-level", "error"]
    if shutil.which("rocprofv3") is None:
        pytest.skip("rocprofv3 is not on this host")
    child = "sh -c 'echo child-out' 2>&1"
    done = subprocess.run(["rocprofv3", *evaluate.PROFILER_QUIET, "--kernel-trace", "--output-format", "json",
                           "--output-directory", str(tmp_path / "tr"), "--", "sh", "-c", child],
                          capture_output=True, text=True, timeout=120)
    assert done.stdout.strip() == "child-out", done.stdout


def test_an_oracle_child_that_aborts_keeps_its_exit_the_request_and_its_log_tail(tmp_path):
    """A native abort (SIGABRT) leaves no reply; the check keeps the exit, the exact request/seed and the child's log
    tail, which is otherwise lost with the scratch tree."""
    import signal
    import sys

    from flybench import evaluate, processes

    script = tmp_path / "oracle.py"
    script.write_text(
        "import json, os, sys\n"
        "for line in sys.stdin:\n"
        "    command = json.loads(line)\n"
        "    if command['op'] == 'start':\n"
        "        print(json.dumps({'op': 'start', 'ok': True}), flush=True)\n"
        "    elif command['op'] == 'check':\n"
        "        print('oracle about to abort', file=sys.stderr, flush=True)\n"
        "        os.abort()\n"
        "    else:\n"
        "        print(json.dumps({'op': command['op'], 'ok': True}), flush=True)\n"
        "        break\n")
    oracle = processes.ProcessOracle(
        command=[sys.executable, str(script)], env=None, cwd=tmp_path,
        shapes={"v0": {"M": 1}}, tolerance={"metric": "allclose", "values": {"bf16": {"atol": 0.01, "rtol": 0.01}}},
        log=tmp_path / "oracle.log", timeout_s=10)
    request = evaluate.Request("trial:v0:0:0", "v0", 123, 456, 1 << 20)
    with pytest.raises(processes.ProcessError) as caught:
        oracle.check([request], ["candidate"])
    assert caught.value.exit_code == -signal.SIGABRT
    wire = caught.value.command["requests"][0]
    assert (wire["id"], wire["seed"], wire["sample_seed"]) == ("trial:v0:0:0", 123, 456)
    assert caught.value.command["sides"] == ["candidate"]
    assert "oracle about to abort" in caught.value.log_tail


def test_a_crashed_check_is_retried_once_on_a_fresh_oracle(tmp_path):
    from flybench import evaluate, processes, runner
    from flybench.worker import dump_name

    request = evaluate.Request("trial:v0:0:0", "v0", 123, 456, 1 << 20)
    dump = tmp_path / "dump"
    (dump / "candidate").mkdir(parents=True)
    (dump / "candidate" / dump_name(request.request_id)).write_bytes(b"outputs")
    made = []

    class Crashed:
        def check(self, requests, sides):
            exc = processes.ProcessError("check: the child exited with -6", exit_code=-6)
            exc.command = {"op": "check", "requests": [{"id": request.request_id, "seed": request.seed,
                                                        "sample_seed": request.sample_seed}],
                           "sides": list(sides)}
            exc.log_tail = "first child aborted"
            raise exc

        def close(self):
            raise processes.ProcessError("the child is gone")

    class Healthy:
        def check(self, requests, sides):
            return [evaluate.Check(request.request_id, side, True) for request in requests for side in sides]

        def close(self):
            pass

    def make():
        made.append(Healthy if made else Crashed)
        return made[-1]()

    oracle = runner.SharedOracle(make, dump)()
    (result,) = oracle.check([request], ["candidate"])
    assert result.ok and len(made) == 2, "the check ran again on a fresh oracle"
    assert not (dump / "candidate" / dump_name(request.request_id)).exists(), "the retry read and deleted the dump"


def test_an_oracle_that_dies_twice_on_a_check_keeps_both_attempts_and_the_request(tmp_path):
    from flybench import evaluate, processes, runner

    request = evaluate.Request("trial:v0:0:0", "v0", 123, 456, 1 << 20)
    dump = tmp_path / "dump"
    made = []

    class Dead:
        def check(self, requests, sides):
            made.append(1)
            exc = processes.ProcessError("check: the child exited with -6", exit_code=-6)
            exc.command = {"op": "check", "requests": [{"id": request.request_id, "seed": request.seed,
                                                        "sample_seed": request.sample_seed}],
                           "sides": list(sides)}
            exc.log_tail = f"child {len(made)} aborted"
            raise exc

        def close(self):
            pass

    with pytest.raises(evaluate.OracleCheckFailed) as caught:
        runner.SharedOracle(Dead, dump).check([request], ["candidate"])
    diagnostic = caught.value.diagnostic
    assert diagnostic["request"] == "trial:v0:0:0" and diagnostic["seed"] == 123
    assert diagnostic["sample_seed"] == 456 and diagnostic["side"] == "candidate"
    assert [item["attempt"] for item in diagnostic["attempts"]] == [1, 2]
    assert [item["exit"] for item in diagnostic["attempts"]] == [-6, -6]
    assert "child 1 aborted" in diagnostic["attempts"][0]["log_tail"]
    assert "child 2 aborted" in diagnostic["attempts"][1]["log_tail"]


def test_an_oracle_reply_error_keeps_its_traceback_and_the_request(tmp_path):
    """A Python failure inside the oracle (a task check, say) is a failed command too: keep its traceback and request
    so a retry that fails the same way can say which side and seed it happened on."""
    import sys

    from flybench import evaluate, processes

    script = tmp_path / "oracle.py"
    script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    command = json.loads(line)\n"
        "    if command['op'] == 'start':\n"
        "        reply = {'op': 'start', 'ok': True}\n"
        "    elif command['op'] == 'check':\n"
        "        reply = {'op': 'check', 'ok': False, 'error': 'RuntimeError: boom',\n"
        "                 'traceback': 'Traceback (most recent call last): RuntimeError: boom'}\n"
        "    else:\n"
        "        reply = {'op': command['op'], 'ok': True}\n"
        "    print(json.dumps(reply), flush=True)\n"
        "    if command['op'] == 'exit':\n"
        "        break\n")
    oracle = processes.ProcessOracle(
        command=[sys.executable, str(script)], env=None, cwd=tmp_path,
        shapes={"v0": {"M": 1}}, tolerance={"metric": "allclose", "values": {"bf16": {"atol": 0.01, "rtol": 0.01}}},
        log=tmp_path / "oracle.log", timeout_s=10)
    request = evaluate.Request("trial:v0:0:0", "v0", 123, 456, 1 << 20)
    with pytest.raises(processes.ProcessError) as caught:
        oracle.check([request], ["candidate"])
    assert "RuntimeError: boom" in str(caught.value)
    assert "Traceback" in caught.value.traceback
    assert caught.value.command["requests"][0]["id"] == "trial:v0:0:0"


def test_a_process_timeout_is_a_timeout_with_the_childs_command_and_log(tmp_path):
    """A `ProcessTimeout` from a side's handle is a worker `timeout`, with the command and the child's log tail kept,
    so the evaluator can record the run unscorable and name the call instead of calling it `incorrect`."""
    from flybench import evaluate, processes, runner

    class Inner:
        side = "candidate"

        def call(self, request):
            exc = processes.ProcessTimeout("run: no reply within 360s (its stacks are in its log)")
            exc.command = {"op": "run", "request": {"id": request.request_id}}
            exc.log_tail = "stuck_in_here\n"
            raise exc

    worker = runner.CandidateWorker(lambda: Inner())
    with pytest.raises(evaluate.WorkerFailed) as caught:
        worker.call(evaluate.Request("timed:v0:0:13", "v0", 123, 456, 1 << 20))
    assert caught.value.kind == "timeout"
    assert caught.value.diagnostic["command"]["request"]["id"] == "timed:v0:0:13"
    assert "stuck_in_here" in caught.value.diagnostic["log_tail"]


def test_a_worker_dies_with_the_driver_that_started_it(tmp_path):
    """A submitted candidate: the bash tool's 300 s timeout kills the /job/evaluate client, not the worker under it; the
    worker asks the kernel to SIGKILL it when its parent exits, so no orphan keeps the GPU busy for the next run."""
    import os
    import signal
    import subprocess
    import sys
    import time

    from flybench import processes

    if not sys.platform.startswith("linux"):
        pytest.skip("PR_SET_PDEATHSIG is Linux")
    root = Path(processes.__file__).resolve().parents[1]
    child = tmp_path / "child.py"
    child.write_text(
        "import os, sys, time\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "from flybench.worker import die_with_parent\n"
        "die_with_parent()\n"
        "print(os.getpid(), flush=True)\n"
        "time.sleep(600)\n")
    driver_code = (
        "import sys, time\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "from pathlib import Path\n"
        "from flybench.processes import _Child\n"
        f"child = _Child([sys.executable, {str(child)!r}], env=None, cwd=Path({str(tmp_path)!r}), "
        f"log=Path({str(tmp_path / 'child.log')!r}))\n"
        "print(child.process.pid, flush=True)\n"
        "time.sleep(600)\n")
    driver = subprocess.Popen([sys.executable, "-c", driver_code], stdout=subprocess.PIPE, text=True,
                              stderr=subprocess.DEVNULL)
    child_pid = None
    try:
        child_pid = int(driver.stdout.readline())
        deadline = time.monotonic() + 10
        while not Path(f"/proc/{child_pid}").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert Path(f"/proc/{child_pid}").exists(), "the worker did not start"
        driver.kill()
    finally:
        driver.wait(timeout=10)
        driver.stdout.close()
        if child_pid is not None and Path(f"/proc/{child_pid}").exists():
            try:
                os.kill(child_pid, signal.SIGKILL)
            except OSError:
                pass
    deadline = time.monotonic() + 10
    while Path(f"/proc/{child_pid}").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not Path(f"/proc/{child_pid}").exists(), "the worker outlived the driver that started it"


def test_a_worker_whose_parent_died_before_its_first_command_exits(tmp_path):
    """The parent can die between the fork and the child's `prctl`; the driver's pid in the environment closes that
    window, so the worker never starts a call it cannot report."""
    import os
    import subprocess
    import sys

    from flybench import processes

    if not sys.platform.startswith("linux"):
        pytest.skip("PR_SET_PDEATHSIG is Linux")
    root = Path(processes.__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c",
         f"import sys; sys.path.insert(0, {str(root)!r})\n"
         "from flybench.worker import die_with_parent\n"
         "die_with_parent()\n"
         "print('alive')\n"],
        capture_output=True, text=True, timeout=30,
        env={**os.environ, processes.PARENT_PID_ENV: "1"})
    assert done.returncode == 1 and "alive" not in done.stdout


@pytest.mark.parametrize("module_name", ["worker", "oracle"])
def test_the_worker_and_oracle_opt_into_parent_death_before_parsing(monkeypatch, module_name):
    import importlib

    module = importlib.import_module(f"flybench.{module_name}")
    called = []
    monkeypatch.setattr(module, "die_with_parent", lambda: called.append(True))
    with pytest.raises(SystemExit) as leaving:
        module.main(["--help"])
    assert leaving.value.code == 0 and called == [True]
def test_a_prepare_timeout_keeps_the_prepare_command_and_the_childs_log_tail(tmp_path):
    """A prepare child past its compile deadline is a `ProcessTimeout` carrying the prepare command (the shapes it was
    building) and the child's own log tail, so the evaluation can keep them after the scratch is gone."""
    from flybench import processes

    worker = object.__new__(processes.ProcessWorker)
    worker.shapes = {"v0": {"M": 1}, "v1": {"M": 2}}
    worker.launches = {}
    worker.compile_budget_s = 1800
    worker.log_path = tmp_path / "external-0.log"
    worker.log_path.write_text("building v0\nstuck_in_build\n", encoding="utf-8")

    class Child:
        @staticmethod
        def ask(command, timeout_s):
            raise processes.ProcessTimeout("prepare: no reply within 1800s (its stacks are in its log)")

    worker.child = Child()
    with pytest.raises(processes.ProcessTimeout) as caught:
        worker.prepare(["v0", "v1"])
    assert caught.value.command == {"op": "prepare", "shapes": [{"id": "v0", "M": 1}, {"id": "v1", "M": 2}]}
    assert "stuck_in_build" in caught.value.log_tail
