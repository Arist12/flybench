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
    with pytest.raises(processes.ProcessError, match="no reply within 2s .its stacks are in its log"):
        child.ask({"op": "check"}, 2)
    child.log.close()
    assert "stuck_in_here" in log.read_text(), "the hang's frame is in the child's log"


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
