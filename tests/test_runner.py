

def test_a_candidate_timing_worker_starts_from_a_private_copy_of_the_sealed_correctness_cache(tmp_path):
    import types

    from flybench import runner

    env = tmp_path / "env"
    (env / "candidate-0" / "cache" / "flydsl").mkdir(parents=True)
    (env / "candidate-0" / "cache" / "flydsl" / "k.co").write_text("compiled")
    fake = types.SimpleNamespace(setup=types.SimpleNamespace(scratch=tmp_path))
    runner.Runner._seed_cache(fake, "candidate-0", env / "candidate-1" / "cache")
    (env / "candidate-0" / "cache" / "flydsl" / "late.co").write_text("written after the snapshot")
    runner.Runner._seed_cache(fake, "candidate-0", env / "candidate-2" / "cache")
    assert (env / "candidate-1" / "cache" / "flydsl" / "k.co").read_text() == "compiled"
    assert not (env / "candidate-2" / "cache" / "flydsl" / "late.co").exists(), "the snapshot is taken once"
    (env / "candidate-1" / "cache" / "flydsl" / "k.co").write_text("poisoned by worker 1")
    assert (env / "candidate-0-sealed" / "cache" / "flydsl" / "k.co").read_text() == "compiled"
    assert (env / "candidate-2" / "cache" / "flydsl" / "k.co").read_text() == "compiled"


def test_the_candidate_worker_forwards_the_harnesss_generation_windows():
    """The candidate's handle wraps its process; the windows the worker reported must reach the evaluator."""
    from flybench import runner

    class Inner:
        side = "candidate"
        harness_windows = [2, 4]

    worker = runner.CandidateWorker(lambda: Inner())
    assert worker.harness_windows == [2, 4]


def test_a_runner_refuses_a_workspace_whose_catalog_changed(tmp_path, monkeypatch):
    """F93: `flybench evaluate` in a job workspace checks the catalog fingerprint too, not only /job/evaluate."""
    import json

    import pytest
    from fixtures import write_task
    from flybench import catalog, runner

    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    job = tmp_path / "job"
    (job / ".flybench").mkdir(parents=True)
    monkeypatch.setenv("JOB_WORKDIR", str(job))
    (job / ".flybench" / "workspace.json").write_text(json.dumps(
        {"task": task.task_id, "catalog": catalog.fingerprint(task)}))
    bars = task.directory / "bars.json"
    bars.write_text(bars.read_text().replace('"production launch"', '"starting code"'))
    with pytest.raises(runner.RunnerError, match="bars.json"):
        runner.Runner(task, runner.Setup(scratch=tmp_path / "scratch"))


def test_pack_logs_keeps_every_children_log_beside_the_result(tmp_path):
    """The scratch tree (the workers' and oracle's stderr, where a no-reply timeout dumps its stacks) is removed when
    the evaluation ends: pack_logs writes it beside the receipt so a hang stays diagnosable."""
    import tarfile

    from flybench import runner

    scratch = tmp_path / "scratch"
    (scratch / "logs").mkdir(parents=True)
    (scratch / "tests").mkdir()
    (scratch / "logs" / "candidate-0.log").write_text("candidate stderr\n")
    (scratch / "logs" / "oracle.log").write_text("oracle stderr\n")
    (scratch / "tests" / "pytest.log").write_text("1 passed\n")
    target = tmp_path / "out" / "logs.tar.gz"
    assert runner.pack_logs(scratch, target) is True
    with tarfile.open(target) as archive:
        assert sorted(archive.getnames()) == ["candidate-0.log", "oracle.log", "pytest.log"]
        assert b"candidate stderr" in archive.extractfile("candidate-0.log").read()
    assert runner.pack_logs(tmp_path / "empty", tmp_path / "none.tar.gz") is False
    assert not (tmp_path / "none.tar.gz").exists()


def test_a_failure_that_escaped_the_per_call_handling_keeps_its_diagnostic(tmp_path):
    """A ProcessError/WorkerFailed that reaches the runner's top-level catch is not a bare `evaluator: ...`: the
    receipt names the side and keeps the command and the child's log tail, result.json repeats it, and a deadline is
    `unscorable` (D7), never a failed check (D3)."""
    from fixtures import gates, write_task
    from flybench import bars as bars_module
    from flybench import evaluate, runner, sandbox, score

    task = write_task(tmp_path)
    evaluation = evaluate.Evaluation(
        task, gates=gates(), workers=lambda side, lane: None, oracle=lambda: None,
        secrets=evaluate.Secrets(b"k" * 32), patch_sha256="f" * 64, rules=evaluate.attribution.Rules(),
        bars=bars_module.load(task), isolation=sandbox.describe(True))
    timed_out = evaluate.WorkerFailed("timeout", "run: no reply within 360s", diagnostic={
        "reason": "run: no reply within 360s", "exit": None, "command": {"op": "run"},
        "traceback": "", "log_tail": "Thread 0x7f stuck_in_here\n"})
    timed_out.side = "external"
    receipt = runner.failed_receipt(evaluation, timed_out)
    assert receipt.verdict == "unscorable" and receipt.task_score == 1.0
    assert receipt.reason.startswith("external did not answer within its deadline:")
    failure = receipt.checks["evaluator_failure"]
    assert failure["side"] == "external" and failure["kind"] == "timeout"
    assert failure["command"] == {"op": "run"} and "stuck_in_here" in failure["log_tail"]
    assert score.result(receipt)["evaluator_failure"] == failure

    candidate_timeout = evaluate.WorkerFailed("timeout", "run: no reply within 360s")
    assert runner.failed_receipt(evaluation, candidate_timeout).verdict == "unscorable", \
        "a candidate's deadline is a run-level timeout, not a wrong output"

    plain = runner.failed_receipt(evaluation, RuntimeError("boom"))
    assert plain.verdict == "unscorable" and "evaluator: RuntimeError: boom" in plain.reason
    kept = plain.checks["evaluator_failure"]
    assert kept["kind"] == "RuntimeError" and "RuntimeError: boom" in kept["reason"]
    assert "RuntimeError: boom" in kept["traceback"]


def test_a_process_timeout_diagnostic_keeps_its_command_and_child_log_tail():
    from flybench import runner
    from flybench.processes import ProcessTimeout

    exc = ProcessTimeout("run: no reply within 360s (its stacks are in its log)")
    exc.command, exc.log_tail, exc.exit_code = {"op": "run", "shape": {"id": "v0"}}, "oracle stderr\n", None
    kept = runner.failure_diagnostic(exc)
    assert kept["kind"] == "timeout" and kept["command"] == {"op": "run", "shape": {"id": "v0"}}
    assert kept["exit"] is None and kept["log_tail"] == "oracle stderr\n"


def test_a_concurrency_timeout_diagnostic_keeps_the_pool_wrap_record():
    """A concurrency sub-test that timed out as a process keeps its pool-wrap (and pool-reuse) telemetry in the
    diagnostic result, so the receipt records a skipped or failed probe as RULES states."""
    import pytest

    from flybench import evaluate, runner
    from flybench.processes import ProcessTimeout

    class Inner:
        side = "candidate"

        def concurrency(self, command, timeout_s):
            exc = ProcessTimeout("concurrency: no reply within 30s (its stacks are in its log)")
            exc.result = {"test": "graphs", "timed_out": True, "wait_s": 30.0,
                          "pool_wrap": {"ran": True, "ok": False, "captures": 5, "rounds": 4,
                                        "capped": None, "worst": 3.0, "reason": "capture 5 replayed with capture 1"},
                          "pool_reuse": {"ok": True, "reused": False}}
            raise exc

    worker = runner.CandidateWorker(lambda: Inner())
    with pytest.raises(evaluate.WorkerFailed) as caught:
        worker.concurrency({"op": "concurrency", "test": "graphs"}, 60.0)
    kept = caught.value.diagnostic["result"]
    assert kept["pool_wrap"]["ok"] is False and kept["pool_wrap"]["captures"] == 5
    assert kept["pool_reuse"] == {"ok": True, "reused": False}
