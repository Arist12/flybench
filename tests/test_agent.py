
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fixtures import write_task
from flybench import agent, brief, runner, xenv


def _flydsl(tmp_path):
    tree = tmp_path / "flydsl"
    (tree / "kernels" / "norm").mkdir(parents=True)
    (tree / "kernels" / "norm" / "toy.py").write_text("def build(N):\n    return None\n")
    (tree / "tests" / "kernels").mkdir(parents=True)
    (tree / "tests" / "kernels" / "test_toy.py").write_text("def test_toy():\n    assert True\n")
    # The pinned FlyDSL source tree ships the package without its built `_mlir` (F114).
    (tree / "python" / "flydsl" / "compiler").mkdir(parents=True)
    (tree / "python" / "flydsl" / "__init__.py").write_text("from . import _mlir\n")
    (tree / "python" / "flydsl" / "compiler" / "__init__.py").write_text("")
    (tree / runner.STAMP).write_text("0" * 40 + "\n")
    (tree / ".claude" / "skills").mkdir(parents=True)
    (tree / "CLAUDE.md").write_text("maintainer rules\n")
    return tree


def test_the_workspace_replaces_a_harness_repository_note(tmp_path, monkeypatch):
    """F141: the job image prepares a repository for its own workflow and writes /job/REPOSITORY.md (use its venv,
    save recovery.patch, open one regular PR to origin). A flybench submission is the /job/repo diff, scored in a
    fresh container with no network, so the workspace replaces the note with flybench's own and leaves no stale job
    instruction under /job."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    job.mkdir()
    # The 641 B note job j-abbc7d260eff carried at /job/REPOSITORY.md (one agent run's event log, seq 21).
    stale = ("Repository is already prepared at `/job/repo` on `<job-id>/j-abbc7d260eff`.\n"
             "Base commit: `cb770e9a96b3454fa9cbbbcdc16dceeda1d8e4e7`. Use "
             "`/tmp/<job-id>-repo-j-abbc7d260eff/venv/bin/python` for every test.\n"
             "Read repository-environment.json for the measured import paths and toolchain.\n"
             "Do not replace Torch/ROCm or clone another working tree. Keep changes here.\n"
             "FlyDSL's native compiler, when present, is supplied by the pinned wheel; changes to native C++ need a "
             "rebuilt compiler before they can be validated.\n"
             "Run focused tests and real GPU numerical checks, then save recovery.patch against the base commit and "
             "open one regular PR to origin.\n")
    assert len(stale.encode()) == 641
    (job / "REPOSITORY.md").write_text(stale)
    info = agent.prepare(task, job, setup=setup)
    assert info["repository_note_replaced"] is True
    text = (job / "REPOSITORY.md").read_text()
    assert "/job/evaluate --diff" in text and "no pull request" in text
    assert (job / "repo" / ".git").is_dir(), "the workspace is still laid out"
    for path in job.iterdir():  # nothing at the workspace root repeats the job image's instruction
        if path.is_file():
            text = path.read_text(errors="replace")
            assert "open one regular PR to origin" not in text, path
            assert "recovery.patch" not in text, path
    assert "repository_note_replaced" not in agent.prepare(task, job, setup=setup), \
        "flybench's own note is not reported as a harness note replaced"


def test_the_workspace_removes_the_job_images_repository_environment(tmp_path, monkeypatch):
    """r0236: the job image stages its own prepared checkout and writes /job/repository-environment.json, naming
    `<scratch>/repo-<job>/venv/bin/python` and a flydsl 0.4.2.dev1 wheel while the task pins FlyDSL 0.5.5. Agents
    followed the receipt into the older package and hit `ModuleNotFoundError: No module named 'flydsl._mlir'` (14 times
    in 6/8 attempts of one analysis batch). The workspace must remove the image's receipts so its own pinned build is
    the only environment it names."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    job.mkdir()
    # The 827 B receipt job j-bda00a3bc32c carried at /job/repository-environment.json (one agent run's event log, seq 35).
    environment = {
        "job_id": "j-bda00a3bc32c", "recipe": "flydsl",
        "origin": "https://github.com/example/FlyDSL.git",
        "source_revision": "cb770e9a96b3454fa9cbbbcdc16dceeda1d8e4e7", "checkout": "/job/repo",
        "python": "/tmp/<job-id>-repo-j-bda00a3bc32c/venv/bin/python",
        "native": "/opt/venv/lib/python3.12/site-packages/flydsl/_mlir",
        "wheel": {"repository": "ROCm/FlyDSL", "run_id": 41422840145, "artifact_id": 13160206935,
                  "filename": "flydsl-0.4.2.dev1-cp312-cp312-manylinux_2_27_x86_64.whl",
                  "sha256": "725f9f448b4e0c295f2db547af7fa6c0d9e63ccf0f264b8bf7daf8da91f9ac68"},
        "rust": None, "runtime": "/tmp/<job-id>-repo-j-bda00a3bc32c",
        "prepared_at": 1797129273.3521872, "module": "/job/repo/python/flydsl/expr/__init__.py",
        "torch": "2.10.0+rocm7.2.4.git3d3aa833", "hip": "7.2.53211",
    }
    (job / "repository-environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    (job / "repository-smoke.json").write_text(json.dumps(
        {"passed": True, "operation": "FlyDSL vector_add 100x1000 (predicated border blocks)",
         "gpu": "AMD Radeon Graphics", "arch": "gfx950", "device_count": 1,
         "wall_s": 0.5799760809750296, "torch": "2.10.0+rocm7.2.4.git3d3aa833", "hip": "7.2.53211"}, indent=2) + "\n")
    assert "/tmp/<job-id>-repo-j-bda00a3bc32c" in (job / "repository-environment.json").read_text()
    info = agent.prepare(task, job, setup=setup)
    assert sorted(info["repository_environment_removed"]) == ["repository-environment.json", "repository-smoke.json"]
    assert not (job / "repository-environment.json").exists() and not (job / "repository-smoke.json").exists()
    assert (job / "repo" / ".git").is_dir(), "the workspace is still laid out"
    for path in job.iterdir():  # no workspace-root file repeats the job image's interpreter or its package
        if path.is_file():
            text = path.read_text(errors="replace")
            assert "/tmp/<job-id>-repo-" not in text, path
            assert "flydsl-0.4.2" not in text, path
    assert "repository_environment_removed" not in agent.prepare(task, job, setup=setup), \
        "a workspace laid out twice reports no job-image receipt the second time"


def test_the_workspace_holds_the_brief_the_tree_and_the_tool(tmp_path, monkeypatch):
    task = write_task(tmp_path)
    (task.directory / "served-routing.json").write_text('{"schema": "shapecap.served-routing/1"}\n')
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    info = agent.prepare(task, job, setup=setup, budget_s=3600)
    assert (job / "repo" / "kernels" / "norm" / "toy.py").is_file() and (job / "repo" / ".git").is_dir()
    assert not (job / "repo" / ".claude").exists() and not (job / "repo" / "CLAUDE.md").exists()
    assert not (job / "repo" / "python").exists(), "F114: an unbuilt source package must not shadow the wheel"
    assert info["flydsl_source_removed"] == ["python"]
    text = (job / "TASK.md").read_text()
    assert len(text.encode()) <= brief.BRIEF_LIMIT and "Time limit set by the harness: 60 minutes" in text and "|v0|" in text
    assert "FLYBENCH_PYTHONPATH" in text and "installed wheel" in text
    assert (job / "SUMMARY.md").is_file() and (job / "evaluate").stat().st_mode & 0o111
    assert "FLYBENCH_PYTHONPATH" in (job / "SUMMARY.md").read_text()
    assert (job / "bench" / "task.py").is_file() and info["task"] == task.task_id
    assert "repository_note_replaced" not in info
    assert "no pull request" in (job / "REPOSITORY.md").read_text()
    assert not (job / "bench" / "served-routing.json").exists(), "MoE routing profiles are not part of the harness"
    (job / "repo" / "kernels" / "norm" / "toy.py").write_text("def build(N):\n    return 1\n")
    patch = agent.patch_of(job, info)
    assert b"+    return 1" in patch and b"tests/" not in patch


EXTERNAL = {"bar": {"side": "external", "set_by": "production kernel", "library": "hip", "kernel": "toy_kernel"},
            "external": {"callable": "external_toy", "library": "hip",
                         "environment": {"name": "toy-env", "manifest": "0" * 64}}}


def _external_bars(manifest: str) -> dict:
    entry = json.loads(json.dumps(EXTERNAL))
    entry["external"]["environment"]["manifest"] = manifest
    return {shape: json.loads(json.dumps(entry)) for shape in ("v0", "v1")}


def test_the_workspace_refuses_a_task_whose_external_environment_does_not_resolve(tmp_path):
    """F62: a task whose bars name an external environment that is not there cannot be scored, so `flybench workspace`
    stops before an agent starts (the evaluation would otherwise be unscorable on its first timed shape)."""
    task = write_task(tmp_path, bars=_external_bars("0" * 64))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches",
                         externals=tmp_path / "externals")
    with pytest.raises(runner.RunnerError) as excinfo:
        agent.prepare(task, tmp_path / "job", setup=setup)
    message = str(excinfo.value)
    assert "no external environment toy-env" in message
    assert str(tmp_path / "externals" / "toy-env") in message
    assert "FLYBENCH_EXTERNALS" in message and "setup, not your code" in message
    assert not (tmp_path / "job" / "repo").exists(), "the workspace is not laid out"


def test_the_workspace_lays_out_a_task_whose_external_environment_resolves(tmp_path):
    environment = tmp_path / "externals" / "toy-env"
    environment.mkdir(parents=True)
    (environment / "module.py").write_text("VALUE = 1\n")
    manifest = xenv.write_manifest(environment, "toy-env", [], {}, {"test": {"built": "here"}})
    task = write_task(tmp_path, bars=_external_bars(manifest))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches",
                         externals=tmp_path / "externals")
    info = agent.prepare(task, tmp_path / "job", setup=setup)
    assert info["task"] == task.task_id and (tmp_path / "job" / "repo" / ".git").is_dir()


def test_the_workspace_seals_a_task_external_environment_staged_in_the_job(tmp_path, monkeypatch):
    """F306: the optimization-loop overlay links each bar environment into the agent's writable workdir
    (`/job/rel/externals/<name>` -> the node cache); importing aiter from it without AITER_JIT_DIR builds a module
    into the source tree and breaks the bar's manifest proof. The workspace seals the environment read-only, like
    the release tree, so the import cannot write it (aiter then falls back to `$HOME/.aiter`)."""
    cache = tmp_path / "cache" / "toy-env"
    cache.mkdir(parents=True)
    (cache / "module.py").write_text("VALUE = 1\n")
    manifest = xenv.write_manifest(cache, "toy-env", [], {}, {"test": {"built": "here"}})
    job = tmp_path / "job"
    externals = job / "rel" / "externals"
    externals.mkdir(parents=True)
    (externals / "toy-env").symlink_to(cache)
    task = write_task(tmp_path, bars=_external_bars(manifest))
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches",
                         externals=externals)
    try:
        info = agent.prepare(task, job, setup=setup, budget_s=3600)
        assert info["externals_sealed"] == [str(cache.resolve())]
        assert not (cache / "module.py").stat().st_mode & 0o222
        assert not cache.stat().st_mode & 0o222
        sealed = json.loads((job / ".flybench" / "workspace.json").read_text())
        assert sealed["externals_sealed"] == [str(cache.resolve())]
        assert agent._workspace(job)[1].task_id == task.task_id, "the sealed environment still proves"
        assert xenv.prove(cache, "toy-env", manifest) is None
        cache.chmod(0o755)
        (cache / "aiter-build.so").write_bytes(b"elf")
        assert "does not hold exactly its manifest" in xenv.prove(cache, "toy-env", manifest), \
            "a write the seal could not stop is still a manifest violation, never a silent score"
    finally:
        runner._writable(cache)


def test_the_workspace_leaves_an_external_environment_outside_the_job_writable(tmp_path):
    """Only an environment a harness staged under the job is sealed: the image's own tree (and any environment
    outside the agent's workdir) is left as its installer made it."""
    environment = tmp_path / "externals" / "toy-env"
    environment.mkdir(parents=True)
    (environment / "module.py").write_text("VALUE = 1\n")
    manifest = xenv.write_manifest(environment, "toy-env", [], {}, {"test": {"built": "here"}})
    task = write_task(tmp_path, bars=_external_bars(manifest))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches",
                         externals=tmp_path / "externals")
    info = agent.prepare(task, tmp_path / "job", setup=setup)
    assert "externals_sealed" not in info
    assert (environment / "module.py").stat().st_mode & 0o222
    assert environment.stat().st_mode & 0o222


def test_the_workspace_removes_evaluator_only_inputs_staged_in_the_job(tmp_path, monkeypatch):
    """F80: jobd materialises `.flybench-hidden` (evaluator.seed, hidden.seed and hot-shapes.json, 0555/0444) inside
    the job workdir and bind-mounts it at /opt/flybench-hidden; an unpacked payload also carries `hidden/` pools.
    The agent's workspace must not expose either, so `flybench workspace` removes the job-local copies before it lays
    anything out (which also empties the read-only mount view)."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_EVALUATOR_INPUTS", str(tmp_path / "no-such-mount"))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    hidden = job / ".flybench-hidden"
    hidden.mkdir(parents=True)
    for name in ("evaluator.seed", "hidden.seed", "hot-shapes.json"):
        (hidden / name).write_text("secret\n")
        (hidden / name).chmod(0o444)
    hidden.chmod(0o555)
    pools = job / "rel" / "hidden"
    pools.mkdir(parents=True)
    (pools / "INDEX.json").write_text("[]\n")
    (pools / "old-task.json").write_text("[]\n")
    info = agent.prepare(task, job, setup=setup)
    assert not hidden.exists() and not pools.exists()
    assert (job / "repo" / ".git").is_dir(), "the workspace is still laid out"
    assert {Path(path) for path in info["evaluator_inputs_removed"]} == {hidden, pools}


def test_the_workspace_refuses_a_readable_evaluator_mount(tmp_path, monkeypatch):
    """F80: a copy mounted from outside the job workdir cannot be removed; the workspace stops before an agent starts
    rather than let the agent read the seed pair and held-out rows."""
    task = write_task(tmp_path)
    mount = tmp_path / "opt" / "flybench-hidden"
    mount.mkdir(parents=True)
    (mount / "hot-shapes.json").write_text("secret\n")
    monkeypatch.setenv("FLYBENCH_EVALUATOR_INPUTS", str(mount))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    with pytest.raises(runner.RunnerError) as excinfo:
        agent.prepare(task, job, setup=setup)
    message = str(excinfo.value)
    assert str(mount / "hot-shapes.json") in message
    assert "scoring container" in message and "setup, not your code" in message
    assert not (job / "repo").exists(), "the workspace is not laid out"


def test_the_tool_works_when_the_agent_exports_its_own_pythonpath(tmp_path, monkeypatch):
    """F88: the contract tells the agent to run `PYTHONPATH=/job/repo python`; exporting that must not break
    `/job/evaluate` with ModuleNotFoundError: No module named 'flybench'."""
    (tmp_path / "flybench").symlink_to(Path(agent.__file__).resolve().parent)
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    agent.prepare(task, job, setup=setup, budget_s=3600)
    repo = tmp_path / "elsewhere"
    repo.mkdir()
    done = subprocess.run([str(job / "evaluate"), "--diff"], cwd=repo,
                          env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout == ""


def test_the_workspace_does_not_ship_an_unbuilt_flydsl_source(tmp_path, monkeypatch):
    """F114: a job's default `PYTHONPATH=/job/repo/python` (and any agent that adds it) used to load the source-only
    package and die `ModuleNotFoundError: No module named 'flydsl._mlir'`. The workspace now omits `python/`, so the
    import falls through to the installed 0.5.5 wheel staged outside the job."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    agent.prepare(task, job, setup=setup)
    assert not (job / "repo" / "python").exists()
    site = tmp_path / "site"
    (site / "flydsl").mkdir(parents=True)
    (site / "flydsl" / "__init__.py").write_text("VALUE = 'installed'\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(job / "repo" / "python"), str(site)])}
    done = subprocess.run([sys.executable, "-c", "import flydsl; print(flydsl.VALUE)"], cwd=tmp_path,
                          env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "installed"


def test_a_tree_that_carries_the_built_mlir_keeps_its_package(tmp_path):
    """F114: a checkout with a built `_mlir` is importable and is left alone; only the source-only copy is removed."""
    repo = tmp_path / "repo"
    (repo / "python" / "flydsl" / "_mlir").mkdir(parents=True)
    (repo / "python" / "flydsl" / "__init__.py").write_text("")
    assert agent.strip_flydsl_source(repo) == []
    assert (repo / "python" / "flydsl" / "__init__.py").is_file()


def test_correctness_is_not_a_separate_mode(tmp_path):
    """F1/F13: after the drawn shapes went, --correctness is identical to --quick; the tool no longer offers it."""
    with pytest.raises(SystemExit) as excinfo:
        agent.main(["--job", str(tmp_path / "job"), "--correctness"])
    assert excinfo.value.code == 2


def test_isa_stats_read_llvm_kernel_info():
    text = ("k:\n; NumVgprs: 128\n; NumAgprs: 64\n; NumSgprs: 40\n; ScratchSize: 0\n; LDSByteSize: 32768\n"
            "; Occupancy: 2\n.end_amdhsa_kernel\n")
    assert agent.isa_stats(text) == [{"kernel": "k", "vgpr": 128, "agpr": 64, "sgpr": 40, "scratch_bytes": 0,
                                      "lds_bytes": 32768, "occupancy": 2}]


def test_a_profile_that_fails_stops_the_worker_it_started(tmp_path, monkeypatch):
    """A profile used to close only the oracle in its finally: a failed call left the worker (and its GPU memory)
    running. It must stop both, as --quick does."""
    from types import SimpleNamespace

    from flybench import processes

    job = tmp_path / "job"
    job.mkdir()
    stops = []

    class Worker:
        def prepare(self, shapes):
            raise processes.ProcessError("the worker failed to start")

        def stop(self):
            stops.append("worker")

    class Oracle:
        def close(self):
            stops.append("oracle")

    monkeypatch.setattr(agent, "_workspace", lambda job: ({}, SimpleNamespace()))
    monkeypatch.setattr(agent, "quick_table", lambda task, only: {"v0": {}})
    monkeypatch.setattr(agent, "_processes", lambda *args, **kwargs: (Worker, Oracle, tmp_path / "dump"))
    said = []
    assert agent.profile(job, "v0", say=said.append) == 1
    assert stops == ["worker", "oracle"]
    assert any("the run failed" in line for line in said)


def test_profile_skips_the_harnesss_input_generation_windows():
    """The profile reads the call windows only: a generation window between the fences and the first call is the
    harness's, not a call."""
    from flybench import attribution

    windows = [attribution.Window(index, 0, 10) for index in range(5)]
    assert [window.index for window in agent.call_windows(windows, [2, 4])] == [3]


def test_profile_prints_the_call_span_and_warns_when_host_time_dominates(tmp_path, monkeypatch):
    """F220: a candidate that sleeps 10 ms between two kernels must show the 10 ms call, not just the 2 us of
    kernels. A submitted candidate read 466 us + 11 us in `--profile` while its official call span was 269.8 ms."""
    from types import SimpleNamespace

    from flybench import attribution

    job = tmp_path / "job"
    job.mkdir()
    marker = lambda start: attribution.Dispatch("kernel", "spin_kernel", start, start + 1, code_object_id=2)  # noqa: E731
    trace = attribution.Trace(tuple(sorted([
        marker(0), marker(2), marker(4), marker(6),  # the two fences (each a window between two markers)
        marker(999),                                 # the call opens; its window starts at 1000
        attribution.Dispatch("kernel", "first_kernel", 1000, 1001, code_object_id=1),
        attribution.Dispatch("kernel", "second_kernel", 10_000_000, 10_000_001, code_object_id=1),
        marker(10_001_000),                          # the call closes; its span is 10,000,000 ns = 10 ms
    ], key=lambda item: (item.start_ns, item.end_ns))))

    class Worker:
        harness_windows: list = []

        def prepare(self, shapes):
            pass

        def call(self, request):
            return {}

        def stop(self):
            pass

        def trace(self):
            return trace

    class Oracle:
        def check(self, requests, sides):
            return [SimpleNamespace(ok=True)]

        def close(self):
            pass

    task = SimpleNamespace(exec_mode="cold", is_graph=lambda shape: False, directory=tmp_path,
                           timed_shapes=("v0",))
    monkeypatch.setattr(agent, "_workspace", lambda job: ({}, task))
    monkeypatch.setattr(agent, "quick_table", lambda task, only: {"v0": {}})
    monkeypatch.setattr(agent, "_processes", lambda *args, **kwargs: (Worker, Oracle, tmp_path / "dump"))
    monkeypatch.setattr(agent.evaluate, "full_limit", lambda task, purpose: 10)
    monkeypatch.setattr(agent, "PROFILE_CALLS", 1)
    said = []
    assert agent.profile(job, "v0", say=said.append) == 0
    text = "\n".join(said)
    assert "call time: median 9999.00 us, worst 9999.00 us" in text, text
    assert "kernel sum: median 0.00 us" in text, text
    assert "host time between kernels dominates" in text, text
    record = json.loads((job / "artifacts" / "profile" / "v0" / "profile.json").read_text())
    assert record["calls"] == [{"span_us": 9999.001, "kernel_us": 0.002}], record["calls"]


def test_profile_call_time_does_not_warn_when_kernels_fill_the_call():
    """The host-bound warning is for a kernel sum under half the call's span, not for every profile."""
    lines = agent.render_call_times([agent.CallTime(span_us=1000.0, kernel_us=990.0)])
    assert "call time: median 1000.00 us, worst 1000.00 us; kernel sum: median 990.00 us (99.00% of the call)" \
        in lines[0]
    assert not any("host time between kernels dominates" in line for line in lines)


def _profile_trace(span_ns: int = 10_000_000):
    """A trace with the two fences and one call window of `span_ns`: the profiler view `--profile` reads."""
    from flybench import attribution

    marker = lambda start: attribution.Dispatch("kernel", "spin_kernel", start, start + 1, code_object_id=2)  # noqa: E731
    end = 1000 + span_ns
    return attribution.Trace(tuple(sorted([
        marker(0), marker(2), marker(4), marker(6),  # the two fences (each a window between two markers)
        marker(999),                                 # the call opens; its window starts at 1000
        attribution.Dispatch("kernel", "first_kernel", 1000, 1001, code_object_id=1),
        attribution.Dispatch("kernel", "second_kernel", end - 1000, end - 999, code_object_id=1),
        marker(end),                                 # the call closes; its span is span_ns
    ], key=lambda item: (item.start_ns, item.end_ns))))


def _run_profile(tmp_path, monkeypatch, task, trace, said):
    """Run `agent.profile` on a synthetic trace, with the worker and oracle stubbed."""
    from types import SimpleNamespace

    class Worker:
        harness_windows: list = []

        def prepare(self, shapes):
            pass

        def call(self, request):
            return {}

        def stop(self):
            pass

        def trace(self):
            return trace

    class Oracle:
        def check(self, requests, sides):
            return [SimpleNamespace(ok=True)]

        def close(self):
            pass

    monkeypatch.setattr(agent, "_workspace", lambda job: ({}, task))
    monkeypatch.setattr(agent, "quick_table", lambda task, only: {"v0": {}})
    monkeypatch.setattr(agent, "_processes", lambda *args, **kwargs: (Worker, Oracle, tmp_path / "dump"))
    monkeypatch.setattr(agent.evaluate, "full_limit", lambda task, purpose: 10)
    monkeypatch.setattr(agent, "PROFILE_CALLS", 1)
    return agent.profile(tmp_path / "job", "v0", say=said.append)


def test_profile_prints_the_published_bar_and_its_ratio_to_the_call_span(tmp_path, monkeypatch):
    """F330: a submitted candidate timed the production Triton bar with CUDA events around a HIP-graph replay (31.0/20.88 us
    against the published 21.0/11.6 and the official 21.45/11.97 us) and submitted 0.9388x while its local geomean
    said 1.0103x. `--profile` already holds the call spans, so it prints the shape's published bar and the bar over
    the median call span with no extra run, and names the event-timer trap."""
    from types import SimpleNamespace

    task = SimpleNamespace(exec_mode="cold", is_graph=lambda shape: False, directory=tmp_path,
                           timed_shapes=("v0",))
    monkeypatch.setattr(agent.brief, "reference_times",
                        lambda task: {"v0": {"bar_us": 5000.0, "starter_us": 9000.0}})
    said = []
    assert _run_profile(tmp_path, monkeypatch, task, _profile_trace(), said) == 0
    text = "\n".join(said)
    assert "[profile] published bar 5000.00 us (release run); bar / median call span 0.50x" in text, text
    assert "a CUDA-event window around a graph replay adds ~10 us of launch latency" in text, text
    record = json.loads((tmp_path / "job" / "artifacts" / "profile" / "v0" / "profile.json").read_text())
    assert record["bar_us"] == 5000.0 and record["calls"] == [{"span_us": 9999.001, "kernel_us": 0.002}]


def test_profile_without_a_published_bar_prints_no_bar_line(tmp_path, monkeypatch):
    """A task whose times.json lacks the shape's bar prints the call span and kernel table only."""
    from types import SimpleNamespace

    task = SimpleNamespace(exec_mode="cold", is_graph=lambda shape: False, directory=tmp_path,
                           timed_shapes=("v0",))
    monkeypatch.setattr(agent.brief, "reference_times", lambda task: {})
    said = []
    assert _run_profile(tmp_path, monkeypatch, task, _profile_trace(), said) == 0
    assert "published bar" not in "\n".join(said)
    record = json.loads((tmp_path / "job" / "artifacts" / "profile" / "v0" / "profile.json").read_text())
    assert record["bar_us"] is None


def test_profile_call_span_excludes_the_gap_to_the_closing_marker():
    """F330/D5: a call's time is its own first GPU op's start to its last op's end, the same span the scorer keeps
    (attribution.judge_all). The worker syncs and enqueues the closing marker after the call, so the gap between
    the last op and the closing marker (35-38 us on <node> c1_m6_kv0, 2026-12-16) is not the call's time: the window
    edge-to-edge read 87.28 us for a 48.4 us two-kernel replay and would have put the bar ratio at 0.24x instead
    of 0.43x."""
    from flybench import attribution, evaluate

    marker = lambda start: attribution.Dispatch("kernel", "spin_kernel", start, start + 1, code_object_id=2)  # noqa: E731
    trace = attribution.Trace(tuple(sorted([
        marker(0), marker(2), marker(4), marker(6),     # the two fences
        marker(999),                                    # the call opens; its window starts at 1000
        attribution.Dispatch("kernel", "first_kernel", 1000, 1001, code_object_id=1),
        attribution.Dispatch("kernel", "second_kernel", 2000, 2001, code_object_id=1),
        marker(30_000),                                 # closing marker: 28 us after the call's last op
    ], key=lambda item: (item.start_ns, item.end_ns))))
    found, _ = attribution.windows(trace, evaluate.MARKER)
    calls = agent.call_windows(found, [])
    assert len(calls) == 1
    (call,) = agent.call_times(trace, calls)
    assert call.span_us == 1.001 and call.kernel_us == 0.002, call
    assert "call time: median 1.00 us" in agent.render_call_times([call])[0]


def test_the_profile_bar_line_uses_the_median_call_span_and_skips_missing_values():
    """`render_bar_time` compares the published bar with the median call span; no bar -> no line, no window -> no
    ratio."""
    assert agent.render_bar_time(None, [agent.CallTime(span_us=100.0, kernel_us=90.0)]) == []
    assert agent.render_bar_time(0.0, [agent.CallTime(span_us=100.0, kernel_us=90.0)]) == []
    lines = agent.render_bar_time(200.0, [agent.CallTime(span_us=100.0, kernel_us=90.0),
                                          agent.CallTime(span_us=300.0, kernel_us=290.0)])
    assert lines and "published bar 200.00 us (release run); bar / median call span 1.00x" in lines[0], lines
    empty = agent.render_bar_time(200.0, [])
    assert empty and "no complete call window" in empty[0], empty


def test_time_subset_keeps_only_named_timed_shapes(tmp_path):
    task = write_task(tmp_path)
    part = agent.time_subset(task, ["v1"], 1)
    assert part.timed_shapes == ("v1",) and part.settings["timing"]["pairs"] == 1
    assert agent.time_subset(task, [], None).settings["timing"]["pairs"] == task.settings["timing"]["pairs"]


def test_time_shows_each_shapes_speedup_and_their_geometric_mean(tmp_path):
    from fixtures import run

    task = write_task(tmp_path)
    receipt, _, _ = run(task, workers={"candidate": {"ns": 800}})
    text = agent.render(task, receipt, 12.0)
    assert "geometric mean of bar/yours 1.250x" in text and "Not a score" in text
    assert "1.250" in text.splitlines()[2]


def test_time_prints_candidate_times_when_a_bar_cannot_run(tmp_path):
    import json

    from fixtures import run

    entry = json.loads(json.dumps(_external_bars("0" * 64)["v0"]))
    task = write_task(tmp_path, bars={"v0": entry, "v1": {"bar": {"side": "launch", "set_by": "production launch"},
                                                          "launch": {}, "launch_from": "production"}})
    receipt, _, _ = run(task, diagnostic=True, unavailable={"v0": "environment: missing"},
                        workers={"candidate": {"ns": 500}})
    text = agent.render(task, receipt, 12.0)
    lines = text.splitlines()
    assert "verdict: unscorable" in lines[1]
    assert any(line.startswith("v0") and "no bar" in line and "0.50" in line for line in lines), text
    assert any("unscorable: no bar for 1 of 2 shape(s)" in line for line in lines), text
    assert "geometric mean of bar/yours" not in text


def test_a_changed_bar_is_refused_after_the_workspace_is_laid_out(tmp_path, monkeypatch):
    """F93: the local --time bar is the one the workspace was laid out with, not a bars.json the agent can rewrite."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    info = agent.prepare(task, job, setup=setup, budget_s=3600)
    bars = task.directory / "bars.json"
    assert info["catalog"]["files"]["tasks/toynorm.bf16.prefill/bars.json"].startswith("sha256:")
    before = bars.read_text()
    bars.write_text(before.replace('"production launch"', '"starting code"'))
    with pytest.raises(agent.AgentError, match="bars.json"):
        agent._workspace(job)
    assert "bars.json" in (job / "artifacts" / "catalog-changed.json").read_text()
    bars.write_text(before)
    _, found = agent._workspace(job)
    assert found.task_id == task.task_id


def test_a_release_tree_staged_inside_the_workspace_is_sealed(tmp_path, monkeypatch):
    """F93: the overlay's /job/rel/flybench is made read-only after the workspace is laid out (best effort; the
    fingerprint is the proof)."""
    root = tmp_path / "job" / "rel" / "flybench"
    task = write_task(root)
    monkeypatch.setenv("FLYBENCH_ROOT", str(root))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=root / "patches")
    job = tmp_path / "job"
    try:
        info = agent.prepare(task, job, setup=setup, budget_s=3600)
        assert info["catalog_sealed"] == str(root.resolve())
        assert not (task.directory / "bars.json").stat().st_mode & 0o222
        assert not root.stat().st_mode & 0o222
        assert agent._workspace(job)[1].task_id == task.task_id
        bars = task.directory / "bars.json"
        bars.chmod(0o644)
        bars.write_text(bars.read_text().replace('"production launch"', '"starting code"'))
        with pytest.raises(agent.AgentError, match="catalog changed"):
            agent._workspace(job)
    finally:
        runner._writable(root)
def _render_with_reference(tmp_path, bar_us):
    import json

    from fixtures import run

    task = write_task(tmp_path)
    (task.directory / "times.json").write_text(json.dumps({
        "aa": {"geomean": 1.0, "noise": 0.01, "pairs": 1},
        "shapes": {shape: {"bar_us": bar_us.get(shape, 1.0), "starter_us": 1.0}
                   for shape in ("v0", "v1")}}))
    receipt, _, _ = run(task, workers={"candidate": {"ns": 1000}, "production": {"ns": 1000}})
    return agent.render(task, receipt, 12.0)


def test_time_calls_a_bar_faster_than_its_reference_a_stale_reference_not_contention(tmp_path):
    """F89: the bar is timed live; a bar faster than the release run's reference means times.json is stale, so the
    agent must not be told to re-run as if the node were contended."""
    text = _render_with_reference(tmp_path, {"v0": 2.0})
    assert "STALE REFERENCE: the bar runs faster here than its published reference on 1 shape(s) (v0 1.00 vs 2.00 us)" in text
    assert "no re-run is needed" in text
    assert "NODE CHECK" not in text


def test_time_calls_a_bar_slower_than_its_reference_contention_and_asks_for_a_rerun(tmp_path):
    text = _render_with_reference(tmp_path, {"v0": 0.5})
    assert "NODE CHECK: the bar runs slower here than its published reference on 1 shape(s) (v0 1.00 vs 0.50 us)" in text
    assert "re-run before deciding" in text
    assert "STALE REFERENCE" not in text


def test_time_splits_faster_and_slower_shapes_when_both_run_away(tmp_path):
    text = _render_with_reference(tmp_path, {"v0": 0.5, "v1": 2.0})
    assert "NODE CHECK: the bar runs slower here than its published reference on 1 shape(s) (v0 1.00 vs 0.50 us)" in text
    assert "STALE REFERENCE: the bar runs faster here than its published reference on 1 shape(s) (v1 1.00 vs 2.00 us)" in text


def test_a_killed_gpu_lock_holder_does_not_block_the_next_command(tmp_path):
    """F100: the lock is the flock, not the pid text: the kernel releases it when the holder dies."""
    job = tmp_path / "job"
    (job / agent.STATE).mkdir(parents=True)
    code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from flybench.agent import gpu_lock\n"
        "with gpu_lock(Path(sys.argv[1]), 'holder'):\n"
        "    print('locked', flush=True)\n"
        "    time.sleep(60)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(job)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        env={**os.environ, "PYTHONPATH": str(Path(agent.__file__).resolve().parent.parent)})
    try:
        assert child.stdout.readline().strip() == "locked"
        child.kill()
    finally:
        child.wait(timeout=10)
        child.stdout.close()
    started = time.monotonic()
    with agent.gpu_lock(job, "after kill", wait_s=1):
        pass
    assert time.monotonic() - started < 1
    assert (job / agent.STATE / "gpu.lock").read_text().split(maxsplit=1)[1].strip() == "after kill"


def test_a_killed_time_run_is_reported_instead_of_waited_on(tmp_path, monkeypatch):
    """F100: a 300 s shell kill leaves a zombie, but --wait/history must not call that run 'running' forever."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    agent.prepare(task, job, setup=setup)

    real_popen = subprocess.Popen
    children = []

    def sleepy(*args, **kwargs):
        command = args[0] if args else kwargs.get("args")
        if not any("flybench.agent" in str(part) for part in (command or [])):
            return real_popen(*args, **kwargs)
        child = real_popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(agent.subprocess, "Popen", sleepy)
    rundir = agent.start_time(job, [], None)
    child = children[0]
    try:
        record = json.loads((rundir / agent.TIME_CHILD).read_text())
        assert record["pid"] == child.pid and record["start_ticks"]
        child.kill()
        deadline = time.monotonic() + 10
        while True:
            found = agent._proc_stat(child.pid)
            if found and found[0] == "Z":
                break
            assert time.monotonic() < deadline, "the killed child never became a zombie"
            time.sleep(0.01)
        assert agent.time_child_running(rundir) is False
        said = []
        assert agent.wait_time(rundir, 10, say=said.append) == 1
        assert "no longer running" in said[-1]
        said = []
        assert agent.history(job, say=said.append) == 0
        assert "failed (process exited before summary)" in said[0]
    finally:
        child.wait(timeout=10)


def _record_time_run(job: Path, patch: bytes, geomean: float = 1.059, name: str = "1") -> Path:
    """A completed `--time` run directory on `patch`, as `time_child` writes it (`result.json` + candidate.patch)."""
    import hashlib

    rundir = job / "artifacts" / "time" / name
    rundir.mkdir(parents=True)
    (rundir / "candidate.patch").write_bytes(patch)
    (rundir / "result.json").write_text(json.dumps({
        "schema": "flybench.result/1", "verdict": "scored",
        "patch_sha256": hashlib.sha256(patch).hexdigest(),
        "speedup": {"geomean": geomean, "shapes": 2, "pairs": 1},
    }) + "\n")
    return rundir


def test_a_tree_edited_after_the_last_time_run_warns_that_it_is_not_timed(tmp_path, monkeypatch, capfd):
    """F244: a submitted candidate quoted the geomean of a 25,091 B tree after editing the tree to 25,134 B. --quick, --diff and
    --history must name both patches when they differ; the warning is a diagnostic, never a gate."""
    import hashlib

    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    info = agent.prepare(task, job, setup=setup, budget_s=3600)
    monkeypatch.setattr(agent.sandbox, "gpu_access_problem", lambda *args, **kwargs: None)
    monkeypatch.setattr(agent.sandbox, "space_problem", lambda *args, **kwargs: None)
    monkeypatch.setattr(agent, "check", lambda *args, **kwargs: {
        "seed": 0, "shapes": {}, "results": {}, "failed": [], "flaky": []})

    # No completed --time run yet: there is no earlier tree to warn about.
    assert agent.main(["--job", str(job), "--quick"]) == 0
    assert "last --time measured patch" not in capfd.readouterr().out

    timed_patch = agent.patch_of(job, info)
    rundir = _record_time_run(job, timed_patch)
    timed_sha = json.loads((rundir / "result.json").read_text())["patch_sha256"]

    # The current tree is still the timed tree: no warning.
    assert agent.main(["--job", str(job), "--quick"]) == 0
    assert "last --time measured patch" not in capfd.readouterr().out

    # Edit one line after the run, as a submitted candidate did after run 12.
    (job / "repo" / "kernels" / "norm" / "toy.py").write_text("def build(N):\n    return 1\n")
    current_sha = hashlib.sha256(agent.patch_of(job, info)).hexdigest()
    warning = (f"[time] WARNING: last --time measured patch {timed_sha[:8]} (geomean 1.059x); current tree "
               f"{current_sha[:8]} is not timed")

    assert agent.main(["--job", str(job), "--quick"]) == 0
    assert warning in capfd.readouterr().out
    assert agent.main(["--job", str(job), "--history"]) == 0
    assert warning in capfd.readouterr().out
    assert agent.main(["--job", str(job), "--diff"]) == 0
    captured = capfd.readouterr()
    assert warning in captured.err, "the diff's warning goes to stderr so the patch on stdout stays clean"
    assert "+    return 1" in captured.out


def test_a_failed_visible_test_is_an_advisory_not_a_refusal(tmp_path, monkeypatch, capsys):
    """F151/D1: the no-flag run reports a failed self-test as an advisory; the exit code follows the timed checks."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    agent.prepare(task, job, setup=setup, budget_s=3600)
    monkeypatch.setattr(agent.sandbox, "gpu_access_problem", lambda *args, **kwargs: None)
    monkeypatch.setattr(agent.sandbox, "space_problem", lambda *args, **kwargs: None)
    monkeypatch.setattr(agent.runner, "run_visible_tests",
                        lambda *args, **kwargs: {"passed": 0, "failed": 1, "skipped": 0})

    def checked(task, tree, table, seed, repeat=1, say=print):
        return {"seed": seed, "shapes": table, "results": {}, "failed": [], "flaky": []}

    monkeypatch.setattr(agent, "check", checked)
    assert agent.main(["--job", str(job)]) == 0
    output = capsys.readouterr().out
    assert "advisory: the visible self-test failed" in output and "would refuse" not in output

    monkeypatch.setattr(agent, "check", lambda *args, **kwargs: {
        "seed": 0, "shapes": {}, "results": {}, "failed": ["check:v0:0:0"], "flaky": []})
    assert agent.main(["--job", str(job)]) == 1


def test_the_submission_drops_profiler_output_left_in_the_repo(tmp_path, monkeypatch, capfd):
    """F267: `rocprofv3` run from `/job/repo` writes `.rocprofv3/` into the tree, and `/job/evaluate --diff` used to
    make those GIT binary blobs part of the submission. The submission now keeps only the task's kernel subtree, and
    the drop is named on stderr (stdout stays the clean patch the harness scores)."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    info = agent.prepare(task, job, setup=setup, budget_s=3600)
    (job / "repo/kernels/norm/toy.py").write_text("def build(N):\n    return 1\n")
    (job / "repo/.rocprofv3").mkdir()
    (job / "repo/.rocprofv3/19375-19376-counter_values.dat").write_bytes(b"\0\1binary\0" * 100)
    (job / "repo/tests/kernels/test_scratch.py").write_text("def test_scratch():\n    assert True\n")

    patch = agent.patch_of(job, info)
    assert b"+    return 1" in patch
    assert b".rocprofv3" not in patch and b"test_scratch.py" not in patch
    assert (job / ".flybench/candidate.patch").read_bytes() == patch, "the saved submission is the filtered patch"

    assert agent.main(["--job", str(job), "--diff"]) == 0
    captured = capfd.readouterr()
    assert ".rocprofv3/19375-19376-counter_values.dat (binary)" in captured.err
    assert "tests/kernels/test_scratch.py (outside_subtree)" in captured.err
    assert "profiler output belongs under /tmp" in captured.err
    assert ".rocprofv3" not in captured.out and "+    return 1" in captured.out


def test_a_tree_that_changed_only_outside_the_subtree_submits_an_empty_diff(tmp_path, monkeypatch, capfd):
    """F267: a scratch file is no submission: --diff prints nothing (the evaluator reads `unchanged`) and says why."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    agent.prepare(task, job, setup=setup, budget_s=3600)
    (job / "repo/.rocprofv3").mkdir()
    (job / "repo/.rocprofv3/20052-20053-counter_values.dat").write_bytes(b"\0\1binary\0")

    assert agent.patch_of(job, agent._workspace(job)[0]) == b""
    assert (job / ".flybench/candidate.patch").read_bytes() == b""
    assert agent.main(["--job", str(job), "--diff"]) == 0
    captured = capfd.readouterr()
    assert captured.out == ""
    assert "20052-20053-counter_values.dat (binary)" in captured.err


def test_a_time_run_keeps_the_evaluator_logs_beside_its_result(tmp_path, monkeypatch):
    """The detached `--time` run removes its scratch tree; its children's logs (the stacks a no-reply timeout dumps)
    stay in the run directory as `logs.tar.gz`, so the next hang is diagnosable from the job artifacts."""
    import hashlib
    import tarfile

    from flybench import score

    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    agent.prepare(task, job, setup=setup)
    rundir = job / "artifacts" / "time" / "1"
    rundir.mkdir(parents=True)
    patch = b"diff --git a/kernels/norm/toy.py b/kernels/norm/toy.py\n"
    (rundir / "candidate.patch").write_bytes(patch)
    (rundir / "request.json").write_text(json.dumps({"shapes": [], "pairs": None}) + "\n")

    def failed_evaluation(self, patch, time_empty=False):
        (self.setup.scratch / "logs").mkdir(parents=True, exist_ok=True)
        (self.setup.scratch / "logs" / "candidate-0.log").write_text("worker stderr with stacks\n")
        return score.Receipt(task=self.task.task_id, verdict="unscorable",
                             reason="evaluator: ProcessError: run: no reply within 360s",
                             patch_sha256=hashlib.sha256(patch).hexdigest()), {}

    monkeypatch.setattr(runner.Runner, "evaluate", failed_evaluation)
    assert agent.time_child(job, rundir) == 0
    assert "run: no reply within 360s" in (rundir / "summary.txt").read_text()
    with tarfile.open(rundir / "logs.tar.gz") as archive:
        assert archive.getnames() == ["candidate-0.log"]
        assert b"worker stderr with stacks" in archive.extractfile("candidate-0.log").read()


def _time_limit_passed(job: Path, seconds_ago: float = 1.0) -> None:
    """Move the workspace's recorded time limit into the past (the harness budget ran out)."""
    path = job / agent.STATE / "workspace.json"
    info = json.loads(path.read_text())
    info["deadline"] = time.time() - seconds_ago
    path.write_text(json.dumps(info, indent=1) + "\n")


def _time_rundir(job: Path, patch: bytes = b"") -> Path:
    rundir = job / "artifacts" / "time" / "1"
    rundir.mkdir(parents=True, exist_ok=True)
    (rundir / "candidate.patch").write_bytes(patch)
    (rundir / "request.json").write_text(json.dumps({"shapes": [], "pairs": None}) + "\n")
    return rundir


def test_the_workspace_time_limit_refuses_new_gpu_runs_and_keeps_diff_and_history(tmp_path, monkeypatch, capfd):
    """F295: a submitted candidate's setsid'ed `./evaluate --time --pairs 1` outlived the 7,200 s budget and held the card
    beside the harness's own final evaluation. `flybench workspace --budget-s N` records the harness's limit as
    `deadline`; after it no GPU run starts, while `--diff` and `--history` still work."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    info = agent.prepare(task, job, setup=setup, budget_s=3600)
    assert info["deadline"] is not None
    (job / "repo" / "kernels" / "norm" / "toy.py").write_text("def build(N):\n    return 1\n")
    _time_limit_passed(job)
    monkeypatch.setattr(agent.sandbox, "gpu_access_problem", lambda *args, **kwargs: None)
    monkeypatch.setattr(agent.sandbox, "space_problem", lambda *args, **kwargs: None)
    for argv in (["--quick"], ["--time"], ["--profile", "--shape", "v0"], []):
        assert agent.main(["--job", str(job), *argv]) == 2, argv
        assert "the workspace's time limit passed" in capfd.readouterr().err, argv
    assert agent.main(["--job", str(job), "--diff"]) == 0
    captured = capfd.readouterr()
    assert "+    return 1" in captured.out and "time limit" not in captured.err
    assert agent.main(["--job", str(job), "--history"]) == 0


def test_no_time_limit_refuses_nothing(tmp_path, monkeypatch):
    """A workspace laid out without `--budget-s` has no deadline recorded and keeps the old behaviour."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    info = agent.prepare(task, job, setup=setup)
    assert info["deadline"] is None and agent.workspace_deadline(job) is None
    assert agent.deadline_passed(job) is None
    with agent.workspace_alarm(None):
        pass


def test_a_time_run_at_the_workspace_time_limit_writes_a_summary_not_a_result(tmp_path, monkeypatch):
    """F295: a `--time` run whose workspace time limit has passed stops without evaluating and leaves no
    result.json for the harness or an analyzer to read as a measurement."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    agent.prepare(task, job, setup=setup, budget_s=3600)
    _time_limit_passed(job)
    rundir = _time_rundir(job)
    calls = []
    monkeypatch.setattr(runner.Runner, "evaluate", lambda *args, **kwargs: calls.append(1))
    assert agent.time_child(job, rundir) == 1
    assert calls == [], "no evaluation is started after the workspace's time limit"
    summary = (rundir / "summary.txt").read_text()
    assert summary.startswith("[time] stopped:") and "time limit passed" in summary
    assert not (rundir / "result.json").exists()
    said = []
    assert agent.history(job, say=said.append) == 0
    assert "stopped at the workspace time limit" in said[0]


def test_a_time_run_still_going_at_the_workspace_time_limit_stops_without_a_result(tmp_path, monkeypatch):
    """F295: the alarm at `workspace.json`'s deadline unwinds a run that is still going (the evaluator's cleanup
    ends its workers and oracle with it) and no result.json is written."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    agent.prepare(task, job, setup=setup, budget_s=3600)
    path = job / agent.STATE / "workspace.json"
    info = json.loads(path.read_text())
    info["deadline"] = time.time() + 1
    path.write_text(json.dumps(info, indent=1) + "\n")
    rundir = _time_rundir(job)
    entered = []

    def slow(self, patch, time_empty=False):
        entered.append(time.monotonic())
        time.sleep(30)
        return None, {}

    monkeypatch.setattr(runner.Runner, "evaluate", slow)
    started = time.monotonic()
    assert agent.time_child(job, rundir) == 1
    elapsed = time.monotonic() - started
    assert entered and elapsed < 10, elapsed
    summary = (rundir / "summary.txt").read_text()
    assert summary.startswith("[time] stopped:") and "time limit passed" in summary
    assert not (rundir / "result.json").exists()


def test_a_receipt_returned_after_the_workspace_time_limit_is_not_installed(tmp_path, monkeypatch):
    """F295: `Runner.evaluate` turns an exception into a receipt; a run whose deadline passed while it was going
    must still not install that receipt as the run's result."""
    import hashlib

    from flybench import score

    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    agent.prepare(task, job, setup=setup, budget_s=3600)
    path = job / agent.STATE / "workspace.json"
    info = json.loads(path.read_text())
    info["deadline"] = time.time() + 0.3
    path.write_text(json.dumps(info, indent=1) + "\n")
    rundir = _time_rundir(job)

    def late(self, patch, time_empty=False):
        time.sleep(0.6)
        return score.Receipt(task=self.task.task_id, verdict="scored", reason="late",
                             patch_sha256=hashlib.sha256(patch).hexdigest(),
                             speedup={"geomean": 1.5, "shapes": 2, "pairs": 1}), {}

    monkeypatch.setattr(runner.Runner, "evaluate", late)
    assert agent.time_child(job, rundir) == 1
    assert (rundir / "summary.txt").read_text().startswith("[time] stopped:")
    assert not (rundir / "result.json").exists()


def test_a_time_run_before_the_workspace_time_limit_still_writes_its_result(tmp_path, monkeypatch):
    """The limit stops only a run that is still going at it: a run that finishes inside the workspace writes its
    result as before."""
    import hashlib

    from flybench import score

    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    agent.prepare(task, job, setup=setup, budget_s=3600)
    rundir = _time_rundir(job)

    def ok(self, patch, time_empty=False):
        return score.Receipt(task=self.task.task_id, verdict="scored", reason="ok",
                             patch_sha256=hashlib.sha256(patch).hexdigest(),
                             speedup={"geomean": 1.5, "shapes": 2, "pairs": 1}), {}

    monkeypatch.setattr(runner.Runner, "evaluate", ok)
    assert agent.time_child(job, rundir) == 0
    result = json.loads((rundir / "result.json").read_text())
    assert result["verdict"] == "scored" and result["speedup"]["geomean"] == 1.5
    assert "geometric mean of bar/yours 1.500x" in (rundir / "summary.txt").read_text()


def test_a_quick_check_still_going_at_the_workspace_time_limit_stops(tmp_path, monkeypatch, capfd):
    """F295: the limit also stops a foreground `--quick` that is still going at it."""
    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    agent.prepare(task, job, setup=setup, budget_s=3600)
    path = job / agent.STATE / "workspace.json"
    info = json.loads(path.read_text())
    info["deadline"] = time.time() + 1
    path.write_text(json.dumps(info, indent=1) + "\n")
    monkeypatch.setattr(agent.sandbox, "gpu_access_problem", lambda *args, **kwargs: None)
    monkeypatch.setattr(agent.sandbox, "space_problem", lambda *args, **kwargs: None)
    stopped = []

    def slow(task, tree, table, seed, repeat=1, say=print):
        stopped.append(time.monotonic())
        time.sleep(30)

    monkeypatch.setattr(agent, "check", slow)
    started = time.monotonic()
    assert agent.main(["--job", str(job), "--quick"]) == 2
    assert stopped and time.monotonic() - started < 10
    assert "time limit passed" in capfd.readouterr().err
