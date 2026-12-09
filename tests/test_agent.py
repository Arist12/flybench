
import pytest

from fixtures import write_task
from flybench import agent, brief, runner


def _flydsl(tmp_path):
    tree = tmp_path / "flydsl"
    (tree / "kernels" / "norm").mkdir(parents=True)
    (tree / "kernels" / "norm" / "toy.py").write_text("def build(N):\n    return None\n")
    (tree / "tests" / "kernels").mkdir(parents=True)
    (tree / "tests" / "kernels" / "test_toy.py").write_text("def test_toy():\n    assert True\n")
    (tree / runner.STAMP).write_text("0" * 40 + "\n")
    (tree / ".claude" / "skills").mkdir(parents=True)
    (tree / "CLAUDE.md").write_text("maintainer rules\n")
    return tree


def test_the_workspace_holds_the_brief_the_tree_and_the_tool(tmp_path, monkeypatch):
    task = write_task(tmp_path)
    (task.directory / "served-routing.json").write_text('{"schema": "shapecap.served-routing/1"}\n')
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=_flydsl(tmp_path), patches=tmp_path / "patches")
    job = tmp_path / "job"
    info = agent.prepare(task, job, setup=setup, budget_s=3600)
    assert (job / "repo" / "kernels" / "norm" / "toy.py").is_file() and (job / "repo" / ".git").is_dir()
    assert not (job / "repo" / ".claude").exists() and not (job / "repo" / "CLAUDE.md").exists()
    text = (job / "TASK.md").read_text()
    assert len(text.encode()) <= brief.BRIEF_LIMIT and "Time limit set by the harness: 60 minutes" in text and "|v0|" in text
    assert (job / "SUMMARY.md").is_file() and (job / "evaluate").stat().st_mode & 0o111
    assert (job / "bench" / "task.py").is_file() and info["task"] == task.task_id
    assert not (job / "bench" / "served-routing.json").exists(), "MoE routing profiles are not part of the harness"
    (job / "repo" / "kernels" / "norm" / "toy.py").write_text("def build(N):\n    return 1\n")
    patch = agent.patch_of(job, info)
    assert b"+    return 1" in patch and b"tests/" not in patch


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


def test_profile_skips_the_harnesss_input_generation_windows():
    """The profile reads the call windows only: a generation window between the fences and the first call is the
    harness's, not a call."""
    from flybench import attribution

    windows = [attribution.Window(index, 0, 10) for index in range(5)]
    assert [window.index for window in agent.call_windows(windows, [2, 4])] == [3]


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
