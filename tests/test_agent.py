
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
    (job / "repo" / "kernels" / "norm" / "toy.py").write_text("def build(N):\n    return 1\n")
    patch = agent.patch_of(job, info)
    assert b"+    return 1" in patch and b"tests/" not in patch


def test_isa_stats_read_llvm_kernel_info():
    text = ("k:\n; NumVgprs: 128\n; NumAgprs: 64\n; NumSgprs: 40\n; ScratchSize: 0\n; LDSByteSize: 32768\n"
            "; Occupancy: 2\n.end_amdhsa_kernel\n")
    assert agent.isa_stats(text) == [{"kernel": "k", "vgpr": 128, "agpr": 64, "sgpr": 40, "scratch_bytes": 0,
                                      "lds_bytes": 32768, "occupancy": 2}]


def test_time_subset_keeps_only_named_timed_shapes(tmp_path):
    task = write_task(tmp_path)
    part = agent.time_subset(task, ["v1"], 3)
    assert part.timed_shapes == ("v1",) and part.timing["pairs"] == 3


def test_time_says_a_faster_candidate_clears_the_timed_rule_without_held_out_shapes(tmp_path):
    from fixtures import run

    task = write_task(tmp_path)
    receipt, _, _ = run(task, workers={"candidate": {"ns": 700}})
    assert receipt.official is False and receipt.gate["evaluated"] is False   # an official score needs held-out shapes
    text = agent.render(task, receipt, 12.0)
    assert "these timed shapes CLEAR the rule" in text and "Not a score" in text
    slow, _, _ = run(task, workers={"candidate": {"ns": 1000}})
    assert "do NOT clear the rule" in agent.render(task, slow, 12.0)


def test_the_declared_range_is_read_from_the_tree(tmp_path):
    import pytest

    task = write_task(tmp_path)
    assert agent.dispatch_of(tmp_path, task).whole
    target = tmp_path / "repo" / task.dispatch_path
    target.parent.mkdir(parents=True)
    target.write_text('{"rules": [{"M": [1, 64]}]}')
    assert agent.dispatch_of(tmp_path, task).contains({"M": 64}) is True
    target.write_text('{"rules": [{"Q": [1, 64]}]}')
    with pytest.raises(agent.AgentError):
        agent.dispatch_of(tmp_path, task)
