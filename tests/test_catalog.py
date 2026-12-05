import ast
import hashlib
import json

import pytest

from fixtures import task_json, write_task
from flybench import bars, brief, catalog, paths


def test_every_shipped_task_loads_with_its_bars_patches_and_a_short_brief():
    tasks = catalog.load_all()
    assert len(tasks) >= 20
    for task in tasks:
        table = bars.load(task)
        assert table is not None and set(table.entries) == set(task.timed_shapes)
        for item in task.stock_patches:
            raw = (paths.patches() / item["file"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == item["sha256"], (task.task_id, item["file"])
        text = brief.task_md(task, budget_s=7200)
        assert len(text.encode()) <= brief.BRIEF_LIMIT, task.task_id
        assert 1 <= len(task.timed_shapes) <= 12
        assert all((entry.get("bar") or {}).get("side") in bars.SIDES for entry in table.entries.values())
        if task.op not in ("rmsnorm", "add-rmsnorm", "moe-reduce", "topk"):
            assert task.exec_mode == ("cold-graph" if task.scenario == "decode" else "cold-eager"), task.task_id
        raw = json.dumps(task.raw)
        assert '"share"' not in raw and '"weights"' not in raw and '"hot"' not in raw
        assert all(path.startswith(tuple(task.subtree)) for path in task.editable)


def test_a_task_with_production_launches_takes_them_in_prepare():
    for task in catalog.load_all():
        launches = [entry for entry in bars.load(task).launches.values() if entry]
        tree = ast.parse((task.directory / "task.py").read_text())
        prepare = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "prepare")
        names = [arg.arg for arg in prepare.args.args + prepare.args.kwonlyargs]
        assert not launches or "launch" in names, task.task_id


def test_a_task_id_names_op_format_and_scenario(tmp_path):
    with pytest.raises(catalog.CatalogError, match="<op>.<format>.<scenario>"):
        write_task(tmp_path, task_json(id="norm.toy"))
    with pytest.raises(catalog.CatalogError, match="scenario"):
        write_task(tmp_path, task_json(id="toynorm.bf16.verify"))


def test_editable_files_stay_under_kernels(tmp_path):
    with pytest.raises(catalog.CatalogError, match="under kernels/"):
        write_task(tmp_path, task_json(editable=["tests/kernels/test_toy.py"]))


def test_timed_shapes_must_be_visible_and_inside_the_subtree(tmp_path):
    raw = task_json()
    raw["shapes"]["timed"] = ["v0", "x9"]
    with pytest.raises(catalog.CatalogError, match="not visible shapes"):
        write_task(tmp_path, raw)
    with pytest.raises(catalog.CatalogError, match="subtree"):
        write_task(tmp_path, task_json(subtree=["kernels/gemm/"]))


def test_bars_must_cover_the_timed_shapes(tmp_path):
    task = write_task(tmp_path, bars={"v0": {"source": "starter", "R": 1, "launch": None}})
    with pytest.raises(bars.BarsError, match="no bar entry"):
        bars.load(task)


def test_the_release_check_holds_the_validation_record_and_documents_to_the_tasks(tmp_path):
    from flybench import cli

    task = write_task(tmp_path)
    (tmp_path / "docs").mkdir()
    record = {"aa": {"rows": [{"task": task.task_id, "result": "pass", "timed": 2}]}}
    (tmp_path / "docs" / "validation.json").write_text(json.dumps(record))
    (tmp_path / "README.md").write_text("flybench\n")
    (tmp_path / "BENCHMARK_CARD.md").write_text("digest: sha256:0123\n")
    assert cli.release_documents(tmp_path, [task]) == []
    record["aa"]["rows"][0]["timed"] = 1
    (tmp_path / "docs" / "validation.json").write_text(json.dumps(record))
    (tmp_path / "BENCHMARK_CARD.md").write_text("digest: IMAGE_DIGEST\n")
    problems = cli.release_documents(tmp_path, [task])
    assert any("records 1 timed shapes" in item for item in problems)
    assert any("BENCHMARK_CARD.md: the placeholder IMAGE_DIGEST" in item for item in problems)
    record["aa"]["rows"] = []
    (tmp_path / "docs" / "validation.json").write_text(json.dumps(record))
    assert any(f"no release gate (aa) row for {task.task_id}" in item
               for item in cli.release_documents(tmp_path, [task]))


def test_the_release_check_couples_environments_only_to_external_bars(tmp_path, monkeypatch, capsys):
    from flybench import cli, report

    def external(name):
        return {"source": "external", "R": 1, "launch": None,
                "external": {"callable": "external_toy", "library": "hip",
                             "environment": {"name": name, "manifest": "a" * 64}},
                "bar": {"side": "external", "set_by": "production kernel", "library": "hip"}}

    # v0's bar is the starting code: the production kernel its entry keeps (env-a) never runs
    stale = {**external("env-a"), "launch": {}, "launch_from": "starter",
             "bar": {"side": "launch", "set_by": "starting code"}}
    task = write_task(tmp_path, bars={"v0": stale, "v1": external("env-b")})
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "environments.json").write_text(json.dumps({"environments": {"env-b": {"tasks": []}}}))
    (task.directory / "times.json").write_text(json.dumps(
        {"shapes": {shape: {"bar_us": 1.0, "check_us": 1.0} for shape in task.timed_shapes}}))
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(report, "check", lambda root=None: [])
    assert cli.main(["check"]) == 1
    out = capsys.readouterr().out
    assert "v1: docker/environments.json does not list the task under env-b" in out
    assert "env-a" not in out and "validation.json is missing" in out
