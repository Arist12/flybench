"""The package audit and the run verifier must stay distinct, including in standalone exports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from flybench import replay as replay


ROOT = Path(replay.__file__).resolve().parent / "replay_data"
KEYS = ("deepseek", "qwen", "kimi", "minimax")


def cli(*args, one=None, expect=True):
    cmd = [sys.executable, "-IBS", one / "replay.py"] if one else [sys.executable, "-BS", "-m", "flybench", "replay"]
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "FLYBENCH_ROOT", "PYTHONHOME"}}
    p = subprocess.run([*cmd, *args], cwd=one or ROOT.parent.parent, env=env, capture_output=True, text=True)
    assert p.returncode == (0 if expect else 1), (p.stdout, p.stderr)
    if "--json" in args:
        doc = json.loads(p.stdout)
        assert doc["ok"] is expect and doc["profile"] == "fresh"
        if not expect:
            assert "error" in doc and "results" not in doc
        return doc


def test_check_has_no_score():
    doc = cli("check", "--json")
    assert doc["scope"] == "package" and doc["results"] == [] and doc["gpu_runs_verified"] == 0
    assert doc["shapes"] == 7 and set(doc["tasks"]) == set(KEYS)
    assert set(cli("list", "--json")["tasks"]) == set(KEYS)
    for path in ROOT.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        assert path.suffix == ".py" or path.name in {"catalog.json", "task.json", "LICENSE", "LICENSE.aiter"}
        if path.suffix == ".json":
            assert not any(k in path.read_text() for k in (
                "recorded_runs", "short_replay", "standard_load", "integrated_run", "evidence", "started_unix"))


@pytest.mark.parametrize("key", KEYS)
def test_standalone(tmp_path, key):
    one = tmp_path / "standalone 任务" / key
    info = cli("export", key, "--out", one, "--json")
    doc = cli("check", "--json", one=one)
    assert doc["tasks"] == [key] and doc["results"] == []
    cli("verify", "--json", one=one, expect=False)
    cli("verify", key, "--json", expect=False)
    cli("export", key, "--out", one, "--json", expect=False)
    cli("start", "--out", one / "bad", one=one, expect=False)
    cli("start", "--out", tmp_path / "edit", one=one)
    cli("controls", "--out", tmp_path / "controls", one=one)
    assert replay.digest(tmp_path / "edit") == replay.digest(tmp_path / "controls/unchanged")
    assert len({replay.digest(d) for d in (tmp_path / "controls").iterdir()}) == 5
    archive = tmp_path / "task.tar.gz"
    gz = cli("export", key, "--out", archive, "--json")
    assert gz["inventory_sha256"] == info["inventory_sha256"]
    with tarfile.open(archive) as tar:
        assert len(tar.getmembers()) == gz["files"]
        for file in tar:
            prefix, name = file.name.split("/", 1)
            assert prefix == f"flybench-{key}-{replay.VERSION}"
            assert file.isfile() and tar.extractfile(file).read() == (one / name).read_bytes()
    (one / "replay" / "tasks" / key / "cpu_check.py").unlink()
    cli("check", "--json", one=one, expect=False)


@pytest.mark.parametrize("kind", ["drop-task", "foreign-schema", "extra-data", "changed-source", "symlink"])
def test_inventory_fails_closed(tmp_path, kind):
    root = tmp_path / "data"
    shutil.copytree(ROOT, root)
    catalog = replay.read(root / "catalog.json")
    if kind == "drop-task":
        del catalog["tasks"]["kimi"]
        shutil.rmtree(root / "tasks/kimi")
        (root / "catalog.json").write_text(json.dumps(catalog))
    if kind == "foreign-schema":
        catalog["schema"] = "flybench.replay/1"
        (root / "catalog.json").write_text(json.dumps(catalog))
    if kind == "extra-data":
        (root / "tasks/qwen/result.json").write_text("{}")
    if kind == "changed-source":
        (root / "tasks/kimi/side.py").write_text("# changed")
    if kind == "symlink":
        (root / "tasks/qwen/link").symlink_to("side.py")
    with pytest.raises(ValueError):
        replay.catalog(root)


def synthetic_outputs(kit, task, row):
    """Create deliberately artificial records in memory for the six-step launcher test."""
    fixture = kit / "summarize_selftest.py"
    code = "import sys,json,runpy; print(json.dumps(runpy.run_path(sys.argv[1])['load']()[0]))"
    docs = json.loads(subprocess.check_output([sys.executable, "-IBS", "-c", code, fixture]))
    info = docs["candidate-1"]
    info["candidate"]["tree_sha256"] = row["starter_sha256"]
    entry = info["entry_file"]
    symbols = {p["id"]: p.get("starter_symbol", "example") for p in task["points"]}
    compiled = [dict(module_file=entry, code_file=entry, kernels=sorted(set(symbols.values())))]
    info["compiled"] = compiled
    trace = docs.pop("report")
    tracer = task.get("tracer", {})
    doc = dict(tracer=tracer.get("tool", "rocprofv3"), candidate=info["candidate"], side="candidate",
               points=[dict(id=p["id"], kernel=p["kernel"]) for p in task["points"]],
               windows=["flush", *symbols], calls=20, entry_file=entry, compiled=compiled,
               **{k: tracer[k] for k in ("sync_after_each_call", "warmups_before_profile") if k in tracer})
    trace["candidate"].update(candidate=info["candidate"], entry_file=entry, flush_dispatches=1,
                              flush=["reduce_kernel"], compiled_from_candidate=sorted(set(symbols.values())),
                              points={k: dict(why=[], ok=True, calls=20, dispatches_per_call=[1],
                                              call_kernels=[v]) for k, v in symbols.items()})
    docs["check-1"]["candidate"] = info["candidate"]
    for i, stage in enumerate(replay.STAGES):
        if stage in docs:
            docs[stage]["started_unix"] = 2 * i + 1.5
    return docs, doc, trace


@pytest.mark.parametrize("key", KEYS)
def test_mocked_launcher_and_verification(monkeypatch, tmp_path, key):
    """No container or GPU is used. Exercise the host protocol with dummy records."""
    row = replay.catalog(ROOT)[key]
    kit, task = replay.adapter(ROOT, key, row)
    clean = tmp_path / "kit"
    shutil.copytree(kit, clean, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    out = tmp_path / "run"
    docs, doc, report = synthetic_outputs(clean, task, row)
    # Trace maps have no order. Different points can share symbols or emit several dispatches.
    windows = report["candidate"]["points"]
    report["candidate"]["points"] = dict(reversed(windows.items()))
    for index, window in enumerate(windows.values()):
        name, = window["call_kernels"]
        names = [name + "_17"]
        if key == "deepseek" and index == 0:
            names.extend([name + "_9", name + "_17"])
        window.update(call_kernels=names, dispatches_per_call=[len(names)])
    actual = subprocess.run
    seen = []

    def mock_container(cmd, **kwargs):
        if cmd[0] != "docker":
            return actual(cmd, **kwargs)
        assert cmd[3:5] == ["--network", "none"]
        assert task["deployment"]["image"] in cmd
        name = Path(kwargs["stdout"].name).relative_to(out).as_posix()
        seen.append(name)
        if name == "cpu_check.txt":
            payload = "RESULT: PASS"
        elif name == "trace-1/doc.json":
            relative = "kernel_trace.csv" if "tracer" in task else "prof/test_kernel_trace.csv"
            path = out / "trace-1" / relative
            path.parent.mkdir(exist_ok=True)
            path.write_text("mock")
            payload = json.dumps(doc)
        elif name == "trace-1/read.txt":
            (out / "trace-1/report.json").write_text(json.dumps(report))
            payload = "mock"
        else:
            payload = json.dumps(docs[Path(name).stem])
        kwargs["stdout"].write(payload.encode())

    clock = iter(range(1, 13))
    with monkeypatch.context() as patch:
        patch.setattr(replay, "time", SimpleNamespace(time=lambda: next(clock)))
        patch.setattr(subprocess, "run", mock_container)
        replay.launch(clean, task, out, clean / "starter", "renderD128")
    assert seen == ["cpu_check.txt", "bar-1.json", "candidate-1.json", "check-1.json", "trace-1/doc.json",
                    "trace-1/read.txt", "bar-2.json"]
    result = cli("verify", key, "--out", out, "--json")
    assert result["results"][0]["source"] == "supplied" and result["results"][0]["score"] == 1
    points = result["results"][0]["points"]
    assert len(points) == len(task["points"])
    for item, point in zip(points, task["points"]):
        assert item["shape"] == point["shape"] and item["id"] == point["id"]
        assert item["deployment_kernel"] == item["kernel"] == point["kernel"]
        assert item["candidate_trace"] == {
            "window": point["id"], "calls": 20, "matched_against": "trace_and_timing_compiles",
            "symbols": windows[point["id"]]["call_kernels"],
        }
    one = tmp_path / "standalone"
    cli("export", key, "--out", one, "--json")
    assert cli("verify", "--out", out, "--json", one=one) == result
    req = replay.read(out / "request.json")
    for field in ("schema", "records_sha256"):
        (out / "request.json").write_text(json.dumps({k: v for k, v in req.items() if k != field}))
        cli("verify", key, "--out", out, "--json", expect=False)
    (out / "request.json").write_text(json.dumps(req))
    (out / "trace-1/report.json").write_text(json.dumps(report) + "\n")
    cli("verify", key, "--out", out, "--json", expect=False)
    first = windows[task["points"][0]["id"]]
    original = first.copy()
    for changes in (dict(calls=19), dict(call_kernels=["foreign"], dispatches_per_call=[1]),
                    dict(call_kernels=dict.fromkeys(original["call_kernels"][:1]), dispatches_per_call=[1])):
        first.update(original, **changes)
        (out / "trace-1/report.json").write_text(json.dumps(report))
        req["records_sha256"] = replay.record_digest(out)
        (out / "request.json").write_text(json.dumps(req))
        cli("verify", key, "--out", out, "--json", expect=False)
