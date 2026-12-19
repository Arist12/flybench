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
        assert 1 <= len(task.timed_shapes) <= 200
        assert all((entry.get("bar") or {}).get("side") in bars.SIDES for entry in table.entries.values())
        assert task.exec_mode == ("cold" if task.phases else catalog.exec_mode_for(task.scenario)), task.task_id
        raw = json.dumps(task.raw)
        assert '"share"' not in raw and '"weights"' not in raw and '"hot"' not in raw
        assert all(path.startswith(tuple(task.subtree)) for path in task.editable)


def test_a_task_records_a_gate_exception_with_its_reason(tmp_path):
    """A task whose starting code wraps a per-call workspace pool records `concurrency.pool_wrap` with the reason;
    the parser accepts a non-empty reason and refuses an empty one or a field outside the allowlist."""
    task = write_task(tmp_path, task_json(concurrency={"pool_wrap": "the starting pool wraps at capture 5"}))
    assert task.concurrency == {"pool_wrap": "the starting pool wraps at capture 5"}
    assert write_task(tmp_path / "empty", task_json(concurrency={})).concurrency == {}
    for bad in ({"pool_wrap": ""}, {"pool_wrap": "  "}, {"pool_wrap": 1}, {"other": "x"}):
        with pytest.raises(catalog.CatalogError):
            write_task(tmp_path / "bad", task_json(concurrency=bad))


def test_a_task_with_production_launches_takes_them_in_prepare():
    for task in catalog.load_all():
        launches = [entry for entry in bars.load(task).launches.values() if entry]
        tree = ast.parse((task.directory / "task.py").read_text())
        prepare = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "prepare")
        names = [arg.arg for arg in prepare.args.args + prepare.args.kwonlyargs]
        assert not launches or "launch" in names, task.task_id


def test_same_code_covers_the_starting_codes_own_launch():
    """The starting code's default launch is production's launch where production dispatches the task's own kernel,
    so the unchanged starting code as the candidate is the same code as such a bar (F68)."""
    assert bars.same_code({"bar": {"side": "launch"}, "launch_from": "starter", "launch": {}})
    assert bars.same_code({"bar": {"side": "launch"}, "launch_from": "production", "launch": {"block_m": 32}})
    assert not bars.same_code({"bar": {"side": "external"}, "launch_from": "production", "launch": {}})
    assert not bars.same_code(None)


def test_a_tuned_gemm_starter_starts_from_the_production_launch():
    """F68: where a shape's bar is production's launch on the task's own kernel, the starting code starts from that
    row, so a submission that only copies production's row is no gain."""
    found = 0
    for task in catalog.load_all():
        table = bars.load(task)
        production = {shape: dict(entry["launch"]) for shape, entry in table.entries.items()
                      if (entry.get("bar") or {}).get("side") == "launch"
                      and entry.get("launch_from") == "production" and entry.get("launch")}
        tree = ast.parse((task.directory / "task.py").read_text())
        assign = next((node for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == "PRODUCTION_LAUNCH"
                               for target in node.targets)), None)
        if assign is None:
            continue
        rows = {tuple(key): value for key, value in ast.literal_eval(assign.value).items()}
        for shape, launch in production.items():
            params = task.params(shape)
            key = (int(params["M"]), int(params["N"]), int(params["K"]))
            assert rows.get(key) == launch, f"{task.task_id}.{shape}: the starter launch is not production's"
            found += 1
    assert found >= 10  # the shapes whose bar is production's launch across the 0.2.0 tuned-GEMM tasks


def _external_bar(library="triton"):
    return {"bar": {"side": "external", "set_by": "production kernel", "library": library},
            "external": {"callable": "external_toy", "library": library,
                         "environment": {"name": "toy-env", "manifest": "0" * 64}}}


STARTER_BAR = {"bar": {"side": "launch", "set_by": "starting code", "library": "flydsl"},
               "launch": {}, "launch_from": "starter"}


def _brief_times(task, rows):
    (task.directory / "times.json").write_text(json.dumps({"shapes": rows}))


def test_an_adoption_brief_names_production_as_the_bar_where_production_sets_it(tmp_path):
    """F90: 'a win is an adoption' is chosen from starter_origin, so an adoption task whose bar is production's
    kernel hides that the starting code is 25x off the bar (mla-sparse-swa prefill: 659 us triton vs 16,758 us)."""
    task = write_task(tmp_path, task_json(starter_origin="adoption"),
                      bars={"v0": _external_bar(), "v1": _external_bar()})
    _brief_times(task, {"v0": {"bar_us": 4.0, "starter_us": 100.0},
                        "v1": {"bar_us": 5.0, "starter_us": 125.0}})
    line = next(item for item in brief.task_md(task).splitlines() if item.startswith("Starting code (adoption):"))
    assert "a win is an adoption" not in line
    assert "Production's triton kernel is the bar at 4.00-5.00 us; the starting code is 25.00x slower" in line
    assert "so a win means beating production" in line
    assert "a win is an adoption" not in brief.summary_md(task)


def test_a_brief_says_the_starting_code_is_faster_where_it_runs_below_production_s_bar(tmp_path):
    """F341: the brief said 'the starting code is 0.21-0.58x slower' where the starting code's time was 0.21-0.58x
    the bar's (faster); the wording must follow the ratio's direction."""
    task = write_task(tmp_path, task_json(starter_origin="upstream"),
                      bars={"v0": _external_bar("tilelang"), "v1": _external_bar("tilelang")})
    _brief_times(task, {"v0": {"bar_us": 43.7293, "starter_us": 9.2299},
                        "v1": {"bar_us": 46.7831, "starter_us": 11.3292}})
    line = next(item for item in brief.task_md(task).splitlines() if item.startswith("Starting code (upstream):"))
    assert "the starting code is 0.21-0.24x the bar's time (faster)" in line
    assert "slower" not in line


def test_a_brief_does_not_call_a_rounded_1_00x_slower_or_faster(tmp_path):
    """The direction is read from the two decimals the phrase prints: 1.001 must not print '1.00x slower' and 0.999
    must not print '1.00x ... (faster)'."""
    task = write_task(tmp_path, task_json(starter_origin="upstream"),
                      bars={"v0": _external_bar("tilelang"), "v1": _external_bar("tilelang")})
    _brief_times(task, {"v0": {"bar_us": 100.0, "starter_us": 100.1},
                        "v1": {"bar_us": 100.0, "starter_us": 100.3}})
    line = next(item for item in brief.task_md(task).splitlines() if item.startswith("Starting code (upstream):"))
    assert "the starting code's time is 1.00x the bar's" in line
    assert "slower" not in line and "faster" not in line
    _brief_times(task, {"v0": {"bar_us": 100.3, "starter_us": 100.0},
                        "v1": {"bar_us": 100.1, "starter_us": 100.0}})
    line = next(item for item in brief.task_md(task).splitlines() if item.startswith("Starting code (upstream):"))
    assert "the starting code's time is 1.00x the bar's" in line and "faster" not in line


def test_an_adoption_brief_keeps_a_win_is_an_adoption_where_the_starter_sets_the_bar(tmp_path):
    task = write_task(tmp_path, task_json(starter_origin="adoption"),
                      bars={"v0": STARTER_BAR, "v1": STARTER_BAR})
    line = next(item for item in brief.task_md(task).splitlines() if item.startswith("Starting code (adoption):"))
    assert line.endswith("; a win is an adoption.") and "production's" not in line


def test_a_mixed_adoption_brief_names_both_bar_sides(tmp_path):
    task = write_task(tmp_path, task_json(starter_origin="adoption"),
                      bars={"v0": STARTER_BAR, "v1": _external_bar("hip")})
    _brief_times(task, {"v0": {"bar_us": 8.0, "starter_us": 8.0},
                        "v1": {"bar_us": 5.0, "starter_us": 100.0}})
    line = next(item for item in brief.task_md(task).splitlines() if item.startswith("Starting code (adoption):"))
    assert "Production's hip kernel is the bar at 5.00 us on v1; the starting code is 20.00x slower there" in line
    assert "The starting code sets the bar on the other timed shape" in line
    assert "a win is an adoption" not in line


def test_an_upstream_brief_names_production_as_the_bar_where_production_sets_it(tmp_path):
    """F200: the upstream sentence is chosen from starter_origin alone, so topk.f32.decode.deepseek-v4.1-flash said
    'a win is a change to it' while production's hip kernel set all four bars 1.23-1.28x above the starting code;
    a submitted candidate read its 0.894x as a ~13% win (official 0.8766)."""
    task = write_task(tmp_path, task_json(starter_origin="upstream"),
                      bars={"v0": _external_bar("hip"), "v1": _external_bar("hip")})
    _brief_times(task, {"v0": {"bar_us": 165.1049, "starter_us": 210.651},
                        "v1": {"bar_us": 619.4171, "starter_us": 763.3399}})
    line = next(item for item in brief.task_md(task).splitlines() if item.startswith("Starting code (upstream):"))
    assert "a win is a change to it" not in line
    assert "Production's hip kernel is the bar at 165-619 us; the starting code is 1.23-1.28x slower" in line
    assert "so a win means beating production" in line
    assert "a win is a change to it" not in brief.summary_md(task)


def test_an_upstream_brief_keeps_a_win_is_a_change_to_it_where_the_starter_sets_the_bar(tmp_path):
    task = write_task(tmp_path, task_json(starter_origin="upstream"),
                      bars={"v0": STARTER_BAR, "v1": STARTER_BAR})
    line = next(item for item in brief.task_md(task).splitlines() if item.startswith("Starting code (upstream):"))
    assert line.endswith("; a win is a change to it.") and "production's" not in line


def test_a_mixed_upstream_brief_names_both_bar_sides(tmp_path):
    task = write_task(tmp_path, task_json(starter_origin="upstream"),
                      bars={"v0": STARTER_BAR, "v1": _external_bar("hip")})
    _brief_times(task, {"v0": {"bar_us": 8.0, "starter_us": 8.0},
                        "v1": {"bar_us": 5.0, "starter_us": 100.0}})
    line = next(item for item in brief.task_md(task).splitlines() if item.startswith("Starting code (upstream):"))
    assert "Production's hip kernel is the bar at 5.00 us on v1; the starting code is 20.00x slower there" in line
    assert "The starting code sets the bar on the other timed shape" in line
    assert "a win means beating production there and the starting code elsewhere" in line
    assert "a win is a change to it" not in line


def test_every_shipped_brief_agrees_with_its_bars():
    wins = {"upstream": "a win is a change to it", "adoption": "a win is an adoption"}
    for task in catalog.load_all():
        table = bars.load(task)
        external = [shape for shape, entry in table.entries.items()
                    if (entry.get("bar") or {}).get("side") == "external"]
        text = brief.task_md(task)
        line = next(item for item in text.splitlines()
                    if item.startswith(f"Starting code ({task.starter_origin}):"))
        realigned = (task.starter or {}).get("win")
        win = brief.WIN[realigned] if realigned else wins[task.starter_origin]
        if realigned:
            # a 0.2.0 task states whether a win is a direct upstream diff or an adoption, whichever side sets the
            # bars; where production sets a bar the brief still says so
            assert win in line, task.task_id
            assert win in brief.summary_md(task), task.task_id
        else:
            assert (win in line) == (not external), task.task_id
            assert (win in brief.summary_md(task)) == (not external), task.task_id
        if external:
            assert "so a win means beating production" in line, task.task_id


def test_every_shipped_brief_states_the_scored_timing_window():
    """F330: the brief says the scored time is the call's span in the rocprofv3 trace, not a CUDA-event window
    around a graph replay (which adds ~10 us and must not be compared with the bar), and points at --time."""
    for task in catalog.load_all():
        for text in (brief.task_md(task), brief.summary_md(task)):
            assert brief.TIMING_WINDOW in text, task.task_id
            assert "CUDA-event window" in text and "~10 us" in text, task.task_id
            assert "`/job/evaluate --time [--shape ID]`" in text, task.task_id
        assert "the published bar and the bar over the median call span" in brief.task_md(task), task.task_id


def test_every_shipped_brief_states_the_input_generator():
    """F289: the brief says what the scored inputs are (one D11 generator, not production's values)."""
    for task in catalog.load_all():
        text = brief.task_md(task)
        assert "Inputs: one generator per task, as in GPU MODE (RULES D11): `torch.randn`" in text, task.task_id
        assert "the exact draw is `/job/bench/task.py`'s `make_inputs`" in text, task.task_id
        assert "production can feed the kernel another distribution" in text, task.task_id


def test_the_dsa_topk_interfaces_state_the_scored_input_distribution():
    """F289: the indexer top-k contracts name the standard-normal scored draw beside production's structured scores."""
    for task_id in ("topk.f32.decode.kimi-k3.1-pro", "topk.f32.prefill.deepseek-v4.1-flash",
                    "topk.f32.prefill.kimi-k3.1-pro"):
        text = (paths.root() / "tasks" / task_id / "interface.md").read_text()
        assert "Input values: one standard-normal draw per" in text, task_id
        assert "the indexer's structured scores" in text and "`sum_h w_h relu(q_h . k)`" in text, task_id
        if "deepseek" in task_id:
            assert "vLLM's DeepSeek-V4.1 indexer also writes -inf" in text, task_id


def test_a_brief_says_the_table_dims_are_raw_and_shows_the_task_layers_call(tmp_path):
    """F150: task.json carries production's raw shape values while task.py::problem() may align them for the call."""
    raw = task_json()
    raw["shapes"]["visible"].append({"id": "v3", "M": 7, "N": 33, "dtype": "bf16"})
    raw["shapes"]["timed"] = ["v0", "v1", "v3"]
    task = write_task(tmp_path, raw)
    (task.directory / "task.py").write_text(
        'def problem(shape):\n'
        '    """(M, N, K) as the kernel runs them."""\n'
        '    return int(shape["M"]), -(-int(shape["N"]) // 8) * 8, int(shape.get("K", 1))\n')
    task = catalog.load_task(task.task_id, root=tmp_path / "tasks", suite=task.suite)
    calls = brief.call_dims(task)
    assert calls == {"v3": {"N": 40}}, calls
    text = brief.task_md(task)
    assert "Dims are production's raw shape values." in text
    assert "`problem(shape)` in `/job/bench/task.py` defines the call" in text
    assert "can round, cap or reinterpret them" in text
    assert "|M|N|call|" in text and "|v3|7|33|N=40|" in text
    assert "The bar times above are for that call." in text
    assert "| call |" in brief.summary_md(task)
    assert "Dims are production's raw shape values." in brief.summary_md(task)


def test_a_task_layer_without_problem_gets_no_dims_note(tmp_path):
    task = write_task(tmp_path)   # the fixture's task.py is a comment: the table's dims are the call's
    assert brief.call_dims(task) == {}
    assert "Dims are production's raw shape values." not in brief.task_md(task)
    assert "Dims are production's raw shape values." not in brief.summary_md(task)


def test_every_shipped_task_with_a_problem_function_states_its_raw_dims():
    for task in catalog.load_all():
        has_problem = "\ndef problem(" in "\n" + (task.directory / "task.py").read_text()
        text = brief.task_md(task)
        assert ("Dims are production's raw shape values." in text) == has_problem, task.task_id


def test_a_dict_problem_shows_the_dims_it_stores_under_the_tables_names():
    task = catalog.load_task("indexer.bf16.prefill.qwen3.8-flash-next")
    calls = brief.call_dims(task)
    assert calls["c1-m4"] == {"n": 4, "pool": 45760}, calls
    assert calls["c1-m16384"] == {"pool": 45760}, calls
    assert "n=4 pool=45760" in brief.task_md(task)


def test_the_known_aligned_gemm_shapes_show_their_call_dims():
    """F150's evidence: mxfp8 c5 K 288 -> 512; 4 timed shapes (the 0.1.0 hy4 and glm-5.3-flash tasks are under
    legacy/0.1.0/tasks/)."""
    for task_id, prefix, dim, value, count in (
            ("gemm.mxfp8.deepseek-v4.1-flash", "c5-m", "K", 512, 4),):
        task = catalog.load_task(task_id)
        calls = brief.call_dims(task)
        assert len(calls) == count, (task_id, calls)
        assert all(shape.startswith(prefix) and changes == {dim: value} for shape, changes in calls.items()), task_id
        text = brief.task_md(task)
        assert f"{dim}={value}" in text, task_id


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
    # one environment name, one manifest: a second manifest under env-b is an error wherever it is named
    (tmp_path / "docker" / "environments.json").write_text(json.dumps(
        {"environments": {"env-b": {"tasks": [task.task_id], "manifest_sha256": "b" * 64}}}))
    assert cli.main(["check"]) == 1
    assert "environment env-b named with manifest aaaaaaaaaaaa, docker/environments.json records bbbbbbbbbbbb" \
        in capsys.readouterr().out


def test_an_evaluation_past_its_deadline_is_unscorable(tmp_path, monkeypatch):
    import time as clock

    from flybench import cli, runner, sandbox, score

    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sandbox, "gpu_access_problem", lambda: None)
    monkeypatch.setattr(runner, "evaluate_task", lambda *a, **k: clock.sleep(5))
    patch = tmp_path / "p.patch"
    patch.write_text("")
    out = tmp_path / "out"
    assert cli.main(["evaluate", task.task_id, "--patch", str(patch), "--out", str(out), "--deadline-s", "1"]) == 0
    receipt = score.load(out / "receipt.json")
    assert receipt.verdict == "unscorable" and "--deadline-s 1" in receipt.reason and not receipt.official


def test_an_evaluation_past_its_deadline_kills_a_real_child_and_returns_promptly(tmp_path, monkeypatch):
    """`--deadline-s 1` with a real child process still running: the alarm unwinds into the wait, the child is killed
    (as `subprocess.run` does), and the receipt is written within seconds -- not after a child's exit-reply timeout."""
    import subprocess
    import sys
    import time as clock

    from flybench import cli, runner, sandbox, score

    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sandbox, "gpu_access_problem", lambda: None)
    children = []

    def stuck(*a, **k):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        children.append(proc)
        try:
            proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise

    monkeypatch.setattr(runner, "evaluate_task", stuck)
    patch = tmp_path / "p.patch"
    patch.write_text("")
    out = tmp_path / "out"
    started = clock.monotonic()
    assert cli.main(["evaluate", task.task_id, "--patch", str(patch), "--out", str(out), "--deadline-s", "1"]) == 0
    assert clock.monotonic() - started < 3.5
    receipt = score.load(out / "receipt.json")
    assert receipt.verdict == "unscorable" and "--deadline-s 1" in receipt.reason and not receipt.official
    assert children and children[0].poll() is not None, "the child is not left running"


def test_an_evaluation_deadline_exception_is_unscorable_not_a_candidate_failure(tmp_path, monkeypatch):
    """A `processes.EvaluationDeadline` (the evaluation's own deadline capping a child wait) is a run-level deadline:
    the CLI writes an `unscorable` receipt naming the deadline, never `compile_failed` or `incorrect`."""
    from flybench import cli, processes, runner, sandbox, score

    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sandbox, "gpu_access_problem", lambda: None)

    def expired(*a, **k):
        raise processes.EvaluationDeadline("prepare: the evaluation deadline passed before the command was sent")

    monkeypatch.setattr(runner, "evaluate_task", expired)
    patch = tmp_path / "p.patch"
    patch.write_text("")
    out = tmp_path / "out"
    assert cli.main(["evaluate", task.task_id, "--patch", str(patch), "--out", str(out), "--deadline-s", "1"]) == 0
    receipt = score.load(out / "receipt.json")
    assert receipt.verdict == "unscorable" and "deadline" in receipt.reason and not receipt.official
    assert cli.DeadlineExceeded is processes.EvaluationDeadline


def test_the_replay_option_parses_a_receipt_failure_and_reaches_the_setup(tmp_path, monkeypatch):
    """F331: `flybench evaluate --replay SIDE:REQUEST_ID=SEED` takes a receipt's failed check (`side`, `request`,
    `seed`) and hands it to the evaluation, which re-runs that call on that seed as a diagnostic only."""
    from flybench import cli, runner, sandbox, score

    assert cli.replay_requests(["candidate:timed:c1-m24:0:106=42"]) == (("candidate", "timed:c1-m24:0:106", 42),)
    assert cli.replay_requests([]) == ()
    for bad in ("candidate:timed:c1-m24:0:106", "candidate=42", "candidate:timed:c1-m24:0:106=x",
                "candidate:=42"):
        with pytest.raises(runner.RunnerError):
            cli.replay_requests([bad])
    seen = {}
    task = write_task(tmp_path)

    def fake(task_, setup, patch):
        seen["replay"] = setup.replay
        return score.Receipt(task=task_.task_id, verdict="unscorable", reason="", patch_sha256="0" * 64), {}

    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sandbox, "gpu_access_problem", lambda: None)
    monkeypatch.setattr(runner, "evaluate_task", fake)
    patch = tmp_path / "p.patch"
    patch.write_text("x")
    assert cli.main(["evaluate", task.task_id, "--patch", str(patch), "--out", str(tmp_path / "out"),
                     "--replay", "candidate:timed:c1-m24:0:106=42"]) == 0
    assert seen["replay"] == (("candidate", "timed:c1-m24:0:106", 42),)


def test_check_refuses_an_address_as_a_cache_key_in_task_code(tmp_path):
    """A cache keyed by id(tensor) hands a later input set, allocated at a freed one's address, the old set's terms."""
    from flybench import cli

    (tmp_path / "tasks" / "t").mkdir(parents=True)
    (tmp_path / "tasks" / "t" / "task.py").write_text(
        "_SPREAD = {}\n\n\ndef reference(inputs, shape):\n    _SPREAD[id(inputs['x'])] = 1\n")
    found = cli.address_keys(tmp_path)
    assert len(found) == 1 and found[0].startswith("tasks/t/task.py:5: id() in task code")
    (tmp_path / "tasks" / "t" / "task.py").write_text(
        "_SPREAD = {}\n\n\ndef reference(inputs, shape):\n    _SPREAD['last'] = (inputs['x'], 1)\n    valid(1)\n")
    assert cli.address_keys(tmp_path) == []


def test_no_release_task_keys_a_cache_by_address():
    from flybench import cli, paths

    assert cli.address_keys(paths.root()) == []


def test_every_call_is_cold_and_the_phase_decides_graph_or_eager(tmp_path):
    """RULES D6: no fresh mode; decode calls replay a HIP graph, prefill calls run eagerly."""
    assert catalog.EXEC_MODES == ("cold-graph", "cold-eager", "cold")
    assert catalog.exec_mode_for("decode") == "cold-graph"
    assert catalog.exec_mode_for("prefill") == "cold-eager"
    with pytest.raises(catalog.CatalogError, match="must be one of"):
        write_task(tmp_path, task_json(exec_mode="fresh-eager"))
    with pytest.raises(catalog.CatalogError, match="runs cold-graph"):
        write_task(tmp_path, task_json(id="toynorm.bf16.decode", exec_mode="cold-eager"))


def test_a_task_that_holds_both_phases_picks_graph_or_eager_per_shape(tmp_path):
    """D14: a task is kernel x format x model; each shape keeps its phase (`shapes.phase`): a decode shape's calls are
    graph-captured and a prefill shape's eager."""
    raw = task_json(id="toynorm.bf16.m1", exec_mode="cold")
    raw["shapes"]["phase"] = {"v0": "decode", "v1": "prefill"}
    task = write_task(tmp_path, raw)
    assert task.is_graph("v0") and not task.is_graph("v1")
    assert task.graph and task.phase("v1") == "prefill"
    raw["exec_mode"] = "cold-eager"
    with pytest.raises(catalog.CatalogError, match="runs `cold`"):
        write_task(tmp_path, raw)
    raw = task_json(id="toynorm.bf16.m1", exec_mode="cold")
    with pytest.raises(catalog.CatalogError, match="shapes.phase"):
        write_task(tmp_path, raw)


def test_the_process_pairs_are_one_suite_parameter(tmp_path):
    """RULES D7: `timing.pairs` lives in the suite's protocol; a task states none, and a validation run may override it."""
    from flybench import runner

    task = write_task(tmp_path)
    assert task.settings["timing"]["pairs"] == 3 and "pairs" not in task.raw
    assert runner.with_pairs(task, 4).settings["timing"]["pairs"] == 4 and runner.with_pairs(task, None) is task
    assert catalog.PROTOCOL["timing"]["min_calls"] == 3 and catalog.PROTOCOL["timing"]["max_calls"] == 1000


def test_the_warmup_is_one_call_per_shape_and_process_for_every_task(tmp_path):
    """D7: the protocol's one warmup call keeps the first call's JIT compile out of timing; a task stating a
    timing block of its own is refused by the field allowlist (F21), so no task is an exception."""
    raw = task_json()
    raw["timing"] = {"warmup_calls": 3}
    with pytest.raises(catalog.CatalogError, match="allowlist"):
        write_task(tmp_path, raw)
    assert write_task(tmp_path / "ok").settings["timing"]["warmup_calls"] == 1


def test_no_release_visible_test_uses_a_stale_task_api():
    from flybench import cli, paths

    assert cli.visible_test_problems(paths.root(), catalog.load_all()) == []


def test_the_release_check_refuses_a_visible_test_with_a_stale_task_api(tmp_path):
    from flybench import cli

    raw = task_json()
    raw["tests"]["own"] = {"file": "visible_test.py", "helper": "flybench_task_toy.py"}
    task = write_task(tmp_path, raw)
    task.task_py.write_text("def make_inputs(shape, seed, device):\n"
                            "    return {}\n\n\n"
                            "def check(name, got, ref, tolerance, inputs, shape):\n"
                            "    return {'ok': True}\n")
    test = task.directory / "visible_test.py"
    test.write_text("import flybench_task_toy as task\n\n\n"
                    "def test_the_op():\n"
                    "    inputs = task.make_inputs({'M': 1}, 'normal', 7, 'cuda')\n"
                    "    assert task.missing(inputs)\n")
    problems = cli.visible_test_problems(tmp_path, [task])
    assert any("calls task.make_inputs with 4 arguments" in item for item in problems), problems
    assert any("uses task.missing, which" in item for item in problems), problems
    test.write_text("import flybench_task_toy as task\n\n\n"
                    "def test_the_op():\n"
                    "    inputs = task.make_inputs({'M': 1}, 7, 'cuda')\n"
                    "    assert task.check('out', None, None, None, inputs, {'M': 1})\n")
    assert cli.visible_test_problems(tmp_path, [task]) == []


def test_the_selftest_command_checks_the_declared_visible_test_counts(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from flybench import cli, runner

    task = write_task(tmp_path)
    monkeypatch.setattr(cli.catalog, "load_task", lambda name: task)
    monkeypatch.setattr(cli.tempfile, "mkdtemp", lambda prefix="": str(tmp_path / "scratch"))
    monkeypatch.setattr(runner, "stage_trees", lambda part, setup: SimpleNamespace(candidate=tmp_path))
    monkeypatch.setattr(runner, "_writable", lambda path: None)
    monkeypatch.setattr(runner, "run_visible_tests", lambda part, setup, tree: {"passed": 1, "failed": 0, "skipped": 0})
    assert cli.main(["selftest", task.task_id]) == 0
    assert '"ok": true' in capsys.readouterr().out

    def failing(part, setup, tree):
        (setup.scratch / "tests").mkdir(parents=True, exist_ok=True)
        (setup.scratch / "tests" / "pytest.log").write_text("E   assert 1 == 2\n")
        return {"passed": 0, "failed": 1, "skipped": 0}

    monkeypatch.setattr(runner, "run_visible_tests", failing)
    assert cli.main(["selftest", task.task_id]) == 1
    assert "E   assert 1 == 2" in capsys.readouterr().out


def test_an_evaluation_keeps_the_evaluator_logs_beside_the_result(tmp_path, monkeypatch):
    """F: `flybench evaluate` removes its scratch tree but keeps the children's logs as `logs.tar.gz` in `--out`, so
    an official scorer that copies the result directory keeps the stacks a no-reply timeout dumped."""
    import tarfile

    from flybench import cli, runner, sandbox, score

    task = write_task(tmp_path)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sandbox, "gpu_access_problem", lambda *a, **k: None)
    monkeypatch.setattr(sandbox, "space_problem", lambda *a, **k: None)

    def failed_evaluation(task, setup, patch):
        (setup.scratch / "logs").mkdir(parents=True, exist_ok=True)
        (setup.scratch / "logs" / "external-0.log").write_text("worker stderr with stacks\n")
        return score.Receipt(task=task.task_id, verdict="unscorable", official=True,
                             reason="evaluator: ProcessError: run: no reply within 360s",
                             patch_sha256="0" * 64), {}

    monkeypatch.setattr(runner, "evaluate_task", failed_evaluation)
    patch = tmp_path / "p.patch"
    patch.write_text("patch\n")
    out = tmp_path / "out"
    assert cli.main(["evaluate", task.task_id, "--patch", str(patch), "--out", str(out)]) == 0
    assert not (out / "scratch").exists()
    with tarfile.open(out / "logs.tar.gz") as archive:
        assert archive.getnames() == ["external-0.log"]
        assert b"worker stderr with stacks" in archive.extractfile("external-0.log").read()
