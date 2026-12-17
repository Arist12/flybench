"""The clean-release rules (F1, F11, F12, F13, F20, F21): what the harness accepts, runs and reports."""

import json

import pytest

from fixtures import run, task_json, write_task
from flybench import catalog


def test_task_json_fields_are_an_allowlist(tmp_path):
    """F21: a field the catalog does not read is refused, not silently carried."""
    raw = task_json()
    raw["notes"] = ["a note"]
    with pytest.raises(catalog.CatalogError, match="outside the allowlist"):
        write_task(tmp_path, raw)


def test_tolerance_blocks_carry_the_family_base_level_and_source(tmp_path):
    """F11: every numeric task states where its tolerance comes from."""
    raw = task_json()
    del raw["tolerance"]["family"]
    with pytest.raises(catalog.CatalogError, match="tolerance.family"):
        write_task(tmp_path, raw)
    raw = task_json()
    raw["tolerance"]["calibration"] = "an unlisted prose field"
    with pytest.raises(catalog.CatalogError, match="outside the allowlist"):
        write_task(tmp_path, raw)


def test_an_exact_index_check_has_no_tolerance_level(tmp_path):
    """F11: index outputs use `metric: exact` (their task layer does the tie handling), no ladder value."""
    raw = task_json(id="topk.f32.decode", exec_mode="cold")
    raw["shapes"]["phase"] = {"v0": "decode", "v1": "prefill"}
    raw["tolerance"] = {"metric": "exact", "values": {"__all__": {}}, "family": "exact", "base": None,
                        "level": None, "ladder": [], "source": "index output"}
    task = write_task(tmp_path, raw)
    assert task.tolerance["metric"] == "exact"
    raw["tolerance"]["level"] = 0.01
    with pytest.raises(catalog.CatalogError, match="no tolerance level"):
        write_task(tmp_path / "bad", raw)


def test_correctness_runs_on_the_timed_deployment_shapes_only(tmp_path):
    """F1/D14/D15: an untimed visible shape is not a correctness shape; no shape is drawn."""
    task = write_task(tmp_path)
    receipt, log, _ = run(task)
    assert receipt.verdict == "scored"
    served = {entry[2].split(":")[1] for entry in log if entry[0] == "call"}
    assert served == {"v0", "v1"} and "v2" not in served


def test_visible_tests_are_the_agents_self_test_never_a_gate(tmp_path):
    """F13/F151: a failed visible test is recorded in the receipt and result.json, and the deployment shapes are
    still scored."""
    from flybench import score

    receipt, _, _ = run(write_task(tmp_path), gate_changes={
        "visible_tests": lambda task: {"passed": 0, "failed": 1, "skipped": 0, "reason": "one test failed"}})
    assert receipt.verdict == "scored" and receipt.checks["visible_tests"]["failed"] == 1
    assert score.result(receipt)["advisories"]["visible_tests"] == {
        "passed": 0, "failed": 1, "skipped": 0, "reason": "one test failed"}


def test_a_suite_cannot_state_the_deleted_staging_settings(tmp_path):
    """F12: the stage pad is gone; the protocol refuses it."""
    with pytest.raises(catalog.CatalogError, match="unknown settings"):
        write_task(tmp_path, suite_protocol={"timing": {"stage_shapes": True}})


def test_a_default_validation_runs_aa_alone(tmp_path):
    """F20: probes and diagnostics run only when named."""
    from flybench import validate

    assert [item.name for item in validate.scenarios_for()] == ["aa"]
    assert [item.name for item in validate.scenarios_for(["aa", "correct"])] == ["aa", "correct"]
    with pytest.raises(ValueError, match="unknown scenarios"):
        validate.scenarios_for(["no-such-scenario"])


def test_result_json_names_the_patch_entries_the_evaluator_dropped(tmp_path):
    """F267: an official result must say when the submitted patch carried entries no evaluation takes (outside the
    task's kernel subtree, binary, locked or over 1 MiB), not silently score a smaller patch. An empty list is no
    advisory, so a clean submission's result keeps the same advisories as before."""
    from flybench import score

    dropped = [{"path": ".rocprofv3/19375-19376-counter_values.dat", "reason": "binary"},
               {"path": "tests/kernels/test_scratch.py", "reason": "outside_subtree"}]
    receipt, _, _ = run(write_task(tmp_path), gate_changes={
        "stage": lambda task, patch: (True, "accepted: stripped 2 entries", dropped)})
    assert receipt.checks["stripped"] == dropped
    assert score.result(receipt)["advisories"]["stripped"] == dropped

    clean, _, _ = run(write_task(tmp_path / "clean"))
    assert "stripped" not in score.result(clean)["advisories"]
