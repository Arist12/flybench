import json

from fixtures import write_task
from flybench import cli

BASE = "ghcr.io/arist12/flybench-base@sha256:" + "b" * 64


def external(name: str, manifest: str = "a" * 64) -> dict:
    return {
        "bar": {"side": "external", "set_by": "production kernel", "library": "hip"},
        "launch": None,
        "launch_from": None,
        "external": {"callable": "external_toy", "library": "hip",
                     "environment": {"name": name, "manifest": manifest}},
    }


def write_release(tmp_path, environments, base_environments, image=BASE, base_image=None):
    (tmp_path / "suite.json").write_text(json.dumps({
        "schema": "flybench.suite/1", "name": "flybench", "version": "test",
        "flydsl": {"version": "0.0", "commit": "0" * 40}, "hardware": {},
        "image": {"base": image}, "protocol": {"timing": {"pairs": 3, "max_calls": 5}}}))
    (tmp_path / "docker").mkdir(exist_ok=True)
    (tmp_path / "docker" / "environments.json").write_text(json.dumps({"environments": environments}))
    (tmp_path / "docker" / "base-environments.json").write_text(json.dumps({
        "schema": "flybench.base-environments/1", "image": base_image or image, "environments": base_environments}))


def test_base_environment_list_must_match_the_release_manifest(tmp_path):
    task = write_task(tmp_path, bars={"v0": external("env-a"), "v1": external("env-a")})
    release = {"env-a": {"tasks": [task.task_id], "manifest_sha256": "a" * 64}}
    write_release(tmp_path, release, {"env-a": "a" * 64})
    assert cli.base_environments_problems(tmp_path, [task]) == []

    write_release(tmp_path, release, {})
    out = cli.base_environments_problems(tmp_path, [task])
    assert any("lists env-a, which the base image does not carry" in item for item in out)
    assert any("references environment env-a, which the base image does not carry" in item for item in out)

    write_release(tmp_path, release, {"env-a": "c" * 64})
    out = cli.base_environments_problems(tmp_path, [task])
    assert any("records manifest aaaaaaaaaaaa, the base carries cccccccccccc" in item for item in out)
    assert any("named with manifest aaaaaaaaaaaa, the base carries cccccccccccc" in item for item in out)

    write_release(tmp_path, release, {"env-a": "a" * 64, "env-b": "d" * 64})
    out = cli.base_environments_problems(tmp_path, [task])
    assert any("carries env-b, which docker/environments.json does not list" in item for item in out)

    write_release(tmp_path, release, {"env-a": "a" * 64}, image="ghcr.io/x/base@sha256:" + "e" * 64, base_image=BASE)
    out = cli.base_environments_problems(tmp_path, [task])
    assert any("records base image" in item and "suite.json pins" in item for item in out)


def test_base_environment_list_must_name_every_environment_a_task_keeps_for_provenance(tmp_path):
    entry = external("env-a")
    entry["bar"] = {"side": "launch", "set_by": "starting code"}
    entry["launch"] = {}
    entry["launch_from"] = "starter"
    task = write_task(tmp_path, bars={"v0": entry, "v1": entry})
    write_release(tmp_path, {"env-b": {"tasks": [task.task_id], "manifest_sha256": "b" * 64}},
                  {"env-b": "b" * 64})
    out = cli.base_environments_problems(tmp_path, [task])
    assert any("references environment env-a, which the base image does not carry" in item for item in out)
