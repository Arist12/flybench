import os

from flybench import xenv


def test_private_jit_links_the_environment_and_never_writes_it(tmp_path):
    root = tmp_path / "env"
    (root / "jit" / "build").mkdir(parents=True)
    (root / "jit" / "module_core.so").write_bytes(b"elf")
    where = tmp_path / "scratch" / "external-aiter-jit"
    environ = xenv.private_jit({"AITER_JIT_DIR": str(root / "jit"), "AITER_LOG_LEVEL": "WARNING"}, root, where)
    assert environ == {"AITER_JIT_DIR": str(where), "AITER_LOG_LEVEL": "WARNING"}
    assert os.readlink(where / "module_core.so") == str(root / "jit" / "module_core.so")
    assert (where / "build").is_dir() and not (where / "build").is_symlink()
    assert xenv.runtime_builds(where) == []
    (where / "build" / "module_missing").mkdir()           # what aiter leaves when it builds a module at run time
    assert xenv.runtime_builds(where) == ["module_missing"]
    assert sorted(os.listdir(root / "jit")) == ["build", "module_core.so"]
    assert xenv.private_jit({"AITER_JIT_DIR": str(root / "jit")}, root, where)["AITER_JIT_DIR"] == str(where)  # again


def test_private_jit_leaves_other_settings(tmp_path):
    root = tmp_path / "env"
    root.mkdir()
    assert xenv.private_jit({"AITER_LOG_LEVEL": "INFO"}, root, tmp_path / "x") == {"AITER_LOG_LEVEL": "INFO"}
    outside = {"AITER_JIT_DIR": str(tmp_path / "elsewhere")}
    assert xenv.private_jit(outside, root, tmp_path / "x") == outside
    assert not (tmp_path / "x").exists()
