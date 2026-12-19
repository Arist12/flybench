import os
import subprocess
import sys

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


def _aiter_environment(root, environ=None):
    """A copy of an aiter external environment: aiter's source tree under `aiter/`, prebuilt modules in `jit/`.

    Its `jit/core.py` mimics aiter's own `get_user_jit_dir`/`build_module`: an import with AITER_JIT_DIR unset builds
    `jit/build/module_aiter_core/build/{build.ninja,aiter_core_pybind.cuda.o,.ninja_log,module_aiter_core.so}` and
    installs `jit/module_aiter_core.so` beside the package (the five files a submitted candidate's analysis script left, F306)."""
    package = root / "aiter" / "aiter"
    (package / "jit").mkdir(parents=True)
    (package / "__init__.py").write_text("from .jit import core\n")
    (package / "jit" / "__init__.py").write_text("")
    (package / "jit" / "core.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "this = Path(__file__).resolve().parent\n"
        "jit = Path(os.environ['AITER_JIT_DIR']) if 'AITER_JIT_DIR' in os.environ else this\n"
        "build = jit / 'build' / 'module_aiter_core' / 'build'\n"
        "build.mkdir(parents=True, exist_ok=True)\n"
        "(build / 'srcs').mkdir(exist_ok=True)\n"
        "for name, data in (('build.ninja', b'rule'), ('aiter_core_pybind.cuda.o', b'obj'),\n"
        "                   ('.ninja_log', b'log'), ('module_aiter_core.so', b'elf')):\n"
        "    (build / name).write_bytes(data)\n"
        "(jit / 'module_aiter_core.so').write_bytes(b'elf')\n"
    )
    (root / "jit").mkdir()
    (root / "jit" / "module_aiter_core.so").write_bytes(b"elf")
    (root / "jit" / "build").mkdir()
    return xenv.write_manifest(root, "toy-env", ["aiter"],
                               {"AITER_JIT_DIR": "{root}/jit"} if environ is None else environ,
                               {"test": {"built": "here"}})


def test_an_agent_import_of_aiter_from_the_environment_keeps_the_manifest_proven(tmp_path):
    """F306: an agent's analysis script that imports production's aiter from the environment without AITER_JIT_DIR
    writes build scratch into the source tree (a submitted candidate's time/7 left five files); the bar must still prove."""
    root = tmp_path / "toy-env"
    manifest = _aiter_environment(root)
    env = {key: value for key, value in os.environ.items() if key not in ("AITER_JIT_DIR", "PYTHONPATH")}
    env["PYTHONPATH"] = str(root / "aiter")
    done = subprocess.run([sys.executable, "-c", "import aiter"], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    scratch = root / "aiter" / "aiter" / "jit"
    assert (scratch / "module_aiter_core.so").is_file()
    assert (scratch / "build" / "module_aiter_core" / "build" / ".ninja_log").is_file()
    assert xenv.prove(root, "toy-env", manifest) is None
    assert xenv.prove(root, "toy-env", "0" * 64) is not None, "the manifest file itself is still the pin"


def test_a_source_only_environment_tolerates_its_own_jit_scratch(tmp_path):
    """An environment whose manifest sets no AITER_JIT_DIR (aiter's sources alone) still tolerates the source-tree
    scratch an import leaves behind."""
    root = tmp_path / "toy-env"
    manifest = _aiter_environment(root, environ={})
    scratch = root / "aiter" / "aiter" / "jit"
    (scratch / "build" / "module_aiter_core" / "build").mkdir(parents=True)
    (scratch / "build" / "module_aiter_core" / "build" / "build.ninja").write_text("rule\n")
    (scratch / "module_aiter_core.so").write_bytes(b"elf")
    assert xenv.prove(root, "toy-env", manifest) is None


def test_an_extra_file_outside_jit_scratch_still_fails_the_manifest(tmp_path):
    root = tmp_path / "toy-env"
    manifest = _aiter_environment(root)
    scratch = root / "aiter" / "aiter" / "jit"
    (scratch / "module_aiter_core.so").write_bytes(b"elf")             # scratch: ignored
    (scratch / ".module_aiter_core.so.abc123.tmp").write_bytes(b"elf")  # atomic_copy's temporary: ignored
    (scratch / "build").mkdir(exist_ok=True)
    (scratch / "build" / "lock_module_aiter_core").write_text("")      # scratch: ignored
    assert xenv.prove(root, "toy-env", manifest) is None
    (root / "aiter" / "aiter" / "evil.py").write_text("VALUE = 1\n")
    why = xenv.prove(root, "toy-env", manifest)
    assert "1 more" in why and "aiter/aiter/evil.py" in why
    (root / "aiter" / "aiter" / "evil.py").unlink()
    (root / "jit" / "module_evil.so").write_bytes(b"elf")              # the environment's own AITER_JIT_DIR
    why = xenv.prove(root, "toy-env", manifest)
    assert "1 more" in why and "jit/module_evil.so" in why
    (root / "jit" / "module_evil.so").unlink()
    (root / "jit" / "build" / "lock_module_aiter_core").write_text("")
    why = xenv.prove(root, "toy-env", manifest)
    assert "1 more" in why and "jit/build/lock_module_aiter_core" in why


def test_a_manifest_listed_file_in_jit_scratch_is_still_checked(tmp_path):
    """Only extras are tolerated: a file the manifest names is verified however it is named."""
    root = tmp_path / "toy-env"
    _aiter_environment(root)
    listed = root / "aiter" / "aiter" / "jit" / "build" / "listed.so"
    listed.parent.mkdir(parents=True, exist_ok=True)
    listed.write_bytes(b"elf")
    manifest = xenv.write_manifest(root, "toy-env", ["aiter"], {"AITER_JIT_DIR": "{root}/jit"},
                                   {"test": {"built": "here"}})
    assert xenv.prove(root, "toy-env", manifest) is None
    listed.write_bytes(b"other")
    why = xenv.prove(root, "toy-env", manifest)
    assert "is not the file its manifest names" in why


def test_private_jit_links_only_the_manifest_files(tmp_path):
    """F306: an extra module in the environment's own AITER_JIT_DIR is never linked into the worker's private JIT
    directory, so the manifest's tolerance of source-tree scratch cannot load an unlisted module."""
    root = tmp_path / "toy-env"
    manifest = _aiter_environment(root)
    (root / "jit" / "module_evil.so").write_bytes(b"elf")
    _, variables = xenv.worker_settings(root)
    where = tmp_path / "scratch" / "external-aiter-jit"
    environ = xenv.private_jit(variables, root, where)
    assert environ["AITER_JIT_DIR"] == str(where)
    assert (where / "module_aiter_core.so").is_symlink()
    assert not (where / "module_evil.so").exists() and not (where / "module_evil.so").is_symlink()
    assert (where / "build").is_dir() and not (where / "build").is_symlink()
    assert xenv.prove(root, "toy-env", manifest) is not None, "the unlisted module still breaks the manifest proof"
