"""External environments: production's code with what it needs compiled, for the external sides (`flybench/bars.py`).

A kernel production runs from a compiled library (aiter's CK, CK-tile, opus and asm modules) cannot be imported from
a source checkout alone: its modules must be built. A Triton or Gluon kernel's code is its Triton's: the flybench
image's Triton is not production's. An external environment is a directory that holds both, built once per
configuration pin (`construction/environments/xenv_build.py`, in a stand-in container: the evaluation image, the pin's sources
and production's own build dependencies), and named by the bar entries that need it:
`external.environment = {"name": ..., "manifest": <sha256 of its manifest>}`.

Its manifest (`fbt-xenv.json`, schema `fbt.xenv/1`: file and schema names fixed by the shipped environments), states:

- `name`;
- `pythonpath`: directories, relative to the environment, the external worker imports first, before any checkout and
  the stock tree;
- `environ`: variables the external worker gets (`AITER_JIT_DIR`, ...); `{root}` in a value is the environment's path,
  and no name the evaluator sets for every worker (`evaluate.worker_env`) may be overridden except those in
  `OVERRIDABLE`;
- `components`: what it holds and where from (an aiter commit with its source tree ids and built modules, a Triton
  copied from a production image, the build image and flags): the provenance a receipt names;
- `files`: every file's sha256, by path relative to the environment.

The evaluator finds an environment under `FLYBENCH_EXTERNALS/<name>`, and uses it only when its manifest
has the sha256 the baseline names and the directory holds exactly the listed files with those bytes (bytecode caches
and aiter's own JIT build scratch in a source tree aside: `jit/build/**` and `jit/module_*.so`, which an `import aiter`
without `AITER_JIT_DIR` writes there and no worker loads); otherwise the shapes that need it drop their external
kernel, as a missing checkout does, and the rest of the task still runs. Shapes of one task on different environments
run in different external workers (a process imports one aiter and one Triton), each its own side of the evaluation
(`external_sides`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "fbt.xenv/1"
MANIFEST = "fbt-xenv.json"
#: Where an image carries its external environments, by name.
ROOT = Path("/opt/flybench/externals")
NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
RELATIVE = re.compile(r"^(?!/)(?!.*(^|/)\.\.(/|$))[A-Za-z0-9_.@+=/-]+$")
#: A file's path inside an environment: relative, no `..`, no control character (production's trees name files freely).
FILE = re.compile(r"^(?!/)(?!.*(^|/)\.\.(/|$))[^\x00-\x1f]+$")
#: The worker variables an environment may set: aiter's JIT and asm locations and its log level, and Triton's
#: backend knobs production sets; everything else is the evaluator's (`evaluate.worker_env`).
OVERRIDABLE = frozenset({"AITER_JIT_DIR", "AITER_ROOT_DIR", "AITER_ASM_DIR", "AITER_META_DIR", "AITER_LOG_LEVEL",
                         "AITER_REBUILD", "AITER_CONFIG_DIR", "GPU_ARCHS"})
ENVIRON = re.compile(r"^(AITER|TRITON|AMDGCN|HIP|HSA|FLYDSL|VLLM|SGLANG)_[A-Z0-9_]+$|^GPU_ARCHS$")
#: Variables the evaluator owns for every worker (caches, threads, device selection, paths): never an environment's.
RESERVED = frozenset({"PATH", "HOME", "LANG", "TMPDIR", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "PYTHONHASHSEED",
                      "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                      "XDG_CACHE_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLYDSL_RUNTIME_CACHE_DIR",
                      "FLYDSL_AUTOTUNE_CACHE_DIR", "FLYDSL_RUNTIME_ENABLE_CACHE", "FLYDSL_RUNTIME_RUN_ONLY",
                      "FLYDSL_COMPILE_OPT_LEVEL", "PYTORCH_TUNABLEOP_ENABLED"})
SKIP = ("__pycache__",)
#: aiter's JIT build scratch in its own source tree: what `import aiter` writes beside the package when AITER_JIT_DIR
#: is unset or points at the package: the build tree `jit/build/**`, the module `jit/module_*.so` aiter installs
#: there, and an interrupted install's temporary (`jit/.<module>.<random>.tmp`, `jit/utils/jit_cache.atomic_copy`).
JIT_SCRATCH = re.compile(r"(?:^|/)jit/(?:build/|module_[^/]*\.so$|\.[^/]+\.tmp$)")


class ManifestError(ValueError):
    """A manifest is malformed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def walk(root: Path) -> Iterable[str]:
    """Every regular file and symlink under `root` by relative path, bytecode caches and the manifest aside."""
    for directory, directories, files in os.walk(root):
        directories[:] = sorted(name for name in directories if name not in SKIP)
        for name in sorted(files):
            if name.endswith(".pyc"):
                continue
            relative = os.path.relpath(os.path.join(directory, name), root)
            if relative != MANIFEST:
                yield relative


def file_digest(path: Path) -> str:
    """A file's sha256, or `link:<target>` for a symlink (never followed)."""
    return f"link:{os.readlink(path)}" if path.is_symlink() else sha256_file(path)


def jit_scratch(root: Path, document: dict[str, Any], relative: str) -> bool:
    """Whether `relative` is aiter's own JIT build scratch in an environment's source tree, never loaded (F306).

    aiter builds a module into `AITER_JIT_DIR` when that is set; a process that imports the environment's aiter
    without it (an agent's analysis script, `aiter/jit/core.py::get_user_jit_dir`) writes `jit/build/**` and
    `jit/module_*.so` into the source package's own `jit/` instead. Every evaluator worker has an `AITER_JIT_DIR` of
    its own (`evaluate.worker_env`, and `private_jit` for the environment's prebuilt modules), so this scratch is
    never read: tolerating it as an extra keeps an accidental import from voiding the bar's manifest proof. The
    environment's own `AITER_JIT_DIR` is not scratch: an unlisted file there is still a manifest violation."""
    if not JIT_SCRATCH.search(relative):
        return False
    jit = (document.get("environ") or {}).get("AITER_JIT_DIR")
    if not jit:
        return True
    path = Path(jit.replace("{root}", str(root)))
    if not path.is_absolute():
        path = root / path
    try:
        (root / relative).resolve().relative_to(path.resolve())
    except (ValueError, OSError):
        return True
    return False


def manifest_files(root: Path) -> set[str] | None:
    """The files the manifest at `root` lists, or None when it is absent or unreadable (a bare tree, as in a unit
    test): the private JIT directory links only listed files, so an extra module in the environment is never
    loaded."""
    try:
        return set(parse(json.loads((root / MANIFEST).read_text()))["files"])
    except (OSError, ManifestError, json.JSONDecodeError):
        return None


def parse(document: Any) -> dict[str, Any]:
    """The manifest, checked: its schema, name, paths and variables."""
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ManifestError(f"an external environment's manifest has schema {SCHEMA!r}")
    if not NAME.match(str(document.get("name"))):
        raise ManifestError("an external environment's name is lowercase letters, digits, '.', '_' and '-'")
    paths = document.get("pythonpath")
    if not isinstance(paths, list) or not all(isinstance(item, str) and RELATIVE.match(item) for item in paths):
        raise ManifestError("pythonpath lists directories relative to the environment")
    environ = document.get("environ") or {}
    if not isinstance(environ, dict) or not all(
            isinstance(key, str) and isinstance(value, str) and ENVIRON.match(key)
            and (key not in RESERVED or key in OVERRIDABLE) for key, value in environ.items()):
        raise ManifestError(f"environ sets only {ENVIRON.pattern} variables the evaluator does not own")
    files = document.get("files")
    if not isinstance(files, dict) or not files or not all(
            isinstance(path, str) and FILE.match(path) and isinstance(value, str)
            and (re.fullmatch(r"[0-9a-f]{64}", value) or value.startswith("link:")) for path, value in files.items()):
        raise ManifestError("files maps every relative path to its sha256 (or link:<target>)")
    if not isinstance(document.get("components"), dict) or not document["components"]:
        raise ManifestError("components says what the environment holds and where it comes from")
    return document


def manifest_sha256(root: Path) -> str:
    return sha256_file(root / MANIFEST)


def locate(name: str, given: dict[str, Path | str] | None = None) -> Path:
    """Where environment `name` is: as given, else under `ROOT`."""
    return Path((given or {}).get(name) or ROOT / name)


def prove(root: Path, name: str, manifest: str) -> str | None:
    """Why `root` cannot stand for environment `name` with manifest sha256 `manifest`, or None when it can: the
    manifest is that file, names `name`, and the directory holds exactly its files with their bytes (bytecode caches
    and aiter's JIT build scratch in a source tree apart, `jit_scratch`)."""
    path = root / MANIFEST
    if not path.is_file():
        return f"no external environment {name} at {root} (no {MANIFEST})"
    found = sha256_file(path)
    if found != manifest:
        return f"{path} has sha256 {found}, the baseline names {manifest}"
    try:
        document = parse(json.loads(path.read_text()))
    except (ManifestError, json.JSONDecodeError) as exc:
        return f"{path}: {exc}"
    if document["name"] != name:
        return f"{path} names environment {document['name']}, not {name}"
    listed = document["files"]
    present = set(walk(root))
    extra = sorted(relative for relative in present - set(listed)
                   if not jit_scratch(root, document, relative))
    missing = sorted(set(listed) - present)
    if extra or missing:
        return (f"{root} does not hold exactly its manifest's files ({len(extra)} more, e.g. {extra[:2]}; "
                f"{len(missing)} missing, e.g. {missing[:2]})")
    for relative in sorted(listed):
        if file_digest(root / relative) != listed[relative]:
            return f"{root}/{relative} is not the file its manifest names"
    return None


def worker_settings(root: Path) -> tuple[list[str], dict[str, str]]:
    """The external worker's leading PYTHONPATH entries and its variables from environment `root`'s manifest."""
    document = parse(json.loads((root / MANIFEST).read_text()))
    paths = [str(root / item) for item in document["pythonpath"]]
    environ = {key: value.replace("{root}", str(root)) for key, value in (document.get("environ") or {}).items()}
    return paths, environ


def private_jit(environ: dict[str, str], root: Path, where: Path) -> dict[str, str]:
    """`environ` with an `AITER_JIT_DIR` inside the environment moved to `where`: a directory of links to the
    environment's prebuilt modules and an empty `build/`.

    aiter makes its build directory and lock files under `AITER_JIT_DIR`, and builds there any module the directory
    lacks. Pointed at the environment itself, a root evaluator would write into the environment (the baseline-tree
    check then makes the evaluation unscorable) and any other uid fails on the lock file (the shape loses its bar):
    the same production code would behave differently by uid. In the private directory every uid behaves the same,
    the environment is never written, and a module built at run time is named by `runtime_builds`."""
    jit = environ.get("AITER_JIT_DIR")
    if not jit:
        return environ
    source = Path(jit)
    try:
        relative = source.resolve().relative_to(root.resolve())
    except ValueError:
        return environ
    where.mkdir(parents=True, exist_ok=True)
    listed = manifest_files(root)
    prefix = "" if relative.as_posix() in (".", "") else relative.as_posix().rstrip("/") + "/"
    if source.is_dir():
        for item in sorted(source.iterdir()):
            if item.name == "build" or (where / item.name).exists():
                continue
            if listed is not None:
                path = f"{prefix}{item.name}"
                if item.is_dir():
                    if not any(name.startswith(path + "/") for name in listed):
                        continue
                elif path not in listed:
                    continue
            (where / item.name).symlink_to(item)
    (where / "build").mkdir(exist_ok=True)
    return {**environ, "AITER_JIT_DIR": str(where)}


def runtime_builds(where: Path) -> list[str]:
    """The aiter modules built at run time in a private JIT directory (`private_jit`): modules the environment lacks."""
    build = where / "build"
    return sorted(item.name for item in build.iterdir() if item.is_dir()) if build.is_dir() else []


def describe(root: Path) -> dict[str, Any]:
    """What a receipt names of an environment: its name, manifest sha256 and components."""
    document = json.loads((root / MANIFEST).read_text())
    return {"name": document["name"], "manifest": manifest_sha256(root), "components": document["components"]}


def write_manifest(root: Path, name: str, pythonpath: list[str], environ: dict[str, str],
                   components: dict[str, Any]) -> str:
    """Write `root`'s manifest over the files it holds now; returns its sha256."""
    document = parse({"schema": SCHEMA, "name": name, "pythonpath": pythonpath, "environ": environ,
                      "components": components,
                      "files": {relative: file_digest(root / relative) for relative in walk(root)}})
    (root / MANIFEST).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    return manifest_sha256(root)
