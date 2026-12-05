#!/usr/bin/env python3
"""Build, check and describe an external environment from its spec (`environments/<name>.json`).

An environment holds what a production kernel needs that the flybench image lacks, taken from production itself:

- `aiter`: aiter's sources at a configuration's pin, a `git archive` of the commit (and of the CK submodule at the
  commit the pin records), with the JIT modules the external kernels load built the way production's image builds
  them (`core.build_module` with each module's `get_args_of_build` and production's `PREBUILD_KERNELS` flag), into
  `jit/` (`AITER_JIT_DIR`), by production's compiler where the spec names one (`aiter.compiler`: its clang, copied
  from the production image, as `HIP_CLANG_PATH` for the flybench image's hipcc, headers and device libraries; a
  CK kernel's code is its compiler's), else the flybench image's own; then the template ops the spec lists
  (`aiter.template_ops`: a module, its compile function and the production key's keywords, e.g.
  `csrc.cpp_itfs.pa.pa_ragged.compile`), which aiter builds into `$AITER_ROOT_DIR/build/<op>/lib.so` and finds there
  without a lock at run time (`tops/`, `AITER_ROOT_DIR`); the CK sources and the modules' build directory are left out
  afterwards;
- `sites`: Python packages copied whole from a production image (its Triton, so a Triton or Gluon external compiles
  with production's Triton; aiter's runtime dependencies the flybench image lacks), each into `site-<name>/`;
- `vendor`: single files copied into `vendor/`;
- `shims`: a few C++ lines of this package's own (`environments/<source>`), built by the stand-in image's g++ against
  its torch's headers into `vendor/<path>`, that let a production binary built for a newer libtorch load in the
  flybench image (vLLM's stable-ABI op libraries: the libtorch stable-ABI functions torch 2.10 lacks); the source's
  and the library's sha256 go into the manifest;
- `checkouts`: another production repository's sources at its commit (a `git archive` of the commit), cut to the
  top-level paths the external imports, each proven by its git tree id at that commit (`keep`), into `<name>/`
  (a GLM-5.3 launch, which imports aiter's FlyDSL helpers: an `aiter` that lists no module and no
  template op is its sources alone, nothing built).

`build` runs inside a stand-in container (the flybench image, the GPU for aiter's arch probe, `/w/src` holding the
archives and copied packages the spec names, extracted from the production images), and writes the manifest last.
`check` proves an environment against a manifest sha256 the way the evaluator does. `describe` prints its name,
manifest sha256 and components.

Usage: xenv_build.py build SPEC --src DIR --out DIR [--jobs N]
       xenv_build.py check DIR [--manifest SHA256]
       xenv_build.py describe DIR
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import hashlib  # noqa: E402
import stat  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from flybench import xenv  # noqa: E402


def _object_id(kind: str, body: bytes) -> bytes:
    return hashlib.sha1(f"{kind} {len(body)}\0".encode() + body).digest()


def tree_id(path: Path) -> str | None:
    """The git tree id of a directory's files as git would store them (bytecode caches left out); None when empty."""

    def walk(directory: Path) -> bytes | None:
        entries = []
        for item in os.scandir(directory):
            if item.name in (".git", "__pycache__") or item.name.endswith(".pyc"):
                continue
            info = item.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                mode, digest = b"120000", _object_id("blob", os.readlink(item.path).encode())
            elif stat.S_ISDIR(info.st_mode):
                digest = walk(Path(item.path))
                if digest is None:
                    continue
                mode = b"40000"
            else:
                mode = b"100755" if info.st_mode & 0o111 else b"100644"
                digest = _object_id("blob", Path(item.path).read_bytes())
            entries.append((item.name + ("/" if mode == b"40000" else ""), mode + b" " + item.name.encode(), digest))
        if not entries:
            return None
        return _object_id("tree", b"".join(head + b"\0" + digest for _, head, digest in sorted(entries)))

    found = walk(path) if path.is_dir() else None
    return found.hex() if found else None

SPECS = Path(__file__).resolve().parent / "environments"
#: aiter's source trees an environment keeps, whose git tree ids at the pin its manifest states.
AITER_TREES = ("aiter", "csrc", "hsa", "aiter_meta")


def _extract(archive: Path, out: Path) -> None:
    with tarfile.open(archive) as handle:
        handle.extractall(out, **({"filter": "tar"} if hasattr(tarfile, "data_filter") else {}))


def _build_modules(root: Path, modules: list[str], flags: list[str], deps: list[Path], jobs: int,
                   clang: Path | None = None, template_ops: list | None = None) -> dict:
    """Build `modules` with aiter's own JIT in a child process (aiter reads its paths at import), then
    `template_ops` (each `{module, func, kwargs}`: aiter's compile of one template op at one key) into `tops/`;
    `clang` is the directory of the compiler hipcc runs (`HIP_CLANG_PATH`)."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root / "aiter"), *map(str, deps)]),
           "AITER_JIT_DIR": str(root / "jit"), "AITER_ROOT_DIR": str(root / "tops"),
           "GPU_ARCHS": os.environ.get("GPU_ARCHS", "gfx950"),
           "MAX_JOBS": str(jobs), "PYTHONDONTWRITEBYTECODE": "1", "AITER_LOG_LEVEL": "INFO",
           **({"HIP_CLANG_PATH": str(clang)} if clang else {})}
    script = (
        "import json, sys, time\n"
        "from aiter.jit import core\n"
        "flags, out = json.loads(sys.argv[1]), {}\n"
        "for md in json.loads(sys.argv[2]):\n"
        "    started = time.time(); a = core.get_args_of_build(md)\n"
        "    core.build_module(md_name=md, srcs=a['srcs'], flags_extra_cc=list(a['flags_extra_cc']) + flags,\n"
        "        flags_extra_hip=list(a['flags_extra_hip']) + flags, blob_gen_cmd=a['blob_gen_cmd'],\n"
        "        extra_include=a['extra_include'], extra_ldflags=a.get('extra_ldflags'), verbose=False,\n"
        "        is_python_module=True, is_standalone=False, torch_exclude=a.get('torch_exclude', False),\n"
        "        third_party=a['third_party'])\n"
        "    out[md] = round(time.time() - started, 1)\n"
        "import importlib\n"
        "for op in json.loads(sys.argv[3]):\n"
        "    started = time.time()\n"
        "    getattr(importlib.import_module(op['module']), op['func'])(**op['kwargs'])\n"
        "    out[op['module'] + '.' + op['func'] + json.dumps(op['kwargs'], sort_keys=True)] = round(time.time() - started, 1)\n"
        "print('BUILT ' + json.dumps(out))\n")
    done = subprocess.run([sys.executable, "-c", script, json.dumps(flags), json.dumps(modules),
                           json.dumps(template_ops or [])], env=env, cwd=root, capture_output=True, text=True)
    sys.stderr.write(done.stdout[-20000:] + done.stderr[-20000:])
    line = next((item for item in done.stdout.splitlines() if item.startswith("BUILT ")), None)
    if done.returncode != 0 or line is None:
        raise SystemExit(f"aiter's JIT failed to build {modules} (exit {done.returncode})")
    built = json.loads(line[len("BUILT "):])
    for md in modules:
        if not (root / "jit" / f"{md}.so").is_file():
            raise SystemExit(f"{md}.so was not built")
    return built


def build(spec_path: Path, src: Path, out: Path, jobs: int) -> str:
    spec = json.loads(spec_path.read_text())
    if out.exists():
        raise SystemExit(f"{out} exists: an environment is built once, into a new directory")
    out.mkdir(parents=True)
    components: dict = {"spec": spec_path.name, "built": {
        "image": os.environ.get("XENV_IMAGE", "unknown"), "date": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()),
        "python": sys.version.split()[0]}}
    pythonpath: list[str] = []
    environ: dict[str, str] = dict(spec.get("environ") or {})
    for site in spec.get("sites") or []:
        target = out / f"site-{site['name']}"
        shutil.copytree(src / site["dir"], target, symlinks=True)
        pythonpath.append(target.name)
        components.setdefault("sites", {})[site["name"]] = {key: site[key] for key in site if key != "dir"}
    aiter = spec.get("aiter")
    if aiter:
        for archive in aiter["archives"]:
            _extract(src / archive, out)
        root = out / "aiter"
        (root / ".git").unlink(missing_ok=True)
        trees = {name: tree_id(root / name) for name in AITER_TREES if (root / name).is_dir()}
        (out / "jit").mkdir()
        if aiter.get("prebuilt"):
            # The production image's own modules, built for the flybench image's torch (an image whose torch is that
            # build, e.g. ATOM's): copied as they are, nothing compiled.
            for md in aiter["modules"]:
                shutil.copy2(src / aiter["prebuilt"] / f"{md}.so", out / "jit" / f"{md}.so")
            (out / "jit" / "build").mkdir()
            for name in aiter.get("drop") or []:
                shutil.rmtree(root / name, ignore_errors=True)
            pythonpath.insert(0, "aiter")
            environ.setdefault("AITER_JIT_DIR", "{root}/jit")
            components["aiter"] = {**{key: aiter[key] for key in aiter if key not in ("archives", "build_deps")},
                                   "trees": trees,
                                   "modules_sha256": {md: xenv.sha256_file(out / "jit" / f"{md}.so")
                                                      for md in aiter["modules"]}}
            aiter = None
    if aiter and not aiter["modules"] and not aiter.get("template_ops"):
        # aiter's sources alone (an external that imports aiter's FlyDSL kernels, which need no built module)
        shutil.rmtree(out / "jit")
        for name in aiter.get("drop") or []:
            shutil.rmtree(root / name, ignore_errors=True)
        pythonpath.insert(0, "aiter")
        components["aiter"] = {**{key: aiter[key] for key in aiter if key not in ("archives", "build_deps")},
                               "trees": trees}
        aiter = None
    if aiter:
        deps = [src / item for item in aiter.get("build_deps") or []]
        compiler = aiter.get("compiler")
        clang = src / compiler["dir"] if compiler else None
        if clang is not None:
            version = subprocess.run([str(clang / "clang"), "--version"], capture_output=True, text=True, check=True)
            components["compiler"] = {**{key: compiler[key] for key in compiler if key != "dir"},
                                      "version": version.stdout.splitlines()[0]}
        else:
            version = subprocess.run(["hipcc", "--version"], capture_output=True, text=True)
            components["compiler"] = {"from": "the flybench image's hipcc",
                                      "version": next((line for line in version.stdout.splitlines()
                                                       if "clang version" in line), "unknown")}
        built = _build_modules(out, list(aiter["modules"]), list(aiter.get("flags") or []), deps, jobs, clang,
                               aiter.get("template_ops"))
        shutil.rmtree(out / "jit" / "build", ignore_errors=True)
        (out / "jit" / "build").mkdir()
        for name in aiter.get("drop") or []:
            shutil.rmtree(root / name, ignore_errors=True)
        after = {name: tree_id(root / name) for name in AITER_TREES if (root / name).is_dir()}
        if after != trees:
            raise SystemExit(f"the build changed aiter's source trees: {trees} -> {after}")
        pythonpath.insert(0, "aiter")
        environ.setdefault("AITER_JIT_DIR", "{root}/jit")
        if aiter.get("template_ops"):
            environ.setdefault("AITER_ROOT_DIR", "{root}/tops")
            components["template_ops"] = {
                str(path.parent.relative_to(out / "tops" / "build")): xenv.sha256_file(path)
                for path in sorted((out / "tops" / "build").glob("*/lib.so"))}
        else:
            shutil.rmtree(out / "tops", ignore_errors=True)
        components["aiter"] = {**{key: aiter[key] for key in aiter if key not in ("archives", "build_deps")},
                               "trees": trees, "build_s": built,
                               "modules_sha256": {md: xenv.sha256_file(out / "jit" / f"{md}.so")
                                                  for md in aiter["modules"]}}
    for checkout in spec.get("checkouts") or []:
        target = out / checkout["name"]
        _extract(src / checkout["archive"], target)
        for item in list(target.iterdir()):
            if item.name not in checkout["keep"]:
                shutil.rmtree(item) if item.is_dir() and not item.is_symlink() else item.unlink()
        trees = {path: tree_id(target / path) for path in checkout["keep"]}
        if trees != checkout["keep"]:
            raise SystemExit(f"{checkout['archive']} does not hold {checkout['name']} {checkout['commit']}'s trees: "
                             f"{trees}")
        pythonpath.append(checkout["name"])
        components.setdefault("checkouts", {})[checkout["name"]] = {
            key: checkout[key] for key in checkout if key not in ("archive",)}
    for item in spec.get("vendor") or []:
        target = out / "vendor" / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / item["file"], target)
        if xenv.sha256_file(target) != item["sha256"]:
            raise SystemExit(f"{item['file']} is not the production file the spec names")
        components.setdefault("vendor", {})[item["path"]] = {key: item[key] for key in item if key != "file"}
    for shim in spec.get("shims") or []:
        source = SPECS / shim["source"]
        target = out / "vendor" / shim["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        import torch.utils.cpp_extension as cpp  # the stand-in image's torch: its headers are the evaluator's
        version = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
        subprocess.run(["g++", "-shared", "-fPIC", "-O2", "-std=c++17",
                        *[f"-I{path}" for path in cpp.include_paths()], str(source), "-o", str(target)], check=True)
        components.setdefault("shims", {})[shim["path"]] = {
            **{key: shim[key] for key in shim if key != "path"}, "source_sha256": xenv.sha256_file(source),
            "compiler": version, "sha256": xenv.sha256_file(target)}
    if spec.get("vendor") or spec.get("shims"):
        pythonpath.append("vendor")
    components["production"] = spec["production"]
    return xenv.write_manifest(out, spec["name"], pythonpath, environ, components)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("build")
    making.add_argument("spec", type=Path)
    making.add_argument("--src", type=Path, required=True)
    making.add_argument("--out", type=Path, required=True)
    making.add_argument("--jobs", type=int, default=48)
    checking = commands.add_parser("check")
    checking.add_argument("root", type=Path)
    checking.add_argument("--manifest")
    describing = commands.add_parser("describe")
    describing.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        spec = args.spec if args.spec.is_file() else SPECS / f"{args.spec}.json"
        print(json.dumps({"manifest": build(spec, args.src, args.out, args.jobs), "root": str(args.out)}))
    elif args.command == "check":
        document = json.loads((args.root / xenv.MANIFEST).read_text())
        why = xenv.prove(args.root, document["name"], args.manifest or xenv.manifest_sha256(args.root))
        print(why or f"ok {document['name']} {xenv.manifest_sha256(args.root)}")
        raise SystemExit(1 if why else 0)
    else:
        print(json.dumps(xenv.describe(args.root), indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
