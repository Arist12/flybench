#!/usr/bin/env python3
"""Stage the FlyDSL source tree at the version under test for one live-kernel run.

Copies /opt/flybench/flydsl-<tag> (baked into the derived image) to --dst. With --aiter-patch it
applies flybench's pinned aiter 7a8a0a37 snapshot patch (kernels/aiter/*) from the release image;
with --aiter-main it vendors aiter main (baked at /opt/flybench/aiter-<short sha>) into
kernels/aiter/ (imports rewritten, see vendor_aiter_main.py), replacing the pinned 7a8a0a37 copy. Records the sha256 of every
kernel source file that the run may import.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH = "/opt/flybench/src/patches/aiter-flydsl-7a8a0a37.patch"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="FlyDSL source tree baked in the image")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--aiter", action="store_true", help="apply the pinned aiter 7a8a0a37 patch (kernels/aiter/*)")
    ap.add_argument("--aiter-main", action="store_true", help="vendor aiter main into kernels/aiter_main/")
    ap.add_argument("--aiter-src", default=None, help="aiter checkout (default: /opt/flybench/aiter-*)")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--fix", default=None, help="name of harness/fixes/<name>.patch to apply to the staged tree")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    # copy the repo (skip .git)
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        rel = Path(root).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for fn in files:
            if fn.endswith(".pyc"):
                continue
            s = Path(root) / fn
            d = dst / rel / fn
            if s.is_symlink():
                os.symlink(os.readlink(s), d)
            else:
                shutil.copy2(s, d)
    if a.aiter:
        r = subprocess.run(["git", "apply", "--unsafe-paths", "--directory", str(dst), PATCH],
                           capture_output=True, text=True)
        if r.returncode != 0:
            # fall back to patch(1) in the tree
            r2 = subprocess.run(["patch", "-p1", "-d", str(dst), "-i", PATCH], capture_output=True, text=True)
            if r2.returncode != 0:
                print("aiter patch failed:", r.stderr[-500:], r2.stdout[-500:], r2.stderr[-500:], file=sys.stderr)
                return 4
        print("applied aiter 7a8a0a37 patch")
    if a.aiter_main:
        asrc = a.aiter_src
        if not asrc:
            cands = sorted(Path("/opt/flybench").glob("aiter-*"))
            if not cands:
                print("no /opt/flybench/aiter-* checkout in image", file=sys.stderr)
                return 5
            asrc = str(cands[0])
        r = subprocess.run([sys.executable, str(HERE / "vendor_aiter_main.py"),
                            "--aiter-src", asrc, "--dst", str(dst / "kernels" / "aiter")],
                           capture_output=True, text=True)
        print(r.stdout.strip(), r.stderr[-500:])
        if r.returncode != 0:
            return 6
    if a.fix:
        pf = HERE / "fixes" / f"{a.fix}.patch"
        r = subprocess.run(["patch", "-p1", "-d", str(dst), "-i", str(pf)], capture_output=True, text=True)
        print(f"fix {a.fix}: rc={r.returncode} {r.stdout.strip()[-200:]}")
        if r.returncode != 0:
            return 7
    # manifest of kernel sources
    files = sorted(str(p.relative_to(dst)) for p in (dst / "kernels").rglob("*.py")) if (dst / "kernels").exists() else []
    manifest = {"src": str(src), "files": {f: sha256(dst / f) for f in files[:2000]}}
    if a.manifest:
        Path(a.manifest).write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"staged {len(files)} kernel files into {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
