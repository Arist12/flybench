#!/usr/bin/env python3
"""Host-side scheduler for the live-kernel CI matrix (versions x kernels x shapes).

Targets (nodes/cards/transports) come from a local JSON file, never from this file: the harness stays
free of internal hosts and paths. See targets.example.json.

    python3 orchestrate.py --targets ../local/targets.json --out ../out
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()


def log(out_dir: Path, msg: str):
    line = f"{time.strftime('%H:%M:%SZ', time.gmtime())} {msg}"
    with LOCK:
        print(line, flush=True)
        (out_dir / "scheduler.log").parent.mkdir(parents=True, exist_ok=True)
        with (out_dir / "scheduler.log").open("a") as f:
            f.write(line + "\n")


class Target:
    def __init__(self, d: dict, out_dir: Path):
        self.name = d["name"]
        self.node = d["node"]
        self.render = d["render"]
        self.nx = d["nx"]
        self.env = {k: str(v) for k, v in (d.get("env") or {}).items()}
        self.work = d.get("work", "/var/tmp/fbci")
        self.out_dir = out_dir

    def run(self, cmd: str, timeout: int = 900) -> tuple[int, str]:
        env = {**os.environ, **self.env, "TO": str(timeout)}
        try:
            r = subprocess.run([self.nx, self.node, cmd], env=env, capture_output=True, text=True,
                               timeout=timeout + 120)
            return r.returncode, r.stdout + r.stderr
        except subprocess.TimeoutExpired:
            return 124, "timeout"

    def push_dir(self, local_dir: Path, remote_name: str):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
            tf.add(local_dir, arcname=remote_name,
                   filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti)
        blob = base64.b64encode(buf.getvalue()).decode()
        # chunked append: many transports cap a single command/argument below 128 KiB
        stage = f"{self.work}/.push-{remote_name}.b64"
        rc, out = self.run(f"mkdir -p {self.work} && rm -f {stage}", timeout=120)
        if rc != 0:
            raise RuntimeError(f"push harness to {self.node}: {out[-400:]}")
        step = 48000
        for i in range(0, len(blob), step):
            chunk = blob[i:i + step]
            rc, out = self.run(f"printf %s {chunk} >> {stage}", timeout=120)
            if rc != 0:
                raise RuntimeError(f"push harness chunk {i} to {self.node}: {out[-400:]}")
        rc, out = self.run(f"base64 -d {stage} | tar -xzf - -C {self.work} && rm -f {stage}", timeout=300)
        if rc != 0:
            raise RuntimeError(f"push harness to {self.node}: {out[-400:]}")

    def push_file(self, local: Path, remote: str):
        blob = base64.b64encode(local.read_bytes()).decode()
        rc, out = self.run(f"mkdir -p $(dirname {remote}) && echo {blob} | base64 -d > {remote}", timeout=120)
        if rc != 0:
            raise RuntimeError(f"push {local.name} to {self.node}:{remote}: {out[-400:]}")

    def fetch(self, remote_dir: str, local_dir: Path, names: list[str]):
        local_dir.mkdir(parents=True, exist_ok=True)
        files = " ".join(names)
        rc, out = self.run(f"cd {remote_dir} 2>/dev/null && tar -czf - {files} 2>/dev/null | base64 -w0", timeout=300)
        blob = "".join(out.split())
        if not blob:
            return
        try:
            with tarfile.open(fileobj=io.BytesIO(base64.b64decode(blob)), mode="r:gz") as tf:
                tf.extractall(local_dir)
        except Exception as exc:  # noqa: BLE001
            (local_dir / "fetch.err").write_text(f"{exc}\n{out[:500]}")


def container_name(version: str, adapter: str, key: str) -> str:
    clean = lambda s: "".join(c if c.isalnum() else "_" for c in s)
    return f"fbci-{clean(version)}-{clean(adapter)}-{clean(f'{version}__{key}')}"


def setup_target(t: Target, harness_dir: Path, versions: dict, build_versions: list[str]):
    log(t.out_dir, f"{t.name}: push harness to {t.node}")
    t.push_dir(harness_dir, "harness")
    t.run(f"chmod +x {t.work}/harness/*.sh {t.work}/harness/*.py", timeout=60)
    t.run(f"mkdir -p {t.work}/out {t.work}/specs", timeout=60)
    for v in build_versions:
        rc, out = t.run(f"bash {t.work}/harness/build_images.sh {t.work}/harness/versions.json {v}", timeout=1800)
        if rc != 0 or "BUILD FAIL" in out:
            raise RuntimeError(f"{t.name}: build image {v} failed: {out[-600:]}")
        if "have flydsl-ci" not in out:
            log(t.out_dir, f"{t.name}: built flydsl-ci:{v}")
    log(t.out_dir, f"{t.name}: images ready ({','.join(build_versions)})")


def run_one(t: Target, versions: dict, job: dict, version: str, force: bool = False):
    v = versions[version]
    key = job["key"]
    adapter = job["adapter"]
    local = t.out_dir / version / key
    result_path = local / "result.json"
    if result_path.exists() and not force:
        try:
            r = json.loads(result_path.read_text())
            if r.get("compile_ok") and not r.get("error"):
                log(t.out_dir, f"skip {t.name} {version} {key}: have result")
                return
        except Exception:
            pass
    remote = f"{t.work}/out/{version}/{key}"
    spec_local = local / "spec.json"
    local.mkdir(parents=True, exist_ok=True)
    spec_local.write_text(json.dumps(job["spec"], indent=1) + "\n")
    t.push_file(spec_local, f"{t.work}/specs/{version}__{key}.json")
    name = container_name(version, adapter, key)
    t0 = time.time()
    log(t.out_dir, f"start {t.name} {version} {key} ({adapter})")
    rc, out = t.run(
        f"bash {t.work}/harness/run_job.sh {version} {v['tag']} {v['commit']} {adapter} "
        f"{t.work}/specs/{version}__{key}.json {1 if job.get('aiter') else 0} {t.render} {remote} {t.work} "
        f"{job.get('spec', {}).get('fix', '')}",
        timeout=300)
    if rc != 0 or name not in out:
        log(t.out_dir, f"start failed {version} {key}: {out[-400:]}")
        (local / "start_failed.txt").write_text(out[-2000:])
        return
    # poll
    misses = 0
    while True:
        time.sleep(15)
        rc, st = t.run(f"timeout 30 docker inspect -f '{{{{.State.Running}}}}' {name} 2>/dev/null || echo gone", timeout=90)
        st = (st or "").strip().splitlines()[-1] if (st or "").strip() else ""
        if st in ("false", "gone"):
            break
        if st == "":
            misses += 1
            if misses >= 20:
                log(t.out_dir, f"poll lost {version} {key}; fetching anyway")
                break
        else:
            misses = 0
        if time.time() - t0 > 5400:
            log(t.out_dir, f"timeout {version} {key}")
            break
    t.fetch(remote, local, ["result.json", "run.log", "setup.log", "tree_manifest.json", "exit", "probe.json"])
    t.run(f"docker rm -f {name} >/dev/null 2>&1; rm -rf {remote}/tree {remote}/isa {remote}/harness", timeout=120)
    dt = time.time() - t0
    verdict = None
    try:
        r = json.loads((local / "result.json").read_text())
        verdict = {"compile_ok": r.get("compile_ok"), "failed": r.get("calls_failed"),
                   "checked": r.get("calls_checked"), "spills": max([x.get("vgpr_spill") or 0 for x in (r.get("isa") or [])], default=0),
                   "warn": len(r.get("warnings") or []), "error": (r.get("error") or "")[:120]}
    except Exception as exc:  # noqa: BLE001
        verdict = {"error": f"no result.json: {exc}"}
    log(t.out_dir, f"done {t.name} {version} {key} in {dt:.0f}s {json.dumps(verdict)}")
    with (t.out_dir / "summary.jsonl").open("a") as f:
        f.write(json.dumps({"target": t.name, "version": version, "key": key, "seconds": round(dt), **verdict}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", default=str(HERE.parent / "out"))
    ap.add_argument("--versions", default=None, help="comma separated version labels (default all)")
    ap.add_argument("--keys", default=None, help="comma separated job keys (default all)")
    ap.add_argument("--setup-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="rerun jobs that already have a result")
    ap.add_argument("--no-build", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    versions = json.loads((HERE / "versions.json").read_text())
    jobs = json.loads((HERE / "kernels.json").read_text())["jobs"]
    targets = [Target(d, out_dir) for d in json.loads(Path(a.targets).read_text())]
    vsel = list(versions) if not a.versions else a.versions.split(",")
    jsel = jobs if not a.keys else [j for j in jobs if j["key"] in a.keys.split(",")]
    if not targets:
        raise SystemExit("no targets")

    # job weight: rough wall seconds estimated from compile-heavy / long-call kernels
    def weight(job: dict) -> int:
        k = job["key"]
        if k.startswith("fp8_8w_k7168"):
            return 420
        if k.startswith("mxfp8"):
            return 300
        if k.startswith("attn"):
            return 300
        if k.startswith("moe"):
            return 420
        return 240

    for t in targets:
        setup_target(t, HERE, versions, [] if a.no_build else vsel)
    if a.setup_only:
        return

    matrix = [(v, j) for v in vsel for j in jsel]
    # LPT: longest first; round-robin over targets by load
    matrix.sort(key=lambda vj: -weight(vj[1]))
    load = {t.name: 0 for t in targets}
    assign = {t.name: [] for t in targets}
    for v, j in matrix:
        t = min(targets, key=lambda tt: load[tt.name])
        assign[t.name].append((v, j))
        load[t.name] += weight(j)
    for t in targets:
        log(out_dir, f"plan {t.name}: {len(assign[t.name])} jobs, load~{load[t.name]}s")

    def worker(t: Target):
        for v, j in assign[t.name]:
            try:
                run_one(t, versions, j, v, force=a.force)
            except Exception as exc:  # noqa: BLE001
                log(out_dir, f"ERROR {t.name} {v} {j['key']}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker, args=(t,)) for t in targets]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    log(out_dir, "all done")


if __name__ == "__main__":
    main()
