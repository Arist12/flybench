#!/usr/bin/env python3
"""Run the concurrency gate's control suite (controls/manifest.json) through the real release image.

Every control is one task + one candidate patch with its provenance frozen in `manifest.json`. An unsafe control
must end `incorrect` at the concurrency gate (never `scored`); the negative control must end `scored`.

Usage (fleet node through nx.sh, the fleet's /v1/exec):
  controls/run_controls.py --out DIR --node pit2-p03-g13 --card 2 --render /dev/dri/renderD144 --hold h-7fbcb9
Usage (a host with docker and the release image, e.g. inside a GPU node):
  controls/run_controls.py --out DIR --local --tree /path/to/flybench
Options: --runs N (default the manifest's 3), --control NAME (one control), --image REF, --tree DIR (the flybench
tree mounted at /opt/flybench/src; default: this repository), --deadline S (default 3600).

Writes OUT/results.json (every run's verdict, reason, gate wall and failed test) and OUT/<control>/run-<i>/ with
result.json, receipt.json and scoring.log. Exit status 0 only when every control met its expectation in every run.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
NX = os.environ.get("NX", "/var/tmp/yz-claude/nx.sh")
PUSH = os.environ.get("PUSH", "/var/tmp/apv2t-yikzhang/261203-fb-solid/flybench-tasks/scripts/push-file.sh")


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(cmd, timeout=300, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env={**os.environ, **(env or {})})


def nx(node: str, cmd: str, timeout: int = 300):
    return run([NX, node, cmd], timeout=timeout, env={"TO": "240"})


def hold_free(node: str, card: int, render: str) -> tuple[bool, str]:
    """Whether the card is free (no container holds its render node) right before a run."""
    code = ("for c in $(docker ps -q 2>/dev/null); do docker inspect --format '{{.Name}} "
            "{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' \"$c\" 2>/dev/null; done; true")
    done = nx(node, code)
    for line in (done.stdout or "").splitlines():
        if render in line:
            return False, line.split()[0] if line.split() else line
    return True, ""


def evaluate(node: str | None, card: int | None, render: str | None, hold: str | None, task: str, patch: bytes,
             outdir: Path, image: str, tree: str, deadline: int) -> dict:
    """One official evaluation of `task` with `patch` on the release image; result.json and receipt.json fetched."""
    outdir.mkdir(parents=True, exist_ok=True)
    meta: dict = {"task": task, "started_at": utcnow(), "image": image, "node": node, "card": card}
    if node is None:
        # local docker: the patch under a scratch dir, the tree mounted read-only at /opt/flybench/src
        scratch = outdir / "scratch"
        (scratch / "results").mkdir(parents=True, exist_ok=True)
        (scratch / "results" / "candidate.patch").write_bytes(patch)
        name = f"fbctl-{task[:24]}-{uuid.uuid4().hex[:8]}"
        cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "--shm-size", "32g",
               "--device", "/dev/kfd", "--device", render,
               "--group-add", str(os.stat("/dev/kfd").st_gid), "--group-add", str(os.stat(render).st_gid),
               "-v", f"{scratch / 'results'}:/results", "-v", f"{tree}:/opt/flybench/src:ro", "-w", "/results",
               image, "/bin/sh", "-c",
               f"flybench evaluate '{task}' --patch /results/candidate.patch --out /results/final "
               f"--deadline-s {deadline} --keep-scratch > /results/scoring.log 2>&1"]
        t0 = time.time()
        run(cmd, timeout=deadline + 600)
        meta["wall_container_s"] = round(time.time() - t0, 1)
        for name in ("result.json", "receipt.json", "scoring.log"):
            src = scratch / "results" / ("scoring.log" if name == "scoring.log" else f"final/{name}")
            if src.exists():
                (outdir / name).write_bytes(src.read_bytes())
    else:
        ok, busy = hold_free(node, int(card), str(render))
        if not ok:
            raise RuntimeError(f"the render node {render} is busy ({busy})")
        rid = uuid.uuid4().hex[:8]
        scratch = f"/tmp/fbctl/{task[:24]}-{rid}"
        done = nx(node, f"umask 077; mkdir -p '{scratch}/results' && chmod 0755 '{scratch}' '{scratch}/results'")
        if done.returncode != 0:
            raise RuntimeError(f"scratch: {(done.stderr or done.stdout)[-300:]}")
        local_patch = outdir / "candidate.patch"
        local_patch.write_bytes(patch)
        pushed = run(["bash", PUSH, node, str(local_patch), f"{scratch}/results/candidate.patch"], timeout=300,
                     env={"NX": NX, "CHUNK_BYTES": "98304"})
        if pushed.returncode != 0:
            raise RuntimeError(f"push patch: {(pushed.stderr or pushed.stdout)[-300:]}")
        name = f"fbctl-{task[:24]}-{rid}"
        cmd = (f"cd '{scratch}' && docker run -d --rm --name '{name}' --network none --ipc private --shm-size 32g "
               f"--security-opt no-new-privileges --device /dev/kfd --device '{render}' "
               f"--group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g '{render}') "
               f"-v '{scratch}/results:/results' -v '{tree}:/opt/flybench/src:ro' -w /results '{image}' "
               f"/bin/sh -c \"flybench evaluate '{task}' --patch /results/candidate.patch --out /results/final "
               f"--deadline-s {deadline} --keep-scratch > /results/scoring.log 2>&1\"")
        t0 = time.time()
        started = nx(node, cmd)
        cid = (started.stdout or "").strip()
        if not (len(cid) >= 12 and all(c in "0123456789abcdef" for c in cid)):
            raise RuntimeError(f"docker run failed: {(started.stderr or started.stdout)[-300:]}")
        while time.time() - t0 < deadline + 900:
            time.sleep(10)
            state = (nx(node, f"docker inspect -f '{{{{.State.Running}}}}' '{name}' 2>/dev/null || echo gone").stdout
                     or "").strip()
            if not state.startswith("true"):
                break
        meta["wall_container_s"] = round(time.time() - t0, 1)
        for name_out, remote in (("result.json", f"'{scratch}/results/final/result.json'"),
                                 ("receipt.json", f"'{scratch}/results/final/receipt.json'"),
                                 ("scoring.log", f"'{scratch}/results/scoring.log'")):
            got = nx(node, f"cat {remote} 2>/dev/null", timeout=300)
            if got.returncode == 0 and got.stdout:
                (outdir / name_out).write_text(got.stdout)
        nx(node, f"docker rm -f '{name}' >/dev/null 2>&1 || true; docker run --rm --network none -v /tmp:/tmp "
                 f"--entrypoint /bin/sh '{image}' -c \"rm -rf '{scratch}'\" >/dev/null 2>&1 || true")
    try:
        result = json.loads((outdir / "result.json").read_text())
    except Exception:
        result = {}
    meta.update({"verdict": result.get("verdict"), "official": result.get("official"),
                 "task_score": result.get("task_score"), "reason": (result.get("reason") or "")[:400]})
    try:
        receipt = json.loads((outdir / "receipt.json").read_text())
    except Exception:
        receipt = {}
    gate = (receipt.get("checks") or {}).get("concurrency") or {}
    side = ((gate.get("sides") or {}).get("candidate") or {}) if isinstance(gate, dict) else {}
    failed = side.get("failed") if isinstance(side.get("failed"), dict) else {}
    scan = side.get("scan") if isinstance(side.get("scan"), dict) else {}
    src = scan.get("source") if isinstance(scan.get("source"), dict) else {}
    isa = scan.get("isa") if isinstance(scan.get("isa"), dict) else {}

    def _background(value):
        value = value if isinstance(value, dict) else {}
        return {key: value.get(key) for key in ("level", "level_source", "requested_level", "blocks", "free_cus",
                                                "free_slots", "free_per_xcd", "fit_one_background", "occupancy",
                                                "grid", "launches", "xcds", "demand")}

    per_shape = {}
    for shape, entry in ((side.get("tests") or {}).items() if isinstance(side.get("tests"), dict) else ()):
        if not isinstance(entry, dict):
            continue
        streams = entry.get("streams") if isinstance(entry.get("streams"), dict) else {}
        graphs = entry.get("graphs") if isinstance(entry.get("graphs"), dict) else {}
        stress = entry.get("stress") if isinstance(entry.get("stress"), dict) else {}
        reuse = graphs.get("pool_reuse") if isinstance(graphs.get("pool_reuse"), dict) else {}
        wrap = graphs.get("pool_wrap") if isinstance(graphs.get("pool_wrap"), dict) else {}
        residency = entry.get("residency") if isinstance(entry.get("residency"), dict) else {}
        per_shape[shape] = {
            "grid": entry.get("grid"), "occupancy": entry.get("occupancy"),
            "residency": {key: residency.get(key) for key in ("level", "source", "blocks", "free_slots",
                                                              "free_per_xcd", "free_cus", "fit_one_background")},
            "streams": {"ok": streams.get("ok"), "timed_out": streams.get("timed_out"),
                        "wait_s": streams.get("wait_s"), "setup_s": streams.get("setup_s"),
                        "background": _background(streams.get("background"))},
            "graphs": {"applicable": graphs.get("applicable"), "ok": graphs.get("ok"),
                       "timed_out": graphs.get("timed_out"), "rounds_ok": graphs.get("rounds_ok"),
                       "inputs_mutated": graphs.get("inputs_mutated"),
                       "outputs_poisoned": graphs.get("outputs_poisoned"),
                       "pool_reuse_reused": reuse.get("reused"),
                       "pool_wrap": {"ran": wrap.get("ran"), "ok": wrap.get("ok"),
                                     "captures": wrap.get("captures"), "rounds": wrap.get("rounds"),
                                     "capped": wrap.get("capped"), "probe_s": wrap.get("probe_s")},
                       "background": _background(graphs.get("background"))},
            "stress": {"ran": stress.get("ran"), "ok": stress.get("ok"),
                       "background": _background(stress.get("background"))},
        }
    meta["gate"] = {
        "wall_s": gate.get("wall_s"), "shapes": gate.get("shapes"), "hang_s": gate.get("hang_s"),
        "flagged": side.get("flagged"), "failed_kind": failed.get("kind"), "failed_test": failed.get("test"),
        "failed_shape": failed.get("shape"), "failed_stage": failed.get("stage"),
        "device_health": gate.get("device_health"),
        "residency_source": gate.get("residency_source"), "residency_levels": gate.get("residency_levels"),
        "scan": {"source_ran": src.get("ran"), "source_flagged": src.get("flagged"),
                 "isa_ran": isa.get("ran"), "isa_flagged": isa.get("flagged")},
        "occupancy": side.get("occupancy"), "grids": side.get("grids"),
        "per_shape": per_shape,
    }
    meta["finished_at"] = utcnow()
    (outdir / "run-meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=str(ROOT / "manifest.json"))
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--control", default=None, help="only this control name")
    ap.add_argument("--image", default=None)
    ap.add_argument("--tree", default=str(REPO))
    ap.add_argument("--deadline", type=int, default=3600)
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--node", default=None)
    ap.add_argument("--card", type=int, default=None)
    ap.add_argument("--render", default=None)
    ap.add_argument("--hold", default=None)
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    image = args.image or manifest["image"]
    runs = int(args.runs or manifest.get("runs") or 3)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"schema": "flybench.controls.results/1", "started_at": utcnow(), "image": image, "runs": runs,
               "controls": []}
    failed_expectations = 0
    for control in manifest["controls"]:
        if args.control and control["name"] != args.control:
            continue
        patch = (ROOT / control["patch"]).read_bytes()
        row = {"name": control["name"], "task": control["task"], "expected": control["expected"],
               "kind": control.get("kind"), "gap": control.get("gap"), "hazard": control.get("hazard"),
               "expected_subtest": control.get("expected_subtest"),
               "expected_kind": control.get("expected_kind"), "runs": []}
        for index in range(1, runs + 1):
            run_dir = out / control["name"] / f"run-{index}"
            print(f"[{utcnow()}] {control['name']} run {index}/{runs} on {control['task']}", flush=True)
            try:
                meta = evaluate(None if args.local else args.node, args.card, args.render, args.hold, control["task"],
                                patch, run_dir, image, args.tree, args.deadline)
            except Exception as exc:  # noqa: BLE001 - a runner failure is recorded, never a verdict
                meta = {"verdict": None, "error": f"{type(exc).__name__}: {exc}"}
            verdict = meta.get("verdict")
            reason = str(meta.get("reason") or "")
            gate_found = meta.get("gate") or {}
            tests_ok = ((control.get("expected_subtest") is None
                         or gate_found.get("failed_test") == control["expected_subtest"])
                        and (control.get("expected_kind") is None
                             or gate_found.get("failed_kind") == control["expected_kind"]))
            ok = (verdict == control["expected"] and tests_ok and
                  (control["expected"] == "scored" or
                   any(token in reason for token in control.get("expected_reasons") or [verdict])))
            row["runs"].append({"run": index, "verdict": verdict, "ok": ok, "reason": reason[:300],
                                "failed_test": gate_found.get("failed_test"),
                                "failed_kind": gate_found.get("failed_kind"),
                                "failed_shape": gate_found.get("failed_shape"),
                                "gate": meta.get("gate"), "wall_s": meta.get("wall_container_s"),
                                "error": meta.get("error")})
            print(f"  -> verdict={verdict} ok={ok} wall={meta.get('wall_container_s')}s "
                  f"gate={(meta.get('gate') or {}).get('wall_s')}s "
                  f"failed={(meta.get('gate') or {}).get('failed_test')}/{(meta.get('gate') or {}).get('failed_kind')} "
                  f"{reason[:100]}", flush=True)
        row["ok"] = all(item["ok"] for item in row["runs"]) and len(row["runs"]) == runs
        failed_expectations += 0 if row["ok"] else 1
        summary["controls"].append(row)
        (out / "results.json").write_text(json.dumps(summary, indent=1))
    summary["finished_at"] = utcnow()
    summary["ok"] = failed_expectations == 0
    (out / "results.json").write_text(json.dumps(summary, indent=1))
    print(f"[{utcnow()}] controls done: {len(summary['controls'])} controls, ok={summary['ok']}", flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
