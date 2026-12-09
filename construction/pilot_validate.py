#!/usr/bin/env python3
"""Validate one converted task through the clean-release gate (D11 ladder, D4 bars, A/A, D17, freeze).

  python3 construction/pilot_validate.py TASK --out OUT

Run inside the evaluation tree (the job script's `$W/flybench`). It:
  1. runs `flybench validate ... --scenario correct` at each level of the task's tolerance ladder, starting at the
     family base, and keeps the first level where the starting code and every bar side pass;
  2. runs `--scenario calibrate` (the starting code against the bars);
  3. re-picks every bar by D4: the starting code becomes the bar on a shape where it is faster than production's
     side (point estimate), production's side is kept under `production_side`;
  4. runs `--scenario aa` (starting code as candidate: correctness, D17, A/A) and requires it scored;
  5. runs `flybench freeze TASK OUT/aa/receipt.json --write`.

It prints one JSON summary (level, A/A, bar split, per-shape times) and exits non-zero on a gate failure.
"""
from __future__ import annotations

import argparse
import re
import json
import subprocess
import sys
from pathlib import Path

STARTER_BAR = {"side": "launch", "set_by": "starting code", "library": "flydsl",
               "kernel": "the task's FlyDSL kernel at its default launch"}


def _run(args: list[str]) -> subprocess.CompletedProcess:
    print("[pilot] " + " ".join(args), flush=True)
    return subprocess.run(args, text=True)


def _read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def _set_level(task_json: Path, level: float) -> None:
    doc = json.loads(task_json.read_text())
    tol = doc["tolerance"]
    for value in (tol.get("values") or {}).values():
        if isinstance(value, dict):
            if "atol" in value:
                value["atol"] = level
            if "rtol" in value:
                value["rtol"] = level
            if "t" in value:
                value["t"] = level
        elif isinstance(value, (int, float)):
            pass
    # scalars and per-dtype scalars live in `values` directly; rewrite them
    tol["values"] = {dtype: (level if isinstance(value, (int, float)) else value)
                     for dtype, value in (tol.get("values") or {}).items()}
    tol["level"] = level
    source = str(tol.get("source") or "")
    tol["source"] = source if "clean-release level" in source else source + f"; clean-release level {level:g} (D11 ladder)"
    task_json.write_text(json.dumps(doc, indent=1) + "\n")


def _correct(task: str, out: Path, levels: list[float]) -> tuple[float, dict]:
    last = None
    for level in levels:
        target = out / f"correct-{level:g}"
        proc = _run([sys.executable, "-m", "flybench", "validate", task, "--scenario", "correct", "--out", str(target)])
        report = _read(target / "report.json")
        receipt = _read(target / "correct" / "receipt.json")
        match = re.search(r"(\d+) of (\d+) shapes with every side correct", str(receipt.get("reason") or ""))
        ok = (bool(report.get("ok")) and receipt.get("verdict") == "scored"
              and match is not None and match.group(1) == match.group(2))
        print(f"[pilot] correct at {level:g}: ok={ok} verdict={receipt.get('verdict')} "
              f"{receipt.get('reason', '')[:300]}", flush=True)
        last = (level, receipt)
        if ok:
            return level, receipt
    raise SystemExit(f"correctness did not pass at any level {levels}: {last}")


def _pick_bars(task_dir: Path, receipt: dict) -> list[str]:
    bars_path = task_dir / "bars.json"
    bars = _read(bars_path)
    switched = []
    for row in receipt.get("per_shape") or []:
        if row.get("kind") != "timed":
            continue
        side = row.get("bar_side")
        times = row.get("t_us") or {}
        if not side or side not in times or not times.get("candidate"):
            continue
        entry = bars["shapes"][row["shape"]]
        if entry.get("launch_from") == "starter":
            continue
        bar_us, starter_us = float(times[side]), float(times["candidate"])
        if starter_us < bar_us:
            if "production_side" not in entry:
                entry["production_side"] = {k: entry[k] for k in ("bar", "launch", "launch_from") if k in entry}
            entry["bar"] = dict(STARTER_BAR)
            entry["launch"] = {}
            entry["launch_from"] = "starter"
            entry.pop("upstream_commit", None)
            entry["opportunity"] = {"production_us": bar_us, "flydsl_us": starter_us, "run": "clean-release calibration"}
            switched.append(row["shape"])
    bars_path.write_text(json.dumps(bars, indent=1) + "\n")
    return switched


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--external-first", action="store_true",
                    help="before calibration, set every shape that has a production external side to that side as "
                         "its bar, so D4 compares production against the starting code; shapes where the starting "
                         "code is faster revert to it")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    from flybench import catalog
    task = catalog.load_task(args.task)
    task_json = task.directory / "task.json"
    tol = task.tolerance
    if tol.get("metric") == "exact":
        levels = []
    else:
        levels = [float(x) for x in (tol.get("ladder") or [tol["level"]])]
        # start at the task's stated level and climb: a lower rung already flaked in validation is not re-tried
        levels = [x for x in levels if x >= float(tol["level"])]
        if float(tol["level"]) not in levels:
            levels.insert(0, float(tol["level"]))
    if levels:
        level, _ = _correct(args.task, out, levels)
        _set_level(task_json, level)
    else:
        level = None
        target = out / "correct-exact"
        _run([sys.executable, "-m", "flybench", "validate", args.task, "--scenario", "correct", "--out", str(target)])
        report = _read(target / "report.json")
        receipt = _read(target / "correct" / "receipt.json")
        if not report.get("ok") or receipt.get("verdict") != "scored":
            raise SystemExit(f"exact correctness was {receipt.get('verdict')}: {receipt.get('reason')}")
    if args.external_first:
        bars_path = task.directory / "bars.json"
        bars = _read(bars_path)
        for entry in bars["shapes"].values():
            ext = entry.get("external")
            if not ext:
                continue
            entry["bar"] = {"side": "external", "set_by": "production kernel",
                            "library": ext.get("library", "hip"),
                            "kernel": (entry.get("production_kernel") or {}).get("kernel", "production")}
            entry["launch_from"] = None
        bars_path.write_text(json.dumps(bars, indent=1) + "\n")
    calibrate = out / "calibrate"
    proc = _run([sys.executable, "-m", "flybench", "validate", args.task, "--scenario", "calibrate",
                 "--out", str(calibrate)])
    receipt = _read(calibrate / "calibrate" / "receipt.json")
    if receipt.get("verdict") != "scored":
        raise SystemExit(f"calibration was {receipt.get('verdict')}: {receipt.get('reason')}")
    switched = _pick_bars(task.directory, receipt)
    aa = out / "aa"
    proc = _run([sys.executable, "-m", "flybench", "validate", args.task, "--scenario", "aa", "--out", str(aa)])
    report = _read(aa / "report.json")
    aa_receipt = _read(aa / "aa" / "receipt.json")
    if not report.get("ok") or aa_receipt.get("verdict") != "scored":
        raise SystemExit(f"aa was {aa_receipt.get('verdict')}: {aa_receipt.get('reason')}")
    proc = _run([sys.executable, "-m", "flybench", "freeze", args.task, str(aa / "aa" / "receipt.json"), "--write"])
    task = catalog.load_task(args.task)
    bars = _read(task.directory / "bars.json")["shapes"]
    split = {}
    for entry in bars.values():
        label = (entry.get("bar") or {}).get("side", "?")
        if label == "launch":
            label = "starter" if entry.get("launch_from") == "starter" else "production-launch"
        split[label] = split.get(label, 0) + 1
    summary = {"task": args.task, "level": level, "aa": (aa_receipt.get("speedup") or {}).get("aa"),
               "switched": switched, "bars": split,
               "shapes": {row["shape"]: row.get("t_us") for row in aa_receipt.get("per_shape") or []}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
