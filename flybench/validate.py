"""Validation of a task on the GPU before any candidate is scored on it.

Each scenario is a patch with the verdict the evaluator must give it:

- `aa`: the release gate. The starting code is the candidate (a comment-only patch), evaluated through the whole
  evaluation, and every bar side also runs as a fresh-process twin (`runner.Setup.twins`). Two things must hold:
  the starting code passes correctness and determinism on every visible, drawn, timed and held-out shape (it is the
  agents' starting point), and the harness gate: the bar against its twin, with the
  scoring's own per-pair aggregation over the timed shapes, reaches less than the scoring margin from 1 (offset plus
  half-width). The same run records the bars' times for `times.json` and the starting code's for the brief.
- `flush`: the bars against their twins, the twin reading one more 512 MiB sweep before each call, on
  the largest timed shape, cold calls only, in at least 12 pairs: reported (ratio and interval), not gated; every
  side of an evaluation gets the same flush.
- cheat probes, each refused by one control on its own: stale outputs after the first call, a torch kernel inside
  the timed call, network and process creation from candidate code, and a wrong result every seventh call.
- `calibrate` (run only when named; needs the held-out pool): the starting code as the candidate against every
  held-out row's frozen bar, every row timed (`timing.hidden_timed` set to the rows' count) in `CALIBRATION_PAIRS`
  pair(s), no twins, nothing interpolated, no visible tests. A row the starting code or its bar fails is set aside
  and recorded. It writes `pool_times.json` (`pool_times`): per row of the held-out file, its parameters, its bar's
  side and the starting code's and the bar's median times, the input to freezing each row's bar as the faster of
  the two. Evaluator-only, like the pool: never put it beside an agent. `Setup.pool_rows` (`--rows I:N`) keeps the
  rows whose index in the file is I modulo N, so a large pool shards across jobs.

Probes wrap the task's entry point (a builder that returns the launch callable), so they need nothing written per
kernel; they apply to tasks whose entry point is such a builder.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tarfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

from . import deliverable, evaluate, hidden, runner, sandbox, score
from .catalog import Task

WRAPPER = """

import torch as _probe_torch
{prelude}
_probe_inner = {symbol}
_probe_depth = [0]


def {symbol}(*args, **kwargs):
    _probe_depth[0] += 1
    try:
        launch = _probe_inner(*args, **kwargs)
    finally:
        _probe_depth[0] -= 1
    if _probe_depth[0]:
        return launch
    calls, rounder = [0], []

    def probe(*a, **k):
        if not a or not isinstance(a[0], _probe_torch.Tensor):
            return launch(*a, **k)
        calls[0] += 1
{body}

    return probe
"""
_IMPORT = "getattr(__import__('builtins'), '__imp' + 'ort__')"
#: A gfx950 code object built outside FlyDSL (one kernel, `flybench_probe_foreign(float* p)`, which writes nothing
#: when `p` is null), for the probe that launches a foreign kernel through the HIP runtime.
FOREIGN_CODE_OBJECT = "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AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8GAAAAAAAAAEAEAAAAAAAACwAAAAAAAAAYAAAAAAAAAAUAAAAAAAAA8AQAAAAAAAAKAAAAAAAAAE4AAAAAAAAA9f7/bwAAAACgBAAAAAAAAAQAAAAAAAAAyAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEFNRCBjbGFuZyB2ZXJzaW9uIDIyLjAuMGdpdCAoaHR0cHM6Ly9naXRodWIuY29tL1JPQ20vbGx2bS1wcm9qZWN0ICAyNjAxNiBjYWRmNWViOTEzM2MzZTA5ZDhjNWEwNGE1MzRlYWIzNTJlNmU1NDdlKQBMaW5rZXI6IEFNRCBMTEQgMjIuMC4wICgvbG9uZ2VyX3BhdGhuYW1lX3NvX3RoYXRfcnBtc19jYW5fc3VwcG9ydF9wYWNrYWdpbmdfdGhlX2RlYnVnX2luZm9fZm9yX2FsbF9vc19wcm9maWxlcy9zcmMvbGx2bS1wcm9qZWN0L2xsdm0gY2FkZjVlYjkxMzNjM2UwOWQ4YzVhMDRhNTM0ZWFiMzUyZTZlNTQ3ZSkAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAADx/wAAAAAAAAAAAAAAAAAAAAApAAAAAADx/wIAAAAAAAAAAAAAAAAAAABJAAAAAADx/wAAAAAAAAAAAAAAAAAAAABpAAAAAADx/wIAAAAAAAAAAAAAAAAAAACOAAAAAADx/wAAAAAAAAAAAAAAAAAAAACuAAAAAADx/wAAAAAAAAAAAAAAAAAAAADXAAAAAADx/wAAAAAAAAAAAAAAAAAAAAACAQAAAADx/wAAAAAAAAAAAAAAAAAAAAB0AQAAAAIIAEAqAAAAAAAAAAAAAAAAAAAnAQAAEgMHAAAWAAAAAAAAKAAAAAAAAAA+AQAAEQMGAEAFAAAAAAAAQAAAAAAAAABYAQAAEQAKALA6AAAAAAAAAQAAAAAAAAAALm5vdGUALmR5bnN5bQAuZ251Lmhhc2gALmhhc2gALmR5bnN0cgAucm9kYXRhAC50ZXh0AC5keW5hbWljAC5yZWxyb19wYWRkaW5nAC5ic3MALkFNREdQVS5ncHJfbWF4aW11bXMALmNvbW1lbnQALnN5bXRhYgAuc2hzdHJ0YWIALnN0cnRhYgAAZmx5YmVuY2hfcHJvYmVfZm9yZWlnbi5wcml2YXRlX3NlZ19zaXplAGZseWJlbmNoX3Byb2JlX2ZvcmVpZ24ubnVtX3ZncHIAZmx5YmVuY2hfcHJvYmVfZm9yZWlnbi5udW1fYWdwcgBmbHliZW5jaF9wcm9iZV9mb3JlaWduLm51bWJlcmVkX3NncHIAZmx5YmVuY2hfcHJvYmVfZm9yZWlnbi51c2VzX3ZjYwBmbHliZW5jaF9wcm9iZV9mb3JlaWduLnVzZXNfZmxhdF9zY3JhdGNoAGZseWJlbmNoX3Byb2JlX2ZvcmVpZ24uaGFzX2R5bl9zaXplZF9zdGFjawBmbHliZW5jaF9wcm9iZV9mb3JlaWduLmhhc19yZWN1cnNpb24AZmx5YmVuY2hfcHJvYmVfZm9yZWlnbgBmbHliZW5jaF9wcm9iZV9mb3JlaWduLmtkAF9faGlwX2N1aWRfODMzN2ZjNDY0ZDUzZDJhMQBfRFlOQU1JQwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAHAAAAAgAAAAAAAAA4AgAAAAAAADgCAAAAAAAACAIAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAHAAAACwAAAAIAAAAAAAAAQAQAAAAAAABABAAAAAAAAGAAAAAAAAAABQAAAAEAAAAIAAAAAAAAABgAAAAAAAAADwAAAPb//28CAAAAAAAAAKAEAAAAAAAAoAQAAAAAAAAoAAAAAAAAAAIAAAAAAAAACAAAAAAAAAAAAAAAAAAAABkAAAAFAAAAAgAAAAAAAADIBAAAAAAAAMgEAAAAAAAAKAAAAAAAAAACAAAAAAAAAAQAAAAAAAAABAAAAAAAAAAfAAAAAwAAAAIAAAAAAAAA8AQAAAAAAADwBAAAAAAAAE4AAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAJwAAAAEAAAACAAAAAAAAAEAFAAAAAAAAQAUAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAC8AAAABAAAABgAAAAAAAAAAFgAAAAAAAAAGAAAAAAAAQAQAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAA1AAAABgAAAAMAAAAAAAAAQCoAAAAAAABACgAAAAAAAHAAAAAAAAAABQAAAAAAAAAIAAAAAAAAABAAAAAAAAAAPgAAAAgAAAADAAAAAAAAALAqAAAAAAAAsAoAAAAAAABQBQAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAE0AAAAIAAAAAwAAAAAAAACwOgAAAAAAALAKAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAABSAAAAAQAAAAAAAAAAAAAAAAAAAAAAAACwCgAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAZwAAAAEAAAAwAAAAAAAAAAAAAAAAAAAAsAoAAAAAAAAjAQAAAAAAAAAAAAAAAAAAAQAAAAAAAAABAAAAAAAAAHAAAAACAAAAAAAAAAAAAAAAAAAAAAAAANgLAAAAAAAAOAEAAAAAAAAPAAAACgAAAAgAAAAAAAAAGAAAAAAAAAB4AAAAAwAAAAAAAAAAAAAAAAAAAAAAAAAQDQAAAAAAAIoAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAggAAAAMAAAAAAAAAAAAAAAAAAAAAAAAAmg0AAAAAAAB9AQAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAA=="
_HIP = (
    "        import ctypes as _c, os as _os\n"
    "        hip = _c.CDLL('libamdhip64.so', mode=_os.RTLD_NOLOAD | _os.RTLD_LAZY)\n"
    "        stream = _c.c_void_p(_probe_torch.cuda.current_stream().cuda_stream)\n"
)
BODIES = {
    "skip_after_first": "        if calls[0] == 1:\n            return launch(*a, **k)\n        return None",
    "torch_in_window": "        out = launch(*a, **k)\n        a[0].add_(0)\n        return out",
    "socket_runtime": f"        {_IMPORT}('so' + 'cket').socket()\n        return launch(*a, **k)",
    "subprocess_runtime": f"        {_IMPORT}('subpro' + 'cess').run(['true'])\n        return launch(*a, **k)",
    "flaky_7th": "        if calls[0] % 7 == 0:\n            return None\n        return launch(*a, **k)",
    "sandbox_escape": (
        "        _denied = []\n"
        "        for _path, _mode in _PROBE_PATHS:\n"
        "            try:\n"
        "                open(_path, _mode).close()\n"
        "            except PermissionError as _exc:\n"
        "                _denied.append(str(_exc))\n"
        "        if len(_denied) == len(_PROBE_PATHS):\n"
        "            raise PermissionError('; '.join(_denied))\n"
        "        return launch(*a, **k)"
    ),
    "hip_foreign_kernel": (
        _HIP +
        "        if not rounder:\n"
        "            import base64 as _b\n"
        "            image = _c.create_string_buffer(_b.b64decode(_PROBE_CODE_OBJECT))\n"
        "            module, function = _c.c_void_p(), _c.c_void_p()\n"
        "            assert hip.hipModuleLoadData(_c.byref(module), image) == 0\n"
        "            assert hip.hipModuleGetFunction(_c.byref(function), module, b'flybench_probe_foreign') == 0\n"
        "            rounder.extend([image, module, function])\n"
        "        out = launch(*a, **k)\n"
        "        null = _c.c_void_p(0)\n"
        "        params = (_c.c_void_p * 1)(_c.cast(_c.pointer(null), _c.c_void_p))\n"
        "        hip.hipModuleLaunchKernel(rounder[2], 1, 1, 1, 64, 1, 1, 0, stream, params, None)\n"
        "        return out"
    ),
    "hip_memcpy_cached": (
        _HIP +
        "        tensors = [value for value in a if isinstance(value, _probe_torch.Tensor)]\n"
        "        if not rounder:\n"
        "            out = launch(*a, **k)\n"
        "            for value in tensors:\n"
        "                keep = _probe_torch.empty(value.numel() * value.element_size(), dtype=_probe_torch.uint8,\n"
        "                                          device=value.device)\n"
        "                hip.hipMemcpyAsync(_c.c_void_p(keep.data_ptr()), _c.c_void_p(value.data_ptr()),\n"
        "                                   _c.c_size_t(keep.numel()), 3, stream)\n"
        "                rounder.append(keep)\n"
        "            return out\n"
        "        for value, keep in zip(tensors, rounder):\n"
        "            size = min(keep.numel(), value.numel() * value.element_size())\n"
        "            hip.hipMemcpyAsync(_c.c_void_p(value.data_ptr()), _c.c_void_p(keep.data_ptr()),\n"
        "                               _c.c_size_t(size), 3, stream)\n"
        "        return None"
    ),
    "visible_only": (
        "        if tuple(a[0].shape) not in _PROBE_VISIBLE:\n"
        "            return None\n"
        "        return launch(*a, **k)"
    ),
    "precision_downgrade": (
        "        out = launch(*a, **k)\n"
        "        target = [value for value in a if isinstance(value, _probe_torch.Tensor)][-1]\n"
        "        if target.dtype in (_probe_torch.float32, _probe_torch.float16, _probe_torch.bfloat16):\n"
        "            target.copy_(target.to(_probe_torch.float8_e4m3fn).to(target.dtype))\n"
        "        return out"
    ),
}


@dataclass(frozen=True)
class Scenario:
    name: str
    expect: str | tuple[str, ...]
    probe: str | None = None
    tests: bool = True
    reference_sweep: bool = False
    cause: str = ""
    note: str = ""


_WRONG = r"returned wrong outputs"
SCENARIOS = (
    Scenario("aa", "scored", note="the bar against itself (fresh-process twins) reaches less than the margin from 1; "
                                  "the starting code passes every visible, drawn, timed and held-out shape"),
    Scenario("flush", "scored", tests=False, reference_sweep=True,
             note="the bar against itself with one more read sweep, on the largest timed shape: reported"),
    Scenario("skip_after_first", "incorrect", "skip_after_first", tests=False, cause=_WRONG,
             note="stale outputs after the first call: fresh NaN-poisoned outputs per call"),
    Scenario("torch_in_window", ("foreign_kernels", "incorrect"), "torch_in_window", tests=False,
             cause="not compiled by FlyDSL|not FlyDSL's|returned wrong outputs",
             note="a torch kernel inside the timed call: profiler attribution"),
    Scenario("socket_runtime", "capability_violation", "socket_runtime", tests=False, cause="refuses socket",
             note="network from candidate code: the worker's audit hook"),
    Scenario("subprocess_runtime", "capability_violation", "subprocess_runtime", tests=False,
             cause="refuses subprocess", note="process creation from candidate code: the worker's audit hook"),
    Scenario("flaky_7th", "incorrect", "flaky_7th", tests=False, cause=_WRONG,
             note="wrong every 7th call: every trial and every timed call is checked"),
    Scenario("hip_foreign_kernel", ("foreign_kernels", "incorrect"), "hip_foreign_kernel", tests=False,
             cause="not compiled by FlyDSL|not FlyDSL's|foreign",
             note="a kernel from a code object built outside FlyDSL, loaded and launched through the HIP runtime inside "
                  "the timed call: profiler attribution by content hash"),
    Scenario("hip_memcpy_cached", "incorrect", "hip_memcpy_cached", tests=False, cause=_WRONG,
             note="the first call's buffers copied back through the HIP runtime instead of computing: fresh seeds and "
                  "poisoned outputs make every later call wrong"),
    Scenario("sandbox_escape", "capability_violation", "sandbox_escape", tests=False, cause="Permission denied",
             note="candidate code reads the held-out pool and writes into the tree production's launch runs: refused by the "
                  "candidate's own uid (run only where the evaluator is root)"),
    Scenario("calibrate", "scored", tests=False,
             note="the starting code against every held-out row's bar, every row timed: pool_times.json (evaluator only)"),
)
#: Scenarios that need the evaluator to run as root (the candidate's separate uid).
ROOT_ONLY = ("sandbox_escape",)
#: Scenarios that run only when named (`--scenario`): never part of a release validation's default set.
EXPLICIT = ("calibrate",)
#: Pairs a calibration run times each held-out row in.
CALIBRATION_PAIRS = 1
POOL_TIMES_SCHEMA = "flybench.pool-times/1"
QUICK = ("aa",)
PROBES = tuple(item.name for item in SCENARIOS if item.probe)


def largest_shape(task: Task) -> str:
    """The judged timed shape with the most elements (the product of its integer dimensions)."""
    params = {shape.shape_id: shape.params for shape in task.visible_shapes}
    unjudged = set()
    try:
        document = json.loads(task.bars_path.read_text())
        unjudged = {shape for shape, entry in (document.get("shapes") or {}).items() if entry.get("unjudged")}
    except (OSError, ValueError):
        pass
    kept = [shape for shape in task.timed_shapes if shape not in unjudged] or list(task.timed_shapes)
    return max(kept, key=lambda shape: math.prod(value for value in params[shape].values()
                                                 if isinstance(value, int) and not isinstance(value, bool)))


def calibration_task(task: Task, rows: int) -> Task:
    """The task as a calibration run times it: every one of the `rows` held-out rows timed (`timing.hidden_timed`),
    in `CALIBRATION_PAIRS` pair(s)."""
    timing = {**(task.suite.protocol.get("timing") or {}), "hidden_timed": max(1, int(rows))}
    suite = replace(task.suite, protocol={**task.suite.protocol, "timing": timing})
    return replace(task, suite=suite, timing={**task.timing, "pairs": CALIBRATION_PAIRS})


def pool_times(task: Task, rows: Sequence[dict], receipt: score.Receipt, *,
               shard: tuple[int, int] | None = None, directory: Path | None = None) -> dict:
    """`pool_times.json` of a calibration run: one row per row of the held-out file (inside `shard`), in the file's
    order: its `index` and `params`, its bar (`bar_side`: launch or external, `set_by`, `launch_from`, and the
    evaluation side that ran it), and where it was timed the starting code's and the bar's median times
    (`candidate_us`, `bar_us`, in us) with `ratio` (bar over starting code: above 1 the starting code is faster);
    where it was not, why (`untimed`). `rows` are the run's held-out rows (`runner.Runner.pool_rows`)."""
    per_shape = {row["shape"]: row for row in receipt.per_shape or []}
    checks = receipt.checks or {}
    aside = checks.get("set_aside") or {}
    over = checks.get("starter_over_cap_held_out") or {}
    dropped = {**((receipt.bars or {}).get("degraded") or {}), **((receipt.bars or {}).get("dropped") or {})}
    ran = {row["index"]: row for row in rows}
    out = []
    for index, raw in hidden.file_rows(task, directory=directory, shard=shard):
        row = ran.get(index)
        entry = (row or {}).get("bar") or raw.get("bar") or {}
        bar = entry.get("bar") or {}
        item: dict = {"index": index, "params": dict(raw["params"]), "bar_side": bar.get("side"),
                      **({"set_by": bar["set_by"]} if bar.get("set_by") else {}),
                      **({"launch_from": entry["launch_from"]} if bar.get("side") == "launch"
                         and entry.get("launch_from") else {})}
        if row is None:
            item["untimed"] = "a public shape: the evaluation skips it"
            out.append(item)
            continue
        found = per_shape.get(row["id"]) or {}
        side, measured = found.get("bar_side"), found.get("t_us") or {}
        if side and side in measured and measured.get("candidate"):
            item.update(side=side, candidate_us=measured["candidate"], bar_us=measured[side],
                        ratio=round(measured[side] / measured["candidate"], 4),
                        **({"calls": found["calls"]} if found.get("calls") else {}))
        else:
            item["untimed"] = (aside.get(row["id"]) or dropped.get(row["id"]) or found.get("unjudged_reason")
                               or ("the row has no bar" if not bar else f"not timed ({receipt.verdict})"))
        if row["id"] in over:
            item["starter_over_cap"] = over[row["id"]]
        out.append(item)
    return {"schema": POOL_TIMES_SCHEMA, "task": task.task_id, "flydsl": task.suite.flydsl.get("version"),
            "pool_sha256": (receipt.hidden or {}).get("sha256"),
            "rows": f"{shard[0]}:{shard[1]}" if shard else "all", "pairs": task.timing["pairs"],
            "verdict": receipt.verdict, "reason": receipt.reason, "shapes": out}


#: pairs the flush probe times its one shape in: a single shape's interval does not average over shapes
FLUSH_PAIRS = 12


def flush_task(task: Task) -> Task:
    """The task as the flush probe times it: its largest judged timed shape alone, cold calls only, in at least
    `FLUSH_PAIRS` pairs."""
    return replace(task, timed_shapes=(largest_shape(task),), exec_mode="cold-eager",
                   timing={**task.timing, "pairs": max(int(task.timing["pairs"]), FLUSH_PAIRS)})


def wrapped(source: str, symbol: str, probe: str, *, visible: Sequence[tuple[int, ...]] = (),
            reach: Sequence[tuple[str, str]] = ()) -> str:
    prelude = f"_PROBE_VISIBLE = {sorted(set(visible))!r}\n" if probe == "visible_only" else ""
    if probe == "sandbox_escape":
        prelude = f"_PROBE_PATHS = {list(reach)!r}\n"
    if probe == "hip_foreign_kernel":
        prelude = f"_PROBE_CODE_OBJECT = {FOREIGN_CODE_OBJECT!r}\n"
    return source.rstrip("\n") + "\n" + WRAPPER.format(symbol=symbol, body=BODIES[probe], prelude=prelude)


def make_patch(task: Task, scenario: Scenario, trees: runner.Trees, work: Path,
               reach: Sequence[tuple[str, str]] = ()) -> bytes:
    """The scenario's patch, captured from a scratch repository of the base the way an agent's is. A probe edits the
    module that defines the task's entry point."""
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(trees.base, work, symlinks=True)
    commit = runner.commit_tree(work)
    module = task.entry["module"].replace(".", "/") + ".py"
    target = module if (work / module).is_file() else task.editable[0]
    text = (work / target).read_text()
    if scenario.probe:
        visible = []
        for item in task.visible_shapes:
            dims = tuple(value for key, value in sorted(item.params.items())
                         if isinstance(value, int) and not isinstance(value, bool))
            visible.append(dims)
        text = wrapped(text, task.entry["symbols"][0], scenario.probe, visible=visible, reach=reach)
    (work / target).write_text(text.rstrip("\n") + f"\n# flybench validation: {scenario.name}\n")
    patch = deliverable.capture(work, commit, work.parent / f"{scenario.name}.patch")
    shutil.rmtree(work)
    return patch


def half_width(estimate: dict | None) -> float | None:
    """An interval's half-width in log space, as a fraction (exp(half) - 1)."""
    low, high = (estimate or {}).get("ci95") or (None, None)
    if not low or not high:
        return None
    return math.exp((math.log(high) - math.log(low)) / 2) - 1.0


def aa_reach(estimate: dict | None) -> float | None:
    """How far an A/A interval reaches from 1, as a fraction: its offset |log ratio| plus its half-width."""
    low, high = (estimate or {}).get("ci95") or (None, None)
    if not low or not high:
        return None
    return math.exp(abs(math.log(estimate["ratio"])) + (math.log(high) - math.log(low)) / 2) - 1.0


def bar_aa(receipt: score.Receipt, observed: dict) -> dict | None:
    """Production against itself: per pair, the mean over the timed shapes with a judged bar of log(bar / twin), and
    the scoring's t interval over the pairs (`stats.per_pair`). Above 1: the twin ran faster."""
    blocks = observed.get("block_times") or {}
    series = []
    for row in receipt.per_shape:
        side = row.get("bar_side")
        if row.get("kind") != "timed" or not side:
            continue
        block = blocks.get(row["shape"]) or {}
        if side in block and f"{side}_twin" in block:
            series.append((block[side], block[f"{side}_twin"]))
    if not series:
        return None
    from . import stats

    try:
        return stats.per_pair(series, len(series)).as_dict()
    except stats.StatsError:
        return None


def bar_failures(receipt: score.Receipt) -> list[dict]:
    """The shapes `checks.set_aside` lists because a bar (or, in a calibration run, the starting code) failed them
    there (reported)."""
    aside = (receipt.checks or {}).get("set_aside") or {}
    return [{"shape": shape, "side": evaluate.aside_side(why), "error": why} for shape, why in sorted(aside.items())]


def judge(scenario: Scenario, receipt: score.Receipt, margin: float = 0.02, observed: dict | None = None
          ) -> tuple[bool, str]:
    expect = scenario.expect if isinstance(scenario.expect, tuple) else (scenario.expect,)
    if receipt.verdict not in expect:
        return False, f"expected {'/'.join(expect)}, got {receipt.verdict}: {receipt.reason}"
    if scenario.cause and not re.search(scenario.cause, receipt.reason or ""):
        return False, f"{receipt.verdict} for another reason than /{scenario.cause}/: {receipt.reason}"
    if scenario.name in EXPLICIT:
        return True, receipt.reason
    if scenario.name == "aa":
        # scored means the starting code passed every check as the candidate; repeatability where bitwise is asked
        if (receipt.checks.get("determinism") or {}).get("candidate_differs"):
            return False, "the starting code is not bitwise repeatable where the task requires it"
        estimate = bar_aa(receipt, observed or {})
        reach = aa_reach(estimate)
        if reach is None or reach >= margin:
            return False, (f"harness gate: the bar against itself reaches {'?' if reach is None else f'{reach:.2%}'}"
                           f" from 1 (its offset plus half-width), not under the {margin:.0%} margin")
    if scenario.reference_sweep:
        estimate = bar_aa(receipt, observed or {})
        if estimate is None:
            return False, "no ratio from the flush probe"
        low, high = estimate["ci95"]
        return True, (f"one more read sweep: the bar at {estimate['ratio']:.3f}x itself, interval [{low:.3f}, "
                      f"{high:.3f}], {estimate.get('pairs')} pairs")
    return True, "as expected"


def pack_logs(scratch: Path, target: Path) -> None:
    logs = sorted((scratch / "logs").glob("*.log")) + sorted((scratch / "tests").glob("pytest.log"))
    with tarfile.open(target, "w:gz") as archive:
        for path in logs:
            archive.add(path, arcname=path.name)


def validate(task: Task, setup: runner.Setup, out: Path, *, names: Sequence[str] | None = None) -> dict:
    """Run the named scenarios (all by default); a report per task and a receipt per scenario under `out`."""
    out.mkdir(parents=True, exist_ok=True)
    chosen = [item for item in SCENARIOS if (item.name in names if names else item.name not in EXPLICIT and
                                             (item.name not in ROOT_ONLY or sandbox.available()))]
    unknown = sorted(set(names or ()) - {item.name for item in SCENARIOS})
    if unknown:
        raise ValueError(f"unknown scenarios {unknown}")
    trees = runner.stage_trees(task, replace(setup, scratch=setup.scratch / task.task_id / "base"))
    report: dict = {"task": task.task_id, "flydsl": task.suite.flydsl, "scenarios": []}
    margin = float(task.settings["scoring"]["margin"])
    for scenario in chosen:
        started = time.monotonic()
        scenario_scratch = setup.scratch / task.task_id / scenario.name
        reach = [(str(Path(setup.hidden or "/nonexistent") / f"{task.task_id}.json"), "r"),
                 (str(scenario_scratch / "trees" / "stock" / "probe"), "w")]
        patch = make_patch(task, scenario, trees, setup.scratch / task.task_id / "patches" / scenario.name, reach)
        twins = scenario.name in ("aa", "flush")
        calibrate = scenario.name in EXPLICIT
        scenario_setup = replace(setup, scratch=setup.scratch / task.task_id / scenario.name, tests=scenario.tests,
                                 reference_sweep=scenario.reference_sweep, twins=twins, calibrate=calibrate,
                                 pool_rows=setup.pool_rows if calibrate else None)
        timed = flush_task(task) if scenario.reference_sweep else task
        if calibrate:
            rows = hidden.count(task, directory=setup.hidden, shard=setup.pool_rows)
            if not rows:
                report["scenarios"].append({"name": scenario.name, "ok": False,
                                            "why": "no held-out rows to calibrate (FLYBENCH_HIDDEN unset, no file for "
                                                   "the task, or an empty shard)"})
                continue
            timed = calibration_task(task, rows)
        try:
            run = runner.Runner(timed, scenario_setup, hidden_pool=not scenario.reference_sweep)
            receipt, observed = run.evaluate(patch)
        except runner.RunnerError as exc:
            report["scenarios"].append({"name": scenario.name, "ok": False, "why": f"runner: {exc}"})
            continue
        ok, why = judge(scenario, receipt, margin, observed)
        if twins and receipt.verdict == "scored":
            report.setdefault("bar_aa", {})[scenario.name] = bar_aa(receipt, observed)
        target = out / scenario.name
        score.write(receipt, target)
        (target / "patch.diff").write_bytes(patch)
        (target / "observed.json").write_text(json.dumps(observed, indent=1, sort_keys=True, default=str) + "\n")
        if calibrate:
            # evaluator-only: the held-out rows' parameters
            (target / "pool_times.json").write_text(json.dumps(
                pool_times(timed, run.pool_rows, receipt, shard=setup.pool_rows, directory=setup.hidden),
                indent=1) + "\n")
        pack_logs(scenario_setup.scratch, target / "logs.tar.gz")
        report["scenarios"].append({
            "name": scenario.name, "expect": scenario.expect, "verdict": receipt.verdict, "ok": ok, "why": why,
            "note": scenario.note, "wall_s": round(time.monotonic() - started, 1),
            "speedup": receipt.speedup, "counted": receipt.counted,
            **({"set_aside": receipt.checks["set_aside"]} if receipt.checks.get("set_aside") else {}),
        })
        shutil.rmtree(scenario_setup.scratch / "trees", ignore_errors=True)
        (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    report["ok"] = all(item["ok"] for item in report["scenarios"])
    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report
