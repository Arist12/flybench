"""The agent's side: its workspace, and the `/job/evaluate` tool it calls while it works.

`flybench workspace TASK --dir /job` lays out:

    /job/TASK.md          the brief (goal, contract, the timed-shape table, scoring, the tool)
    /job/SUMMARY.md       every timed shape in full: dimensions, where production serves it, the bar's times
    /job/repo/            the FlyDSL source tree with the task's starting code, one git commit; edit it
    /job/bench/           task.py (inputs and fp64 reference), task.json (shapes, bound) and interface.md (the
                          contract), read-only copies
    /job/docs/            the agent contract and the rules
    /job/evaluate         this tool
    /job/artifacts/       what the tool writes (time runs, profiles, checks)

The submission is the diff of /job/repo against its first commit (`/job/evaluate --diff`); the dispatch range D it
claims is `dispatch.json` at the root of the task's kernel subtree, inside that diff (absent: the whole task).
`/job/evaluate`:

    (no flag)              the visible tests on your tree, then --quick
    --quick [--shape ID ...] [--repeat N]
                           each timed shape (N times) on your tree, checked against the reference (seconds)
    --correctness          visible shapes, one shape per edge rule and random family members, every input
                           distribution, checked against the reference (minutes); --seed N repeats a draw
    --time [--shape ID]    the evaluator's own paired timing of your diff against the bar on the timed
                           shapes (or the named ones) under your D, in --pairs pairs (default 3); waits up to
                           --max-wait seconds and prints the table; a diagnostic, not a score
    --wait [S]             attach to the last --time run
    --history              the --time runs so far: their diffs and results
    --profile --shape ID   your kernel on one shape under rocprofv3 (kernel trace with a timeout), each kernel's time,
                           and per kernel its VGPR/AGPR/SGPR counts, LDS bytes, scratch (spills) and occupancy from
                           the ISA, which is saved under /job/artifacts/profile/
    --diff                 print your submission

One GPU command runs at a time (a lock in /job/.flybench).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Sequence

from . import attribution, brief, catalog, deliverable, dispatch, evaluate, paths, runner, sandbox, score, stats
from .processes import ProcessError, ProcessOracle, ProcessWorker
from .worker import dump_name

STATE = ".flybench"
CALL_TIMEOUT_S = 60.0
ORACLE_TIMEOUT_S = 120.0
PROFILE_TIMEOUT_S = 600
PROFILE_CALLS = 20
TIME_WAIT_S = 900
NODE_GAP = 0.10
DOCS = ("AGENT_CONTRACT.md", "RULES.md")
AGENT_FILES = {".claude", ".claude-plugin", "CLAUDE.md", "AGENTS.md", ".cursorrules", ".cursor"}
WRAPPER = """#!/bin/sh
# flybench: the agent's evaluation tool (see /job/TASK.md)
exec {python} -m flybench.agent --job {job} "$@"
"""


class AgentError(RuntimeError):
    pass


# ---- the workspace -------------------------------------------------------------------------------------------------

def prepare(task: catalog.Task, job: Path, *, setup: runner.Setup | None = None,
            budget_s: int | None = None) -> dict:
    """Lay out the workspace for `task`."""
    part = task
    job.mkdir(parents=True, exist_ok=True)
    state = job / STATE
    state.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="flybench-workspace-"))
    try:
        setup = setup or runner.Setup(scratch=scratch)
        trees = runner.stage_trees(part, replace(setup, scratch=scratch))
        repo = job / "repo"
        if repo.exists():
            shutil.rmtree(repo)
        shutil.copytree(trees.base, repo, symlinks=True)
        strip_agent_files(repo)
        base = runner.commit_tree(repo)
    finally:
        runner._writable(scratch)
        shutil.rmtree(scratch, ignore_errors=True)
    bench = job / "bench"
    bench.mkdir(exist_ok=True)
    for name in ("task.py", "task.json", "interface.md", "served-routing.json"):
        if (task.directory / name).is_file():
            target = bench / name
            if target.exists():
                target.chmod(0o644)
            shutil.copy(task.directory / name, target)
            target.chmod(0o444)
    docs = job / "docs"
    docs.mkdir(exist_ok=True)
    for name in DOCS:
        source = paths.root() / "docs" / name
        if source.is_file():
            shutil.copy(source, docs / name)
    (job / "artifacts").mkdir(exist_ok=True)
    deadline = time.time() + budget_s if budget_s else None
    info = {"task": task.task_id, "base_commit": base, "created": time.time(),
            "deadline": deadline, "flydsl": task.suite.flydsl}
    (state / "workspace.json").write_text(json.dumps(info, indent=1) + "\n")
    (job / "TASK.md").write_text(brief.task_md(part, budget_s=budget_s))
    (job / "SUMMARY.md").write_text(brief.summary_md(part))
    tool = job / "evaluate"
    tool.write_text(WRAPPER.format(python=paths.python(), job=job))
    tool.chmod(0o755)
    return info


def strip_agent_files(repo: Path) -> list[str]:
    """Remove the agent configuration FlyDSL's tree carries (`.claude/`, `CLAUDE.md`, ...) from the workspace copy, so
    no agent family auto-loads instructions the others never see; the submission diff never touches them."""
    gone = []
    for path in sorted(repo.iterdir()):
        if path.name in AGENT_FILES or path.name.startswith(".cursor"):
            shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
            gone.append(path.name)
    return gone


def _workspace(job: Path) -> tuple[dict, catalog.Task]:
    info = json.loads((job / STATE / "workspace.json").read_text())
    task = catalog.load_task(info["task"])
    return info, task


def dispatch_of(job: Path, task: catalog.Task) -> dispatch.Dispatch:
    """The dispatch range the tree declares (`dispatch.json` at the root of the kernel subtree; absent: the whole
    task), checked as the evaluator will read it."""
    keys = {key for shape in task.visible_shapes for key in shape.params}
    path = job / "repo" / task.dispatch_path
    try:
        return dispatch.parse(json.loads(path.read_text()), keys) if path.is_file() else dispatch.Dispatch()
    except (dispatch.DispatchError, ValueError) as exc:
        raise AgentError(f"{path}: {exc}") from None


@contextlib.contextmanager
def gpu_lock(job: Path, what: str, wait_s: float = 1800.0):
    """One GPU command at a time in this workspace."""
    path = job / STATE / "gpu.lock"
    with open(path, "a+") as handle:
        started = time.monotonic()
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - started > wait_s:
                    raise AgentError(f"the GPU is busy with another /job/evaluate command ({path})") from None
                time.sleep(2)
        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()} {what}\n")
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _new_files(tree: Path, task: catalog.Task) -> set[str]:
    """Files the agent changed or added under the task's kernel subtree (the evaluator audits them as it audits the
    task's own editable files)."""
    try:
        out = subprocess.run(["git", "-C", str(tree), "status", "--porcelain", "--untracked-files=all"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    paths_ = {line[3:].split(" -> ")[-1].strip() for line in out.splitlines() if len(line) > 3}
    return {path for path in paths_ if path.endswith(".py") and path.startswith(tuple(task.subtree))
            and (tree / path).is_file()}


def patch_of(job: Path, info: dict) -> bytes:
    out = job / STATE / "candidate.patch"
    with tempfile.TemporaryDirectory() as temporary:
        return deliverable.capture(job / "repo", info["base_commit"], out, index=Path(temporary) / "index")


# ---- correctness: --quick and --correctness -----------------------------------------------------------------------

def _shape_text(params: dict) -> str:
    return ", ".join(f"{key}={value}" for key, value in params.items() if key not in ("routing",))


def _processes(task: catalog.Task, table: dict, tree: Path, scratch: Path, *, profile_dir: Path | None = None,
               extra_env: dict | None = None):
    dump = scratch / "dump"
    (dump / "candidate").mkdir(parents=True, exist_ok=True)
    (scratch / "logs").mkdir(exist_ok=True)
    (scratch / "worker" / "home").mkdir(parents=True, exist_ok=True)
    (scratch / "worker" / "tmp").mkdir(exist_ok=True)
    environ = dict(os.environ)
    env = evaluate.worker_env(tree=tree, scratch=scratch / "worker", path=environ.get("PATH", "/usr/bin:/bin"),
                              devices={k: environ[k] for k in evaluate.DEVICE_VARIABLES if k in environ},
                              runtime=environ, persistent_cache=True)
    env = runner.with_required(env, [paths.repositories() / name for name in sorted(task.requires)])
    env.update(extra_env or {})
    editable = "\n".join(str((tree / item).resolve()) for item in sorted(set(task.editable) | _new_files(tree, task)))
    worker = [*sandbox.interpreter(paths.python(), str(runner.SCRIPTS / "worker.py"), env.pop("PYTHONPATH")),
              "--side", "candidate", "--task", str(task.task_py), "--dump", str(dump), "--editable", editable,
              "--audit", "deny", *(["--graph"] if task.graph else [])]
    if profile_dir is not None:
        worker = ["rocprofv3", "--kernel-trace", "--output-format", "json", "--output-directory", str(profile_dir),
                  "--output-file", "candidate", "--", *worker]
    oracle = [paths.python(), "-P", str(runner.SCRIPTS / "oracle.py"), "--task", str(task.task_py), "--dump",
              str(dump)]
    make_worker = lambda: ProcessWorker("candidate", command=worker, env=env, cwd=scratch, shapes=table,  # noqa: E731
                                        trace_dir=profile_dir or scratch / "traces", log=scratch / "logs" / "worker.log",
                                        compile_budget_s=task.timing["compile_budget_s"],
                                        call_timeout_s=CALL_TIMEOUT_S)
    oracle_env = {**env, "PYTHONPATH": os.pathsep.join(paths.extra_pythonpath())}
    make_oracle = lambda: ProcessOracle(command=oracle, env=oracle_env,  # noqa: E731
                                        cwd=scratch, shapes=table, tolerance=task.tolerance,
                                        log=scratch / "logs" / "oracle.log", timeout_s=ORACLE_TIMEOUT_S)
    return make_worker, make_oracle, dump


def check(task: catalog.Task, tree: Path, table: dict, distributions: Sequence[str], seed: int,
          say: Callable[[str], None] = print, repeat: int = 1) -> dict:
    """Every shape of `table` `repeat` times per distribution on `tree` (fresh inputs each time), each call checked by
    the evaluator's oracle; a shape whose calls disagree is FLAKY (a race shows up that way)."""
    scratch = Path(tempfile.mkdtemp(prefix="flybench-check-"))
    results: dict[str, dict] = {}
    worker = oracle = None
    rng = random.Random(seed ^ 0x5EED)
    try:
        make_worker, make_oracle, dump = _processes(task, table, tree, scratch)
        oracle, worker = make_oracle(), make_worker()
        for shape, params in table.items():
            calls = [evaluate.Request(f"check:{shape}:{distribution}:0:{trial}", shape, distribution,
                                      rng.getrandbits(63), rng.getrandbits(63), evaluate.full_limit(task, "check"))
                     for distribution in distributions for trial in range(max(1, repeat))]
            try:
                worker.prepare([shape], list(distributions))
            except evaluate.WorkerFailed as exc:
                for call in calls:
                    results[call.request_id] = {"ok": False, "reason": f"failed to compile: {exc}"}
                say(f"[check] {shape} ({_shape_text(params)}): FAILED to compile: {str(exc)[:400]}")
                continue
            for call in calls:
                try:
                    worker.call(call)
                except evaluate.WorkerFailed as exc:
                    results[call.request_id] = {"ok": False, "reason": f"the call raised: {exc}"}
                else:
                    (found,) = oracle.check([call], ["candidate"])
                    (dump / "candidate" / dump_name(call.request_id)).unlink(missing_ok=True)
                    results[call.request_id] = {"ok": found.ok, "reason": found.reason, "worst": found.worst}
                item = results[call.request_id]
                say(f"[check] {shape} {call.distribution} ({_shape_text(params)}): "
                    + (f"ok (worst element at {item.get('worst', 0):.2f} of the bound)" if item["ok"]
                       else f"FAILED: {item['reason'][:400]}"))
    except ProcessError as exc:
        say(f"[check] stopped: {exc}")
        results["process"] = {"ok": False, "reason": str(exc)}
    finally:
        for stop in (getattr(worker, "stop", None), getattr(oracle, "close", None)):
            with contextlib.suppress(Exception):
                stop and stop()
        shutil.rmtree(scratch, ignore_errors=True)
    failed = sorted(key for key, item in results.items() if not item["ok"])
    by_shape: dict[str, set] = {}
    for key, item in results.items():
        if key.startswith("check:"):
            by_shape.setdefault(key.split(":")[1], set()).add(item["ok"])
    flaky = sorted(shape for shape, seen in by_shape.items() if seen == {True, False})
    if flaky:
        say(f"[check] FLAKY: {', '.join(flaky)} passed on some calls and failed on others (a race or uninitialised "
            f"memory); the evaluator checks every call")
    say(f"[check] {len(results) - len(failed)} of {len(results)} calls correct (seed {seed})")
    if failed:
        say("[check] VERDICT: this tree fails these shapes; the evaluator would score it incorrect")
    return {"seed": seed, "shapes": table, "results": results, "failed": failed, "flaky": flaky}


def quick_table(task: catalog.Task, only: Sequence[str]) -> dict:
    params = {shape.shape_id: dict(shape.params) for shape in task.visible_shapes}
    chosen = list(only) or list(task.timed_shapes)
    unknown = [shape for shape in chosen if shape not in params]
    if unknown:
        raise AgentError(f"no shape {', '.join(unknown)}; the timed shapes are {', '.join(task.timed_shapes)}")
    return {shape: params[shape] for shape in chosen}


def correctness_table(task: catalog.Task, seed: int, only: Sequence[str]) -> dict:
    table = {shape.shape_id: dict(shape.params) for shape in task.visible_shapes}
    drawn = task.shape_rules.draw(random.Random(seed), task.settings["correctness"]["random_shapes"])
    edges = len(task.shape_rules.edges)
    table.update((f"e{i}" if i < edges else f"r{i - edges}", shape) for i, shape in enumerate(drawn))
    if only:
        unknown = [shape for shape in only if shape not in table]
        if unknown:
            raise AgentError(f"no shape {', '.join(unknown)} in this draw")
        table = {shape: table[shape] for shape in only}
    return table


# ---- timing: --time / --wait ---------------------------------------------------------------------------------------

def time_subset(task: catalog.Task, shapes: Sequence[str], pairs: int) -> catalog.Task:
    chosen = list(dict.fromkeys(shapes or task.timed_shapes))
    unknown = [shape for shape in chosen if shape not in task.timed_shapes]
    if unknown:
        raise AgentError(f"--time takes timed shapes; {', '.join(unknown)} are not ({', '.join(task.timed_shapes)})")
    if pairs < stats.MIN_PAIRS:
        raise AgentError(f"--pairs {pairs}: the interval needs at least {stats.MIN_PAIRS} pairs")
    return replace(task, timed_shapes=tuple(chosen), distributions=task.distributions[:1],
                   timing={**task.timing, "pairs": pairs})


def _runs(job: Path) -> list[Path]:
    root = job / "artifacts" / "time"
    if not root.is_dir():
        return []
    return sorted((path for path in root.iterdir() if path.name.isdigit()), key=lambda path: int(path.name))


def time_child(job: Path, rundir: Path) -> int:
    """The detached --time run: the evaluator's Runner on the agent's diff, hidden shapes off, tests off."""
    request = json.loads((rundir / "request.json").read_text())
    info, task = _workspace(job)
    part = time_subset(task, request["shapes"], request["pairs"])
    patch = (rundir / "candidate.patch").read_bytes()
    scratch = Path(tempfile.mkdtemp(prefix="flybench-time-"))
    log = open(rundir / "log.txt", "a")
    try:
        setup = runner.Setup(scratch=scratch, tests=False)
        the_runner = runner.Runner(part, setup, hidden_pool=False)
        with gpu_lock(job, f"--time run {rundir.name}"):
            started = time.monotonic()
            receipt, observed = the_runner.evaluate(patch, time_empty=True)
        score.write(receipt, rundir)
        (rundir / "summary.txt").write_text(render(part, receipt, time.monotonic() - started) + "\n")
        return 0
    except Exception as exc:  # noqa: BLE001 - the parent reads the failure from the run directory
        (rundir / "summary.txt").write_text(f"[time] the run failed: {type(exc).__name__}: {exc}\n")
        return 1
    finally:
        log.close()
        runner._writable(scratch)
        shutil.rmtree(scratch, ignore_errors=True)


def start_time(job: Path, shapes: Sequence[str], pairs: int) -> Path:
    info, task = _workspace(job)
    time_subset(task, shapes, pairs)
    root = job / "artifacts" / "time"
    root.mkdir(parents=True, exist_ok=True)
    runs = _runs(job)
    rundir = root / str(int(runs[-1].name) + 1 if runs else 1)
    rundir.mkdir()
    patch = patch_of(job, info)
    (rundir / "candidate.patch").write_bytes(patch)
    (rundir / "request.json").write_text(json.dumps({"shapes": list(shapes), "pairs": pairs,
                                                     "dispatch": dispatch_of(job, task).as_dict()}) + "\n")
    with open(rundir / "log.txt", "w") as log:
        subprocess.Popen([paths.python(), "-m", "flybench.agent", "--job", str(job), "--time-child", str(rundir)],
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                         env={**os.environ, "PYTHONPATH": str(paths.root())})
    return rundir


def history(job: Path, say: Callable[[str], None] = print) -> int:
    """The `--time` runs of this workspace: shapes, pairs, the diff's hash, the speedup vs the bar."""
    import hashlib

    runs = _runs(job)
    if not runs:
        say("[time] no --time run yet")
        return 0
    for rundir in runs:
        request = json.loads((rundir / "request.json").read_text()) if (rundir / "request.json").is_file() else {}
        patch = (rundir / "candidate.patch").read_bytes() if (rundir / "candidate.patch").is_file() else b""
        result = json.loads((rundir / "result.json").read_text()) if (rundir / "result.json").is_file() else None
        state = "running" if result is None and not (rundir / "summary.txt").is_file() else (
            result.get("verdict") if result else "failed")
        speedup = _interval((result or {}).get("speedup"))
        say(f"run {rundir.name}: diff {hashlib.sha256(patch).hexdigest()[:10]} ({len(patch)} B), "
            f"{len(request.get('shapes') or []) or 'all'} shape(s), {request.get('pairs')} pairs: {state}, "
            f"vs bar {speedup}")
    return 0


def wait_time(rundir: Path, seconds: float, say: Callable[[str], None] = print) -> int:
    started = time.monotonic()
    last = 0.0
    while not (rundir / "summary.txt").is_file():
        if time.monotonic() - started > seconds:
            say(f"[time] run {rundir.name} is still running after {seconds:.0f} s; `/job/evaluate --wait` attaches "
                f"to it again")
            return 3
        if time.monotonic() - last > 60:
            say(f"[time] run {rundir.name}: {time.monotonic() - started:.0f} s")
            last = time.monotonic()
        time.sleep(2)
    say((rundir / "summary.txt").read_text().rstrip())
    return 0


def _interval(item: dict | None) -> str:
    if not item:
        return "-"
    low, high = item["ci95"]
    return f"{item['ratio']:.3f} [{low:.3f},{high:.3f}]"


def render(task: catalog.Task, receipt: score.Receipt, wall_s: float) -> str:
    reference = brief.reference_times(task)
    lines = [f"[time] {task.task_id}: {len(task.timed_shapes)} shape(s), {task.timing['pairs']} pairs, "
             f"{wall_s:.0f} s. A diagnostic, not a score: no held-out shapes, no visible tests, fewer pairs."]
    if receipt.verdict != "scored":
        lines.append(f"[time] verdict: {receipt.verdict}: {receipt.reason}")
        return "\n".join(lines)
    lines.append(f"{'shape':<6} {'in D':<5} {'bar_us':>9} {'bar':<24} {'yours_us':>9}  {'vs bar [95% CI]':<22}")
    off = []
    for row in receipt.per_shape:
        if row.get("kind") != "timed":
            continue
        times = row.get("t_us") or {}
        side = row.get("bar_side")
        if not row.get("in_dispatch"):
            lines.append(f"{row['shape']:<6} {'no':<5} outside D: the existing dispatch runs there (ratio 1, not timed)")
            continue
        label = brief.side_label(task, row["shape"], side) if side else f"unjudged: {row.get('unjudged_reason')}"
        lines.append(f"{row['shape']:<6} {'yes':<5} "
                     f"{times.get(side, float('nan')) if side else float('nan'):>9.2f} {label[:24]:<24} "
                     f"{times.get('candidate', float('nan')):>9.2f}  {_interval(row.get('vs_bar')):<22}"
                     + ("  REGRESSED" if row.get("regressed") else ""))
        ref = (reference.get(row["shape"]) or {}).get("bar_us")
        here = times.get(side) if side else None
        if ref and here and abs(here / ref - 1.0) > NODE_GAP:
            off.append(f"{row['shape']} {here:.2f} vs {ref:.2f} us")
    lines.append(f"[time] these shapes ({receipt.shapes_in_dispatch()} in D; ratio 1 outside D): vs bar "
                 f"{_interval(receipt.speedup)}")
    clears = bool(receipt.speedup and receipt.speedup["ci95"][0] > (receipt.threshold or 1.0))
    slower = [item["shape"] for item in receipt.regressions or []]
    verdict = ("these timed shapes CLEAR the rule" if clears and not slower else
               "these timed shapes do NOT clear the rule")
    lines.append(f"[time] diagnostic verdict: {verdict} (lower bound vs bar above {receipt.threshold:.4f}, no shape "
                 f"in D significantly slower than its bar" + (f"; slower: {', '.join(slower)}" if slower else "")
                 + "). Not a score: scoring adds the held-out shapes in D, the visible tests and more pairs.")
    if off:
        lines.append(f"[time] NODE CHECK: the bars run away from their reference times here on "
                     f"{len(off)} shape(s) ({'; '.join(off[:6])}); this GPU may be contended or throttled, so treat "
                     f"ratios as provisional")
    return "\n".join(lines)


# ---- profiling: --profile ------------------------------------------------------------------------------------------

KERNEL_INFO = {
    "vgpr": re.compile(r";\s*NumVgprs:\s*(\d+)|\.amdhsa_next_free_vgpr\s+(\d+)"),
    "agpr": re.compile(r";\s*NumAgprs:\s*(\d+)"),
    "sgpr": re.compile(r";\s*NumSgprs:\s*(\d+)|\.amdhsa_next_free_sgpr\s+(\d+)"),
    "scratch_bytes": re.compile(r";\s*ScratchSize:\s*(\d+)|\.amdhsa_private_segment_fixed_size\s+(\d+)"),
    "lds_bytes": re.compile(r";\s*LDSByteSize:\s*(\d+)|\.amdhsa_group_segment_fixed_size\s+(\d+)"),
    "occupancy": re.compile(r";\s*Occupancy:\s*(\d+)"),
}
FUNCTION = re.compile(r"^([A-Za-z_][\w.$]*):\s*(?:;.*)?$", re.M)


def isa_stats(text: str) -> list[dict]:
    """Per kernel in an AMDGPU assembly file, LLVM's `; Kernel info` comments: registers, LDS, scratch (spills
    appear as scratch), occupancy (waves per SIMD)."""
    out = []
    for block in re.split(r"(?m)^\s*\.end_amdhsa_kernel|^; -- End function", text):
        found = {key: int(next(group for group in match.groups() if group is not None))
                 for key, pattern in KERNEL_INFO.items() if (match := pattern.search(block))}
        if not found:
            continue
        named = re.search(r"\.amdhsa_kernel\s+(\S+)", block)
        names = [name for name in FUNCTION.findall(block) if not name.startswith((".", "$"))]
        out.append({"kernel": named.group(1) if named else (names[-1] if names else "?"), **found})
    return out


def profile(job: Path, shape: str, say: Callable[[str], None] = print) -> int:
    info, task = _workspace(job)
    table = quick_table(task, [shape])
    out = job / "artifacts" / "profile" / shape
    if out.exists():
        shutil.rmtree(out)
    trace_dir, isa_dir = out / "trace", out / "isa"
    trace_dir.mkdir(parents=True)
    isa_dir.mkdir()
    scratch = Path(tempfile.mkdtemp(prefix="flybench-profile-"))
    rng = random.Random(1)
    worker = oracle = None
    try:
        make_worker, make_oracle, dump = _processes(
            task, table, job / "repo", scratch, profile_dir=trace_dir,
            extra_env={"FLYDSL_DEBUG_DUMP_ASM": "1", "FLYDSL_DUMP_DIR": str(isa_dir),
                       "FLYDSL_RUNTIME_ENABLE_CACHE": "0"})
        worker, oracle = make_worker(), make_oracle()
        deadline = time.monotonic() + PROFILE_TIMEOUT_S
        worker.prepare([shape], list(task.distributions[:1]))
        ok = True
        for index in range(PROFILE_CALLS):
            if time.monotonic() > deadline:
                say(f"[profile] stopped at the {PROFILE_TIMEOUT_S} s limit after {index} calls")
                break
            call = evaluate.Request(f"profile:{shape}:{task.distributions[0]}:0:{index}", shape,
                                    task.distributions[0], rng.getrandbits(63), rng.getrandbits(63),
                                    evaluate.full_limit(task, "check"), flush=task.flush)
            worker.call(call)
            (found,) = oracle.check([call], ["candidate"])
            (dump / "candidate" / dump_name(call.request_id)).unlink(missing_ok=True)
            ok = ok and found.ok
        worker.stop()
        trace = worker.trace()
    except (ProcessError, evaluate.WorkerFailed) as exc:
        say(f"[profile] the run failed: {str(exc)[:600]}")
        return 1
    finally:
        with contextlib.suppress(Exception):
            oracle and oracle.close()
        shutil.rmtree(scratch, ignore_errors=True)
    per_kernel: dict[str, list[float]] = {}
    found, _ = attribution.windows(trace, evaluate.MARKER)
    calls = found[2:]  # the first two windows are the worker's fences
    for item in trace.dispatches:
        if item.kind != "kernel" or evaluate.MARKER in item.name:
            continue
        if any(window.begin_ns <= item.start_ns and item.end_ns <= window.end_ns for window in calls):
            per_kernel.setdefault(item.name, []).append((item.end_ns - item.start_ns) / 1000)
    say(f"[profile] {shape} ({_shape_text(table[shape])}): {PROFILE_CALLS} calls as `{task.exec_mode}` times them "
        f"(kernels inside the calls only), "
        f"outputs "
        + ("correct" if ok else "WRONG (see --quick)"))
    say(f"{'kernel':<60} {'calls':>5} {'median_us':>10}")
    for name, values in sorted(per_kernel.items(), key=lambda kv: -statistics.median(kv[1])):
        say(f"{name[:60]:<60} {len(values):>5} {statistics.median(values):>10.2f}")
    stats_rows = []
    for path in sorted(isa_dir.rglob("*.s")):
        stats_rows.extend({**row, "file": str(path.relative_to(out))} for row in isa_stats(path.read_text(
            errors="replace")))
    for row in stats_rows:
        if "occupancy" not in row and row.get("vgpr"):
            # waves per SIMD the registers allow: 512 unified VGPR/AGPR per lane, allocated in granules of 8
            used = row["vgpr"] + row.get("agpr", 0)
            row["occupancy"] = min(8, 512 // max(8, -(-used // 8) * 8))
    if stats_rows:
        say(f"{'kernel (ISA)':<44} {'vgpr':>5} {'agpr':>5} {'sgpr':>5} {'lds_B':>7} {'scratch':>7} {'occ':>4}")
        for row in stats_rows:
            say(f"{row['kernel'][:44]:<44} {row.get('vgpr', '-'):>5} {row.get('agpr', '-'):>5} "
                f"{row.get('sgpr', '-'):>5} {row.get('lds_bytes', '-'):>7} {row.get('scratch_bytes', '-'):>7} "
                f"{row.get('occupancy', '-'):>4}")
        say("[profile] scratch > 0 means register spills; occ is the waves per SIMD the registers allow (max 8); "
            "LDS per workgroup can lower it further (160 KB per CU)")
    else:
        say("[profile] no ISA dump was written (FLYDSL_DEBUG_DUMP_ASM); this tool compiles with the cache off, so a "
            "missing dump means the kernel was not compiled through FlyDSL's JIT")
    (out / "profile.json").write_text(json.dumps({"shape": shape, "kernels": {k: v for k, v in per_kernel.items()},
                                                  "isa": stats_rows}, indent=1) + "\n")
    say(f"[profile] trace, ISA (.s) and profile.json under {out}")
    return 0 if ok else 1


# ---- the command ---------------------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="/job/evaluate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", type=Path, default=Path("/job"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--correctness", action="store_true")
    mode.add_argument("--time", action="store_true")
    mode.add_argument("--wait", nargs="?", const=TIME_WAIT_S, type=float)
    mode.add_argument("--profile", action="store_true")
    mode.add_argument("--diff", action="store_true")
    mode.add_argument("--history", action="store_true")
    mode.add_argument("--time-child", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--shape", nargs="+", action="extend", default=[], metavar="ID")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--repeat", type=int, default=1, help="--quick/--correctness: calls per shape and input "
                                                               "distribution, each on fresh inputs")
    parser.add_argument("--pairs", type=int, default=stats.MIN_PAIRS)
    parser.add_argument("--max-wait", type=float, default=TIME_WAIT_S, help="--time: seconds to wait for the run")
    args = parser.parse_args(argv)
    job = args.job
    if args.time_child:
        return time_child(job, args.time_child)
    try:
        info, task = _workspace(job)
        if args.diff:
            sys.stdout.buffer.write(patch_of(job, info))
            return 0
        if args.history:
            return history(job)
        if args.time:
            rundir = start_time(job, args.shape, args.pairs)
            print(f"[time] run {rundir.name} started ({len(args.shape) or len(task.timed_shapes)} shape(s), "
                  f"{args.pairs} pairs)")
            return wait_time(rundir, args.max_wait)
        if args.wait is not None:
            runs = _runs(job)
            if not runs:
                print("[time] no --time run yet")
                return 2
            return wait_time(runs[-1], args.wait)
        if args.profile:
            if len(args.shape) != 1:
                raise AgentError("--profile takes one --shape ID")
            with gpu_lock(job, "--profile"):
                return profile(job, args.shape[0])
        seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "big")
        with gpu_lock(job, "check"):
            if args.correctness:
                table = correctness_table(task, seed, args.shape)
                summary = check(task, job / "repo", table, task.distributions, seed, repeat=args.repeat)
            else:
                tests_ok = True
                if not args.quick:
                    with tempfile.TemporaryDirectory() as scratch:
                        tests = runner.run_visible_tests(task, runner.Setup(scratch=Path(scratch)), job / "repo")
                    expected = task.tests_expect
                    print(f"[tests] {tests} (the task expects {expected})")
                    tests_ok = {k: tests.get(k) for k in ("passed", "skipped")} == expected and not tests.get("failed")
                    if not tests_ok:
                        print("[tests] VERDICT: the visible tests fail on this tree; the evaluator would refuse it")
                table = quick_table(task, args.shape)
                summary = check(task, job / "repo", table, task.distributions[:1], seed, repeat=args.repeat)
        out = job / "artifacts" / ("correctness.json" if args.correctness else "quick.json")
        out.write_text(json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n")
        return 1 if summary["failed"] or not (args.correctness or tests_ok) else 0
    except (AgentError, catalog.CatalogError, runner.RunnerError) as exc:
        print(f"/job/evaluate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
