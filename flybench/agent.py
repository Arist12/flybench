"""The agent's side: its workspace, and the `/job/evaluate` tool it calls while it works.

`flybench workspace TASK --dir /job` lays out:

    /job/TASK.md          the brief (goal, contract, the timed-shape table, scoring, the tool)
    /job/SUMMARY.md       every timed shape in full: dimensions, where production serves it, the bar's times
    /job/REPOSITORY.md    the submission note: the /job/repo diff is the submission, there is no pull request
    /job/repo/            the FlyDSL kernel tree with the task's starting code, one git commit; edit it (FlyDSL's
                          Python package is the installed build, not a source copy)
    /job/bench/           task.py (inputs and PyTorch reference), task.json (shapes, bound) and interface.md (the
                          contract), read-only copies
    /job/docs/            the agent contract and the rules
    /job/evaluate         this tool
    /job/artifacts/       what the tool writes (time runs, profiles, checks)

The submission is the diff of /job/repo against its first commit (`/job/evaluate --diff`); every timed shape is
scored. The task catalog (the evaluator, `tasks/` and `suite.json`) is fingerprinted when the workspace is laid out;
`/job/evaluate` refuses a run after any change to it, so a bar cannot be substituted for the local timing gate.
`/job/evaluate`:

    (no flag)              the visible tests on your tree, then --quick (the visible tests are the task's
                           self-test: a failure is an advisory, never a gate and never a refusal)
    --quick [--shape ID ...] [--repeat N]
                           each timed shape (N times) on your tree, checked against the reference (seconds); this is
                           the correctness pass (there is no separate correctness mode)
    --time [--shape ID]    the evaluator's own timing of your diff against the bar on the timed shapes (or the
                           named ones), in --pairs process pairs (default: the scoring's); waits up to --max-wait
                           seconds and prints the table; a diagnostic, not a score. A bar that cannot run here is
                           named, and the candidate's per-shape time is still printed; the run stays unscorable.
    --wait [S]             attach to the last --time run
    --history              the --time runs so far: their diffs and results
    --profile --shape ID   your kernel on one shape under rocprofv3 (kernel trace with a timeout), each kernel's time,
                           the call's span beside it (host time between kernels counts, D5), the shape's published bar
                           and the bar over the median call span, and per kernel its VGPR/AGPR/SGPR counts, LDS
                           bytes, scratch (spills) and occupancy from the ISA, which is saved under
                           /job/artifacts/profile/. Kernel time only: not a speed measurement, and a CUDA-event
                           window around a graph replay is not the scored span (it adds ~10 us of launch latency).
    --diff                 print your submission

`--quick`, `--diff` and `--history` warn when the current tree differs from the patch the last completed `--time`
run measured; the warning is a reminder to re-time, never a gate. The timed patch and its result stay in
`/job/artifacts/time/<run>/`.

One GPU command runs at a time (a lock in /job/.flybench). The lock is an `fcntl.flock`: the kernel releases it
when its holder exits, including after a kill. The pid written beside it is a diagnostic, not the lock state, so a
leftover `gpu.lock` line does not need to be removed.

The workspace's time limit is enforced: `flybench workspace --budget-s N` records it as `deadline` in
/job/.flybench/workspace.json, `/job/evaluate` starts no GPU run after it (`--diff`, `--history` and `--wait` still
work), and a `--time` run still going at the limit stops there without writing a result (F295).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

from . import attribution, bars, brief, catalog, deliverable, evaluate, paths, processes, runner, sandbox, score
from .processes import ProcessError, ProcessOracle, ProcessWorker
from .worker import dump_name

STATE = ".flybench"
PROFILE_TIMEOUT_S = 600
PROFILE_CALLS = 20
#: A profile call's kernel time under this fraction of its span: host time between kernels dominates, so the profile
#: line warns that the kernel table is not a speed measurement (F220). Diagnostic only; no score or gate reads it.
PROFILE_KERNEL_SHARE = 0.5
TIME_WAIT_S = 900
NODE_GAP = 0.10
#: A side's scored mean over its median kept span, above which `--time` warns that the run may be outlier-inflated.
#: Diagnostic only: every sample is kept and the score is the mean (D3, D8); F213.
UNSTABLE_RATIO = 1.05
DOCS = ("AGENT_CONTRACT.md", "RULES.md")
AGENT_FILES = {".claude", ".claude-plugin", "CLAUDE.md", "AGENTS.md", ".cursorrules", ".cursor"}
WRAPPER = """#!/bin/sh
# flybench: the agent's evaluation tool (see /job/TASK.md)
# The brief tells the agent to put /job/repo on PYTHONPATH; keep the evaluator's own package ahead of any caller path,
# so an exported PYTHONPATH cannot make `python -m flybench.agent` fail (F88).
PYTHONPATH={root}${{PYTHONPATH:+:$PYTHONPATH}}
export PYTHONPATH
exec {python} -m flybench.agent --job {job} "$@"
"""


class AgentError(RuntimeError):
    pass


#: The evaluator-only inputs a release stages for scoring: the held-out rows and the two seeds. They belong in the
#: scoring container, never in the agent's. `flybench workspace` removes a copy staged inside `--dir` before it lays
#: anything out, and refuses to start while a copy is readable outside it (for example the job daemon's
#: `/opt/flybench-hidden` bind mount, whose source is the job workdir's `.flybench-hidden`).
EVALUATOR_INPUTS = ("evaluator.seed", "hidden.seed", "hot-shapes.json")
#: Where the launcher mounts the evaluator-only directory inside the container.
EVALUATOR_MOUNT_ENV = "FLYBENCH_EVALUATOR_INPUTS"
DEFAULT_EVALUATOR_MOUNT = "/opt/flybench-hidden"

#: The repository note a job image writes for its own checkout/recovery workflow. A flybench workspace replaces it:
#: this benchmark's submission is the `/job/repo` diff, not a recovered patch plus a pull request.
REPOSITORY_NOTE = "REPOSITORY.md"
#: The job image's repository-recipe receipts. `repository-environment.json` names the image's own checkout, its
#: private `<scratch>/repo-<job>` venv and the flydsl wheel that venv has; `repository-smoke.json` is the image's
#: smoke result for that environment, and `repository-environment-error.json` records a failed image bootstrap. A
#: flybench workspace replaces the checkout with the task tree and pins its own FlyDSL, so none of them applies (r0236).
REPOSITORY_ENVIRONMENT = ("repository-environment.json", "repository-smoke.json",
                          "repository-environment-error.json")
REPOSITORY_NOTE_TEXT = """# flybench workspace

This is a flybench task workspace, not a repository pull-request job.

- The submission is the diff of `/job/repo` against its first commit, printed by `/job/evaluate --diff` and scored
  by `flybench evaluate`. There is no pull request to open, and scoring does not use the network.
- `/job/TASK.md` has the task's shapes, bars, tolerance, timing and time limit; `/job/docs/AGENT_CONTRACT.md` has the
  full workspace and scoring contract.
- The job image's private repository environment and its venv are not this task's toolchain: the workspace's FlyDSL
  is the task's pinned build, staged on `FLYBENCH_PYTHONPATH`.
- Run the work through `/job/evaluate` (no flag: visible tests, then `--quick`).
"""


def _writable_tree(path: Path) -> None:
    """Remove `path` even when a release staged it read-only (dirs 0555, files 0444), as jobd does."""
    for root, _, _ in os.walk(path):
        os.chmod(root, 0o700)
    shutil.rmtree(path)


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        try:
            path.chmod(0o600)
        except OSError:
            pass
        path.unlink()
    elif path.is_dir():
        _writable_tree(path)


def _staged_evaluator_inputs(job: Path) -> list[Path]:
    """The evaluator-only paths a harness staged under the agent's `job` directory, if any.

    The job workdir is bind-mounted at `/job`, so a copy there is readable by the agent whether it is named
    `.flybench-hidden` or is the `hidden/` pool directory of an unpacked release payload (`<payload>/hidden/INDEX.json`).
    """
    found = [job / ".flybench-hidden"]
    children = [job]
    try:
        children += [path for path in job.iterdir() if path.is_dir() and not path.is_symlink()]
    except OSError:
        pass
    for parent in children:
        found += [parent / name for name in EVALUATOR_INPUTS]
        pools = parent / "hidden"
        if pools.is_dir() and not pools.is_symlink() and (pools / "INDEX.json").is_file():
            found.append(pools)
    unique = {}
    for path in found:
        unique.setdefault(str(path), path)
    paths = [path for path in unique.values() if path.is_symlink() or path.exists()]
    # A parent (`.flybench-hidden`, a payload's `hidden/`) already takes its children with it.
    return [path for path in paths
            if not any(other != path and path.is_relative_to(other) for other in paths)]


def evaluator_inputs_problem(job: Path) -> str | None:
    """A readable evaluator-only input left after sealing, or None.

    `job`'s own copies are removed first. A copy mounted from elsewhere (the default `/opt/flybench-hidden`, or
    whatever `FLYBENCH_EVALUATOR_INPUTS` names) cannot be removed; the workspace then stops before an agent starts
    rather than expose held-out rows or the seed pair to it.
    """
    left = [str(path) for path in _staged_evaluator_inputs(job)]
    mount = Path(os.environ.get(EVALUATOR_MOUNT_ENV) or DEFAULT_EVALUATOR_MOUNT)
    try:
        if not mount.is_dir():
            if mount.exists():
                left.append(str(mount))
        else:
            left += [str(path) for path in mount.iterdir()
                     if path.exists() and os.access(path, os.R_OK)]
    except OSError:
        pass
    if not left:
        return None
    return ("evaluator-only inputs are readable from the agent's workspace: " + ", ".join(left) +
            " (evaluator.seed, hidden.seed and the held-out rows belong in the scoring container; "
            "this is the container's setup, not your code)")


def seal_evaluator_inputs(job: Path) -> list[str]:
    """Remove the evaluator-only inputs staged under `job`, and prove none is left readable.

    A workspace is the agent's: the release stages the held-out pools and the seed pair for the scoring container,
    which the contract runs fresh, not beside the agent. The copy under `job` is job-local (the launcher materialises
    it for its `/opt/flybench-hidden` mount), so removing it also empties that mount.
    """
    seed_file = os.environ.get(evaluate.Secrets.SEED_FILE_ENV)
    if seed_file:
        mount = Path(os.environ.get(EVALUATOR_MOUNT_ENV) or DEFAULT_EVALUATOR_MOUNT)
        try:
            resolved = Path(seed_file).resolve()
            inside = any(resolved.is_relative_to(root.resolve()) for root in (job, mount))
        except OSError:
            inside = False
        if inside:
            raise runner.RunnerError(f"{evaluate.Secrets.SEED_FILE_ENV} names {seed_file}, inside the agent's "
                                     "workspace: a seed the candidate can read cannot be used for scoring")
    removed = []
    for path in _staged_evaluator_inputs(job):
        try:
            _remove(path)
        except OSError:
            continue
        removed.append(str(path))
    problem = evaluator_inputs_problem(job)
    if problem:
        raise runner.RunnerError(f"{problem}. Remove the mount, or run the evaluation in a fresh container.")
    return removed


# ---- the workspace -------------------------------------------------------------------------------------------------

def _seal_tree(root: Path) -> None:
    """Remove every write bit under `root` (best effort: the agent has the same uid)."""
    for directory, directories, files in os.walk(root, topdown=False):
        for name in files:
            item = Path(directory) / name
            if item.is_symlink():
                continue
            with contextlib.suppress(OSError):
                item.chmod(item.stat().st_mode & ~0o222)
        for name in directories:
            item = Path(directory) / name
            if item.is_symlink():
                continue
            with contextlib.suppress(OSError):
                item.chmod(item.stat().st_mode & ~0o222)
    with contextlib.suppress(OSError):
        root.chmod(root.stat().st_mode & ~0o222)


def seal_release_tree(job: Path) -> str | None:
    """Make a release tree staged under `job` read-only, or None when the evaluator is not inside the workspace.

    The release image installs `/opt/flybench/src` read-only already; a job that unpacks a payload under its own
    writable workdir (the optimization-loop overlay's `/job/rel/flybench`) does not. Best effort, because the agent has the same uid:
    the catalog fingerprint below is the proof. Sealing keeps an ordinary edit from silently changing the bar the
    local `--time` gate measures.
    """
    root = paths.root().resolve()
    workspace = job.resolve()
    if root == workspace or not root.is_relative_to(workspace):
        return None
    _seal_tree(root)
    return str(root)


def seal_external_environments(job: Path, task: catalog.Task, setup: runner.Setup) -> list[str]:
    """Make the task's bar environments read-only when a harness staged them under `job` (F306).

    The release image installs `/opt/flybench/externals` read-only already; the optimization-loop overlay links the environments
    into the agent's writable workdir (`/job/rel/externals/<name>` -> the node's cache). An agent's analysis script
    that imports aiter from such an environment without `AITER_JIT_DIR` makes aiter build a module into the source
    tree (`jit/build/**`, `jit/module_*.so`) and breaks the bar's manifest proof; sealing keeps the write out (aiter
    then falls back to its own cache under `$HOME`), and `xenv.prove` tolerates such scratch either way. Best
    effort, because the agent has the same uid; an environment outside the job (the image's own tree) is left alone.
    Returns the sealed environments' paths."""
    workspace = job.resolve()
    sealed: list[str] = []
    for name in sorted(bars.load(task).environments()):
        link = setup.externals / name
        with contextlib.suppress(OSError):
            if not (link.parent.resolve() / link.name).is_relative_to(workspace):
                continue
            target = link.resolve()
            if not target.is_dir() or not os.access(target, os.W_OK):
                continue
            _seal_tree(target)
            sealed.append(str(target))
    return sealed


def prepare(task: catalog.Task, job: Path, *, setup: runner.Setup | None = None,
            budget_s: int | None = None) -> dict:
    """Lay out the workspace for `task`."""
    part = task
    job.mkdir(parents=True, exist_ok=True)
    sealed = seal_evaluator_inputs(job)
    replaced_note = replace_repository_note(job)
    removed_environment = remove_repository_environment(job)
    state = job / STATE
    state.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="flybench-workspace-"))
    try:
        setup = setup or runner.Setup(scratch=scratch)
        problem = runner.external_environment_problem(part, replace(setup, scratch=scratch))
        if problem:
            raise runner.RunnerError(f"{problem}. This is the container's setup, not your code.")
        trees = runner.stage_trees(part, replace(setup, scratch=scratch))
        repo = job / "repo"
        if repo.exists():
            shutil.rmtree(repo)
        shutil.copytree(trees.base, repo, symlinks=True)
        strip_agent_files(repo)
        flydsl_source = strip_flydsl_source(repo)
        base = runner.commit_tree(repo)
    finally:
        runner._writable(scratch)
        shutil.rmtree(scratch, ignore_errors=True)
    bench = job / "bench"
    bench.mkdir(exist_ok=True)
    for name in ("task.py", "task.json", "interface.md"):
        if (task.directory / name).is_file():
            target = bench / name
            if target.exists():
                target.chmod(0o644)
            shutil.copy(task.directory / name, target)
            target.chmod(0o444)
    shared = task.directory.parent / "_shared"
    if shared.is_dir():  # helpers task layers share (`load_shared`), beside the agent's copy of task.py
        (bench / "_shared").mkdir(exist_ok=True)
        for source in sorted(shared.glob("*.py")):
            target = bench / "_shared" / source.name
            if target.exists():
                target.chmod(0o644)
            shutil.copy(source, target)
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
            "deadline": deadline, "flydsl": task.suite.flydsl,
            "catalog": catalog.fingerprint(task)}
    if sealed:
        info["evaluator_inputs_removed"] = sealed
    if flydsl_source:
        info["flydsl_source_removed"] = flydsl_source
    if replaced_note:
        info["repository_note_replaced"] = replaced_note
    if removed_environment:
        info["repository_environment_removed"] = removed_environment
    (state / "workspace.json").write_text(json.dumps(info, indent=1) + "\n")
    (job / "TASK.md").write_text(brief.task_md(part, budget_s=budget_s))
    (job / "SUMMARY.md").write_text(brief.summary_md(part))
    tool = job / "evaluate"
    tool.write_text(WRAPPER.format(root=shlex.quote(str(paths.root().resolve())), python=paths.python(), job=job))
    tool.chmod(0o755)
    catalog_sealed = seal_release_tree(job)
    if catalog_sealed:
        info["catalog_sealed"] = catalog_sealed
        (state / "workspace.json").write_text(json.dumps(info, indent=1) + "\n")
    externals_sealed = seal_external_environments(job, part, setup)
    if externals_sealed:
        info["externals_sealed"] = externals_sealed
        (state / "workspace.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


FLYDSL_SOURCE = "python"


def strip_flydsl_source(repo: Path) -> list[str]:
    """Remove FlyDSL's Python package source from the agent's tree (F114).

    The workspace is a source checkout, not a build: `python/flydsl` has no `_mlir` extension. Job harnesses put
    `/job/repo/python` on `PYTHONPATH` (the normal FlyDSL repository layout), so leaving it makes every `import flydsl`
    load the unbuilt source and fail `ModuleNotFoundError: No module named 'flydsl._mlir'`, hiding the installed 0.5.5
    wheel. The package source is not the task's kernel subtree; the brief and the agent contract point at the installed
    build instead. A tree that already carries a built `_mlir` keeps its package.
    """
    package = repo / FLYDSL_SOURCE / "flydsl"
    if not package.is_dir() or (package / "_mlir").exists():
        return []
    source = repo / FLYDSL_SOURCE
    if source.is_symlink() or source.is_file():
        source.unlink()
    else:
        shutil.rmtree(source)
    return [FLYDSL_SOURCE]


def replace_repository_note(job: Path) -> bool:
    """Replace a job image's repository note under `job` with flybench's submission note (F141).

    A job image prepares a pinned checkout and writes `/job/REPOSITORY.md` for its own workflow: use the repository
    environment, save `recovery.patch`, open one regular PR to `origin`. That contradicts the flybench contract, whose
    submission is the `/job/repo` diff (`/job/evaluate --diff`) scored in a fresh container with no network, so
    `prepare` unlinks the harness note and writes flybench's own. Returns whether a note was there to replace.
    """
    path = job / REPOSITORY_NOTE
    present = path.is_symlink() or path.exists()
    try:
        ours = present and path.is_file() and path.read_bytes() == REPOSITORY_NOTE_TEXT.encode()
    except OSError:
        ours = False
    if present:
        _remove(path)
    path.write_text(REPOSITORY_NOTE_TEXT)
    return present and not ours


def remove_repository_environment(job: Path) -> list[str]:
    """Remove the job image's repository-recipe receipts from the flybench workspace (r0236).

    A job image prepares a FlyDSL checkout for its own workflow and writes `/job/repository-environment.json`: its
    private `<scratch>/repo-<job>/venv/bin/python`, the flydsl wheel that venv carries and a smoke result under
    `/job/repository-smoke.json`. A flybench task pins its own FlyDSL release (0.5.5), staged on
    `FLYBENCH_PYTHONPATH`, and `/job/repo` is the task tree. An agent that follows the job image's receipt loads the
    older package (the 12-13 attempts found 0.4.2.dev1) and can fail `ModuleNotFoundError: No module named
    'flydsl._mlir'`. The receipts are not this benchmark's contract, so `prepare` unlinks them; the task brief and
    `/job/docs/AGENT_CONTRACT.md` name the workspace's own toolchain. Returns the names removed.
    """
    removed = []
    for name in REPOSITORY_ENVIRONMENT:
        path = job / name
        if path.is_symlink() or path.exists():
            _remove(path)
            removed.append(name)
    return removed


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
    problem = catalog.workspace_problem(job, expected_root=paths.root())
    if problem:
        catalog.record_workspace_problem(job, problem)
        raise AgentError(problem)
    task = catalog.load_task(info["task"])
    return info, task


class WorkspaceDeadline(processes.EvaluationDeadline):
    """The workspace's time limit (`--budget-s`) passed while a run was going: a run-level deadline (`BaseException`,
    like `--deadline-s`), so no `except Exception` in the driver turns it into a candidate verdict or swallows it."""


def workspace_deadline(job: Path) -> float | None:
    """The wall-clock instant this workspace's time limit ends, or None when the harness set none.

    `flybench workspace --budget-s N` records the harness's time limit as `deadline` in `.flybench/workspace.json`.
    The harness ends the session at that instant and scores the tree in its own process, so a run must not still
    hold the one card beside that process (F295)."""
    try:
        info = json.loads((job / STATE / "workspace.json").read_text())
    except (OSError, ValueError):
        return None
    deadline = info.get("deadline") if isinstance(info, dict) else None
    return float(deadline) if isinstance(deadline, (int, float)) else None


def _utc(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def deadline_passed(job: Path) -> str | None:
    """Why the workspace's time limit forbids new GPU work now, or None while the workspace is still open."""
    deadline = workspace_deadline(job)
    if deadline is None or time.time() < deadline:
        return None
    return (f"the workspace's time limit passed at {_utc(deadline)} (`--budget-s`, recorded as `deadline` in "
            f"{STATE}/workspace.json); the harness may end this session at any instant and score the tree in its own "
            f"process, so no new GPU run is started. `/job/evaluate --diff` still reads the submission")


@contextlib.contextmanager
def workspace_alarm(deadline: float | None):
    """Stop a run at the workspace's time limit (`workspace_deadline`): `WorkspaceDeadline` unwinds through the
    evaluator's cleanup, which ends its workers and the oracle, so nothing keeps holding the card."""
    if deadline is None:
        yield
        return
    seconds = deadline - time.time()
    if seconds <= 0:
        raise WorkspaceDeadline(f"the workspace's time limit passed at {_utc(deadline)}")

    def expired(signum, frame):
        raise WorkspaceDeadline(f"the workspace's time limit passed at {_utc(deadline)}")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(max(1, math.ceil(seconds)))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


@contextlib.contextmanager
def gpu_lock(job: Path, what: str, wait_s: float = 1800.0):
    """One GPU command at a time in this workspace.

    The lock is the BSD `flock` on `gpu.lock`, released by the kernel when the holder exits, including after a
    signal. The pid text is diagnostic: a line left by a killed process is stale but holds no lock, so it does not
    block the next command and must not be removed by hand (removing the file would also let two holders in).
    """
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


def submission(job: Path, info: dict, task: catalog.Task | None = None) -> deliverable.Verdict:
    """The submission: the `/job/repo` diff with every entry no evaluation takes stripped.

    The evaluator already drops entries outside the task's kernel subtree, binary/symlink entries, locked test files
    and a single file over 1 MiB (`deliverable.locked`). The agent's submission and `candidate.patch` are that same
    patch, so profiler output left in the repo never travels with it (F267). `candidate.patch` carries exactly the
    returned `Verdict.patch`; an empty result means no applicable change (`unchanged`).
    """
    task = task or catalog.load_task(info["task"])
    rules = deliverable.locked(task.visible_tests, "tests/", task.subtree)
    out = job / STATE / "candidate.patch"
    with tempfile.TemporaryDirectory() as temporary:
        return deliverable.submission(job / "repo", info["base_commit"], out, rules,
                                      index=Path(temporary) / "index")


def patch_of(job: Path, info: dict, task: catalog.Task | None = None) -> bytes:
    """The submission diff's bytes (see `submission`)."""
    return submission(job, info, task).patch


def dropped_warning(verdict: deliverable.Verdict, task: catalog.Task) -> str | None:
    """Name the entries the submission dropped, so an agent knows an out-of-subtree edit or a profiler dump is not
    part of the patch. Diagnostic only; never a gate."""
    dropped = verdict.stripped_list()
    if not dropped:
        return None
    shown = ", ".join(f"{item['path']} ({item['reason']})" for item in dropped[:5])
    more = f" and {len(dropped) - 5} more" if len(dropped) > 5 else ""
    roots = ", ".join(f"`{root}`" for root in task.subtree) or "the task's kernel subtree"
    return (f"[diff] WARNING: dropped {len(dropped)} entr{'y' if len(dropped) == 1 else 'ies'} from the submission "
            f"(edit only under {roots}; profiler output belongs under /tmp): {shown}{more}")


# ---- correctness: --quick -------------------------------------------------------------------------------------------

def _shape_text(params: dict) -> str:
    return ", ".join(f"{key}={value}" for key, value in params.items())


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
        worker = ["rocprofv3", *evaluate.PROFILER_QUIET, "--kernel-trace", "--output-format", "json",
                  "--output-directory", str(profile_dir),
                  "--output-file", "candidate", "--", *worker]
    oracle = [paths.python(), "-P", str(runner.SCRIPTS / "oracle.py"), "--task", str(task.task_py), "--dump",
              str(dump)]
    make_worker = lambda: ProcessWorker("candidate", command=worker, env=env, cwd=scratch, shapes=table,  # noqa: E731
                                        trace_dir=profile_dir or scratch / "traces", log=scratch / "logs" / "worker.log",
                                        compile_budget_s=task.settings["limits"]["compile_s"],
                                        call_timeout_s=task.settings["limits"]["call_s"])
    oracle_env = {**env, "PYTHONPATH": os.pathsep.join(paths.extra_pythonpath())}
    make_oracle = lambda: ProcessOracle(command=oracle, env=oracle_env,  # noqa: E731
                                        cwd=scratch, shapes=table, tolerance=task.tolerance,
                                        log=scratch / "logs" / "oracle.log",
                                        timeout_s=task.settings["limits"]["reference_s"])
    return make_worker, make_oracle, dump


def check(task: catalog.Task, tree: Path, table: dict, seed: int,
          say: Callable[[str], None] = print, repeat: int = 1) -> dict:
    """Every shape of `table` `repeat` times on `tree` (fresh inputs each time), each call checked by the evaluator's
    oracle; a shape whose calls disagree is FLAKY (a race shows up that way)."""
    scratch = Path(tempfile.mkdtemp(prefix="flybench-check-"))
    results: dict[str, dict] = {}
    worker = oracle = None
    rng = random.Random(seed ^ 0x5EED)
    try:
        make_worker, make_oracle, dump = _processes(task, table, tree, scratch)
        oracle, worker = make_oracle(), make_worker()
        for shape, params in table.items():
            calls = [evaluate.Request(f"check:{shape}:0:{trial}", shape,
                                      rng.getrandbits(63), rng.getrandbits(63), evaluate.full_limit(task, "check"),
                                      graph=task.is_graph(shape))
                     for trial in range(max(1, repeat))]
            try:
                worker.prepare([shape])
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
                say(f"[check] {shape} ({_shape_text(params)}): "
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


# ---- timing: --time / --wait ---------------------------------------------------------------------------------------

def time_subset(task: catalog.Task, shapes: Sequence[str], pairs: int | None) -> catalog.Task:
    chosen = list(dict.fromkeys(shapes or task.timed_shapes))
    unknown = [shape for shape in chosen if shape not in task.timed_shapes]
    if unknown:
        raise AgentError(f"--time takes timed shapes; {', '.join(unknown)} are not ({', '.join(task.timed_shapes)})")
    if pairs is not None and pairs < 1:
        raise AgentError(f"--pairs {pairs}: at least 1 process pair")
    return runner.with_pairs(replace(task, timed_shapes=tuple(chosen)), pairs)


def _runs(job: Path) -> list[Path]:
    root = job / "artifacts" / "time"
    if not root.is_dir():
        return []
    return sorted((path for path in root.iterdir() if path.name.isdigit()), key=lambda path: int(path.name))


def time_child(job: Path, rundir: Path) -> int:
    """The detached --time run: the evaluator's Runner on the agent's diff, tests off.

    The run stops at the workspace's time limit (`workspace.json`'s `deadline`, from `--budget-s`): the harness ends
    the session at the limit and scores the tree in its own process, so a run cut by it writes a summary and never a
    `result.json` (F295)."""
    record_time_child(rundir)
    request = json.loads((rundir / "request.json").read_text())
    info, task = _workspace(job)
    part = time_subset(task, request["shapes"], request["pairs"])
    patch = (rundir / "candidate.patch").read_bytes()
    scratch = Path(tempfile.mkdtemp(prefix="flybench-time-"))
    log = open(rundir / "log.txt", "a")
    deadline = workspace_deadline(job)
    try:
        # the workspace deadline also caps every worker command/exit wait (`Setup.deadline`), so a stuck candidate
        # worker is killed at the budget instead of the 120 s exit-reply timeout
        setup = runner.Setup(scratch=scratch, tests=False, diagnostic=True, deadline=deadline)
        the_runner = runner.Runner(part, setup)
        with workspace_alarm(deadline):
            with gpu_lock(job, f"--time run {rundir.name}"):
                started = time.monotonic()
                receipt, observed = the_runner.evaluate(patch, time_empty=True)
            if deadline is not None and time.time() >= deadline:
                raise WorkspaceDeadline(f"the workspace's time limit passed at {_utc(deadline)}")
        score.write(receipt, rundir)
        (rundir / "summary.txt").write_text(render(part, receipt, time.monotonic() - started) + "\n")
        return 0
    except (WorkspaceDeadline, processes.EvaluationDeadline) as exc:
        (rundir / "summary.txt").write_text(
            f"[time] stopped: {exc}. This run measured nothing and wrote no result.json; the harness may be ending "
            f"the session (a run started after the limit is refused)\n")
        return 1
    except Exception as exc:  # noqa: BLE001 - the parent reads the failure from the run directory
        (rundir / "summary.txt").write_text(f"[time] the run failed: {type(exc).__name__}: {exc}\n")
        return 1
    finally:
        log.close()
        runner.pack_logs(scratch, rundir / "logs.tar.gz")
        runner._writable(scratch)
        shutil.rmtree(scratch, ignore_errors=True)


#: Where a detached --time run records the process that owns it (`time_child_running`).
TIME_CHILD = "child.json"


def _proc_stat(pid: int) -> tuple[str, str] | None:
    """A process's state and start time from `/proc/<pid>/stat`, or None once it has exited and been reaped."""
    try:
        # The comm field may contain spaces and parentheses; fields after its closing ')' start with the state.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0], fields[19]
    except (OSError, IndexError):
        return None


def record_time_child(rundir: Path, pid: int | None = None) -> None:
    """Record the detached --time process in `rundir`, with its start time so a reused pid is not mistaken for it."""
    pid = os.getpid() if pid is None else pid
    found = _proc_stat(pid)
    record = {"pid": pid, "start_ticks": found[1] if found else None}
    temporary = rundir / f"{TIME_CHILD}.tmp"
    temporary.write_text(json.dumps(record) + "\n")
    temporary.replace(rundir / TIME_CHILD)


def time_child_running(rundir: Path) -> bool | None:
    """Whether the process that owns `rundir` is still alive, or None when the run predates this record."""
    try:
        record = json.loads((rundir / TIME_CHILD).read_text())
        pid = int(record["pid"])
        start_ticks = record.get("start_ticks")
    except (OSError, ValueError, TypeError, KeyError):
        return None
    found = _proc_stat(pid)
    if found is None:
        return False
    state, actual_ticks = found
    if state in {"Z", "X", "x"}:
        return False
    return not start_ticks or str(start_ticks) == actual_ticks


def start_time(job: Path, shapes: Sequence[str], pairs: int | None) -> Path:
    info, task = _workspace(job)
    time_subset(task, shapes, pairs)
    root = job / "artifacts" / "time"
    root.mkdir(parents=True, exist_ok=True)
    runs = _runs(job)
    rundir = root / str(int(runs[-1].name) + 1 if runs else 1)
    rundir.mkdir()
    verdict = submission(job, info, task)
    patch = verdict.patch
    (rundir / "candidate.patch").write_bytes(patch)
    warning = dropped_warning(verdict, task)
    if warning:
        print(warning, file=sys.stderr)
    (rundir / "request.json").write_text(json.dumps({"shapes": list(shapes), "pairs": pairs}) + "\n")
    with open(rundir / "log.txt", "w") as log:
        child = subprocess.Popen(
            [paths.python(), "-m", "flybench.agent", "--job", str(job), "--time-child", str(rundir)],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "PYTHONPATH": str(paths.root())})
    record_time_child(rundir, child.pid)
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
        if result is not None:
            state = result.get("verdict")
        elif (rundir / "summary.txt").is_file():
            summary = (rundir / "summary.txt").read_text(errors="replace")
            state = ("stopped at the workspace time limit" if summary.startswith("[time] stopped:") else "failed")
        elif time_child_running(rundir) is False:
            state = "failed (process exited before summary)"
        else:
            state = "running"
        speedup = _speedup((result or {}).get("speedup"))
        say(f"run {rundir.name}: diff {hashlib.sha256(patch).hexdigest()[:10]} ({len(patch)} B), "
            f"{len(request.get('shapes') or []) or 'all'} shape(s), {request.get('pairs')} pairs: {state}, "
            f"vs bar {speedup}")
    return 0


def last_timed_run(job: Path) -> tuple[Path, dict] | None:
    """The most recent `--time` run that measured a tree, and its `result.json` (F244).

    A run directory keeps the patch it timed (`candidate.patch`) and the evaluator's result (`result.json`), so the
    record cannot drift from the run. A failed diagnostic run measured nothing; an earlier completed run is the patch
    a quoted geomean belongs to.
    """
    for rundir in reversed(_runs(job)):
        try:
            result = json.loads((rundir / "result.json").read_text())
        except (OSError, ValueError):
            continue
        if (result.get("speedup") or {}).get("geomean") is not None or result.get("verdict") == "unchanged":
            return rundir, result
    return None


def stale_time_warning(job: Path, info: dict) -> str | None:
    """One line when the current tree is not the one the last completed `--time` run measured (F244).

    Diagnostic only: it never gates or reverts. Naming both patches stops a number quoted from
    `--time` from silently describing an earlier tree; the fix is to re-run `--time` on the current tree.
    """
    import hashlib

    try:
        found = last_timed_run(job)
        if found is None:
            return None
        rundir, result = found
        timed = result.get("patch_sha256")
        if not timed and (rundir / "candidate.patch").is_file():
            timed = hashlib.sha256((rundir / "candidate.patch").read_bytes()).hexdigest()
        if not timed:
            return None
        current = hashlib.sha256(patch_of(job, info)).hexdigest()
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return None
    if current == timed:
        return None
    geomean = (result.get("speedup") or {}).get("geomean")
    if geomean is None and result.get("verdict") == "unchanged":
        geomean = 1.0
    measured = f"{float(geomean):.3f}x" if geomean is not None else "-"
    return (f"[time] WARNING: last --time measured patch {timed[:8]} (geomean {measured}); current tree "
            f"{current[:8]} is not timed -- re-run --time before quoting the result")


def wait_time(rundir: Path, seconds: float, say: Callable[[str], None] = print) -> int:
    started = time.monotonic()
    last = 0.0
    while not (rundir / "summary.txt").is_file():
        if time_child_running(rundir) is False:
            say(f"[time] run {rundir.name} is no longer running: its process exited without writing a summary "
                f"(a killed command cannot be resumed; start a new run with `/job/evaluate --time`)")
            return 1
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


def _speedup(item: dict | None) -> str:
    if not item or item.get("geomean") is None:
        return "-"
    return f"{item['geomean']:.3f}x"


def render(task: catalog.Task, receipt: score.Receipt, wall_s: float) -> str:
    reference = brief.reference_times(task)
    pairs = task.settings["timing"]["pairs"]
    lines = [f"[time] {task.task_id}: {len(task.timed_shapes)} shape(s), {pairs} process pair(s), {wall_s:.0f} s. "
             f"A diagnostic, not a score: no visible tests."]
    if receipt.verdict != "scored":
        lines.append(f"[time] verdict: {receipt.verdict}: {receipt.reason}")
        if not receipt.per_shape:
            return "\n".join(lines)
    lines.append(f"{'shape':<6} {'bar_us':>9} {'bar':<24} {'yours_us':>9}  {'bar/yours':>9}")
    slower, faster, unstable = [], [], []
    for row in receipt.per_shape:
        times = row.get("t_us") or {}
        side = row.get("bar_side")
        label = (brief.side_label(task, row["shape"], side) if side else
                 f"no bar: {row.get('unjudged_reason') or row.get('unjudged') or 'unjudged'}")
        speedup = row.get("speedup")
        here = times.get(side) if side else None
        lines.append(f"{row['shape']:<6} {f'{here:.2f}' if here is not None else '-':>9} "
                     f"{label[:24]:<24} {times.get('candidate', float('nan')):>9.2f}  "
                     f"{(f'{speedup:.3f}' if speedup else '-'):>9}")
        ref = (reference.get(row["shape"]) or {}).get("bar_us")
        if ref and here and abs(here / ref - 1.0) > NODE_GAP:
            (slower if here > ref else faster).append(f"{row['shape']} {here:.2f} vs {ref:.2f} us")
        for name, ratio in (row.get("mean_over_median") or {}).items():
            if ratio is not None and float(ratio) > UNSTABLE_RATIO:
                unstable.append(f"{row['shape']} {name} mean/median {float(ratio):.2f}x")
    if receipt.checks.get("timing_retry"):
        lines.append(f"[time] {len(receipt.checks['timing_retry'])} timing group(s) re-timed in fresh processes with "
                     f"fresh seeds after an accelerator/HIP runtime failure (result.json timing_retry)")
    gate = receipt.checks.get("concurrency")
    if isinstance(gate, dict) and gate.get("sides"):
        parts = []
        for side, found in gate["sides"].items():
            if not isinstance(found, dict):
                continue
            tests = [found.get(name) for name in ("streams", "graphs", "stress") if isinstance(found.get(name), dict)]
            bad = bool(found.get("failed")) or any(item.get("ok") is False for item in tests)
            grid = found.get("grid")
            parts.append(f"{side} {'FAIL' if bad else 'ok'}"
                         + (f" (flagged: source/ISA cross-CTA wait; stress"
                            + (" grid==1 exempt" if found.get("stress_exempt") else "")
                            + ")" if found.get("flagged") else "")
                         + (f" grid={grid}" if grid is not None else ""))
        lines.append(f"[time] concurrency gate at {gate.get('shape')}"
                     + (f" / graph {gate.get('graph_shape')}" if gate.get("graph_shape") else "")
                     + f" (hang_s {gate.get('hang_s')}): " + "; ".join(parts) + "  (checks.concurrency)")
    if receipt.verdict == "scored":
        noise = brief.noise(task)
        worst = brief.worst_shape(task)
        lines.append(f"[time] these shapes: geometric mean of bar/yours {_speedup(receipt.speedup)}"
                     + (f" (the bar against itself reads {noise:.2%} from 1"
                        + (f" on {worst[0]}" if worst else "") + ": a result within that is no win or regression)"
                        if noise is not None else "") + ". Not a score: scoring times every timed shape.")
    else:
        no_bar = [row for row in receipt.per_shape if not row.get("bar_side")]
        if no_bar:
            lines.append(f"[time] unscorable: no bar for {len(no_bar)} of {len(receipt.per_shape)} shape(s); "
                         f"the candidate's times above are a diagnostic and the official score stays unscorable "
                         f"(no score over fewer shapes).")
        else:
            lines.append(f"[time] unscorable: {receipt.reason}")
    if slower:
        # The bar is timed live on this node. Slower than the release run's reference (times.json) can be real
        # contention or throttling, so the ratio above is provisional until a re-run on a quiet card.
        lines.append(f"[time] NODE CHECK: the bar runs slower here than its published reference on "
                     f"{len(slower)} shape(s) ({'; '.join(slower[:6])}); this GPU may be contended or throttled, so "
                     f"treat ratios as provisional and re-run before deciding")
    if faster:
        # The other direction is not contention: the bar ran faster than the release run's reference, so that
        # reference is stale for this task. The bar is timed live in every run; the ratio above still stands.
        lines.append(f"[time] STALE REFERENCE: the bar runs faster here than its published reference on "
                     f"{len(faster)} shape(s) ({'; '.join(faster[:6])}); the release run's bar time does not reproduce on "
                     f"this GPU, but the bar is timed live in every run, so the ratios above stand and "
                     f"no re-run is needed")
    if unstable:
        # F213: the score is the mean over every kept sample (D3, D8), so one slow sample (a clock or contention
        # excursion) can move it far above the median. This warning is a diagnostic, not a gate.
        lines.append(f"[time] UNSTABLE: the scored mean is more than {UNSTABLE_RATIO:.2f}x the median kept span on "
                     f"{len(unstable)} side(s) ({'; '.join(unstable[:6])}); every sample is kept and the score is the "
                     f"mean, so a single slow sample can inflate the ratio above -- re-run on a quiet card before "
                     f"deciding")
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


def call_windows(found, harness=()):
    """A trace's call windows: every marked window after the two fences, but not the harness's input-generation
    windows (`found` is `attribution.windows`' list; `harness` its absolute positions)."""
    generated = set(harness)
    return [window for position, window in enumerate(found)
            if position >= attribution.FENCES and position not in generated]


@dataclass(frozen=True)
class CallTime:
    """One call window's span (D5: the call's time, host gaps included) and the sum of its kernels' times."""
    span_us: float
    kernel_us: float


def call_times(trace: attribution.Trace, windows: Sequence[attribution.Window]) -> list[CallTime]:
    """Per call window, its span and the sum of its kernel dispatches (F220, F330).

    The span is the call's own dispatches from their first GPU op's start to their last op's end (D5), the same
    quantity `attribution.judge_all` records as `CallVerdict.span_ns`: host time between an eager call's kernels
    and a host sync inside it are inside the span, while the gap from the opening marker to the first op and the
    gap from the last op to the closing marker (the worker's sync and marker enqueue after the call, ~35 us in a
    graph replay: <node> c1_m6_kv0 read an 87.28 us window for a 48.4 us call) are not the call's time. The kernel
    sum is what the profile's per-kernel table adds up. A call whose kernels are a small fraction of its span is
    host-bound, and the profile must say so rather than let the kernel table read as the call's speed.
    """
    out = []
    for window in windows:
        items = [item for item in trace.dispatches
                 if not (item.kind == "kernel" and evaluate.MARKER in item.name) and window.holds(item)]
        spans = attribution.intervals(items)
        kernel_ns = sum(item.end_ns - item.start_ns for item in items if item.kind == "kernel")
        span_ns = (max(end for _, end in spans) - min(start for start, _ in spans)) if spans else 0
        out.append(CallTime(span_us=span_ns / 1000, kernel_us=kernel_ns / 1000))
    return out


def render_call_times(times: Sequence[CallTime]) -> list[str]:
    """The `--profile` call-time line, and the host-bound warning when the kernel sum is under PROFILE_KERNEL_SHARE."""
    if not times:
        return ["[profile] no complete call window in the trace: the call time is unknown"]
    span_us = statistics.median(item.span_us for item in times)
    worst_us = max(item.span_us for item in times)
    kernel_us = statistics.median(item.kernel_us for item in times)
    share = kernel_us / span_us if span_us > 0 else 1.0
    lines = [f"[profile] call time: median {span_us:.2f} us, worst {worst_us:.2f} us; kernel sum: median "
             f"{kernel_us:.2f} us ({share:.2%} of the call)"]
    if share < PROFILE_KERNEL_SHARE:
        lines.append("[profile] WARNING: host time between kernels dominates (the kernel sum is "
                     f"{share:.2%} of the call time); --profile reports kernel time only and is not a speed "
                     "measurement -- use --time for the scored call time")
    return lines


def published_bar_us(task: catalog.Task, shape: str) -> float | None:
    """The shape's published bar time from the release's validation run (`times.json`, the brief's table), or None."""
    try:
        value = (brief.reference_times(task).get(shape) or {}).get("bar_us")
    except (OSError, ValueError):
        return None
    return float(value) if value is not None and float(value) > 0 else None


def render_bar_time(bar_us: float | None, times: Sequence[CallTime]) -> list[str]:
    """The `--profile` bar line: the shape's published bar and the bar over the profile's median call span (F330).

    The scored time is a call's span in the rocprofv3 trace (D5) and the bar itself is timed live in every
    evaluation (D4). `--profile` already holds those call spans, so a tree's distance from the bar is printed with
    no extra run, beside the kernel table (`--time` measures the live bar and takes 260-300 s for a whole task).
    A CUDA-event window around a HIP-graph replay is not that span: it adds ~10 us of launch latency, so a submitted candidate
    read the production Triton bar at 31.0/20.88 us against the published 21.0/11.6 and the official 21.45/11.97
    us and submitted 0.9388x while its local geomean said 1.0103x. Diagnostic only: never a score or a gate.
    """
    if bar_us is None or float(bar_us) <= 0:
        return []
    if not times:
        return [f"[profile] published bar {float(bar_us):.2f} us (release run); no complete call window, so there is "
                f"no bar/call ratio"]
    span_us = statistics.median(item.span_us for item in times)
    ratio = f"{float(bar_us) / span_us:.2f}x" if span_us > 0 else "-"
    return [f"[profile] published bar {float(bar_us):.2f} us (release run); bar / median call span {ratio} "
            f"-- the scorer times this whole call span (D5) and --time measures the live bar; a CUDA-event window "
            f"around a graph replay adds ~10 us of launch latency and is not this number"]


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
        worker.prepare([shape])
        ok = True
        for index in range(PROFILE_CALLS):
            if time.monotonic() > deadline:
                say(f"[profile] stopped at the {PROFILE_TIMEOUT_S} s limit after {index} calls")
                break
            call = evaluate.Request(f"profile:{shape}:0:{index}", shape,
                                    rng.getrandbits(63), rng.getrandbits(63),
                                    evaluate.full_limit(task, "check"), graph=task.is_graph(shape))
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
        for stop in (getattr(worker, "stop", None), getattr(oracle, "close", None)):
            with contextlib.suppress(Exception):
                stop and stop()
        shutil.rmtree(scratch, ignore_errors=True)
    per_kernel: dict[str, list[float]] = {}
    found, _ = attribution.windows(trace, evaluate.MARKER)
    calls = call_windows(found, worker.harness_windows)
    for item in trace.dispatches:
        if item.kind != "kernel" or evaluate.MARKER in item.name:
            continue
        if any(window.holds(item) for window in calls):
            per_kernel.setdefault(item.name, []).append((item.end_ns - item.start_ns) / 1000)
    times = call_times(trace, calls)
    bar_us = published_bar_us(task, shape)
    say(f"[profile] {shape} ({_shape_text(table[shape])}): {len(calls)} calls as `{task.exec_mode}` times them "
        f"(kernels inside the calls only), "
        f"outputs "
        + ("correct" if ok else "WRONG (see --quick)"))
    for line in render_call_times(times):
        say(line)
    for line in render_bar_time(bar_us, times):
        say(line)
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
    (out / "profile.json").write_text(json.dumps({"shape": shape, "bar_us": bar_us,
                                                  "calls": [{"span_us": item.span_us, "kernel_us": item.kernel_us}
                                                            for item in times],
                                                  "kernels": {k: v for k, v in per_kernel.items()},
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
    mode.add_argument("--time", action="store_true")
    mode.add_argument("--wait", nargs="?", const=TIME_WAIT_S, type=float)
    mode.add_argument("--profile", action="store_true")
    mode.add_argument("--diff", action="store_true")
    mode.add_argument("--history", action="store_true")
    mode.add_argument("--time-child", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--shape", nargs="+", action="extend", default=[], metavar="ID")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--repeat", type=int, default=1, help="--quick: calls per shape, each on fresh inputs")
    parser.add_argument("--pairs", type=int, help="--time: process pairs (default: the scoring's)")
    parser.add_argument("--max-wait", type=float, default=TIME_WAIT_S, help="--time: seconds to wait for the run")
    args = parser.parse_args(argv)
    job = args.job
    if args.time_child:
        return time_child(job, args.time_child)
    try:
        info, task = _workspace(job)
        # F244: a --time result describes the tree it timed, not the current one. Warn on every command where the
        # agent may read or quote that result; the warning is a diagnostic and never changes the command's outcome.
        if not (args.time or args.wait is not None or args.profile):
            warning = stale_time_warning(job, info)
            if warning:
                print(warning, file=sys.stderr if args.diff else sys.stdout)
        if args.diff:
            verdict = submission(job, info, task)
            sys.stdout.buffer.write(verdict.patch)
            warning = dropped_warning(verdict, task)
            if warning:
                print(warning, file=sys.stderr)
            return 0
        if args.history:
            return history(job)
        problem = sandbox.gpu_access_problem() if args.wait is None else None
        if problem:
            raise AgentError(f"no GPU: {problem}. This is the container's setup, not your code.")
        problem = sandbox.space_problem([job, Path(tempfile.gettempdir())]) if args.wait is None else None
        if problem:
            raise AgentError(f"{problem}. This is the container's setup, not your code.")
        if args.wait is None:
            # F295: a run started after the workspace's time limit would outlive the session and hold the card
            # beside the harness's own scoring process; the limit is the workspace's `--budget-s` deadline.
            why = deadline_passed(job)
            if why:
                raise AgentError(why)
        if args.time:
            rundir = start_time(job, args.shape, args.pairs)
            print(f"[time] run {rundir.name} started ({len(args.shape) or len(task.timed_shapes)} shape(s), "
                  f"{args.pairs or task.settings['timing']['pairs']} process pair(s))")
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
            try:
                with workspace_alarm(workspace_deadline(job)), gpu_lock(job, "--profile"):
                    return profile(job, args.shape[0])
            except WorkspaceDeadline as exc:
                raise AgentError(f"{exc}; the profile was stopped") from None
        seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "big")
        try:
            with workspace_alarm(workspace_deadline(job)), gpu_lock(job, "check"):
                if not args.quick:
                    with tempfile.TemporaryDirectory() as scratch:
                        tests = runner.run_visible_tests(task, runner.Setup(scratch=Path(scratch)), job / "repo")
                    expected = task.tests_expect
                    print(f"[tests] {tests} (the task expects {expected})")
                    if {k: tests.get(k) for k in ("passed", "skipped")} != expected or tests.get("failed"):
                        # D1/F13: the visible tests are the task's self-test. They are reported in the receipt
                        # and, as an advisory, in result.json; the official score checks the timed shapes only,
                        # so a failed self-test is never a refusal.
                        print("[tests] advisory: the visible self-test failed on this tree; it never gates the "
                              "official score, which checks the timed shapes")
                table = quick_table(task, args.shape)
                summary = check(task, job / "repo", table, seed, repeat=args.repeat)
        except WorkspaceDeadline as exc:
            raise AgentError(f"{exc}; the check was stopped") from None
        out = job / "artifacts" / "quick.json"
        out.write_text(json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n")
        return 1 if summary["failed"] else 0
    except (AgentError, catalog.CatalogError, runner.RunnerError) as exc:
        print(f"/job/evaluate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
