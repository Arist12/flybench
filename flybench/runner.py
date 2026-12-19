"""One evaluation: stage the trees, wire the gates, drive the worker and oracle processes.

The driver stays CPU-only and imports no code under test. The candidate tree is imported only by the visible-test
process and the candidate worker, both children whose environment is built from nothing. A failure of the candidate's
process is the candidate's failure; a failure of any other process makes the evaluation unscorable, except that an
oracle child that dies twice on one side's check leaves that side's check failed (a bar side then breaks the baseline,
the candidate side is `incorrect`), with the child's log tail and request in the receipt.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import traceback
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

from . import attribution, bars, catalog, concurrency, deliverable, evaluate, gpustate, paths, sandbox, score, xenv
from .catalog import Task
from .processes import EvaluationDeadline, ProcessError, ProcessOracle, ProcessTimeout, ProcessWorker
from .score import Receipt
from .worker import dump_name

SKIP = shutil.ignore_patterns(".git", ".github", "build", "thirdparty", "__pycache__", "*.pyc", ".flydsl")
TEST_ENV = {"FLYDSL_AUTOTUNE": "0"}
SCRIPTS = Path(__file__).resolve().parent
GIT_ENV = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_AUTHOR_NAME": "flybench",
    "GIT_AUTHOR_EMAIL": "flybench@invalid",
    "GIT_COMMITTER_NAME": "flybench",
    "GIT_COMMITTER_EMAIL": "flybench@invalid",
}
#: A plain-directory checkout (no `.git`) names its commit in this file.
STAMP = ".flybench-commit"
#: Where a task's own visible test is installed in the tree.
OWN_TESTS = "tests/flybench/"
NO_AUTO_GC = ("-c", "gc.auto=0", "-c", "maintenance.auto=false")


class RunnerError(RuntimeError):
    """The evaluator itself cannot proceed: missing tree, wrong commit, broken task material."""


def pack_logs(scratch: Path, target: Path) -> bool:
    """Pack the evaluator's child logs (each side's worker and the oracle: their stderr, with the stacks a no-reply
    timeout asked them to dump, and the visible self-test's pytest log) into `target`, a .tar.gz beside the receipt.
    The scratch tree is removed when an evaluation ends, so this is what keeps a hang or a crash diagnosable after it.
    False where the scratch holds no log yet."""
    logs = sorted((scratch / "logs").glob("*.log")) + sorted((scratch / "tests").glob("pytest.log"))
    if not logs:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "w:gz") as archive:
        for path in logs:
            archive.add(path, arcname=path.name)
    return True


def failure_diagnostic(exc: BaseException) -> dict:
    """What an evaluator-level failure keeps in the receipt (`checks.evaluator_failure`): its reason and, where the
    exception carries them, its kind, side, command, child exit, traceback and the child's own log tail. A failure
    that escaped the per-call handling is never a bare `evaluator: ...` again."""
    if isinstance(exc, evaluate.WorkerFailed):
        return {**exc.diagnostic, "kind": exc.kind, "side": getattr(exc, "side", None), "reason": str(exc)}
    if isinstance(exc, ProcessError):
        return {"kind": "timeout" if isinstance(exc, ProcessTimeout) else "crash", **exc.diagnostic()}
    return {"kind": type(exc).__name__, "reason": f"{type(exc).__name__}: {exc}",
            "traceback": "".join(traceback.format_exception(exc))[-4000:]}


def failed_receipt(evaluation: evaluate.Evaluation, exc: BaseException) -> Receipt:
    """The receipt for a failure that escaped the per-side handling. A WorkerFailed keeps the verdict mapping the
    evaluator uses everywhere (a deadline is a run-level timeout: `unscorable`, D7, never a failed check, D3; a bar
    side's failure is never the candidate's); any other exception is an evaluator failure, `unscorable`. The receipt
    keeps `checks.evaluator_failure`: the side, command, child exit and child log tail where the exception carries
    them."""
    if isinstance(exc, evaluate.WorkerFailed):
        side, verdict, reason = evaluate.worker_failure(exc)
        return evaluation.receipt(verdict if evaluate.candidate_code(side) else "unscorable", reason,
                                  checks={"evaluator_failure": failure_diagnostic(exc)})
    return evaluation.receipt("unscorable", f"evaluator: {type(exc).__name__}: {exc}",
                              checks={"evaluator_failure": failure_diagnostic(exc)})


@dataclass(frozen=True)
class Setup:
    """Where things are inside the evaluator, and the validation-only switches (`tests=False` lets a probe meet the
    runtime control it is aimed at; `replicas`, `calibrate`, `pairs`). A scored evaluation sets none."""

    scratch: Path
    flydsl: Path = field(default_factory=paths.flydsl)
    patches: Path = field(default_factory=paths.patches)
    repositories: Path = field(default_factory=paths.repositories)
    externals: Path = field(default_factory=paths.externals)
    python: str = field(default_factory=paths.python)
    rocprof: str = "rocprofv3"
    card: int = 0
    devices: dict = field(default_factory=lambda: {k: v for k, v in os.environ.items()
                                                   if k in evaluate.DEVICE_VARIABLES})
    audit: str = "deny"
    tests: bool = True
    #: Validation only (`flybench validate --scenario aa`): each production and external bar side also runs as a
    #: fresh-process replica (the bar against itself).
    replicas: bool = False
    #: Validation only (`flybench validate --scenario calibrate`): the starting code against the bars, nothing scored
    #: (`Evaluation.calibrate`).
    calibrate: bool = False
    #: The agent's `--time` diagnostic: time the candidate even where a bar cannot run here (its row has no bar and
    #: the receipt is unscorable), instead of stopping before any worker starts (`Evaluation.diagnostic`).
    diagnostic: bool = False
    #: Per-task validation (`flybench validate --scenario aa` / `correct`): the output must change with the inputs
    #: (D17).
    sensitivity: bool = False
    #: The process pairs of this run where it overrides `timing.pairs` (`flybench validate --pairs`, E3).
    pairs: int | None = None
    #: Overrides of the task's protocol limits (`suite.json` `limits`, the constants table); None uses
    #: them. They exist for tests and diagnosis, not for a release configuration.
    tests_timeout_s: float | None = None
    call_timeout_s: float | None = None
    oracle_timeout_s: float | None = None
    compile_timeout_s: float | None = None
    #: The wall-clock instant (epoch seconds) the evaluation must be done by: a retry after a baseline failure is
    #: started only when it fits.
    deadline: float | None = None
    #: Recorded calls to replay on their input seeds (`flybench evaluate --replay SIDE:REQUEST_ID=SEED`, F331):
    #: `(side, request id, seed)`. A replay is a diagnostic, never a score (`Evaluation.replay`).
    replay: tuple[tuple[str, str, int], ...] = ()
    #: Residency measurement (`flybench residency TASK`): the concurrency gate measures each gate shape's residency
    #: level on the starting code instead of applying a stored one (owner decision 95).
    residency: bool = False
    #: A dedicated residency measurement run: candidate side only (no bar sides, no timing).
    residency_only: bool = False


@dataclass(frozen=True)
class Trees:
    """Stock (the pinned FlyDSL release with the task's stock patches), base (what the agent was given) and candidate
    (base plus the patch, once applied; `changed` lists the files it changed)."""

    stock: Path
    base: Path
    candidate: Path
    changed: list[str] = field(default_factory=list)

    def candidate_files(self, editable: Sequence[str]) -> list[str]:
        return [path for path in sorted(set(editable) | set(self.changed)) if (self.candidate / path).is_file()]


def shared_helpers(task) -> Path:
    """`tasks/_shared`: helper modules task layers load by path (`load_shared` in a task.py), not a task."""
    return task.directory.parent / "_shared"


def _git(args: Sequence[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True, timeout=300,
                          env={**os.environ, **GIT_ENV})


def commit_tree(tree: Path) -> str:
    """Make `tree` a one-commit repository, so a patch applies and only the files it names can show as changed."""
    _git(["init", "-q"], tree)
    _git(["add", "-A", "-f"], tree)
    _git([*NO_AUTO_GC, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "base"], tree)
    return _git(["rev-parse", "HEAD"], tree).stdout.decode().strip()


def source_commit(path: Path) -> str | None:
    """The commit a checkout is at: git's HEAD (with `+dirty` for tracked changes), or a plain directory's stamp."""
    if (path / ".git").exists():
        trusted = ["-c", f"safe.directory={path.resolve()}"]
        head = _git([*trusted, "rev-parse", "HEAD"], path).stdout.decode().strip()
        dirty = _git([*trusted, "status", "--porcelain", "--untracked-files=no"], path).stdout.decode().strip()
        return head + ("+dirty" if dirty else "")
    stamp = path / STAMP
    return stamp.read_text().strip() if stamp.is_file() else None


def _writable(root: Path) -> None:
    for directory, _, files in os.walk(root):
        for item in [directory, *(os.path.join(directory, name) for name in files)]:
            if not os.path.islink(item):
                os.chmod(item, os.stat(item).st_mode | stat.S_IWUSR)


@contextlib.contextmanager
def read_only(root: Path) -> Iterator[None]:
    """`root` without write permission while the evaluation runs, then as it was. A first line only: the candidate
    runs as the same uid; `baseline_digest` is the check."""
    modes = {}
    for directory, _, files in os.walk(root):
        for item in [directory, *(os.path.join(directory, name) for name in files)]:
            if not os.path.islink(item):
                modes[item] = os.stat(item).st_mode
    for item, mode in modes.items():
        os.chmod(item, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    try:
        yield
    finally:
        for item, mode in modes.items():
            with contextlib.suppress(OSError):
                os.chmod(item, stat.S_IMODE(mode))


def tree_digest(root: Path, *, bytecode: bool = True) -> dict[str, str]:
    """Every entry under `root` by relative path: a file's sha256, a symlink's target, a directory as such.
    `bytecode=False` leaves `__pycache__` and `.git` out, for a tree the evaluator's own imports may write."""
    out: dict[str, str] = {}
    for directory, directories, files in os.walk(root):
        if not bytecode:
            directories[:] = [name for name in directories if name not in ("__pycache__", ".git")]
        base = Path(directory)
        for name in directories:
            item = base / name
            out[str(item.relative_to(root))] = f"link:{os.readlink(item)}" if item.is_symlink() else "dir"
        for name in files:
            item = base / name
            if item.is_symlink():
                out[str(item.relative_to(root))] = f"link:{os.readlink(item)}"
                continue
            digest = hashlib.sha256()
            with open(item, "rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(chunk)
            out[str(item.relative_to(root))] = digest.hexdigest()
    return out


FLYDSL_PACKAGE = (
    "import importlib.util\n"
    "spec = importlib.util.find_spec('flydsl')\n"
    "print((spec.submodule_search_locations or [''])[0] if spec else '')\n"
)
GPU_ADDRESS = (
    "import torch\n"
    "p = torch.cuda.get_device_properties(0)\n"
    "print(f'{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0')\n"
)
PCI_DEVICES = Path("/sys/bus/pci/devices")


def cpu_list(text: str) -> set[int]:
    """`0-3,8,10-11` as a set of CPU numbers."""
    out: set[int] = set()
    for part in text.strip().split(","):
        if part:
            low, _, high = part.partition("-")
            out.update(range(int(low), int(high or low) + 1))
    return out


def gpu_address(setup: Setup, tree: Path) -> str | None:
    """The PCI address of the GPU the workers see (its first device), or None."""
    try:
        found = subprocess.run([setup.python, "-P", "-c", GPU_ADDRESS], env=_scratch_env(setup, tree, "locate"),
                               cwd=setup.scratch, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return None
    return found.stdout.strip().splitlines()[-1] if found.returncode == 0 and found.stdout.strip() else None


def numa_local(setup: Setup, tree: Path, devices: Path = PCI_DEVICES) -> dict:
    """Bind this process, and so every process it starts, to the CPUs of the NUMA node the GPU hangs off.

    On a two-socket MI355X host an unbound worker lands on either socket, and one on the far socket runs a
    multi-workgroup kernel of a few microseconds about 15% slower for its whole life: a bias between processes that
    fresh processes per pair turn into noise the interval cannot shed. Says what it did, and why not when it could not.
    """
    found = subprocess.run([setup.python, "-P", "-c", GPU_ADDRESS], env=_scratch_env(setup, tree, "locate"),
                           cwd=setup.scratch, capture_output=True, text=True, timeout=300)
    address = found.stdout.strip().splitlines()[-1] if found.returncode == 0 and found.stdout.strip() else ""
    out: dict = {"gpu": address or None, "bound": False}
    if not address:
        out["why"] = f"the GPU's PCI address could not be read: {found.stderr.strip()[-300:]}"
        return out
    try:
        node = int((devices / address / "numa_node").read_text())
        local = cpu_list((devices / address / "local_cpulist").read_text())
    except (OSError, ValueError) as exc:
        out["why"] = f"sysfs has no NUMA locality for {address}: {exc}"
        return out
    allowed = os.sched_getaffinity(0)
    chosen = local & allowed
    out.update(numa_node=node, cpus=len(chosen))
    if node < 0:
        out["why"] = "the host has one NUMA node"
        return out
    if not chosen:
        out["why"] = "none of the node's CPUs is allowed to this process"
        return out
    if chosen != allowed:
        os.sched_setaffinity(0, chosen)
    out["bound"] = True
    return out


def apply_stock_patches(task: Task, setup: Setup, tree: Path) -> None:
    """Apply the task's stock patches to `tree`, in order; each must be the bytes the task names and apply cleanly."""
    env = {key: value for key, value in {**os.environ, **GIT_ENV}.items()
           if key not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    env["GIT_CEILING_DIRECTORIES"] = str(tree.resolve().parent)
    for item in task.stock_patches:
        path = setup.patches / item["file"]
        if not path.is_file():
            raise RunnerError(f"stock patch {item['file']} of {task.task_id} is not under {setup.patches}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise RunnerError(f"stock patch {item['file']} is not the file {task.task_id} names")
        done = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=raw, cwd=tree, env=env,
                              capture_output=True, timeout=120)
        if done.returncode != 0:
            raise RunnerError(f"stock patch {item['file']} does not apply to {tree}: "
                              f"{done.stderr.decode(errors='replace').strip()[-500:]}")


def required_checkouts(task: Task, setup: Setup) -> list[Path]:
    """The pinned production checkouts a task's tree imports beside itself (`requires`: a ported layer imports
    aiter's FlyDSL helpers), each a clean checkout at the task's commit, on every worker's PYTHONPATH after the tree."""
    out = []
    for name, commit in sorted(task.requires.items()):
        path = setup.repositories / name
        found = source_commit(path) if path.is_dir() else None
        if found != commit:
            raise RunnerError(f"{task.task_id} imports {name} at {commit}: "
                              + (f"{path} is at {found}" if path.is_dir() else f"no checkout of it at {path}"))
        out.append(path)
    return out


def with_required(env: dict[str, str], required: Sequence[Path]) -> dict[str, str]:
    if required:
        env["PYTHONPATH"] = os.pathsep.join([env["PYTHONPATH"], *map(str, required)])
    return env


def external_environments(table: bars.Bars | None, setup: Setup) -> tuple[dict[str, Path], dict[str, str]]:
    """The external environments the bars name, found under `setup.externals` and proven against the manifest sha256
    each entry states; and per shape whose environment is missing or unproven, why: only those shapes lose their
    production kernel (and are unjudged), the rest of the task still runs."""
    found: dict[str, Path] = {}
    missing: dict[str, str] = {}
    for name, manifest in sorted((table.environments() if table else {}).items()):
        path = setup.externals / name
        why = xenv.prove(path, name, manifest)
        if why is None:
            found[name] = path
        else:
            missing[name] = why
    unavailable = {shape: f"environment: {missing[entry['environment']['name']]}"
                   for shape, entry in (table.externals.items() if table else ())
                   if (entry.get("environment") or {}).get("name") in missing}
    return found, unavailable


def external_environment_problem(task: Task, setup: Setup) -> str | None:
    """Why a workspace cannot score `task` here, or None: every external environment its bars name must be under
    `setup.externals` with the manifest the bar entry states.

    `flybench workspace` runs this before it starts an agent: a payload whose environments dangle then fails at once
    with the environment's path, instead of after the agent's budget at the evaluation's first bar (where every
    timed shape would be unscorable). The evaluator proves the same environments again before it runs any worker.
    """
    table = bars.load(task)
    _, unavailable = external_environments(table, setup)
    if not unavailable:
        return None
    reasons = sorted(set(unavailable.values()))
    shapes = len(unavailable)
    return (f"the bars of {shapes} timed shape{'s' if shapes != 1 else ''} cannot run here: {'; '.join(reasons)} "
            f"(FLYBENCH_EXTERNALS is {setup.externals})")


def stage_trees(task: Task, setup: Setup) -> Trees:
    source = setup.flydsl
    pinned = task.suite.flydsl["commit"]
    found = source_commit(source) if source.is_dir() else None
    if found != pinned:
        raise RunnerError(f"{source} is missing, the suite pins FlyDSL {pinned}" if found is None else
                          f"{source} is at {found}, the suite pins FlyDSL {pinned}")
    root = setup.scratch / "trees"
    if root.exists():
        _writable(root)
        shutil.rmtree(root)
    root.mkdir(parents=True)
    stock = root / "stock"
    shutil.copytree(source, stock, ignore=SKIP, symlinks=True)
    apply_stock_patches(task, setup, stock)
    base = root / "base"
    shutil.copytree(stock, base, symlinks=True)
    if task.own_test:
        for relative in task.visible_tests:
            target = base / relative.split("::", 1)[0]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text((task.directory / task.own_test["file"]).read_text())
            helper = task.own_test.get("helper")
            if helper:  # a test that builds its inputs with the task layer loads it from beside itself
                (target.parent / helper).write_text(task.task_py.read_text())
                # with the task's own task.json beside it: a task layer that reads its calibrated parameter there
                (target.parent / "task.json").write_text((task.directory / "task.json").read_text())
    candidate = root / "candidate"
    shutil.copytree(base, candidate, symlinks=True)
    commit_tree(candidate)
    return Trees(stock, base, candidate)


def junit_counts(path: Path) -> dict[str, int]:
    root = ElementTree.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    total = {key: sum(int(suite.get(key) or 0) for suite in suites) for key in ("tests", "failures", "errors", "skipped")}
    return {"passed": total["tests"] - total["failures"] - total["errors"] - total["skipped"],
            "failed": total["failures"] + total["errors"], "skipped": total["skipped"]}


def device_health_probe(setup: Setup, tree: Path) -> dict:
    """After a concurrency kill: run a small kernel on the card and say whether it still works.

    Bounded by `setup.deadline` when the evaluation has one: a probe started past the deadline raises
    `EvaluationDeadline` (a run-level deadline, never a `device_health` failure, RULES D7), and a probe whose time
    was cut short by the deadline and then timed out is the deadline too, not a wedged card."""
    timeout_s, capped = 30.0, False
    if setup.deadline is not None:
        remaining = setup.deadline - time.time()
        if remaining <= 0:
            raise EvaluationDeadline("device_health: the evaluation deadline passed before the probe")
        capped = remaining < timeout_s
        timeout_s = min(timeout_s, remaining)
    result = concurrency.device_health(
        setup.python, env=_scratch_env(setup, tree, "health"), cwd=setup.scratch, timeout_s=timeout_s)
    if capped and result.get("timed_out"):
        raise EvaluationDeadline(f"device_health: the evaluation deadline passed during the {timeout_s:.1f}s probe")
    return result


def _scratch_env(setup: Setup, tree: Path, name: str, *, cache: bool = False,
                 cache_of: str | None = None) -> dict[str, str]:
    scratch = setup.scratch / "env" / name
    (scratch / "home").mkdir(parents=True, exist_ok=True)
    (scratch / "tmp").mkdir(exist_ok=True)
    return evaluate.worker_env(
        tree=tree, card=setup.card, scratch=scratch, path=os.environ.get("PATH", "/usr/bin:/bin"),
        devices=setup.devices, runtime=dict(os.environ), persistent_cache=cache,
        shared_cache=setup.scratch / "env" / cache_of / "cache" if cache_of else None,
    )


def seeded_cache(task: Task, side: str, lane: int) -> str | None:
    """The worker whose compile cache, sealed after it ended, seeds a candidate-code timing worker's own cache, or
    None: under `timing.compile_cache` each of the candidate's timing processes starts from a private copy of a snapshot
    the evaluator took of the candidate's correctness worker's caches once that worker had ended (FlyDSL's JIT and
    autotune caches, an aiter tree's JIT builds), so it loads what that worker compiled instead of compiling every
    specialization again. No candidate process writes what another reads: the snapshot is the evaluator's and each
    copy is the worker's own. A code object loaded from it is FlyDSL's only if the correctness worker's compile record
    holds it (`Evaluation._attribute`)."""
    if lane > 0 and task.settings["timing"]["compile_cache"] and evaluate.candidate_code(side):
        return f"{side}-0"
    return None


def shared_cache(task: Task, side: str, lane: int) -> str | None:
    """The worker whose compile cache a side's worker shares, or None for a cache of its own.

    Under `timing.compile_cache` a bar side's timing workers share its correctness worker's caches (FlyDSL's JIT and
    autotune caches, an aiter tree's JIT builds): only that side's own evaluator code writes them, and under the
    sandbox the candidate's uid cannot. The candidate's workers never share a live cache: its correctness worker writes
    its cache as the candidate; each candidate timing worker starts from its own copy of a sealed snapshot of it
    instead (`seeded_cache`)."""
    if lane > 0 and task.settings["timing"]["compile_cache"] and not evaluate.candidate_code(side):
        return f"{side}-0"
    return None


def run_visible_tests(task: Task, setup: Setup, tree: Path) -> dict:
    out = setup.scratch / "tests"
    out.mkdir(parents=True, exist_ok=True)
    junit = out / "junit.xml"
    command = [setup.python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml", str(junit),
               *(["-m", task.tests_markers] if task.tests_markers else []), *task.visible_tests]
    env = {**with_required(_scratch_env(setup, tree, "tests"), required_checkouts(task, setup)), **TEST_ENV}
    isolated = sandbox.available() and sandbox.reachable([tree, setup.scratch]) is None
    if isolated:
        sandbox.hand_over([out, setup.scratch / "env" / "tests"])
    with open(out / "pytest.log", "wb") as log:
        limit = setup.tests_timeout_s or task.settings["limits"]["test_s"]
        try:
            done = subprocess.run(command, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=limit, **sandbox.popen_kwargs(isolated))
        except subprocess.TimeoutExpired:
            return {"passed": 0, "failed": 1, "skipped": 0, "reason": f"over {limit:.0f}s"}
    if not junit.is_file():
        return {"passed": 0, "failed": 1, "skipped": 0, "reason": f"pytest exited {done.returncode} without a report"}
    counts = junit_counts(junit)
    if done.returncode not in (0, 1):
        counts["failed"] = max(counts["failed"], 1)
        counts["reason"] = f"pytest exited {done.returncode}"
    return counts


class CandidateWorker:
    """A side's handle: once its code is loaded, its process dying or hanging is a failure of that side, never an
    evaluator crash. The guard is the same for every side; only the side decides what the failure means (the
    candidate's contract, RULES D3-D12, and `evaluation._failed`)."""

    def __init__(self, make):
        self.inner = make()
        self.side = self.inner.side

    def _guard(self, call, *args, **kwargs):
        try:
            return call(*args, **kwargs)
        except ProcessError as exc:
            # A deadline is not a wrong output: `timeout` keeps the process-level kind, so the evaluator records the
            # run as unscorable with the call named, never as `incorrect` (a failed check, D3).
            kind = "timeout" if isinstance(exc, ProcessTimeout) else "crash"
            diagnostic = exc.diagnostic()
            partial = getattr(exc, "result", None)
            if isinstance(partial, dict):
                # A concurrency sub-test that answered `timed_out` still carries its background/residency level and
                # wait time: keep them for the receipt (telemetry on a failed test).
                diagnostic["result"] = {key: partial[key] for key in
                                        ("background", "wait_s", "max_wait_s", "setup_s", "timed_out", "stage",
                                         "hang_s", "calls", "grid", "occupancy", "test", "shape", "residency_level",
                                         "round", "rounds_ok", "probe_s", "pool_wrap", "pool_reuse")
                                        if key in partial}
            raise evaluate.WorkerFailed(kind, str(exc), diagnostic=diagnostic) from None

    def prepare(self, shapes, build=True):
        return self._guard(self.inner.prepare, shapes, build)

    def call(self, request):
        return self._guard(self.inner.call, request)

    def concurrency(self, command, timeout_s):
        """One concurrency sub-test: `timeout_s` bounds the whole command (the harness setup and comparison);
        `ProcessWorker.concurrency` turns a wait on candidate work past `hang_s` into a `ProcessTimeout` carrying
        the worker's phase (`stage`) in its result, and an evaluation deadline expiry into an `EvaluationDeadline`
        that `_guard` must not turn into a candidate failure."""
        return self._guard(self.inner.concurrency, command, timeout_s)

    def stop(self):
        return self._guard(self.inner.stop)

    def trace(self):
        return self.inner.trace()

    @property
    def harness_windows(self) -> list:
        """The harness's own outside-call windows, from the worker's exit reply (`ProcessWorker.harness_windows`)."""
        return list(self.inner.harness_windows)


#: A bar side's failed call keeps its dumped outputs (each up to this size, at most `KEPT_CALLS` of them) and its
#: request (seed) under the scratch's `kept/`: a repeat on the same inputs tells a harness fault from the
#: kernel's (`validate` copies them beside the receipt where the failure is on a public timed shape).
KEPT_BYTES = 256 << 20
KEPT_CALLS = 4


class SharedOracle:
    """One oracle process per evaluation; each check deletes the dumps it has read, except a bar side's failed call's
    (`KEPT_BYTES`). A check the child dies on is retried once on a fresh oracle (the request, seed and dumps are still
    there); a second death raises `evaluate.OracleCheckFailed` with the child's log tail, so the evaluation names the
    side's failed check instead of losing the run as a silent `unscorable`."""

    def __init__(self, make, dump: Path):
        self.make = make
        self.dump = dump
        self.oracle: ProcessOracle | None = None
        self.kept = 0

    def __call__(self):
        if self.oracle is None:
            self.oracle = self.make()
        return self

    @staticmethod
    def _diagnostic(exc: ProcessError, requests, sides, attempt: int) -> dict:
        """What a crashed check preserves: the child's exit, its log tail, and the exact request(s)/seed(s)/side(s)."""
        command = getattr(exc, "command", None) or {}
        wire = command.get("requests") or [{"id": request.request_id, "seed": request.seed,
                                            "sample_seed": request.sample_seed} for request in requests]
        return {
            "attempt": attempt,
            "reason": str(exc),
            "exit": getattr(exc, "exit_code", None),
            "sides": list(command.get("sides") or sides),
            "requests": [{"request": item.get("id"), "seed": item.get("seed"),
                          "sample_seed": item.get("sample_seed")} for item in wire],
            "traceback": str(getattr(exc, "traceback", "") or ""),
            "log_tail": str(getattr(exc, "log_tail", "") or ""),
        }

    def _restart(self) -> None:
        if self.oracle is not None:
            with contextlib.suppress(Exception):
                self.oracle.close()
        self.oracle = None
        self.oracle = self.make()

    def check(self, requests, sides):
        if self.oracle is None:
            self.oracle = self.make()
        try:
            results = self.oracle.check(requests, sides)
        except ProcessError as exc:
            if getattr(exc, "command", None) is None:  # a bad shape or tolerance, not a failed child command
                raise
            first = self._diagnostic(exc, requests, sides, 1)
            self._restart()
            try:
                results = self.oracle.check(requests, sides)
            except ProcessError as exc2:
                if getattr(exc2, "command", None) is None:
                    raise
                second = self._diagnostic(exc2, requests, sides, 2)
                diagnostic = {
                    "reason": f"{first['reason']}; a fresh oracle failed again: {second['reason']}",
                    "attempts": [first, second],
                    "request": first["requests"][0]["request"] if first["requests"] else None,
                    "seed": first["requests"][0]["seed"] if first["requests"] else None,
                    "sample_seed": first["requests"][0]["sample_seed"] if first["requests"] else None,
                    "side": first["sides"][0] if first["sides"] else None,
                }
                raise evaluate.OracleCheckFailed(diagnostic) from exc2
        failed = {(item.request_id, item.side): item for item in results if not item.ok
                  and not evaluate.candidate_code(item.side)}
        for request in requests:
            for side in sides:
                path = self.dump / side / dump_name(request.request_id)
                item = failed.get((request.request_id, side))
                if item is not None and self.kept < KEPT_CALLS:
                    self._keep(request, side, item, path)
                path.unlink(missing_ok=True)
        return results

    def _keep(self, request, side: str, item, path: Path) -> None:
        kept = self.dump.parent / "kept"
        kept.mkdir(exist_ok=True)
        stem = f"{side}-{dump_name(request.request_id)[:-3]}"
        record = {"side": side, "request": request.request_id, "shape": request.shape,
                  "seed": int(request.seed),
                  "sample_seed": request.sample_seed, "full_limit": request.full_limit, "reason": item.reason,
                  "worst": item.worst, "outputs": None}
        if path.is_file() and path.stat().st_size <= KEPT_BYTES:
            shutil.copy2(path, kept / f"{stem}.pt")
            record["outputs"] = f"{stem}.pt"
        (kept / f"{stem}.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
        self.kept += 1

    def close(self):
        if self.oracle is not None:
            self.oracle.close()


def with_pairs(task: Task, pairs: int | None) -> Task:
    """`task` timed in `pairs` process pairs (a validation run's override of `timing.pairs`), or as it is."""
    if pairs is None:
        return task
    timing = {**(task.suite.protocol.get("timing") or {}), "pairs": int(pairs)}
    suite = dataclasses.replace(task.suite, protocol={**task.suite.protocol, "timing": timing})
    return dataclasses.replace(task, suite=suite)


class Runner:
    def __init__(self, task: Task, setup: Setup, *, secrets: evaluate.Secrets | None = None,
                 required: Sequence[Path] | None = None):
        job = os.environ.get("JOB_WORKDIR")
        if job:
            # The local finish gate is an evaluation too: a workspace that no longer matches the catalog it was laid
            # out from is refused, so an edited bars.json cannot select the bar the agent then reports.
            problem = catalog.workspace_problem(Path(job), expected_root=paths.root(), required=True)
            if problem:
                catalog.record_workspace_problem(Path(job), problem)
                raise RunnerError(problem)
        task = with_pairs(task, setup.pairs)
        self.task = task
        self.setup = setup
        try:
            self.secrets = secrets or evaluate.Secrets.draw(candidate_dirs=(setup.scratch,))
        except evaluate.SeedError as exc:
            raise RunnerError(str(exc)) from exc
        self.bars = bars.load(task)
        #: Whether the candidate's processes run under the sandbox's uid (`flybench/sandbox.py`), and why not.
        self.sandboxed, self.unsandboxed_why = False, None
        self.required = list(required) if required is not None else required_checkouts(task, setup)
        self.handles: dict[str, ProcessWorker] = {}
        self.environments: dict[str, Path] = {}
        self.unavailable: dict[str, str] = {}
        self.external_sides: dict = {}
        #: Per external side, its private aiter JIT directory (`xenv.private_jit`).
        self.private_jits: dict[str, Path] = {}

    def _prove_environments(self) -> None:
        self.environments, self.unavailable = external_environments(self.bars, self.setup)
        self.external_sides = bars.external_sides(self.bars.externals) if self.bars else {}

    def gates(self, trees: Trees) -> evaluate.Gates:
        task, setup = self.task, self.setup

        def stage(task: Task, patch: bytes):
            verdict = deliverable.apply(patch, trees.candidate,
                                        deliverable.locked(task.visible_tests, "tests/", task.subtree))
            if verdict.ok:
                trees.changed[:] = verdict.paths
            return verdict.ok, f"{verdict.code}: {verdict.reason}", verdict.stripped_list()

        roots: dict = {}

        def baselines() -> dict[str, str]:
            if not roots:
                roots.update({"stock": (trees.stock, True), "task": (task.directory, True),
                              "flybench": (SCRIPTS, False)})
                if shared_helpers(task).is_dir():  # what task.py loads beside it (`load_shared`) is the task's too
                    roots["shared"] = (shared_helpers(task), True)
                found = subprocess.run([setup.python, "-P", "-c", FLYDSL_PACKAGE],
                                       env=_scratch_env(setup, trees.stock, "locate"), cwd=setup.scratch,
                                       capture_output=True, text=True, timeout=60)
                package = found.stdout.strip() if found.returncode == 0 else ""
                if package:
                    roots["flydsl"] = (Path(package), False)
                roots.update({f"xenv-{name}": (path, False) for name, path in sorted(self.environments.items())})
                roots.update({f"required{index}": (path, False) for index, path in enumerate(self.required)})
            return {f"{name}/{path}": value for name, (root, bytecode) in roots.items()
                    for path, value in tree_digest(root, bytecode=bytecode).items()}

        def source_scan(task: Task) -> dict:
            """The concurrency gate's source scan over the candidate's editable files: cross-CTA spin waits and
            per-call synchronization-slot pools (a ring that wraps or an append-only slab; `concurrency.scan_sources`)
            in code the candidate adds or changes flag or fail the side; findings on the unchanged starting code (the
            base tree it was given) are reported separately as `starter_findings` / `sync_pool_starter` and do not.
            No annotation or self-declared property counts."""
            files = trees.candidate_files(task.editable)
            return concurrency.scan_sources([trees.candidate / path for path in files],
                                            base=[trees.base / path for path in files])

        def device_health() -> dict:
            """After a concurrency kill: run a small kernel on the card and say whether it still works."""
            return device_health_probe(setup, trees.stock)

        return evaluate.Gates(
            stage=stage,
            visible_tests=lambda task: run_visible_tests(task, setup, trees.candidate) if setup.tests else None,
            baselines=baselines,
            source_scan=source_scan,
            device_health=device_health,
        )

    def _seed_cache(self, seed: str, target: Path) -> None:
        """A private copy, at `target`, of the sealed snapshot of worker `seed`'s caches (taken the first time, once that
        worker has ended: the correctness pass is over before any timing worker starts)."""
        scratch = self.setup.scratch / "env"
        sealed = scratch / f"{seed}-sealed"
        source = scratch / seed / "cache"
        if not sealed.exists():
            if source.is_dir():
                shutil.copytree(source, sealed / "cache", symlinks=True)
            else:
                (sealed / "cache").mkdir(parents=True)
            for path in [sealed, *sealed.rglob("*")]:
                if not path.is_symlink():
                    path.chmod(path.stat().st_mode & ~(stat.S_IWGRP | stat.S_IWOTH))
        shutil.copytree(sealed / "cache", target, symlinks=True, dirs_exist_ok=True)

    def _worker(self, side: str, lane: int, trees: Trees, shapes: dict, dump: Path):
        """One worker process of `side`. The candidate runs from the candidate tree, isolated; every other side runs
        the stock tree or production's kernels."""
        setup, task = self.setup, self.task
        mine = evaluate.candidate_code(side)
        tree = trees.candidate if mine else trees.stock
        name = f"{side}-{lane}"
        traces = setup.scratch / "traces" / name
        traces.mkdir(parents=True, exist_ok=True)
        editable = [(trees.candidate / item).resolve() for item in trees.candidate_files(task.editable)] \
            if mine else []
        shared = shared_cache(task, side, lane)
        seed = seeded_cache(task, side, lane)
        cache = bool(shared) or bool(seed) or lane == 0 and task.settings["correctness"]["persistent_cache"]
        env = with_required(_scratch_env(setup, tree, name, cache=cache, cache_of=shared), self.required)
        if seed:
            self._seed_cache(seed, setup.scratch / "env" / name / "cache")
        launches = None
        if bars.is_external(side):
            environment, served = self.external_sides[bars.role(side)]
            launches = {shape: entry for shape, entry in self.bars.externals.items() if shape in served}
            if environment is not None:
                leading, variables = xenv.worker_settings(self.environments[environment])
                jit = self.private_jits.setdefault(side, setup.scratch / "env" / f"{side}-aiter-jit")
                env.update(xenv.private_jit(variables, self.environments[environment], jit))
                env["PYTHONPATH"] = os.pathsep.join([*leading, env["PYTHONPATH"]])
        elif bars.role(side) == "production":
            launches = self.bars.launches
        command = evaluate.worker_command(
            python=setup.python, script=str(SCRIPTS / "worker.py"), side=side, task=task.task_py, dump=dump,
            trace_dir=traces, path=env.pop("PYTHONPATH"), editable=editable, audit=setup.audit,
            rocprof=setup.rocprof, graph=task.graph and lane != evaluate.CONCURRENCY_LANE,
        )
        popen = {}
        if mine and self.sandboxed:
            sandbox.hand_over([setup.scratch / "env" / name, traces, dump / side])
            popen = sandbox.popen_kwargs()

        def make():
            self.handles[name] = ProcessWorker(
                side, command=command, env=env, cwd=setup.scratch / "env" / name, shapes=shapes, trace_dir=traces,
                log=setup.scratch / "logs" / f"{name}.log",
                compile_budget_s=setup.compile_timeout_s or task.settings["limits"]["compile_s"],
                call_timeout_s=setup.call_timeout_s or task.settings["limits"]["call_s"], launches=launches,
                popen=popen, strict=setup.audit == "deny", deadline=setup.deadline)
            return self.handles[name]

        return CandidateWorker(make)

    def evaluate(self, patch: bytes, *, time_empty: bool = False) -> tuple[Receipt, dict]:
        """One evaluation's receipt, and what the run observed beyond it. Fresh seeds, trees and processes."""
        setup, task = self.setup, self.task
        started = time.monotonic()
        setup.scratch.mkdir(parents=True, exist_ok=True)
        (setup.scratch / "logs").mkdir(exist_ok=True)
        trees = stage_trees(task, setup)
        if sandbox.available():
            shared = [shared_helpers(task)] if shared_helpers(task).is_dir() else []
            blocked = sandbox.reachable([trees.candidate, task.directory, *shared, SCRIPTS, setup.scratch,
                                         *map(Path, paths.extra_pythonpath()), Path(setup.python)])
            self.sandboxed = blocked is None
            if blocked:
                self.unsandboxed_why = f"another uid cannot reach {blocked}: the candidate shares the evaluator's uid"
        locality = numa_local(setup, trees.stock) if task.settings["timing"]["numa_local"] else None
        # D14/D15: correctness runs on the timed (deployment) shapes only; no shapes are drawn.
        shapes = {shape: task.params(shape) for shape in task.timed_shapes}
        self._prove_environments()
        dump = setup.scratch / "dump"
        dump.mkdir(exist_ok=True)
        oracle = SharedOracle(
            lambda: ProcessOracle(
                command=[setup.python, "-P", str(SCRIPTS / "oracle.py"), "--task", str(task.task_py),
                         "--dump", str(dump)],
                env=_scratch_env(setup, trees.stock, "oracle"), cwd=setup.scratch, shapes=shapes,
                tolerance=task.tolerance, log=setup.scratch / "logs" / "oracle.log",
                timeout_s=setup.oracle_timeout_s or task.settings["limits"]["reference_s"], deadline=setup.deadline),
            dump)
        limit = gpustate.worker_limit()
        evaluation = evaluate.Evaluation(
            task, gates=self.gates(trees), workers=lambda side, lane: self._worker(side, lane, trees, shapes, dump),
            oracle=oracle, secrets=self.secrets, patch_sha256=hashlib.sha256(patch).hexdigest(),
            rules=attribution.Rules(allowed_foreign=attribution.DEFAULT_ALLOWED_FOREIGN + tuple(task.allowed_foreign)),
            bars=self.bars, unavailable=self.unavailable, locality=locality,
            gpu_monitor=lambda: gpustate.Monitor((locality or {}).get("gpu") or gpu_address(setup, trees.stock)),
            max_workers=limit["max_alive"], worker_limit=limit,
            isolation=sandbox.describe(self.sandboxed, self.unsandboxed_why), replicas=setup.replicas,
            calibrate=setup.calibrate, diagnostic=setup.diagnostic, sensitivity=setup.sensitivity,
            replay=setup.replay, measure_residency=setup.residency, residency_only=setup.residency_only,
            provenance={"flydsl": task.suite.flydsl, "flydsl_tree": source_commit(setup.flydsl),
                        "suite": f"{task.suite.name} {task.suite.version}", "image": task.suite.image,
                        **({"requires": {name: source_commit(path) for name, path in
                                         zip(sorted(task.requires), self.required)}} if self.required else {})})
        try:
            with read_only(trees.stock):
                receipt = evaluation.run(patch, time_empty=time_empty)
        except Exception as exc:  # noqa: BLE001 - an evaluator failure is a receipt, never a crash
            receipt = failed_receipt(evaluation, exc)
        finally:
            unwinding = sys.exc_info()[0] is not None
            try:
                oracle.close()
            except EvaluationDeadline:
                # a deadline that expires while the oracle exits is a run-level deadline, unless another exception
                # is already unwinding (that one keeps its receipt)
                if not unwinding:
                    raise
            except Exception:
                pass
        built = {side: found for side, path in sorted(self.private_jits.items()) if (found := xenv.runtime_builds(path))}
        observed = {
            "wall_s": round(time.monotonic() - started, 1),
            "order": len(evaluation.order),
            **({"runtime_builds": built} if built else {}),
            **({"block_times": evaluation.block_times} if evaluation.block_times else {}),
            **({"loops": evaluation.loops} if evaluation.loops else {}),
            **({"call_profile": evaluation.call_profile} if evaluation.call_profile else {}),
        }
        return receipt, observed


def evaluate_task(task: Task, setup: Setup, patch: bytes) -> tuple[Receipt, dict]:
    """`patch` evaluated on `task`. A bar that fails a timed shape makes the receipt `baseline_broken`: out of N, never
    the candidate's failure."""
    receipt, observed = Runner(task, setup).evaluate(patch)
    failed = evaluate.broken_baseline(receipt, task)
    if failed is not None:
        receipt = dataclasses.replace(
            receipt, verdict=score.BASELINE_BROKEN, baseline_failure=failed,
            reason=(f"the {failed['side']} baseline fails {failed['what']} {failed['call']} on the public timed "
                    f"shape {failed['shape']}: {failed['reason']}"))
    return receipt, observed
