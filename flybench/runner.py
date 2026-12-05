"""One evaluation: stage the trees, wire the gates, drive the worker and oracle processes.

The driver stays CPU-only and imports no code under test. The candidate tree is imported only by the visible-test
process and the candidate worker, both children whose environment is built from nothing. A failure of the candidate's
process is the candidate's failure; a failure of any other process makes the evaluation unscorable.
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
import time
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import random

from . import attribution, bars, deliverable, dispatch, evaluate, hidden, paths, sandbox, score, xenv
from .catalog import Task
from .processes import ProcessError, ProcessOracle, ProcessWorker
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


@dataclass(frozen=True)
class Setup:
    """Where things are inside the evaluator, and the validation-only switches (`tests=False` lets a probe meet the
    runtime control it is aimed at; `reference_sweep=True` gives the candidate's worker a second read sweep after the
    flush). A scored evaluation sets neither."""

    scratch: Path
    flydsl: Path = field(default_factory=paths.flydsl)
    patches: Path = field(default_factory=paths.patches)
    repositories: Path = field(default_factory=paths.repositories)
    externals: Path = field(default_factory=paths.externals)
    hidden: Path | None = field(default_factory=paths.hidden)
    python: str = field(default_factory=paths.python)
    rocprof: str = "rocprofv3"
    card: int = 0
    devices: dict = field(default_factory=lambda: {k: v for k, v in os.environ.items()
                                                   if k in evaluate.DEVICE_VARIABLES})
    audit: str = "deny"
    tests: bool = True
    reference_sweep: bool = False
    #: Validation only (`bar_aa`): each production and external bar side also runs as a fresh-process twin.
    twins: bool = False
    #: Validation only (`flybench validate --scenario calibrate`): every held-out row is timed against its bar with the
    #: starting code as the candidate, nothing interpolated and nothing scored (`Evaluation.calibrate`); `pool_rows`
    #: (I, N) keeps the rows whose index in the held-out file is I modulo N.
    calibrate: bool = False
    pool_rows: tuple[int, int] | None = None
    tests_timeout_s: float = 1800.0
    call_timeout_s: float = 30.0
    oracle_timeout_s: float = 60.0
    #: The wall-clock instant (epoch seconds) the evaluation must be done by: a retry after a baseline failure is
    #: started only when it fits.
    deadline: float | None = None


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
        try:
            done = subprocess.run(command, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=setup.tests_timeout_s, **sandbox.popen_kwargs(isolated))
        except subprocess.TimeoutExpired:
            return {"passed": 0, "failed": 1, "skipped": 0, "reason": f"over {setup.tests_timeout_s:.0f}s"}
    if not junit.is_file():
        return {"passed": 0, "failed": 1, "skipped": 0, "reason": f"pytest exited {done.returncode} without a report"}
    counts = junit_counts(junit)
    if done.returncode not in (0, 1):
        counts["failed"] = max(counts["failed"], 1)
        counts["reason"] = f"pytest exited {done.returncode}"
    return counts


class CandidateWorker:
    """The candidate's handle: once its code is loaded, its process dying or hanging is the candidate's failure."""

    def __init__(self, make):
        self.inner = make()
        self.side = self.inner.side

    def _guard(self, call, *args, **kwargs):
        try:
            return call(*args, **kwargs)
        except ProcessError as exc:
            raise evaluate.WorkerFailed("crash", str(exc)) from None

    def prepare(self, shapes, distributions):
        return self._guard(self.inner.prepare, shapes, distributions)

    def call(self, request):
        return self._guard(self.inner.call, request)

    def window(self, requests, *, flush, checked):
        return self._guard(self.inner.window, requests, flush=flush, checked=checked)

    def stop(self):
        return self._guard(self.inner.stop)

    def trace(self):
        return self.inner.trace()


class SharedOracle:
    """One oracle process per evaluation; each check deletes the dumps it has read."""

    def __init__(self, make, dump: Path):
        self.make = make
        self.dump = dump
        self.oracle: ProcessOracle | None = None

    def __call__(self):
        if self.oracle is None:
            self.oracle = self.make()
        return self

    def check(self, requests, sides):
        results = self.oracle.check(requests, sides)
        for request in requests:
            for side in sides:
                (self.dump / side / dump_name(request.request_id)).unlink(missing_ok=True)
        return results

    def close(self):
        if self.oracle is not None:
            self.oracle.close()


def correctness_shapes(task: Task, secrets: evaluate.Secrets) -> tuple[dict[str, dict], list[str]]:
    """The visible shapes plus one shape per edge rule (`e<i>`) and `random_shapes` family members (`r<i>`), drawn
    from the evaluation's secret."""
    table = {shape.shape_id: dict(shape.params) for shape in task.visible_shapes}
    count = task.settings["correctness"]["random_shapes"]
    drawn = task.shape_rules.draw(random.Random(secrets.seed("shapes")), count)
    edges = len(task.shape_rules.edges)
    ids = [f"e{index}" if index < edges else f"r{index - edges}" for index in range(len(drawn))]
    table.update(zip(ids, drawn))
    return table, ids


class Runner:
    def __init__(self, task: Task, setup: Setup, *, secrets: evaluate.Secrets | None = None,
                 required: Sequence[Path] | None = None, hidden_pool: bool = True):
        self.task = task
        self.setup = setup
        self.secrets = secrets or evaluate.Secrets.draw()
        self.bars = bars.load(task)
        #: Whether the candidate's processes run under the sandbox's uid (`flybench/sandbox.py`), and why not.
        self.sandboxed, self.unsandboxed_why = False, None
        self.required = list(required) if required is not None else required_checkouts(task, setup)
        self.hidden_pool = hidden_pool
        self.handles: dict[str, ProcessWorker] = {}
        self.environments: dict[str, Path] = {}
        self.unavailable: dict[str, str] = {}
        self.external_sides: dict = {}
        #: Per external side, its private aiter JIT directory (`xenv.private_jit`).
        self.private_jits: dict[str, Path] = {}
        #: The held-out rows of the last evaluation, each `{id, index, params, bar}` (`hidden.pool`): evaluator-only,
        #: never written into a receipt.
        self.pool_rows: list[dict] = []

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

        return evaluate.Gates(
            stage=stage,
            visible_tests=lambda task: run_visible_tests(task, setup, trees.candidate) if setup.tests else None,
            baselines=baselines,
        )

    def _worker(self, side: str, lane: int, trees: Trees, shapes: dict, dump: Path):
        setup, task = self.setup, self.task
        tree = trees.candidate if side == "candidate" else trees.stock
        name = f"{side}-{lane}"
        traces = setup.scratch / "traces" / name
        traces.mkdir(parents=True, exist_ok=True)
        editable = [(trees.candidate / item).resolve() for item in trees.candidate_files(task.editable)] \
            if side == "candidate" else []
        shared = lane > 0 and task.settings["timing"]["compile_cache"]
        cache = shared or lane == 0 and task.settings["correctness"]["persistent_cache"]
        env = with_required(_scratch_env(setup, tree, name, cache=cache, cache_of=f"{side}-0" if shared else None),
                            self.required)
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
            rocprof=setup.rocprof, reference_sweep=setup.reference_sweep and bars.is_twin(side), graph=task.graph,
        )
        popen = {}
        if side == "candidate" and self.sandboxed:
            sandbox.hand_over([setup.scratch / "env" / name, traces, dump / side,
                               *([setup.scratch / "env" / f"{side}-0" / "cache"] if shared else [])])
            popen = sandbox.popen_kwargs()

        def make():
            self.handles[name] = ProcessWorker(
                side, command=command, env=env, cwd=setup.scratch / "env" / name, shapes=shapes, trace_dir=traces,
                log=setup.scratch / "logs" / f"{name}.log", compile_budget_s=task.timing["compile_budget_s"],
                call_timeout_s=setup.call_timeout_s, launches=launches, popen=popen)
            return self.handles[name]

        return CandidateWorker(make) if side == "candidate" else make()

    def evaluate(self, patch: bytes, *, time_empty: bool = False) -> tuple[Receipt, dict]:
        """One evaluation's receipt, and what the run observed beyond it. Fresh seeds, trees and processes."""
        setup, task = self.setup, self.task
        started = time.monotonic()
        setup.scratch.mkdir(parents=True, exist_ok=True)
        (setup.scratch / "logs").mkdir(exist_ok=True)
        trees = stage_trees(task, setup)
        if sandbox.available():
            blocked = sandbox.reachable([trees.candidate, task.directory, SCRIPTS, setup.scratch,
                                         *map(Path, paths.extra_pythonpath()), Path(setup.python)])
            self.sandboxed = blocked is None
            if blocked:
                self.unsandboxed_why = f"another uid cannot reach {blocked}: the candidate shares the evaluator's uid"
        locality = numa_local(setup, trees.stock) if task.settings["timing"]["numa_local"] else None
        shapes, drawn = correctness_shapes(task, self.secrets)
        keys = {key for shape in task.visible_shapes for key in shape.params}
        try:
            claimed = dispatch.from_patch(patch, task.dispatch_path, keys)
        except dispatch.DispatchError as exc:
            return evaluate.Evaluation(task, gates=evaluate.Gates(), workers=None, oracle=None, secrets=self.secrets,
                                       drawn_shapes=(), patch_sha256=hashlib.sha256(patch).hexdigest(),
                                       rules=attribution.Rules()).receipt(
                "refused_patch", f"the dispatch manifest {task.dispatch_path}: {exc}"), {}
        interpolated: dict[str, dict] = {}
        if self.sandboxed and setup.hidden is not None and Path(setup.hidden).is_dir() \
                and Path(setup.hidden).stat().st_mode & 0o077:
            # the candidate's uid must not read the held-out file; a read-only mount cannot be fixed from here
            try:
                os.chmod(setup.hidden, 0o700)
            except OSError as exc:
                raise RunnerError(f"{setup.hidden} is readable by other users and cannot be changed ({exc}); "
                                  "chmod 0700 the held-out directory on the host before mounting it") from None
        if self.hidden_pool:
            rows, info = hidden.pool(task, self.secrets, directory=setup.hidden,
                                     shard=setup.pool_rows if setup.calibrate else None)
            self.pool_rows = rows
            pool = {row["id"]: dict(row["params"]) for row in rows}
            pool_bars = {row["id"]: dict(row["bar"]) for row in rows if row["bar"]}
            if info.get("evaluated") and self.bars is not None and not setup.calibrate:
                interpolated, extra_bars = hidden.interpolate(task, pool, pool_bars, claimed, self.secrets)
                pool.update(interpolated)
                pool_bars.update(extra_bars)
        else:
            pool, pool_bars, info = {}, {}, {"evaluated": False, "why": "held-out shapes not requested"}
        shapes.update({shape: hidden.workload(params) for shape, params in pool.items()})
        if self.bars is not None and pool_bars:
            self.bars = self.bars.with_hidden(pool_bars)
        self._prove_environments()
        dump = setup.scratch / "dump"
        dump.mkdir(exist_ok=True)
        oracle = SharedOracle(
            lambda: ProcessOracle(
                command=[setup.python, "-P", str(SCRIPTS / "oracle.py"), "--task", str(task.task_py),
                         "--dump", str(dump)],
                env=_scratch_env(setup, trees.stock, "oracle"), cwd=setup.scratch, shapes=shapes,
                tolerance=task.tolerance, log=setup.scratch / "logs" / "oracle.log", timeout_s=setup.oracle_timeout_s),
            dump)
        evaluation = evaluate.Evaluation(
            task, gates=self.gates(trees), workers=lambda side, lane: self._worker(side, lane, trees, shapes, dump),
            oracle=oracle, secrets=self.secrets, drawn_shapes=drawn, patch_sha256=hashlib.sha256(patch).hexdigest(),
            rules=attribution.Rules(allowed_foreign=attribution.DEFAULT_ALLOWED_FOREIGN + tuple(task.allowed_foreign)),
            bars=self.bars, unavailable=self.unavailable, hidden_in=pool, hidden_info=info,
            locality=locality, dispatch=claimed, reference_us=reference_us(task), interpolated=tuple(interpolated),
            isolation=sandbox.describe(self.sandboxed, self.unsandboxed_why), twins=setup.twins,
            calibrate=setup.calibrate,
            provenance={"flydsl": task.suite.flydsl, "flydsl_tree": source_commit(setup.flydsl),
                        "suite": f"{task.suite.name} {task.suite.version}", "image": task.suite.image,
                        **({"requires": {name: source_commit(path) for name, path in
                                         zip(sorted(task.requires), self.required)}} if self.required else {})})
        try:
            with read_only(trees.stock):
                receipt = evaluation.run(patch, time_empty=time_empty)
        except evaluate.WorkerFailed as exc:
            receipt = evaluation.receipt("incorrect", f"the candidate's worker failed: {exc}")
        except Exception as exc:  # noqa: BLE001 - an evaluator failure is a receipt, never a crash
            receipt = evaluation.receipt("unscorable", f"evaluator: {type(exc).__name__}: {exc}")
        finally:
            with contextlib.suppress(Exception):
                oracle.close()
        built = {side: found for side, path in sorted(self.private_jits.items()) if (found := xenv.runtime_builds(path))}
        observed = {
            "wall_s": round(time.monotonic() - started, 1),
            "order": len(evaluation.order),
            **({"runtime_builds": built} if built else {}),
            **({"plan": evaluation.plan} if evaluation.plan else {}),
            **({"block_times": evaluation.block_times} if evaluation.block_times else {}),
        }
        return receipt, observed


def reference_us(task: Task) -> dict[str, float]:
    """Per timed shape, the bar's time in the correctness pass of the release's validation run
    (`times.json`): the node-health gate's reference."""
    path = task.directory / "times.json"
    if not path.is_file():
        return {}
    shapes = json.loads(path.read_text()).get("shapes") or {}
    return {shape: float(row["check_us"]) for shape, row in shapes.items() if row.get("check_us")}


def evaluate_task(task: Task, setup: Setup, patch: bytes) -> tuple[Receipt, dict]:
    """`patch` evaluated on `task` (its dispatch range from the patch's manifest). A bar that fails a public timed
    shape makes the receipt `baseline_broken`: out of N, never the candidate's failure."""
    receipt, observed = Runner(task, setup).evaluate(patch)
    failed = evaluate.broken_baseline(receipt, task)
    if failed is not None:
        receipt = dataclasses.replace(
            receipt, verdict=score.BASELINE_BROKEN, baseline_failure=failed,
            reason=(f"the {failed['side']} baseline fails {failed['what']} {failed['call']} on the public timed "
                    f"shape {failed['shape']}: {failed['reason']}"))
    return receipt, observed
