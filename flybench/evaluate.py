"""The evaluator driver: trusted, CPU-only, and the only place a verdict is formed.

Process model. The candidate runs only inside a candidate worker process; GPU times come only from that worker's
rocprofv3 kernel trace; the fp32 reference runs only in the oracle process, and only for inputs whose outputs every
worker has already produced. The driver never imports torch, FlyDSL, `kernels.*` or candidate code.

Calls. A worker gets one call at a time: the seed of a call reaches it only after the oracle has checked the previous
call's outputs, warmup calls included. Only the candidate and the bars run: on each timed shape the faster of
production's kernel (its launch on the task's FlyDSL code, or its own kernel in its environment) and the task's
starting code at its default launch, as frozen in the bars file (RULES D4). On every input a bar runs, the bar is judged
before the candidate: an input the bar fails never makes the candidate incorrect. Correctness runs on the timed
(deployment) shapes only (D14, D15); a timed shape whose bar fails makes the task `baseline_broken`, and one whose
bar cannot run here (its environment missing or unproven) makes the evaluation unscorable: never scored over fewer
shapes. A bar side whose prepare fails on a tool or device failure (its prepare child stops answering or dies, or its
worker reports an accelerator/HIP runtime failure) is re-measured once on a fresh worker: only a second failure is
`bar_unavailable` (unscorable), never the candidate's, and a candidate's own failure is its own (D3). A timing call
whose worker reports an accelerator/HIP runtime failure is re-timed once in fresh processes drawing fresh seeds: a
recovered retry is kept in `checks.timing_retry`, and only a second failure is `accelerator_failure` on the candidate
or `bar_unavailable` on a bar side (`unscorable`, never `incorrect`), while a wrong output or a process that dies
stays a failed check (D3). Candidate code runs only in isolated processes (`flybench/sandbox.py`).

Timing (RULES D5-D8). After the correctness pass every timed shape runs in `timing.pairs` alternating pairs of fresh
processes (AB, BA, ...): the bar's process and the candidate's are never one. Every call is cold: a 768 MiB read
flush, then the call enqueued right behind it on the same stream, as GPU MODE's eval does (only the window's opening
marker and an AQL barrier between them); a decode call is captured in a HIP graph and replayed once, a prefill call
runs eagerly. A call's time is its span in the trace, from its first GPU op's raw start to its last end, gaps the call
makes included; early work is timed, never hidden, and work that ran before the call's window opened fails closed
(`attribution.escapes`), a dispatch the window holds by enqueue order on the call's stream excepted (the AQL barrier
orders it behind the flush; only a profiler timestamp can put its end early), as is a fill or memset the call
enqueued (it writes bytes and hides no kernel): each is timed from its raw start instead. In each process each shape
runs GPU MODE 2026's loop (`_loop`): warmup calls, then
at least
`min_calls` and at most `max_calls` timed calls on fresh inputs, stopping once the standard error of their mean is
under `rel_err` of it, their GPU time reaches `kernel_s` or the shape's calls took `wall_s`. Every warmup call and every
timed call are checked whole against the reference (GPU MODE's recheck mode, D11).

Scoring (RULES D3). Per timed shape a side's time is the mean over its processes of each process's mean kept span; the
shape's speedup is the bar's time over the candidate's, and the task's score is the geometric mean over every timed
shape. A wrong output on any checked call fails the submission. Each task publishes its A/A reading, the bar timed
against itself on every shape in a validation run (`replicas`); its worst per-shape distance from 1 is the task's
noise, and nothing is gated on statistics. The visible tests are
the agent's self-test (D1): their result is recorded in the receipt, never a gate (F13).

Attribution. Only code objects the candidate's FlyDSL compile in the same worker process produced may run in a
candidate call; a host sync, a second stream or any other process's kernel is caught in the trace. What the baselines
load is hashed before any candidate code runs and after every timing pair. A launch bar's call whose window holds no
FlyDSL dispatch cannot be timed from the trace (a profiler can drop one call's record out of thousands): it is
re-measured once in a fresh process with the same request and seed, and only a second failure is `bar_unavailable`.

Harness. The candidate's code shares its worker process with the harness, so what that worker ran outside its call
windows is read from its trace (`_outside`): a full flush before every call, and before every call the bar's worker of
the same task layer also ran after the same call, the same work (staging, dumps). The worker guards itself too
(`flybench/worker.py`); a refusal there, caught by the candidate's code or not, is a capability violation.

"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import hmac
import math
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from . import attribution, concurrency, paths, residency, sandbox, stats
from .bars import Bars, external_sides, is_external, is_replica, role, same_code
from .catalog import Task
from .score import UNISOLATED, Receipt

MARKER = "spin_kernel"
#: The dump limit: every output of every checked call is dumped and checked whole.
WHOLE_ELEMENTS = 1 << 62
#: The lane index a bar side's one-shot re-measure worker starts under (`_remeasure`): past the timing pairs (1..n)
#: and `_baselines_first`'s per-block lanes (100..), so its trace directory and env are its own and, being above 0,
#: it shares the side's correctness worker's compile cache (`runner.shared_cache`).
REMEASURE_LANE = 1000
#: The lane index the concurrency gate's fresh worker starts under (`_concurrency_pass`): past every other lane, so
#: its trace directory and env are its own. Being above 0, a candidate concurrency worker starts from a private copy
#: of the sealed snapshot of its correctness worker's compile cache (`runner.seeded_cache`) and a bar side's shares
#: its correctness worker's cache (`runner.shared_cache`): the gate compiles nothing it has already compiled.
CONCURRENCY_LANE = 2000
#: Failed checks a receipt lists by side, shape and call (`checks.failed_checks`; the count is always whole).
FAILED_LISTED = 400
_ASIDE = re.compile(r"^the (\S+) baseline fails ")
#: A worker-reported accelerator/HIP runtime failure: torch's `AcceleratorError`, a bare `HIP error:` message or a
#: `hipError...`/`HIP_ERROR_...` name. It is a device-level failure of that process, not a compile error and not a
#: wrong output: a frozen bar's build does not change between two fresh processes (F317), and a candidate's kernel
#: does not change between a process and its fresh replacement on the same tree (F318), so one such failure is
#: re-measured once in fresh processes (a bar side's prepare, F317; a timing call, F318). A wrong output or a process
#: that dies stays a failed check (D3).
ACCELERATOR_FAILURE = re.compile(r"\bAcceleratorError\b|\bHIP error\b|\bhipError[A-Z]\w*\b|\bHIP_ERROR_[A-Z0-9_]+\b")


def accelerator_failure(exc: BaseException | str) -> bool:
    """Whether a worker's failure is an accelerator/HIP runtime failure (`AcceleratorError`, `HIP error: ...`) rather
    than a compile error or a wrong output: the class of failure re-measured once in fresh processes (F317 prepare,
    F318 timing)."""
    return bool(ACCELERATOR_FAILURE.search(str(exc)))


def aside_why(side: str, what: str, reason: str) -> str:
    """A `checks.set_aside` entry: which baseline failed which call, and how."""
    if side == "candidate":
        return f"the starting code fails {what}: {reason}"
    return f"the {side} baseline fails {what}: {reason}"


def aside_side(why: str) -> str | None:
    """The side a `checks.set_aside` entry (`aside_why`) names."""
    found = _ASIDE.match(str(why))
    return found.group(1) if found else None


def baseline_failure(side: str, shape: str, call: str, what: str, reason: str, *, public: bool,
                     seed: int | None = None, sample_seed: int | None = None) -> dict:
    """A `checks.baseline_failure` entry: which baseline failed which call on which shape, and how.

    `public` is whether the shape is one of the task's public timed shapes: the shapes its score is made of. A public
    one that a baseline fails is the task's own defect (`baseline_broken`: out of N, never the candidate's failure).
    `seed` is the failing call's input seed (`Check.seed`), so the call can be replayed deterministically
    (`flybench evaluate --replay`, F331).
    """
    return {"side": side, "shape": shape, "call": call, "what": what, "reason": reason, "public": bool(public),
            **({"seed": int(seed)} if seed is not None else {}),
            **({"sample_seed": int(sample_seed)} if sample_seed is not None else {})}


def seed_note(seed: int | None) -> str:
    """The input seed a failed check ran on, in a receipt reason: `on input seed N` (F331: a failed official check
    is replayable from the receipt alone). Empty where the check carries no seed."""
    return f" on input seed {int(seed)}" if seed is not None else ""


def failure_note(seed: int | None, worst: float | None) -> str:
    """A failed check's input seed and worst error over its bound, in a receipt reason (` (input seed N, worst 10.48x
    the bound)`): the call's inputs are its shape and that seed, so the failure is replayable from the receipt and the
    margin is in `result.json`'s reason too, where the receipt itself is not read (F331)."""
    parts = []
    if seed is not None:
        parts.append(f"input seed {int(seed)}")
    if worst is not None and math.isfinite(worst):
        parts.append(f"worst {worst:.2f}x the bound")
    return f" ({', '.join(parts)})" if parts else ""


def broken_baseline(receipt, task: Task) -> dict | None:
    """The baseline failure that makes `receipt` `baseline_broken`, or None: a side that is not the candidate failed
    a call on one of the task's public timed shapes."""
    found = (getattr(receipt, "checks", None) or {}).get("baseline_failure")
    if not isinstance(found, dict) or found.get("side") == "candidate" or not found.get("shape"):
        return None
    if found["shape"] not in task.timed_shapes:
        return None
    return {**found, "public": True}


def _source_errors(source: dict | None) -> list[str]:
    """The source scan's error records, whether it listed `errors` or stopped with a single `error`."""
    if not isinstance(source, dict):
        return []
    found = list(source.get("errors") or [])
    if source.get("error"):
        found.append(str(source["error"]))
    return found


def candidate_code(side: str) -> bool:
    """A side that runs candidate code: the candidate."""
    return side == "candidate"


def is_own(side: str) -> bool:
    """A bar side: a launch bar (the task's FlyDSL code at its frozen launch), or production's own kernel (or their
    replicas)."""
    return role(side) == "production" or is_external(side)


def full_limit(task: Task, purpose: str) -> int:
    """The largest output a call dumps whole: every output of every checked call is checked whole."""
    return WHOLE_ELEMENTS


class NotWired(RuntimeError):
    """A stage this evaluation needs has no implementation installed."""


class WorkerFailed(RuntimeError):
    """A worker answered and the answer was a failure of the code it runs, or its process stopped answering.

    `kind` is the worker's own failure kind (`error`, `capability`), or `timeout`/`crash` from its handle. A
    `timeout` is run-level: it is not a failed check (D3), so the evaluation is `unscorable` and the receipt's
    `failed_checks` names the call with the child's log tail. `diagnostic` is what the handle preserved.
    """

    def __init__(self, kind: str, message: str, *, diagnostic: dict | None = None):
        super().__init__(message)
        self.kind = kind
        self.diagnostic = dict(diagnostic or {})



class EvaluationDeadline(BaseException):
    """The evaluation's own wall-clock deadline (`--deadline-s`, `Setup.deadline`) passed.

    A run-level deadline, never a failed check (RULES D7): it inherits `BaseException` (like `KeyboardInterrupt`) so
    no `except Exception` in the driver turns a deadline hit into a candidate verdict (`incorrect`/`compile_failed`)
    or swallows it while a `finally` block unwinds. Every `finally` still runs; the child that could not answer in
    time has already been killed by `_Child.ask`/`_Child.wait`."""

def worker_failure(exc: WorkerFailed) -> tuple[str, str, str]:
    """(side, verdict, reason) for a WorkerFailed that ended a run: a capability refusal, a run-level deadline (D7:
    unscorable, never a failed check, D3) or the side's own failure. `_checked` keeps the call and the child's log
    tail in `checks.failed_checks` where the failure is a timeout."""
    side = getattr(exc, "side", None) or "candidate"
    verdict = ("capability_violation" if exc.kind == "capability"
               else "unscorable" if exc.kind == "timeout" else "incorrect")
    reason = (f"{side} did not answer within its deadline: {exc}" if exc.kind == "timeout"
              else f"{side} failed while running: {exc}")
    return side, verdict, reason


class SeedError(ValueError):
    """A run that pins its seeds cannot use the seed it was given safely."""


@dataclass(frozen=True)
class Secrets:
    master: bytes
    #: The evaluator seed the run was pinned to (`None`: fresh per evaluation).
    seed_value: str | None = None

    #: A run may pin every correctness and timing seed (`FLYBENCH_EVALUATOR_SEED`, or a file named by
    #: `FLYBENCH_EVALUATOR_SEED_FILE`): calibration and a re-run then draw the same shapes and inputs. Unset, the
    #: master is fresh `os.urandom`, as every scored evaluation runs. A seed file is accepted only when it is the
    #: evaluator's own private file and outside the agent's workspace: a candidate that can read it can predict every
    #: call's inputs, which RULES' anti-cheat section forbids.
    SEED_ENV = "FLYBENCH_EVALUATOR_SEED"
    SEED_FILE_ENV = "FLYBENCH_EVALUATOR_SEED_FILE"

    @classmethod
    def seed_file_problem(cls, path: Path, candidate_dirs: Sequence[Path] = ()) -> str | None:
        """Why `path` is not a private evaluator seed file, or None."""
        if path.is_symlink():
            return f"{cls.SEED_FILE_ENV} names the symlink {path}; a seed file must be a regular file"
        try:
            info = path.stat()
        except OSError as exc:
            return f"{cls.SEED_FILE_ENV} names {path}, which cannot be read ({exc.strerror}); refusing to draw fresh"
        if not path.is_file():
            return f"{cls.SEED_FILE_ENV} names {path}, which is not a regular file"
        if info.st_mode & 0o077:
            return (f"{cls.SEED_FILE_ENV} names {path} with mode {info.st_mode & 0o777:04o}; group or other access "
                    "would let the candidate read every call's seed (0600 is the only safe mode)")
        try:
            parent_mode = path.parent.stat().st_mode
        except OSError:
            parent_mode = 0
        if parent_mode & 0o022:
            return (f"{cls.SEED_FILE_ENV} names {path} under a group- or other-writable directory {path.parent}; "
                    "another process could replace the seed file")
        resolved = path.resolve()
        roots = [*(Path(root) for root in candidate_dirs)]
        job = os.environ.get("JOB_WORKDIR")
        if job:
            roots.append(Path(job))
        for root in roots:
            try:
                inside = resolved.is_relative_to(root.resolve())
            except OSError:
                inside = False
            if inside:
                return (f"{cls.SEED_FILE_ENV} names {path}, inside the agent's workspace {root}; "
                        "a seed the candidate can read cannot be used for scoring")
        return None

    @classmethod
    def draw(cls, candidate_dirs: Sequence[Path] = ()) -> "Secrets":
        seed = os.environ.get(cls.SEED_ENV)
        if seed:
            return cls(hashlib.sha256(seed.encode()).digest(), seed)
        name = os.environ.get(cls.SEED_FILE_ENV)
        if not name:
            return cls(os.urandom(32), None)
        path = Path(name)
        problem = cls.seed_file_problem(path, candidate_dirs)
        if problem:
            raise SeedError(problem)
        try:
            seed = path.read_text().strip()
        except OSError as exc:
            raise SeedError(f"{cls.SEED_FILE_ENV} names {path}, which cannot be read ({exc.strerror})") from exc
        if not seed:
            raise SeedError(f"{cls.SEED_FILE_ENV} names the empty file {path}")
        return cls(hashlib.sha256(seed.encode()).digest(), seed)

    def seed(self, *parts: object) -> int:
        message = "|".join(str(part) for part in parts).encode()
        return int.from_bytes(hmac.new(self.master, message, hashlib.sha256).digest()[:8], "big")

    def digest(self) -> str:
        return hashlib.sha256(self.master).hexdigest()


DEVICE_VARIABLES = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
RUNTIME_VARIABLES = ("LD_LIBRARY_PATH", "ROCM_PATH", "HIP_PATH")


def worker_env(
    *,
    tree: Path,
    card: int = 0,
    scratch: Path,
    path: str,
    devices: dict[str, str] | None = None,
    runtime: dict[str, str] | None = None,
    persistent_cache: bool = False,
    shared_cache: Path | None = None,
) -> dict[str, str]:
    """A worker's whole environment, built from nothing: no evaluator token or knob leaks in.

    `devices` carries the evaluator's own device selection through unchanged
    when it has one, so a worker opens the card the evaluator was given;
    `runtime` carries only where the ROCm libraries are. `persistent_cache`
    turns on FlyDSL's on-disk compile cache, FlyDSL's default, in the
    worker's own empty cache directory, or in `shared_cache` (FlyDSL's JIT and
    autotune caches, and an aiter tree's JIT builds) when that names another
    worker's of the same side: only a bar side's (`runner.shared_cache`). A
    candidate timing worker's own cache starts as a copy of the evaluator's sealed
    snapshot of the candidate's correctness worker's (`runner.seeded_cache`).
    """
    cache = scratch / "cache"
    flydsl = shared_cache or cache
    selection = {name: devices[name] for name in DEVICE_VARIABLES if devices and name in devices}
    libraries = {name: runtime[name] for name in RUNTIME_VARIABLES if runtime and name in runtime}
    return {
        **libraries,
        "PATH": path,
        "HOME": str(scratch / "home"),
        "LANG": "C.UTF-8",
        "PYTHONPATH": os.pathsep.join([str(tree), *paths.extra_pythonpath()]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        **(selection or {"HIP_VISIBLE_DEVICES": str(card)}),
        "XDG_CACHE_HOME": str(cache),
        # aiter merges its tuned tables into $TMPDIR/aiter_configs: each worker its own, so no side reads the tables
        # another merged (an external environment's aiter at another pin, a candidate's edited rows).
        "TMPDIR": str(scratch / "tmp"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
        "FLYDSL_RUNTIME_CACHE_DIR": str(flydsl / "flydsl"),
        # An aiter tree's JIT outputs stay in the side's own cache, so no side reuses another's; a bar side's timing
        # workers load its correctness worker's, as FlyDSL's launchers (each would otherwise rebuild aiter's core
        # module, some 20 s a worker). Each candidate worker builds its own: what one candidate process wrote, no
        # other loads.
        "AITER_JIT_DIR": str(flydsl / "aiter-jit"),
        "FLYDSL_AUTOTUNE_CACHE_DIR": str(flydsl / "autotune"),
        "FLYDSL_RUNTIME_ENABLE_CACHE": "1" if persistent_cache else "0",
        "FLYDSL_RUNTIME_RUN_ONLY": "0",
        "FLYDSL_COMPILE_OPT_LEVEL": "2",
        "PYTORCH_TUNABLEOP_ENABLED": "0",
    }


#: rocprofv3 at error level: no tool banner on any child process's stderr (see `worker_command`).
PROFILER_QUIET = ("--log-level", "error")


def worker_command(
    *,
    python: str,
    script: str,
    side: str,
    task: Path,
    dump: Path,
    trace_dir: Path,
    path: str,
    editable: Sequence[Path] = (),
    audit: str = "deny",
    rocprof: str = "rocprofv3",
    graph: bool = False,
) -> list[str]:
    """A worker's command line: the isolated interpreter (`flybench/sandbox.py`) under the profiler, its import path
    `path` an argument rather than a `PYTHONPATH`."""
    return [
        rocprof,
        # the tool is inherited by every child process: at its default level each one prints glog warnings on
        # stderr, which a child's own merged-output parse (TileLang's `which hipcc`, an arch probe) misreads
        *PROFILER_QUIET,
        "--kernel-trace",
        "--memory-copy-trace",
        # (`rocprof.normalise` reads the HIP runtime's memory API calls, kind host, from a trace that has them; the
        # worker's own runs no `--hip-runtime-trace`: rocprofv3 7.2.4 crashed serializing the API records' arguments at
        # exit, SIGSEGV in rocprofiler_iterate_buffer_tracing_record_args, truncating the trace, fhp2)
        "--output-format",
        "json",
        "--output-directory",
        str(trace_dir),
        "--output-file",
        side,
        "--",
        *sandbox.interpreter(python, script, path),
        "--side",
        side,
        "--task",
        str(task),
        "--dump",
        str(dump),
        "--editable",
        "\n".join(str(item) for item in editable),
        "--audit",
        audit,
        *(["--graph"] if graph else []),
    ]


@dataclass(frozen=True)
class Request:
    """One call a worker makes: which shape, which secret seed.

    `sample_seed` picks the checked elements of an output too large to dump
    whole; the worker learns it only after the call.
    """

    request_id: str
    shape: str
    seed: int
    sample_seed: int = 0
    full_limit: int = 1 << 26
    #: The call is captured in a HIP graph and replayed once (a decode shape, `Task.is_graph`); else it runs eagerly.
    graph: bool = False


@dataclass(frozen=True)
class Check:
    """`worst` is the largest error over its element-wise bound; above 1 fails."""

    request_id: str
    side: str
    ok: bool
    max_abs: float = 0.0
    tolerance: float = 0.0
    reason: str = ""
    worst: float = 0.0
    #: sha256 of the side's output bytes, for a request whose check asks for it (`_sensitivity`); "" otherwise.
    digest: str = ""
    #: Elements outside the bound and checked, where the comparison counts them (`oracle.compare`); None where a task
    #: check or a whole-output metric does not. `failed_checks` records them with their fraction.
    mismatched: int | None = None
    elements: int | None = None
    #: The oracle child's failure while checking this output, where there was one (request, seed, exit code and the
    #: child's log tail): kept in the receipt and in result.json's `failed_checks` so a crash is never silent.
    diagnostic: dict | None = None
    #: The input seed (`Request.seed`) the checked call drew its inputs from, and the sample seed: kept on the check
    #: so `failed_checks` and `baseline_failure` name the failing input and the call can be replayed (F331).
    seed: int | None = None
    sample_seed: int | None = None


class OracleCheckFailed(RuntimeError):
    """The oracle child failed one check, a fresh oracle failed the same check again, and the diagnostic is kept.

    A child that dies on a side's output (SIGABRT, a native abort, a failed reply) is not an evaluator failure in the
    abstract: the check could not be completed on that side, and `Evaluation._checked` records it as that side's failed
    check. A bar side then makes the task `baseline_broken`; the candidate side `incorrect` (task_score 1.0, D3).
    """

    def __init__(self, diagnostic: dict):
        super().__init__(diagnostic.get("reason") or "the oracle child failed")
        self.diagnostic = diagnostic


class Worker(Protocol):
    """`prepare` compiles between the two fences; `call` runs one marked call and dumps its outputs."""

    side: str

    def prepare(self, shapes: Sequence[str], build: bool = True) -> None: ...

    def call(self, request: Request) -> None: ...

    def concurrency(self, command: dict, timeout_s: float) -> dict: ...

    def stop(self) -> None: ...

    def trace(self) -> attribution.Trace: ...


class Oracle(Protocol):
    def check(self, requests: Sequence[Request], sides: Sequence[str]) -> list[Check]: ...


@dataclass
class Gates:
    """The stages that need trees, git or a test runner; installed by the job entry point.

    `stage` answers whether the patch applied, why, and each path it stripped
    with its reason (`deliverable.Verdict.stripped_list`). `baselines` is a
    digest of every file the baseline workers load, by path.
    """

    stage: Callable[[Task, bytes], tuple[bool, str, list[dict]]] | None = None
    visible_tests: Callable[[Task], dict | None] | None = None
    baselines: Callable[[], dict[str, str]] | None = None
    #: The concurrency gate's source scan (`flybench/concurrency.py::scan_sources`): cross-CTA spin waits the
    #: candidate introduced (its added/changed lines and added files) flag the side; a per-call synchronization-slot
    #: pool that wraps (`sync_ring`) or grows without bound (`sync_slab`) fails the side (`concurrency_sync_pool`);
    #: findings on the unchanged starting code are reported under `starter_findings` / `sync_pool_starter` and do not.
    source_scan: Callable[[Task], dict] | None = None
    #: The post-kill device health probe (`flybench/concurrency.py::device_health`), run after a concurrency hang.
    device_health: Callable[[], dict] | None = None

    def need(self, name: str):
        stage = getattr(self, name)
        if stage is None:
            raise NotWired(f"the {name} stage is not wired into this evaluator")
        return stage


@dataclass
class Lane:
    """One worker process and, in order, the windows it was asked to run as (purpose, shape, block, calls), so trace
    windows map back to purposes: one call each. `requests` holds each window's request id and whether a flush
    preceded it (always)."""

    side: str
    index: int
    worker: Worker
    calls: list[tuple[str, str, int, int]] = field(default_factory=list)
    requests: list[tuple[str, bool]] = field(default_factory=list)
    #: Absolute positions, among the lane's marked windows, of the windows that hold the evaluator's own work outside
    #: the calls (input generation, single-shape builds): their dispatches are neither a call's nor outside-work
    #: findings. The worker reports them at exit (`Worker.finish`).
    harness: list[int] = field(default_factory=list)
    #: Per call window, what the worker reported for the sampling loop (`event_us`): never scored.
    online: list = field(default_factory=list)
    #: Per timed call window (its position among the call windows): whether the loop kept its sample (`_loop`).
    kept: dict[int, bool] = field(default_factory=dict)
    #: A lane whose worker was replaced after a prepare failure (`_restart_lane`) or a timing accelerator failure
    #: (`_timing`): its trace directory is the fresh worker's now, so the timing pass judges the fresh lane only
    #: (`_timed_calls`).
    replaced: bool = False


class _Verdict(Exception):
    """Unwinds a measurement with the receipt it ends in."""

    def __init__(self, receipt: Receipt):
        super().__init__(receipt.reason)
        self.receipt = receipt


class _Dropped(Exception):
    """Unwinds the external side's blocks of one shape: its kernel failed a check there, so it is no baseline."""

    def __init__(self, shape: str, why: str, *, side: str = "external", call: str = "", what: str = "call",
                 seed: int | None = None, sample_seed: int | None = None, worst: float | None = None):
        super().__init__(why)
        self.shape, self.why, self.side, self.call, self.what = shape, why, side, call, what
        self.seed, self.sample_seed, self.worst = seed, sample_seed, worst


class Evaluation:
    def __init__(
        self,
        task: Task,
        *,
        gates: Gates,
        workers: Callable[[str, int], Worker],
        oracle: Callable[[], Oracle],
        secrets: Secrets,
        patch_sha256: str,
        rules: attribution.Rules,
        clock: Callable[[], float] = time.monotonic,
        bars: Bars | None = None,
        unavailable: Mapping[str, str] | None = None,
        locality: dict | None = None,
        provenance: Mapping[str, Any] | None = None,
        isolation: Mapping[str, Any] | None = None,
        replicas: bool = False,
        calibrate: bool = False,
        diagnostic: bool = False,
        sensitivity: bool = False,
        gpu_monitor: Callable[[], Any] | None = None,
        max_workers: int | None = None,
        worker_limit: Mapping[str, Any] | None = None,
        replay: Sequence[tuple[str, str, int]] = (),
        measure_residency: bool = False,
        residency_only: bool = False,
    ):
        self.task = task
        #: A dedicated residency measurement (`flybench residency TASK`): only the candidate (the starting code) runs
        #: the correctness pass and the gate — no bar side, no timing — so the level measurement is cheap.
        self.residency_only = residency_only
        #: Validation / residency runs (`flybench validate --scenario aa`, `flybench residency`): the concurrency gate
        #: measures each gate shape's residency level on the starter (strict first, relaxed when strict hangs) and
        #: records it in `checks.concurrency.residency` for `flybench freeze --write` (owner decision 95).
        self.measure_residency = measure_residency
        #: At most this many workers hold the GPU at once in the correctness pass (lane 0), the oracle aside: its
        #: sides run in groups of this size, the bars' first and the candidate's last (`_correctness_pass`); None
        #: runs every side at once. `worker_limit` says how it was set (`gpustate.worker_limit`), for the receipt.
        self.max_workers = max_workers
        self.worker_limit = dict(worker_limit) if worker_limit else None
        #: A read-only sampler of the GPU's clocks, power and temperatures (`flybench/gpustate.py`), run while the
        #: timing pairs run; its summary is `checks.gpu_state`. Clocks are never locked (RULES D9).
        self.gpu_monitor = gpu_monitor
        #: Validation only (`flybench validate --scenario aa`): every bar side also runs as a fresh-process replica in each
        #: timing pair, so the bar is timed against itself (the task's A/A reading). Replicas never set a bar.
        self.replicas = replicas
        #: Validation only (`--scenario calibrate`): the starting code is the candidate against the bars; a bar that
        #: fails a shape leaves it unjudged and the run goes on, and the receipt holds times, never a score.
        self.calibrate = calibrate
        #: A diagnostic run (the agent's `--time`): a timed shape whose bar cannot run here is reported with the
        #: candidate's time and no bar, and the run goes on. Its receipt is unscorable, never a score over fewer
        #: shapes; where every bar runs, it is the usual diagnostic comparison.
        self.diagnostic = diagnostic
        #: Per-task validation (`--scenario aa` / `correct`): two input seeds per checked shape must give different
        #: outputs (D17).
        self.sensitivity = sensitivity
        #: Whether the candidate's windows were judged by attribution (trace, code objects, outside-work checks): a
        #: receipt whose attribution was not checked is unofficial, whatever the isolation.
        self.attributed = False
        #: Recorded calls to re-run on their input seeds (F331: `(side, request id, seed)`, as a receipt's
        #: `checks.failed_checks.calls[]` names them): a replay is a diagnostic, never a score (`run`).
        self.replay_requests = tuple((str(side), str(request_id), int(seed)) for side, request_id, seed in replay)

        #: The task's bars (`flybench/bars.py`): launch bars (the task's FlyDSL code at production's, upstream's or the
        #: starting code's launch) run as the `production` side on the shapes whose bar is one, production's own
        #: kernels as external sides on the shapes whose bar is one. A shape whose environment is `unavailable` starts
        #: out dropped.
        self.bars = bars if bars and bars.entries else None
        self.production_shapes = frozenset(self.bars.launches) if self.bars else frozenset()
        entries = self.bars.entries if self.bars else {}
        self.unjudged: dict[str, str] = {shape: str(entry["unjudged"]) for shape, entry in entries.items()
                                         if entry.get("unjudged")}
        self.dropped: dict[str, str] = {shape: why for shape, why in (unavailable or {}).items()
                                        if self.bars and shape in self.bars.externals}
        #: Shapes whose production kernel's environment is missing or unproven here: unjudged, and said so.
        self.degraded: dict[str, str] = dict(self.dropped)
        #: Validation runs only (`calibrate`): timed shapes the starting code failed, left out of everything after.
        self.starter_failed: dict[str, str] = {}
        self.external_groups: dict[str, frozenset[str]] = {
            side: shapes - set(self.dropped)
            for side, (_, shapes) in (external_sides(self.bars.externals) if self.bars else {}).items()}
        self.gates = gates
        self.workers = workers
        self.oracle = oracle
        self.secrets = secrets
        self.isolation = dict(isolation) if isolation is not None else sandbox.describe(False, "not wired")
        self.provenance = dict(provenance or {})
        #: Per side and shape, the seconds its build (compile) took in the correctness worker.
        self.compile_s: dict[str, dict[str, float]] = {}
        #: Per side and shape, the host-side time (us) of each timed eager call in the timing pairs, as its worker
        #: measured it around the call's launch (an advisory, `host_us`).
        self.host_us: dict[str, dict[str, list[float]]] = {}
        self.patch_sha256 = patch_sha256
        self.rules = rules
        self.clock = clock
        #: When the measurement started and when its correctness pass and timing ended (`receipt`'s wall clock).
        self.marks: dict[str, float] = {}
        self.locality = locality
        self.lanes: list[Lane] = []
        #: Every check of every call the evaluation ran (trials, warmup and timed calls): `checks.worst`, the margin,
        #: is read over all of them.
        self.all_checks: list[Check] = []
        #: Per side and timed shape, the largest CTA grid its correctness trace reported for a call of that shape
        #: (`rocprof` `grid_size`): the concurrency gate's critical-shape choice and `grid == 1` stress exemption.
        self.grids: dict[str, dict[str, int]] = {}
        #: Per side, the compiled code objects its correctness worker's FlyDSL compile hook saved (`code_objects` in
        #: its prepare reply): the concurrency gate's ISA scan.
        self.code_objects: dict[str, dict] = {}
        #: Per side and shape, the candidate kernel's resident CTAs per CU from the prepare reply (`occupancy`):
        #: the concurrency gate sizes its residency background from it.
        self.occupancy: dict[str, dict[str, int | None]] = {}
        #: Per side and shape, the kernels' resources (block threads, VGPRs, LDS bytes) from the code objects'
        #: AMDGPU metadata: how many candidate CTAs fit beside one background CTA.
        self.resources: dict[str, dict[str, list[dict]]] = {}
        #: Per bar side, the code objects FlyDSL's compile path made in its correctness worker (and, under
        #: `timing.compile_cache`, in any of its timing workers, which share that worker's cache). The candidate's
        #: workers share no cache: each is held to its own record.
        self.compiled: dict[str, frozenset[str]] = {}
        #: Per candidate-code side, its correctness worker's FlyDSL compile record: the code objects its timing
        #: workers may load from their copy of the sealed snapshot of that worker's cache (`runner.seeded_cache`).
        self.seeded: dict[str, frozenset[str]] = {}
        self.order: list[str] = []
        #: Requests whose bar call was re-measured once in a fresh worker because its trace window held no FlyDSL
        #: dispatch (`_remeasure`): the defective bar trace around them is no base for the outside-work comparison.
        self.remeasured: set[str] = set()
        self.baselines: dict[str, str] = {}
        #: Bytes of one call's inputs and outputs per shape, as a bar side's worker drew them.
        self.sizes: dict[str, int] = {}
        #: Per timed shape and side: each process's mean kept span (us), by pair (kept in `observed.json`).
        self.block_times: dict[str, dict] = {}
        #: Per timed shape, side and pair: the sampling loop's record (`_loop`: calls, kept, discarded, why it stopped).
        self.loops: dict[str, dict[str, dict[int, dict]]] = {}
        #: Per group of sides that ran alone in a timing pair, the seconds its processes held the GPU (`checks.cost`).
        self.group_s: dict[str, float] = {}
        #: Calls (side, request id) whose check passed: a bar that already passed the input a candidate failed is not
        #: run on it again (`_baselines_first`).
        self.passed: set[tuple[str, str]] = set()
        #: Per side, its timed calls checked whole (`checks.recheck`, D11).
        self.recheck: dict[str, dict[str, int]] = {}
        #: Per timed shape and side, every timed call's span, busy time (the union of its dispatches' intervals) and
        #: dispatch count, in ns per call (kept in `observed.json`, never scored).
        self.call_profile: dict[str, dict[str, dict[str, list]]] = {}

    @property
    def sides(self) -> tuple[str, ...]:
        own = (("production",) if self.production_shapes else ()) + tuple(
            side for side, shapes in self.external_groups.items() if shapes)
        return ("candidate",) + own + (tuple(side + "_replica" for side in own) if self.replicas else ())

    def serves(self, side: str, shape: str) -> bool:
        """Whether `side` runs `shape`: the candidate runs every shape; the production side the shapes whose bar entry
        states a launch; an external side the shapes that name its kernel and have not dropped it."""
        side = role(side)
        if shape in self.starter_failed:
            return False
        if side == "production":
            return shape in self.production_shapes and shape not in self.dropped
        if is_external(side):
            return shape in self.external_groups.get(side, ()) and shape not in self.dropped
        return True

    def drop(self, shape: str, why: str, checks: dict, *, side: str = "external", call: str = "",
             what: str = "call", seed: int | None = None, sample_seed: int | None = None,
             worst: float | None = None) -> None:
        """Production's own kernel (an external side) failed a check on the timed shape `shape`, or cannot run it: the
        bar is broken there. A calibration run leaves the shape unjudged and goes on; any other ends unscorable with
        `checks.baseline_failure` (the runner makes it `baseline_broken`), never scored over fewer shapes.
        `seed`/`sample_seed` are the failed call's input seeds where a call failed (F331)."""
        where = f"{what} {call}".strip()
        if self.calibrate:
            self.dropped.setdefault(shape, f"{where}: {why}")
            return
        checks["baseline_failure"] = baseline_failure(side, shape, call, what, why, public=True,
                                                      seed=seed, sample_seed=sample_seed)
        raise _Verdict(self.receipt(
            "unscorable", f"the {side} baseline fails {where} on the timed shape {shape}"
                          f"{failure_note(seed, worst)}: {why}", checks=checks))

    def _bars_ready(self, checks: dict) -> dict[str, str]:
        """Before any worker starts: every public timed shape has a frozen bar that can run here. A missing bar, or
        one whose environment is missing or unproven, makes the evaluation unscorable: the score is over all K timed
        shapes or none.

        A diagnostic run (the agent's `--time`) records each such shape in `checks.diagnostic.no_bar` and goes on, so
        the candidate is still timed; `_score` returns it unscorable with the per-shape candidate times."""
        no_bar: dict[str, str] = {}
        for shape in self.task.timed_shapes:
            entry = (self.bars.entries.get(shape) if self.bars else None) or {}
            if self._frozen_side(shape) is None:
                why = entry.get("unjudged") or "the bars file names no bar here"
                reason = f"the public timed shape {shape} has no bar: {why}"
            elif shape in self.degraded:
                reason = f"the bar of the public timed shape {shape} cannot run here: {self.degraded[shape]}"
            else:
                continue
            if not self.diagnostic:
                raise _Verdict(self.receipt("unscorable", reason, checks=checks))
            no_bar[shape] = reason
        if no_bar:
            checks["diagnostic"] = {"no_bar": no_bar}
        return no_bar

    @staticmethod
    def side_name(side: str) -> str:
        """A bar side in a reason: production's own kernel, or the task's FlyDSL code at a launch bar's launch
        (production's, upstream's or the starting code's: the bars entry says whose)."""
        if is_external(side):
            return "production kernel" + ("" if side == "external" else f" ({side})")
        return {"production": "launch bar", "production_replica": "launch bar (replica)"}.get(side, side)


    def isolated(self) -> bool:
        """Whether the candidate's processes run under a uid of their own (`flybench/sandbox.py`)."""
        return (self.isolation or {}).get("uid") is not None

    def official(self, verdict: str | None = None) -> bool:
        """Whether this evaluation can be official: the candidate's processes ran under a uid of their own (in one
        process with the evaluator's uid, the candidate's code can reach what the harness relies on), it is no
        calibration run and no replay, and a `scored` verdict had its windows judged by attribution (an unscorable or
        failing verdict is an official finding, not a score)."""
        if self.calibrate or self.replay_requests or not self.isolated():
            return False
        return verdict != "scored" or self.attributed

    def unofficial_why(self, verdict: str | None = None) -> str | None:
        """What keeps this evaluation from being official (`official`), or None."""
        if self.calibrate:
            return "a calibration run: times for the bars' re-pick, not a score"
        if self.replay_requests:
            return "a replay of recorded calls: a diagnostic, not a score"
        if not self.isolated():
            note = (self.isolation or {}).get("note")
            return UNISOLATED + (f" ({note})" if note else "")
        if verdict == "scored" and not self.attributed:
            return "attribution was not checked: the candidate's windows were not judged"
        return None

    def receipt(self, verdict: str, reason: str, **fields) -> Receipt:
        checks = fields.get("checks")
        if isinstance(checks, dict) and "start" in self.marks:
            # the evaluation's cost: the builds, the correctness pass, the concurrency gate (its own wall time is
            # `checks.concurrency.wall_s`), the timing pairs (per group of sides that ran alone: `checks.cost`), the
            # whole
            now, marks = self.clock(), self.marks
            correctness = marks.get("correctness")
            gate = checks.get("concurrency", {}).get("wall_s") if isinstance(checks, dict) else None
            gate_s = float(gate) if isinstance(gate, (int, float)) else 0.0
            checks["wall_s"] = {
                "compile": round(sum(sum(found.values()) for found in self.compile_s.values()), 1),
                **({"correctness": round(correctness - marks["start"], 1)} if correctness else {}),
                **({"timing": round(marks["timing"] - correctness - gate_s, 1)}
                   if correctness and "timing" in marks else {}),
                **({"timing_by_side": {side: round(value, 1) for side, value in self.group_s.items()}}
                   if self.group_s else {}),
                "total": round(now - marks["start"], 1)}
        if isinstance(checks, dict) and self.all_checks:
            # every failed check of every side, listed (a non-finite output's worst is inf: `oracle.compare`), never
            # dropped from a maximum or a mean by a summary that reads `worst` alone
            failed = [item for item in self.all_checks if not item.ok]
            checks["failed_checks"] = {"count": len(failed), "calls": [
                {"side": item.side, "shape": shape_of(item.request_id), "request": item.request_id,
                 "worst": item.worst,
                 **({"seed": item.seed} if item.seed is not None else {}),
                 **({"sample_seed": item.sample_seed} if item.sample_seed is not None else {}),
                 **({"mismatched": item.mismatched, "elements": item.elements,
                     "fraction": item.mismatched / item.elements}
                    if item.mismatched is not None and item.elements else {}),
                 **({"diagnostic": item.diagnostic} if item.diagnostic else {}),
                 "reason": item.reason[:300]} for item in failed[:FAILED_LISTED]]}
        fields.setdefault("official", self.official(verdict))
        if not fields["official"]:
            fields.setdefault("note", self.unofficial_why(verdict))
        return Receipt(
            task=self.task.task_id,
            verdict=verdict,
            reason=reason,
            patch_sha256=self.patch_sha256,
            seeds_sha256=self.secrets.digest(),
            provenance=self.provenance or None,
            **fields,
        )

    def run(self, patch: bytes, *, time_empty: bool = False) -> Receipt:
        """The evaluation of `patch`. An empty patch is `unchanged` (production keeps its kernels) unless
        `time_empty`, which evaluates the starting code itself against the bars (the agent's `--time` before any edit,
        and a validation run's check of the starting code). A replay (`replay_requests`) re-runs those recorded calls
        on their input seeds and stops there: no trials, no timing, no score."""
        checks: dict = {"stripped": []}
        if patch.strip():
            ok, reason, stripped = self.gates.need("stage")(self.task, patch)
            checks["stripped"] = stripped
            if not ok:
                return self.receipt("refused_patch", reason, checks=checks)
        if self.replay_requests:
            # The patch is staged first: the replay runs the very tree the recorded call ran (F331).
            return self.replay(checks)
        if not patch.strip() and not time_empty:
            return self.receipt("unchanged", "the patch is empty: production keeps its kernels")
        self.baselines = self.gates.need("baselines")()
        tests = self.gates.need("visible_tests")(self.task)
        # D1/F13: the visible tests are the agent's self-test. Their result is reported in the receipt, never a gate:
        # a task with a broken visible test is still scored on its deployment shapes.
        checks["visible_tests"] = tests if tests is not None else {"run": False}
        return self.measure(checks)

    def replay(self, checks: dict) -> Receipt:
        """Re-run recorded calls on their input seeds: a diagnostic, never a score (F331).

        Each `replay_requests` entry is `(side, request_id, seed)`, as a receipt's `checks.failed_checks.calls[]`
        records them (`side`, `request`, `seed`); `request_id` is `purpose:shape:block:index`. Every named call is
        drawn again on that seed, its side's worker started fresh, and checked whole against the oracle exactly as
        the original call was (`_checked`). `checks.replay` lists the calls and their checks, and
        `checks.failed_checks` keeps every failure with the same fields a scored run records. A candidate failure is
        `incorrect` (D3's verdict for a failed check; the diagnostic keeps `task_score` 1.0) and a bar side's is
        `unscorable`; a replay where every call passes is `scored` as a diagnostic only: `official` is False and the
        note says so. No trials, no timing, no attribution and no score is made."""
        calls: list[tuple[str, Request, str, int]] = []
        for side, request_id, seed in self.replay_requests:
            parts = request_id.split(":")
            if len(parts) != 4 or not parts[3].isdigit():
                return self.receipt("unscorable", f"replay: {request_id!r} is not a request id "
                                                  f"(purpose:shape:block:index)", checks=checks)
            purpose, shape, block, _index = parts
            if shape not in self.task.timed_shapes:
                return self.receipt("unscorable", f"replay: {shape!r} is not a timed shape of {self.task.task_id}",
                                    checks=checks)
            if side not in self.sides:
                return self.receipt("unscorable", f"replay: no side {side!r} here (sides: {', '.join(self.sides)})",
                                    checks=checks)
            request = Request(request_id, shape, int(seed), 0, WHOLE_ELEMENTS, graph=self.task.is_graph(shape))
            calls.append((side, request, purpose, int(block)))
        self.marks["start"] = self.clock()
        oracle = self.oracle()
        try:
            shapes = list(dict.fromkeys(request.shape for _, request, _, _ in calls))
            lanes = self._lanes(0, shapes, checks, sides=list(dict.fromkeys(side for side, _, _, _ in calls)))
            for side, request, purpose, block in calls:
                self._checked(lanes, oracle, side, request, purpose, block)
        except _Verdict as verdict:
            return verdict.receipt
        except WorkerFailed as exc:
            failed, verdict, reason = worker_failure(exc)
            return self._failed(failed, verdict, reason, checks)
        finally:
            self._stop(self.lanes)
        failed = [item for item in self.all_checks if not item.ok]
        checks["replay"] = [{"side": item.side, "request": item.request_id, "seed": item.seed,
                             "ok": item.ok, "worst": item.worst,
                             **({"reason": item.reason[:300]} if item.reason else {})} for item in self.all_checks]
        if not failed:
            return self.receipt("scored", f"replay: {len(calls)} of {len(calls)} recorded call(s) correct on their "
                                          f"input seeds", checks=checks, per_shape=[])
        verdict = "incorrect" if any(candidate_code(item.side) for item in failed) else "unscorable"
        reason = "replay: " + "; ".join(f"{item.side} {item.request_id}{seed_note(item.seed)} failed: "
                                        f"{item.reason[:200]}" for item in failed[:5])
        return self.receipt(verdict, reason, checks=checks, per_shape=[])

    def requests(self, purpose: str, shape: str, count: int, *, block: int | str = 0) -> list[Request]:
        """`count` calls on fresh secret seeds."""
        return [
            Request(
                f"{purpose}:{shape}:{block}:{index}",
                shape,
                self.secrets.seed(purpose, shape, block, index),
                self.secrets.seed("sample", purpose, shape, block, index),
                full_limit(self.task, purpose),
                graph=self.task.is_graph(shape),
            )
            for index in range(count)
        ]


    def measure(self, checks: dict) -> Receipt:
        """Every worker process this starts has ended when it returns or raises.

        Correctness runs in one process per side. Timing then starts fresh processes for every pair: on MI355X an
        identical kernel times differently from one process to another, so the bar and the candidate alternate over
        `timing.pairs` pairs of processes.
        """
        try:
            return self._measure(checks)
        except _Verdict as verdict:
            return verdict.receipt
        except WorkerFailed as exc:
            failed, verdict, reason = worker_failure(exc)
            return self._failed(failed, verdict, reason, checks)
        finally:
            self._stop(self.lanes)

    def _measure(self, checks: dict) -> Receipt:
        self.marks["start"] = self.clock()
        if self.locality is not None:
            checks["locality"] = self.locality
        checks["isolation"] = self.isolation
        checks["graph"] = sorted(shape for shape in self.task.timed_shapes if self.task.is_graph(shape))
        self._bars_ready(checks)
        timed = list(self.task.timed_shapes)
        # D14/D15: correctness runs on the timed (deployment) shapes only; there are no drawn correctness shapes.
        shapes = list(dict.fromkeys(timed))
        trials = [request for shape in shapes for request in self.requests("trial", shape, 3)]
        self._attribute(self._correctness_pass(shapes, trials, checks), checks)
        self.marks["correctness"] = self.clock()
        self._concurrency_pass(checks)
        self._compile_advisory(checks)
        if int(self.task.settings["timing"]["pairs"]) == 0:
            return self._correct_only(timed, checks)
        monitor = self.gpu_monitor() if self.gpu_monitor else None
        if monitor is not None:
            monitor.start()
        try:
            self._timing(timed, checks)
        finally:
            self.marks["timing"] = self.clock()
            if monitor is not None:
                checks["gpu_state"] = monitor.stop()
        # the margin over every checked call, not the trials alone: a warmup or timed call on another seed can
        # reach further toward a bound than any trial did
        checks["worst"] = worst_by_shape(self.all_checks)
        return self._score(timed, checks)

    def _compile_advisory(self, checks: dict) -> None:
        """`checks.compile_s`: the seconds the candidate's builds of the timed shapes took (an advisory)."""
        timed = set(self.task.timed_shapes)
        checks["compile_s"] = {side: round(sum(value for shape, value in found.items() if shape in timed), 2)
                               for side, found in self.compile_s.items() if side == "candidate"}

    def _correct_only(self, timed: Sequence[str], checks: dict) -> Receipt:
        """A run with no timing pairs (`flybench validate --scenario correct`): the correctness pass alone, per timed
        shape each side's worst error over its bound, and the bars it dropped."""
        worst = worst_by_shape(self.all_checks)
        checks["worst"] = worst
        rows = [{"shape": shape, "kind": "timed", "phase": self.task.phase(shape),
                 "worst": {side: found[shape] for side, found in worst.items() if shape in found},
                 **({"dropped": self.dropped[shape]} if shape in self.dropped else {})} for shape in timed]
        return self.receipt("scored", f"correctness pass only: {sum('dropped' not in row for row in rows)} of "
                                      f"{len(rows)} shapes with every side correct", checks=checks, per_shape=rows,
                            bars=self._bars_record())

    def _lanes(self, index: int, shapes: Sequence[str], checks: dict,
               sides: Sequence[str] | None = None, build: bool = True,
               flip: bool | None = None) -> dict[str, Lane]:
        """Start one worker per side (`sides`, by default every side), then build every shape outside any call.

        Baselines start first, except that every other timing pair (`flip`) reverses the order of both steps: which
        side creates its GPU queues first is not neutral for a microsecond kernel, so it alternates like the processes
        do. A worker draws each call's inputs fresh, after its fence.
        """
        chosen = list(self.sides) if sides is None else [side for side in self.sides if side in sides]
        # replicas run in the timing pairs only: the correctness pass has judged their bar side's code already
        chosen = [side for side in chosen if any(self.serves(side, shape) for shape in shapes)
                  and not (index == 0 and is_replica(side))]
        baselines = [side for side in chosen if not candidate_code(side)]
        starts, builds = baselines + [side for side in chosen if candidate_code(side)], list(chosen)
        if (index and index % 2 == 0) if flip is None else flip:
            starts, builds = starts[::-1], builds[::-1]
        lanes: dict[str, Lane] = {}
        for side in starts:
            try:
                worker = self.workers(side, index)
            except Exception as exc:
                raise _Verdict(self.receipt("unscorable", f"the {side} worker did not start: {exc}", checks=checks))
            lanes[side] = Lane(side, index, worker)
            self.lanes.append(lanes[side])
        budget = self.task.settings["limits"]["compile_s"]
        for side in builds:
            started = self.clock()
            attempts: list[dict] = []
            while True:
                served = [shape for shape in shapes if self.serves(side, shape)]
                try:
                    built = lanes[side].worker.prepare(served, **({} if build else {"build": False}))
                    break
                except Exception as exc:  # noqa: BLE001 - every failure is a verdict below
                    shape = self._unbuildable(side, exc)
                    if shape is None:
                        if self._retryable_prepare(side, exc):
                            # A child that stops answering or dies in prepare, or a bar side's worker-reported
                            # accelerator/HIP runtime failure (F317), is a tool/device failure, not the side's build
                            # failing: retry once on a fresh worker (as SharedOracle does for a crashed check), and
                            # keep both attempts' prepare command and the child's log tail.
                            attempts.append(self._prepare_attempt(side, exc, len(attempts) + 1, served))
                            if len(attempts) == 1:
                                self._restart_lane(lanes, side, index, checks)
                                started = self.clock()
                                continue
                            if not candidate_code(side):
                                # The bar itself did not prepare: a bar-side/tool failure, never the candidate's, and
                                # a distinct reason the loop can retry on another card (`bar_unavailable`).
                                checks["bar_unavailable"] = {"side": side, "shapes": list(served),
                                                             "reason": str(exc), "attempts": attempts}
                                reason = (f"bar_unavailable: the {self.side_name(side)} could not prepare: "
                                          f"{attempts[0]['reason']}; a fresh worker failed again: {exc}")
                                raise _Verdict(self.receipt("unscorable", reason, checks=checks))
                            checks["prepare_failure"] = {"side": side, "shapes": list(served),
                                                         "reason": str(exc), "attempts": attempts}
                            raise _Verdict(self._failed(
                                side, "compile_failed", f"{self.who(side)} failed to compile: {exc}", checks))
                        verdict = "capability_violation" if isinstance(exc, WorkerFailed) and \
                            exc.kind == "capability" else "compile_failed"
                        raise _Verdict(self._failed(side, verdict, f"{self.who(side)} failed to compile: {exc}",
                                                    checks))
                    # a validation run: the bar cannot build this shape (its launch does not fit it), so the shape is
                    # dropped there and the side rebuilt without it
                    self.drop(shape, str(exc)[:300], checks, side=side, what="build")
                    lanes[side].worker.stop()
                    lanes[side].replaced = True
                    lanes[side] = Lane(side, index, self.workers(side, index))
                    self.lanes.append(lanes[side])
                    attempts.clear()
            if attempts:
                # The fresh worker prepared what the first one did not: keep the retry in the receipt and result.json
                # (`prepare_retry`), so a bar side's crash rate stays visible (F317).
                checks.setdefault("prepare_retry", []).append({
                    "side": side, "lane": index, "shapes": list(served),
                    "attempts": [dict(item) for item in attempts], "ok": True})
            # the calls' input and output bytes, from the evaluator's own draw in a bar side's worker
            if not candidate_code(side) and isinstance(built, dict):
                self.sizes.update({shape: int(size) for shape, size in (built.get("bytes") or {}).items()
                                   if shape not in self.sizes})
            if index == 0 and isinstance(built, dict) and built.get("compile_s"):
                self.compile_s[side] = {shape: float(value) for shape, value in built["compile_s"].items()}
            if index == 0 and isinstance(built, dict) and isinstance(built.get("code_objects"), dict):
                self.code_objects[side] = dict(built["code_objects"])
            # Merge, never overwrite: the concurrency lane prepares only the gate shapes, so its reply must not
            # drop the timed shapes' occupancy/resources from the correctness lane (and vice versa).
            if (index == 0 or index == CONCURRENCY_LANE) and isinstance(built, dict) and isinstance(built.get("occupancy"), dict):
                merged = dict(self.occupancy.get(side) or {})
                for shape, count in built["occupancy"].items():
                    if count is not None or shape not in merged:
                        merged[shape] = int(count) if count else None
                self.occupancy[side] = merged
            if (index == 0 or index == CONCURRENCY_LANE) and isinstance(built, dict) and isinstance(built.get("resources"), dict):
                merged = dict(self.resources.get(side) or {})
                for shape, value in built["resources"].items():
                    if isinstance(value, list) and (value or shape not in merged):
                        merged[shape] = list(value)
                self.resources[side] = merged
            if self.clock() - started > budget:
                raise _Verdict(self._failed(side, "compile_timeout", f"{self.who(side)} compiled for more than "
                                                                     f"{budget}s", checks))
        return {side: lanes[side] for side in chosen if side in lanes}

    def _restart_lane(self, lanes: dict[str, Lane], side: str, index: int, checks: dict) -> Lane:
        """Replace a side's worker with a fresh process after a prepare failure that is a tool/device failure (stop
        the old handle quietly: it may already be dead), or make the run unscorable if no fresh worker starts. The
        old lane is marked `replaced`: its trace directory holds the fresh worker's trace now, and only that one is
        judged (`_timed_calls`)."""
        old = lanes[side]
        self._stop([old], unwinding=False)
        try:
            worker = self.workers(side, index)
        except Exception as exc:
            raise _Verdict(self.receipt("unscorable", f"the {side} worker did not restart: {exc}", checks=checks))
        old.replaced = True
        lanes[side] = Lane(side, index, worker)
        self.lanes.append(lanes[side])
        return lanes[side]

    @staticmethod
    def _prepare_attempt(side: str, exc: Exception, attempt: int, shapes: Sequence[str]) -> dict:
        """One prepare attempt's failure: its kind, the prepare command (the shapes it was building), and the child's
        own exit, traceback and log tail where its handle kept them."""
        diagnostic = dict(getattr(exc, "diagnostic", None) or {})
        diagnostic.setdefault("reason", str(exc))
        diagnostic.setdefault("exit", None)
        diagnostic.setdefault("command", {"op": "prepare", "shapes": [{"id": shape} for shape in shapes]})
        diagnostic.setdefault("traceback", "")
        diagnostic.setdefault("log_tail", "")
        return {"attempt": attempt, "side": side, "kind": getattr(exc, "kind", "error"),
                "shapes": list(shapes), **diagnostic}

    def _retryable_prepare(self, side: str, exc: Exception) -> bool:
        """Whether a prepare failure is a tool/device failure to retry once on a fresh worker, not the side's build
        failing: a prepare child that stops answering or dies (`WorkerFailed` kinds `timeout`/`crash`, F156), or a bar
        side's worker-reported accelerator/HIP runtime failure (F317: the frozen bar's build does not change between
        two fresh processes, so a HIP launch failure is transient). A candidate's own error is its build failure and
        is never retried (D3)."""
        if not isinstance(exc, WorkerFailed):
            return False
        if exc.kind in ("timeout", "crash"):
            return True
        return exc.kind == "error" and not candidate_code(side) and accelerator_failure(exc)

    def _unbuildable(self, side: str, exc: Exception) -> str | None:
        """In a validation run (`calibrate`), the timed shape a bar side's build failure names, or None."""
        if not self.calibrate or candidate_code(side):
            return None
        found = re.search(r"\bshape ([A-Za-z0-9_.-]+): ", str(exc))
        shape = found.group(1) if found else None
        return shape if shape in self.task.timed_shapes and self.serves(side, shape) else None

    def _failed(self, side: str, verdict: str, reason: str, checks: dict) -> Receipt:
        if not candidate_code(side):
            return self.receipt("unscorable", reason, checks=checks)
        return self.receipt(verdict, reason, checks=checks)

    @staticmethod
    def who(side: str) -> str:
        """A side in a reason."""
        return side

    @staticmethod
    def _end(lane: Lane) -> None:
        """Stop one lane's worker: a failure its exit reports (a refusal its code caught, a change to its harness) is
        that side's. An evaluation-deadline expiry while stopping (`--deadline-s` firing in the exit wait) propagates
        as a run-level deadline (`unscorable`), unless another exception is already unwinding: that one keeps its
        receipt."""
        unwinding = sys.exc_info()[0] is not None
        try:
            lane.worker.stop()
        except EvaluationDeadline:
            if unwinding:
                return
            raise
        except WorkerFailed as exc:
            exc.side = lane.side
            raise
        lane.harness = [int(value) for value in getattr(lane.worker, "harness_windows", ()) or ()]

    @staticmethod
    def _stop(lanes: Sequence[Lane], *, unwinding: bool | None = None) -> None:
        """Stop every lane's worker; an evaluation-deadline expiry during the stop still ends the run as a run-level
        deadline (`unscorable`), unless another exception is already unwinding (that one keeps its receipt).

        `unwinding` defaults to whether an exception is in flight; a caller that stops lanes inside a retry's
        `except` block (the caught failure is being retried, not unwound) passes `unwinding=False`."""
        if unwinding is None:
            unwinding = sys.exc_info()[0] is not None
        pending: EvaluationDeadline | None = None
        for lane in lanes:
            try:
                lane.worker.stop()
            except EvaluationDeadline as exc:
                pending = pending or exc
            except Exception:
                pass
        if pending is not None and not unwinding:
            raise pending


    def _checked(self, lanes: dict[str, Lane], oracle, side: str, request: Request, purpose: str, block: int) -> Check:
        """One call, then its check; the next seed is revealed only after this returns. Every timed call is checked
        whole (GPU MODE's recheck mode): the worker dumps it and the oracle compares it against the reference."""
        lane = lanes[side]
        self.order.append(f"{side}:{purpose}:{request.shape}:{block}")
        try:
            reply = lane.worker.call(request)
            if purpose == "timed" and lane.index:
                self._host(side, request.shape, reply)
        except WorkerFailed as exc:
            diagnostic = {
                **(getattr(exc, "diagnostic", None) or {}),
                "request": request.request_id,
                "shape": request.shape,
                "call": request.request_id.rsplit(":", 1)[-1],
                "seed": request.seed,
                "sample_seed": request.sample_seed,
                "side": side,
            }
            failed = WorkerFailed(exc.kind, f"{request.request_id}: {exc}", diagnostic=diagnostic)
            failed.side = side
            if exc.kind == "timeout":
                # A run/dump no-reply or a child timeout is not a wrong output: keep it in `failed_checks` with the
                # shape, call index and the child's log tail, and let `measure` record the run unscorable (D7).
                self.all_checks.append(Check(
                    request.request_id, side, False, 0.0, 0.0,
                    f"the worker did not answer within its call timeout: {exc}", 1e300, diagnostic=diagnostic,
                    seed=int(request.seed), sample_seed=int(request.sample_seed)))
            raise failed from exc
        lane.calls.append((purpose, request.shape, block, 1))
        lane.requests.append((request.request_id, True))
        lane.online.append({key: reply.get(key) for key in ("event_us",)} if isinstance(reply, dict) else {})
        if purpose == "timed":
            record = self.recheck.setdefault(side, {"checked": 0})
            record["checked"] += 1
        self.order.append(f"oracle:{side}:{request.request_id}")
        try:
            (result,) = oracle.check([request], [side])
        except OracleCheckFailed as exc:
            # The child aborted on this side's output and aborted again on a fresh oracle. A check that cannot run is
            # a failed check of that side (D3): `_wrong` makes the candidate `incorrect` and a bar `baseline_broken`,
            # never a silent `unscorable`. The diagnostic keeps the request, seed, exit code and the child's log tail.
            diagnostic = {**exc.diagnostic, "request": request.request_id, "seed": request.seed,
                          "sample_seed": request.sample_seed, "side": side}
            result = Check(request.request_id, side, False, 0.0, 0.0,
                           f"the oracle child failed while checking this output: {exc}", 1e300,
                           diagnostic=diagnostic)
        # F331: the check carries the input seed its call drew, so a failed check names the failing input and the
        # call can be replayed deterministically (`flybench evaluate --replay`).
        result = dataclasses.replace(result, seed=int(request.seed), sample_seed=int(request.sample_seed))
        self.all_checks.append(result)
        return result

    def _host(self, side: str, shape: str, reply: Any) -> None:
        """Keep a timed call's host-side time where its worker measured one: eager calls only, an advisory."""
        if isinstance(reply, dict) and reply.get("host_us") is not None:
            self.host_us.setdefault(side, {}).setdefault(shape, []).append(float(reply["host_us"]))

    def _host_advisory(self, shapes: Sequence[str], checks: dict) -> None:
        """`checks.host_us`: per timed shape, the median host-side time of the candidate's timed calls and of its
        bar's (us), under eager timing. Never a gate: GPU spans set the score, this shows Python and launch overhead
        a span cannot."""
        out = {}
        for shape in shapes:
            mine = (self.host_us.get("candidate") or {}).get(shape)
            if not mine:
                continue
            theirs = (self.host_us.get(self._frozen_side(shape) or "") or {}).get(shape)
            out[shape] = {"candidate": round(statistics.median(mine), 2),
                          **({"bar": round(statistics.median(theirs), 2)} if theirs else {})}
        if out:
            checks["host_us"] = out


    def _wrong(self, side: str, request: Request, result: Check, what: str, checks: dict) -> _Verdict:
        """A side's wrong outputs. The candidate's is `incorrect`; a baseline's is `unscorable` and leaves
        `checks.baseline_failure` behind; on a timed shape the runner makes it `baseline_broken`, never the
        candidate's failure."""
        note = failure_note(result.seed, result.worst)
        if candidate_code(side):
            return _Verdict(self.receipt("incorrect", f"{what} {result.request_id} returned wrong outputs{note}: "
                                                      f"{result.reason}", checks=checks))
        checks["baseline_failure"] = baseline_failure(side, request.shape, result.request_id, what, result.reason,
                                                      public=request.shape in self.task.timed_shapes,
                                                      seed=result.seed, sample_seed=result.sample_seed)
        return _Verdict(self.receipt("unscorable", f"the {side} baseline fails {what} {result.request_id}{note}: "
                                                   f"{result.reason}", checks=checks))

    def _baselines_first(self, lanes: dict[str, Lane], oracle, request: Request, purpose: str, block: int,
                         checks: dict) -> None:
        """The baselines on a timed input the candidate failed before them: if one fails it too, it is unscorable. A
        baseline whose worker is not running (its half of the pair runs alone) is started for the check."""
        for side in [side for side in self.sides if not candidate_code(side) and not is_replica(side)]:
            if (side, request.request_id) in self.passed or not self.serves(side, request.shape):
                continue
            if side not in lanes:
                lanes = {**lanes, **self._lanes(100 + block, [request.shape], checks, sides=[side])}
            result = self._checked(lanes, oracle, side, request, purpose, block)
            if not result.ok and is_external(side):
                self.drop(request.shape, result.reason, checks, side=side, call=result.request_id,
                          what=f"{purpose} call", seed=result.seed, sample_seed=result.sample_seed,
                          worst=result.worst)
            elif not result.ok:
                raise self._wrong(side, request, result, f"{purpose} call", checks)

    def _correctness_pass(self, shapes: Sequence[str], trials: Sequence[Request], checks: dict) -> list[Lane]:
        """The correctness pass (lane 0): every side on every timed shape it serves; returns its lanes, ended where
        they ran in groups.

        At most `max_workers` workers hold the GPU at once (`gpustate.worker_limit`: what the GPU's hardware scheduler
        maps at once, less the oracle and a margin), however many production environments the task has: its sides
        run in groups of that size, the bars' groups first and the candidate's last, each group ended before the next
        starts. Every request still meets the bars before the candidate, and the checks gather across the groups."""
        chosen = [side for side in self.sides if any(self.serves(side, shape) for shape in shapes)
                  and not is_replica(side)]
        if self.residency_only:
            chosen = [side for side in chosen if candidate_code(side)]
        size = self.max_workers if self.max_workers and self.max_workers > 0 else max(1, len(chosen))
        if len(chosen) <= size:
            groups: list[Sequence[str] | None] = [None]
        else:
            bars = [side for side in chosen if not candidate_code(side)]
            own = [side for side in chosen if candidate_code(side)]
            groups = [part[start:start + size] for part in (bars, own) for start in range(0, len(part), size)]
        checks["workers"] = {"max_alive": self.max_workers, "sides": len(chosen), "groups": len(groups),
                             **({"limit": self.worker_limit} if self.worker_limit else {})}
        state = self._correctness_state(checks)
        ended: list[Lane] = []
        for group in groups:
            lanes = self._lanes(0, shapes, checks, sides=group)
            ended.extend(lanes.values())
            self._correctness(lanes, trials, checks, state)
            if self.sensitivity and "candidate" in lanes:
                self._sensitivity(lanes, checks)
            if len(groups) > 1:
                for lane in lanes.values():
                    self._end(lane)
        self._correctness_done(state, checks)
        return ended

    def _sensitivity(self, lanes: dict[str, Lane], checks: dict) -> None:
        """D17: on up to three timed shapes, the candidate's output for two different input seeds must differ. If every
        checked shape returns the same output for both seeds, the task's output does not depend on its inputs (or its
        `make_inputs` ignores the seed): the task is not a benchmark and fails validation."""
        oracle = self.oracle()
        shapes = [shape for shape in self.task.timed_shapes if self.serves("candidate", shape)]
        if not shapes:
            return
        chosen = [shapes[index] for index in sorted({0, len(shapes) // 2, len(shapes) - 1})]
        found: dict = {"shapes": [], "changed": []}
        for shape in chosen:
            requests = [
                Request(f"sensitivity:{shape}:0:{index}", shape,
                        self.secrets.seed("sensitivity", shape, 0, index),
                        self.secrets.seed("sample", "sensitivity", shape, 0, index),
                        full_limit(self.task, "sensitivity"), graph=self.task.is_graph(shape))
                for index in range(2)]
            results = []
            for request in requests:
                result = self._checked(lanes, oracle, "candidate", request, "sensitivity", 0)
                if not result.ok:
                    raise self._wrong("candidate", request, result, "sensitivity call", checks)
                results.append(result)
            changed = results[0].digest != results[1].digest
            found["shapes"].append({"shape": shape, "changed": changed})
            if changed:
                found["changed"].append(shape)
        checks["sensitivity"] = found
        if not found["changed"]:
            raise _Verdict(self.receipt(
                "incorrect", "output does not change with the inputs: two seeds returned the same output on every "
                             "checked shape (D17)", checks=checks))

    def _record_grids(self, lane: Lane, trace: attribution.Trace) -> None:
        """Per side and timed shape, the largest CTA grid the lane's trace reports for a call (`rocprof` `grid_size`):
        the concurrency gate's critical-shape choice and its `grid == 1` stress exemption. A trace without grid sizes
        (a profiler that does not report them, a test's fixture) leaves the map empty and the gate falls back to the
        shape's numeric volume."""
        try:
            found, _code = attribution.windows(trace, MARKER)
        except attribution.TraceError:
            return
        calls = [window for position, window in enumerate(found)
                 if position >= attribution.FENCES and position not in set(lane.harness)]
        lookup = attribution.Windows(calls)
        position = {id(window): number for number, window in enumerate(calls)}
        for item in trace.dispatches:
            if item.kind != "kernel" or item.grid is None:
                continue
            for window in lookup.held(item):
                number = position.get(id(window))
                if number is None or number >= len(lane.calls):
                    continue
                shape = lane.calls[number][1]
                found_grids = self.grids.setdefault(lane.side, {})
                found_grids[shape] = max(found_grids.get(shape, 0), int(item.grid))

    def _concurrency_pass(self, checks: dict) -> None:
        """The concurrency gate (owner decisions 81, 82 and 95, RULES "Concurrency"), after the correctness pass and
        before timing.

        Runs at the task's gate shapes (`concurrency.gate_selection`: per phase and per distinct production
        dispatch/launch row, the smallest and the largest timed shape, at most `max_shapes`). Every gate shape runs
        at the **residency level stored with the task** (`flybench/residency.py`, measured on the starter at freeze):
        `strict` (free slots on every XCD, fewer than the shape's grid) or `relaxed` (the one-wave room the starter
        needs), in the 3-stream, graph and stress tests alike; the graph test's pool-wrap probe runs at the same
        stored level with the background sized for one grid (`launches=1`), so the two replays overlap only
        partially and a shared arrival counter mixes. A candidate can shift the gate selection onto a timed
        shape the starter's freeze did not pick: that shape follows the starter's grid — a measured shape of the same
        CTA grid first (`source="same_grid"`, relaxed when any is relaxed), else relaxed for a one-wave grid
        (`G <= CUs`, `source="unmeasured_one_wave"`) and strict for a multi-wave one (`source="unmeasured"`);
        unknown resources always run relaxed (`unknown_resources`) and never leave zero free CUs. In a validation run (`calibrate` / `replicas`) or a dedicated `flybench residency` run
        the starter's level is *measured* here instead (strict first, relaxed when the starter hangs at strict) and
        recorded under `checks.concurrency.residency`.

        The candidate is always gated; in validation every bar side that serves a gate shape is gated too, so a bar
        that does not finish is `bar_unavailable`. Every sub-test runs in a fresh worker process (compile cache
        seeded from the correctness worker) and `hang_s` bounds every wait on candidate work (the sequential
        baselines and the concurrent launches/replays); a wait past it reports its phase (`stage`) and the worker is
        killed; the device's health is probed after a kill and at the end of the gate, and recorded. Results go to
        `checks.concurrency` (per side:
        scan, each gate shape and its sub-tests, the residency level and the background's blocks/free slots,
        occupancy, resources, timings, worst)."""
        settings = dict(self.task.settings.get("concurrency") or {})
        started = self.clock()
        hang_s = float(settings.get("hang_s", concurrency.DEFAULTS["hang_s"]))
        grids = self.grids.get("candidate") or {}
        selection = concurrency.gate_selection(
            self.task, grids, max_shapes=int(settings.get("max_shapes", concurrency.DEFAULTS["max_shapes"])))
        picks = selection["shapes"]
        stored = residency.levels(self.task.residency)
        record: dict[str, Any] = {
            "hang_s": hang_s,
            "shapes": [item["shape"] for item in picks],
            "selection": picks,
            "shapes_dropped": selection["dropped"],
            "rows": selection["rows"], "timed_shapes": selection["timed"],
            "max_shapes": selection["max_shapes"],
            "candidate": self.task.task_id, "sides": {},
            "xcds": concurrency.DEFAULT_XCDS,
            "all_grids": {shape: int(grid) for shape, grid in grids.items() if grid is not None},
            "residency_source": ("measured_on_starter" if self.measure_residency
                                 else ("task" if stored else "missing")),
            "residency_levels": dict(stored),
            "protocol": residency.protocol(self.task),
        }
        checks["concurrency"] = record
        if not picks:
            record["skipped"] = "the task has no timed shape"
            record["wall_s"] = round(self.clock() - started, 3)
            return
        source = self._source_scan()
        record["source_scan"] = source
        sides = ["candidate"]
        if not self.residency_only and (self.calibrate or self.replicas):
            sides += [side for side in self.sides
                      if not candidate_code(side) and not is_replica(side)
                      and any(self.serves(side, item["shape"]) for item in picks)]
        try:
            for side in sides:
                served = [item["shape"] for item in picks if self.serves(side, item["shape"])]
                if not served:
                    continue
                side_record: dict[str, Any] = {"side": side, "shapes": served, "tests": {}}
                record["sides"][side] = side_record
                if self.measure_residency and candidate_code(side):
                    self._concurrency_measure(side_record, side, served, settings, checks, hang_s)
                    record["residency_levels"] = {
                        shape: entry.get("level") for shape, entry in (record.get("residency") or {}).items()
                        if entry.get("level")}
                else:
                    self._concurrency_side(side_record, side, served, source, settings, checks, hang_s)
            health = record.get("device_health")
            if not health:
                health = self._device_health()
                health.setdefault("stage", "gate_end")
                record["device_health"] = health
                checks.setdefault("concurrency", {})["device_health"] = health
            if health.get("checked") and health.get("ok") is False:
                raise _Verdict(self.receipt(
                    "unscorable", f"device_health: the card did not answer at the end of the gate: "
                                  f"{health.get('reason') or 'health probe failed'}", checks=checks))
        finally:
            record["wall_s"] = round(self.clock() - started, 3)

    def _source_scan(self) -> dict:
        """The concurrency gate's source scan (the candidate's changed editable code; unchanged starting code is
        reported as `starter_findings` and does not flag), or a record saying it was not wired."""
        scan = self.gates.source_scan
        if scan is None:
            return {"ran": False, "flagged": False, "findings": [], "starter_findings": [],
                    "sync_pools": [], "sync_pool_starter": [],
                    "reason": "the source scan is not wired"}
        try:
            found = scan(self.task)
        except Exception as exc:  # noqa: BLE001 - a broken scan is recorded, never a candidate failure
            return {"ran": False, "flagged": False, "findings": [], "starter_findings": [],
                    "sync_pools": [], "sync_pool_starter": [],
                    "error": f"{type(exc).__name__}: {exc}"}
        return dict(found) if isinstance(found, dict) else {
            "ran": False, "flagged": False, "findings": [], "starter_findings": [],
            "sync_pools": [], "sync_pool_starter": []}

    def _concurrency_side(self, record: dict, side: str, shapes: list[str], source: dict,
                          settings: dict, checks: dict, hang_s: float) -> dict:
        """One side's concurrency gate, filled into `record`: source + ISA scan (a candidate-introduced source
        finding, an ISA finding or an incomplete scan flags the side), then for every gate shape the 3-stream test,
        the 2-graph test with its pool-reuse and pool-wrap stages (graph-mode shapes) and — for a flagged kernel
        whose grid is not 1 — the partial-residency stress, each at the shape's stored residency level
        (`checks.concurrency.residency_levels`; unknown resources run relaxed and say so). One worker process
        (`CONCURRENCY_LANE`) runs the side's sub-tests
        in order, its compile cache seeded from the correctness worker; a sub-test that times out is killed and the
        next one starts in a fresh process. A candidate failure is `incorrect` (`concurrency_mismatch`,
        `concurrency_graph_mismatch`, `concurrency_deadlock` or `concurrency_sync_pool` for a candidate-introduced
        per-call synchronization-slot pool that wraps or grows without bound); a bar side's is `bar_unavailable`."""
        isa = concurrency.scan_code_dir((self.code_objects.get(side) or {}).get("dir"))
        record["scan"] = {
            "source": (source if candidate_code(side) else
                       {"ran": False, "flagged": False, "findings": [], "starter_findings": [],
                        "sync_pools": [], "sync_pool_starter": [],
                        "reason": "a bar side's source is not scanned"}),
            "isa": isa,
        }
        # Fail closed on an incomplete ISA scan: code objects the worker reported but the scan could not read (no
        # objdump, a missing directory, an unparsed object) treat the side as flagged so the stress still runs, and
        # the record says why. A side with no code objects at all (a non-FlyDSL candidate) has nothing to scan.
        reported = int((self.code_objects.get(side) or {}).get("count") or 0)
        source_errors = _source_errors(record["scan"]["source"])
        incomplete = bool(isa.get("unparsed")) or (reported > 0 and not isa.get("ran")) \
            or bool(isa.get("ran") and not isa.get("complete", True)) or bool(source_errors)
        flagged = bool((record["scan"]["source"] or {}).get("flagged") or isa.get("flagged") or incomplete)
        record["flagged"] = flagged
        if incomplete:
            record["scan_incomplete"] = (isa.get("reason") or f"unparsed code objects: {isa.get('unparsed')}"
                                         if not source_errors else
                                         f"source files the scan could not read: {source_errors[:3]}")
        # A candidate-introduced per-call synchronization-slot pool that wraps (a ring, whatever its size) or grows
        # without bound (an append-only slab) breaks owner decision 81 before any shape runs: the pool-wrap probe is
        # bounded by its capture budget, and the source scan does not assume a ring size (rsi-fb-r0407).
        pools = [item for item in ((record["scan"]["source"] or {}).get("sync_pools") or [])
                 if item.get("kind") in concurrency.SYNC_POOL_BLOCKING]
        if pools and candidate_code(side):
            first = pools[0]
            name = Path(str(first.get("file") or "")).name or "?"
            reason = (f"concurrency_sync_pool: the candidate keeps a per-call synchronization-slot pool "
                      f"({first.get('kind')} in {name}:{first.get('line')}, {first.get('function', '?')}): "
                      f"{first.get('why')}")
            record["failed"] = {"side": side, "test": "source_scan", "kind": "sync_pool",
                                "reason": reason[:500], "findings": pools}
            self._concurrency_failed(side, shapes[0] if shapes else "", "source_scan", reason, checks)
            return record
        grids = self.grids.get(side) or {}
        occupancy = self.occupancy.get(side) or {}
        resources = self.resources.get(side) or {}
        record["grids"] = {shape: grids.get(shape) for shape in shapes}
        record["occupancy"] = {shape: occupancy.get(shape) for shape in shapes}
        record["resources"] = {shape: resources.get(shape) for shape in shapes}
        lanes = self._lanes(CONCURRENCY_LANE, shapes, checks, sides=[side])
        lane = lanes.get(side)
        if lane is None:
            record["skipped"] = "the side serves no gate shape"
            return record
        # The concurrency lane's own build reply carries the occupancy and resources of the code objects it actually
        # launches (A5): prefer it over the correctness lane's snapshot when it is complete.
        if isinstance(self.occupancy.get(side), dict):
            occupancy = self.occupancy[side]
        if isinstance(self.resources.get(side), dict):
            resources = self.resources[side]
        record["occupancy"] = {shape: occupancy.get(shape) for shape in shapes}
        record["resources"] = {shape: resources.get(shape) for shape in shapes}
        # The levels a side runs at: freshly measured on the starter in a validation/residency run, the task's
        # stored levels in an evaluation. The receipt says which (`residency.source`), and an unmeasured shape (a
        # candidate-shifted gate selection) is resolved from the starter's stored grid (`residency.for_shape`).
        levels = residency.levels(self.task.residency)
        measured_levels = ({name: value for name, value in
                            ((checks.get("concurrency") or {}).get("residency_levels") or {}).items() if value}
                           if self.measure_residency else {})
        levels.update(measured_levels)
        try:
            for shape in shapes:
                grid = grids.get(shape)
                if shape in measured_levels:
                    level, level_source = measured_levels[shape], "measured_on_starter"
                elif shape in levels:
                    level, level_source = levels[shape], "task"
                else:
                    level, level_source = residency.for_shape(self.task.residency, shape)
                levels[shape] = level
                entry: dict[str, Any] = {
                    "shape": shape, "phase": self.task.phase(shape), "grid": grid,
                    "occupancy": occupancy.get(shape),
                    "resources": resources.get(shape) or [],
                    "residency": {"level": level, "source": level_source},
                    "stress_planned": bool(flagged and grid != 1),
                    "tests": {},
                }
                record["tests"][shape] = entry
                if flagged and grid == 1:
                    entry["stress_exempt"] = "grid == 1"
                tests = [("streams", shape)]
                if self.task.is_graph(shape):
                    tests.append(("graphs", shape))
                else:
                    entry["graphs"] = {"applicable": False, "reason": "not_applicable: eager (prefill) shape"}
                if flagged and grid != 1:
                    tests.append(("stress", shape))
                else:
                    entry["stress"] = {"ran": False, "reason": ("grid == 1 (exempt)" if flagged else "not flagged")}
                for test, target in tests:
                    self._concurrency_test(lane, side, test, target, settings, record, checks, hang_s,
                                           grid=grid, occupancy=occupancy.get(shape),
                                           resources=resources.get(shape), level=level)
                    if shape in self.starter_failed:
                        break
        finally:
            with contextlib.suppress(Exception):
                self._end(lane)
        return record

    def _concurrency_measure(self, record: dict, side: str, shapes: list[str], settings: dict, checks: dict,
                             hang_s: float) -> dict:
        """Measure each gate shape's residency level on the starter (owner decision 95).

        For each gate shape the shape's sub-tests run at `strict`; when the starter finishes them, the shape's level
        is `strict`; otherwise they run at `relaxed` (the one-wave room the starter needs) and the level is
        `relaxed`. A starter that fails at relaxed too is recorded in `checks.starter_failed`. Every attempt is
        recorded under `checks.concurrency.residency[shape]` (the level, the strict and relaxed backgrounds and the
        test that failed strict); `flybench freeze --write` stores it in the task's `residency.json`."""
        isa = concurrency.scan_code_dir((self.code_objects.get(side) or {}).get("dir"))
        source = self._source_scan() if candidate_code(side) else {
            "ran": False, "flagged": False, "findings": [], "starter_findings": [],
            "sync_pools": [], "sync_pool_starter": [],
            "reason": "a bar side's source is not scanned"}
        record["scan"] = {"source": source, "isa": isa}
        reported = int((self.code_objects.get(side) or {}).get("count") or 0)
        source_errors = _source_errors(source)
        incomplete = bool(isa.get("unparsed")) or (reported > 0 and not isa.get("ran")) \
            or bool(isa.get("ran") and not isa.get("complete", True)) or bool(source_errors)
        flagged = bool((source or {}).get("flagged") or isa.get("flagged") or incomplete)
        record["flagged"] = flagged
        if incomplete:
            record["scan_incomplete"] = (isa.get("reason") or f"unparsed code objects: {isa.get('unparsed')}"
                                         if not source_errors else
                                         f"source files the scan could not read: {source_errors[:3]}")
        grids = self.grids.get(side) or {}
        record["grids"] = {shape: grids.get(shape) for shape in shapes}
        lanes = self._lanes(CONCURRENCY_LANE, shapes, checks, sides=[side])
        lane = lanes.get(side)
        if lane is None:
            record["skipped"] = "the side serves no gate shape"
            return record
        occupancy = self.occupancy.get(side) or {}
        resources = self.resources.get(side) or {}
        record["occupancy"] = {shape: occupancy.get(shape) for shape in shapes}
        record["resources"] = {shape: resources.get(shape) for shape in shapes}
        measured: dict[str, dict] = {}
        record["residency"] = measured
        checks.setdefault("concurrency", {})["residency"] = measured
        try:
            for shape in shapes:
                grid = grids.get(shape)
                entry: dict[str, Any] = {
                    "shape": shape, "phase": self.task.phase(shape), "grid": grid,
                    "occupancy": occupancy.get(shape),
                    "resources": resources.get(shape) or [],
                    "stress_planned": bool(flagged and grid != 1), "tests": {},
                }
                record["tests"][shape] = entry
                tests = [("streams", shape)]
                if self.task.is_graph(shape):
                    tests.append(("graphs", shape))
                else:
                    entry["graphs"] = {"applicable": False, "reason": "not_applicable: eager (prefill) shape"}
                if flagged and grid != 1:
                    tests.append(("stress", shape))
                else:
                    entry["stress"] = {"ran": False, "reason": ("grid == 1 (exempt)" if flagged else "not flagged")}
                attempts: dict[str, dict] = {}
                level: str | None = None
                failed: dict[str, str | None] = {}
                for attempt in concurrency.RESIDENCY_LEVELS:
                    attempt_results: dict[str, Any] = {}
                    attempts[attempt] = attempt_results
                    failed_test = None
                    diagnostic = None
                    for test, target in tests:
                        result, diagnostic = self._concurrency_attempt(
                            lane, side, test, target, settings, hang_s, grid=grid,
                            occupancy=occupancy.get(shape), resources=resources.get(shape), level=attempt)
                        attempt_results[test] = result if result is not None else diagnostic
                        if result is None or not result.get("ok") or result.get("timed_out"):
                            failed_test = test
                            break
                    failed[attempt] = failed_test
                    if failed_test is None:
                        level = attempt
                        entry["tests"] = attempt_results
                        entry.update(attempt_results)
                        break
                    # A timed-out worker is dead: probe the card, then start a fresh one (and re-prepare its shapes)
                    # before the next attempt; a mismatch leaves the worker alive but a restart is simpler.
                    if isinstance(diagnostic, dict) and diagnostic.get("kind") in ("timeout", "crash"):
                        health = self._device_health()
                        health.setdefault("stage", "after_kill")
                        record["device_health"] = health
                        checks.setdefault("concurrency", {})["device_health"] = health
                        if health.get("checked") and health.get("ok") is False:
                            raise _Verdict(self.receipt(
                                "unscorable", f"device_health: the card did not answer after the starter's {failed_test} "
                                              f"kill on {shape} at {attempt}: {health.get('reason') or 'health probe failed'}",
                                checks=checks))
                    lane = self._restart_concurrency_lane(lanes, side, shapes, checks)
                    occupancy = self.occupancy.get(side) or occupancy
                    resources = self.resources.get(side) or resources
                first = next((res for res in (attempts.get(level or "", {}).values()) if isinstance(res, dict)
                              and isinstance(res.get("background"), dict)), None)
                if first is None:
                    first = next((res for results in attempts.values() for res in results.values()
                                  if isinstance(res, dict) and isinstance(res.get("background"), dict)), None)
                background = (first or {}).get("background") or {}
                attempt = level
                if attempt is None:
                    # The starter failed both levels: no level is stored for the shape, the receipt says so and
                    # freeze refuses it (residency.from_receipt raises); the shape is recorded as starter_failed.
                    level = None
                    why = (f"the starter failed strict ({failed.get('strict')}) and relaxed "
                           f"({failed.get('relaxed')})")
                else:
                    # The stored level is the background's applied level, not the attempt's name: a strict attempt
                    # for a grid no larger than the XCD count (or with unknown resources) builds the relaxed
                    # background, so the measured level is relaxed and the receipt says why.
                    applied = (background.get("level") if background.get("level") in concurrency.RESIDENCY_LEVELS
                               else level)
                    level = applied
                if attempt is not None and applied == "relaxed" and attempt == "strict":
                    why = (f"strict is unavailable for grid {grid} (free slots on every XCD cost {concurrency.DEFAULT_XCDS} "
                           f"slots; {background.get('level_source') or 'unknown resources'}); the starter passed the "
                           f"relaxed level in {', '.join(name for name, _ in tests)}")
                elif attempt is not None:
                    why = f"the starter passed {applied} in {', '.join(name for name, _ in tests)}"
                measured[shape] = {
                    "level": level, "attempt": attempt, "grid": grid, "occupancy": occupancy.get(shape),
                    "level_source": background.get("level_source"),
                    "blocks": background.get("blocks"), "free_slots": background.get("free_slots"),
                    "free_per_xcd": background.get("free_per_xcd"), "free_cus": background.get("free_cus"),
                    "fit_one_background": background.get("fit_one_background"),
                    "xcds": background.get("xcds", concurrency.DEFAULT_XCDS),
                    "why": why, "strict": attempts.get("strict", {}), "relaxed": attempts.get("relaxed", {}),
                }
                entry["residency"] = {"level": level, "source": "measured_on_starter",
                                      **{key: measured[shape][key] for key in
                                         ("blocks", "free_slots", "free_per_xcd", "free_cus", "why")}}
                if level is None:
                    entry["tests"] = attempts.get("relaxed") or attempts.get("strict") or {}
                    self.starter_failed.setdefault(shape, why[:300])
                    checks.setdefault("starter_failed", {})[shape] = self.starter_failed[shape]
        finally:
            with contextlib.suppress(Exception):
                self._end(lane)
        return record

    def _restart_concurrency_lane(self, lanes: dict[str, Lane], side: str, shapes: Sequence[str],
                                  checks: dict) -> Lane:
        """A fresh concurrency worker after a kill, with the gate shapes prepared (its compile cache seeded from the
        correctness worker, so the re-prepare loads the code objects instead of compiling them)."""
        lane = self._restart_lane(lanes, side, CONCURRENCY_LANE, checks)
        try:
            built = lane.worker.prepare(list(shapes))
        except Exception as exc:  # noqa: BLE001
            raise _Verdict(self.receipt("unscorable", f"the {side} worker did not prepare after a concurrency kill: "
                                                       f"{type(exc).__name__}: {exc}", checks=checks))
        if isinstance(built, dict):
            if isinstance(built.get("occupancy"), dict):
                merged = dict(self.occupancy.get(side) or {})
                for shape, count in built["occupancy"].items():
                    if count is not None or shape not in merged:
                        merged[shape] = int(count) if count else None
                self.occupancy[side] = merged
            if isinstance(built.get("resources"), dict):
                merged = dict(self.resources.get(side) or {})
                for shape, value in built["resources"].items():
                    if isinstance(value, list) and (value or shape not in merged):
                        merged[shape] = list(value)
                self.resources[side] = merged
        return lane

    def _concurrency_command(self, test: str, shape: str, settings: dict, *, grid: int | None = None,
                             occupancy: int | None = None, resources: list[dict] | None = None,
                             level: str | None = None) -> dict:
        """The worker command of one concurrency sub-test: the gate shape, the seeds the correctness pass already
        checked (`trial:<shape>:0:0..`), the task's tolerance, the shape's CTA grid (from the trace), the candidate
        kernel's occupancy and resources, the shape's stored residency level (owner decision 95), the protocol's
        fractions and the `hang_s` deadline (which bounds every wait on candidate work)."""
        tolerance = self.task.tolerance
        metric = str(tolerance.get("metric") or "allclose")
        if metric == "exact":
            bound: Any = {}
        else:
            values = tolerance.get("values") or {}
            dtype = self.task.params(shape).get("dtype")
            if dtype is None and len(values) == 1:
                dtype = next(iter(values))
            bound = values.get(dtype) if isinstance(values, dict) and dtype in values else (
                next(iter(values.values())) if isinstance(values, dict) and len(values) == 1 else values)
        if test == "graphs":
            count = int(settings.get("graphs", concurrency.DEFAULTS["graphs"]))
            count = max(1, min(count, 2))
        elif test == "streams":
            count = max(1, min(int(settings.get("streams", concurrency.DEFAULTS["streams"])), 3))
        else:
            count = max(1, min(int(settings.get("stress_launches", concurrency.DEFAULTS["stress_launches"])), 3))
        seeds = [self.secrets.seed("trial", shape, 0, index) for index in range(count)]
        sample = [self.secrets.seed("sample", "trial", shape, 0, index) for index in range(count)]
        command: dict[str, Any] = {
            "op": "concurrency", "test": test, "shape": {"id": shape, **self.task.params(shape)},
            "seeds": seeds, "sample_seeds": sample, "full_limit": WHOLE_ELEMENTS,
            "metric": metric, "tolerance": bound,
            "hang_s": float(settings.get("hang_s", concurrency.DEFAULTS["hang_s"])),
            "background_fraction": float(settings.get("background_fraction",
                                                      concurrency.DEFAULTS["background_fraction"])),
        }
        if grid is not None:
            command["grid"] = int(grid)
        if occupancy is not None:
            command["occupancy"] = int(occupancy)
        if resources:
            command["resources"] = list(resources)
        if level in concurrency.RESIDENCY_LEVELS:
            command["level"] = level
        if test == "graphs":
            command["replays"] = int(settings.get("replays", concurrency.DEFAULTS["replays"]))
            if (getattr(self.task, "concurrency", None) or {}).get("pool_wrap"):
                command["pool_wrap"] = False  # the task records that the starting code itself wraps a workspace pool
        elif test == "stress":
            command["background_fraction"] = float(settings.get("stress_background_fraction",
                                                               concurrency.DEFAULTS["stress_background_fraction"]))
            command["launches"] = count
        return command

    def _concurrency_attempt(self, lane: Lane, side: str, test: str, shape: str, settings: dict,
                             hang_s: float, *, grid: int | None = None, occupancy: int | None = None,
                             resources: list[dict] | None = None,
                             level: str | None = None) -> tuple[dict | None, dict | None]:
        """One worker sub-test: `(result, None)` or `(None, diagnostic)` on a timeout/crash/error. Never raises the
        verdict itself, so the residency measurement can re-run the shape at the next level."""
        command = self._concurrency_command(test, shape, settings, grid=grid, occupancy=occupancy,
                                            resources=resources, level=level)
        started = self.clock()
        effort = float(self.task.settings["limits"]["call_s"]) + hang_s + 120.0
        try:
            reply = lane.worker.concurrency(command, effort)
            result = reply.get("concurrency") if isinstance(reply, dict) else None
            if not isinstance(result, dict):
                raise WorkerFailed("error", "the worker returned no concurrency record")
        except WorkerFailed as exc:
            partial = getattr(exc, "result", None)
            if not isinstance(partial, dict) and isinstance(exc.diagnostic, dict):
                partial = exc.diagnostic.get("result")
            # The phase the worker named in its `timed_out` reply (a baseline, capture, replay, pool-wrap round...);
            # a child that never answered its command is a deadline at the command bound (`command_deadline`).
            stage = partial.get("stage") if isinstance(partial, dict) else None
            if not stage and exc.kind == "timeout":
                stage = "command_deadline"
            diagnostic = {"side": side, "test": test, "shape": shape, "kind": exc.kind,
                          **({"stage": stage} if stage else {}),
                          "reason": str(exc)[:500], "hang_s": hang_s, "command_s": effort,
                          "diagnostic": exc.diagnostic,
                          "residency_level": level, "ok": False, "timed_out": exc.kind == "timeout"}
            if isinstance(partial, dict):
                for key in ("background", "wait_s", "max_wait_s", "setup_s", "calls", "grid", "occupancy",
                            "timed_out", "round", "rounds_ok", "probe_s", "pool_wrap", "pool_reuse"):
                    if key in partial:
                        diagnostic[key] = partial[key]
            return None, diagnostic
        result["wall_s"] = round(self.clock() - started, 3)
        if test == "stress":
            result.setdefault("ran", True)
        return result, None

    def _concurrency_test(self, lane: Lane, side: str, test: str, shape: str, settings: dict, record: dict,
                          checks: dict, hang_s: float, *, grid: int | None = None,
                          occupancy: int | None = None, resources: list[dict] | None = None,
                          level: str | None = None) -> None:
        """Run one sub-test in `lane` under the `hang_s` deadline (every wait on candidate work — the sequential
        baselines and the concurrent launches/replays — is bounded by it; the driver allows the harness setup and the
        comparison their own, longer command bound), record it and map its failure to the verdict: the
        candidate's mismatch/hang is `incorrect`; a bar side's is `bar_unavailable` (a calibration run drops the
        shape). After a kill the GPU's health is probed and recorded; a failed probe makes the run `unscorable`
        (a device failure, never the candidate's)."""
        result, diagnostic = self._concurrency_attempt(lane, side, test, shape, settings, hang_s, grid=grid,
                                                       occupancy=occupancy, resources=resources, level=level)
        entry = (record.get("tests") or {}).get(shape) or record
        if diagnostic is not None:
            record["failed"] = diagnostic
            entry[test] = {"ok": False, "timed_out": diagnostic.get("kind") == "timeout", "failed": diagnostic,
                           "reason": str(diagnostic.get("reason") or "")[:300],
                           "residency_level": level,
                           **({"stage": diagnostic["stage"]} if diagnostic.get("stage") else {}),
                           **({"wait_s": diagnostic["wait_s"]} if diagnostic.get("wait_s") is not None else {}),
                           **({"setup_s": diagnostic["setup_s"]} if diagnostic.get("setup_s") is not None else {}),
                           **({"pool_wrap": diagnostic["pool_wrap"]} if isinstance(diagnostic.get("pool_wrap"), dict)
                              else {}),
                           **({"pool_reuse": diagnostic["pool_reuse"]}
                              if isinstance(diagnostic.get("pool_reuse"), dict) else {}),
                           **({"background": diagnostic["background"]} if diagnostic.get("background") else {})}
            background = diagnostic.get("background") if isinstance(diagnostic.get("background"), dict) else None
            if background:
                resolved = (entry.get("residency") or {}).get("source")
                entry["residency"] = {"level": background.get("level"),
                                      "source": resolved or background.get("level_source"),
                                      "background_source": background.get("level_source"),
                                      "requested": background.get("requested_level"),
                                      "xcds": background.get("xcds"), "blocks": background.get("blocks"),
                                      "free_cus": background.get("free_cus"),
                                      "free_slots": background.get("free_slots"),
                                      "free_per_xcd": background.get("free_per_xcd"),
                                      "fit_one_background": background.get("fit_one_background"),
                                      "occupancy": background.get("occupancy"), "grid": background.get("grid"),
                                      "demand": background.get("demand")}
            if diagnostic.get("kind") in ("timeout", "crash"):
                health = self._device_health()
                health.setdefault("stage", "after_kill")
                record["device_health"] = health
                checks.setdefault("concurrency", {})["device_health"] = health
                if health.get("checked") and health.get("ok") is False:
                    raise _Verdict(self.receipt(
                        "unscorable", f"device_health: the card did not answer after the {side}'s {test} kill on "
                                      f"{shape}: {health.get('reason') or 'health probe failed'}", checks=checks))
            deadlock = diagnostic.get("kind") == "timeout"
            stage = diagnostic.get("stage")
            if deadlock and stage == "command_deadline":
                reason = (f"concurrency_deadlock: the {side} did not answer its {test} command within "
                          f"command_s={diagnostic.get('command_s')}s on {shape} (stage command_deadline)")
            elif deadlock:
                where = f" (stage {stage})" if stage else ""
                reason = (f"concurrency_deadlock: the {side} did not finish within hang_s={hang_s:g}s in the {test} "
                          f"test on {shape}{where}")
            else:
                reason = (f"concurrency: the {side} failed in the {test} test on {shape}: "
                          f"{diagnostic.get('reason')}")
            # Keep the per-test entry's failed diagnostic in step with the side-level one.
            if isinstance(entry.get(test), dict):
                entry[test].setdefault("failed", diagnostic)
            self._concurrency_failed(side, shape, test, reason, checks, deadlock=deadlock)
            return
        entry[test] = result
        background = result.get("background") if isinstance(result.get("background"), dict) else None
        if background:
            resolved = (entry.get("residency") or {}).get("source")
            entry["residency"] = {"level": background.get("level"),
                                  "source": resolved or background.get("level_source"),
                                  "background_source": background.get("level_source"),
                                  "requested": background.get("requested_level"), "xcds": background.get("xcds"),
                                  "blocks": background.get("blocks"), "free_cus": background.get("free_cus"),
                                  "free_slots": background.get("free_slots"),
                                  "free_per_xcd": background.get("free_per_xcd"),
                                  "fit_one_background": background.get("fit_one_background"),
                                  "occupancy": background.get("occupancy"), "grid": background.get("grid"),
                                  "demand": background.get("demand")}
        if result.get("timed_out"):
            # The worker's own deadline: a wait on candidate work (its events) passed hang_s. `ProcessWorker.concurrency`
            # kills the child before this reply is seen, so the GPU is reset and the health probe is meaningful.
            stage = result.get("stage") or "concurrent_wait"
            diag = {"side": side, "test": test, "shape": shape, "kind": "timeout",
                    "reason": str(result.get("reason") or "")[:500], "hang_s": hang_s,
                    "wait_s": result.get("wait_s"), "stage": stage}
            record["failed"] = diag
            entry["failed"] = diag
            entry[test]["failed"] = diag
            entry[test]["stage"] = stage
            entry[test]["timed_out"] = True
            health = self._device_health()
            health.setdefault("stage", "after_kill")
            record["device_health"] = health
            checks.setdefault("concurrency", {})["device_health"] = health
            if health.get("checked") and health.get("ok") is False:
                raise _Verdict(self.receipt(
                    "unscorable", f"device_health: the card did not answer after the {side}'s {test} kill on "
                                  f"{shape}: {health.get('reason') or 'health probe failed'}", checks=checks))
            reason = (f"concurrency_deadlock: the {side} did not finish within hang_s={hang_s:g}s in the {test} "
                      f"test on {shape} (stage {stage}, wait {result.get('wait_s')}s)")
            self._concurrency_failed(side, shape, test, reason, checks, deadlock=True)
            return
        if result.get("ok"):
            return
        reason_kind = ("concurrency_graph_mismatch" if test == "graphs" else "concurrency_mismatch")
        reason = (f"{reason_kind}: the {side}'s {test} test on {shape} differs from its checked sequential output: "
                  f"{str(result.get('reason') or 'outside tolerance')[:400]}")
        diag = {"side": side, "test": test, "shape": shape, "kind": "mismatch",
                "reason": str(result.get("reason") or "")[:500], "worst": result.get("worst"),
                "residency_level": level}
        record["failed"] = diag
        entry["failed"] = diag
        self._concurrency_failed(side, shape, test, reason, checks)

    def _concurrency_failed(self, side: str, shape: str, test: str, reason: str, checks: dict, *,
                            deadlock: bool = False) -> None:
        """The verdict of a failed concurrency sub-test: the candidate's `incorrect`; a bar side's `bar_unavailable`
        (a calibration run records it in `dropped` and goes on), never `unscorable` for the candidate."""
        if candidate_code(side):
            if self.calibrate and shape in self.task.timed_shapes:
                self.starter_failed.setdefault(shape, reason[:300])
                checks.setdefault("starter_failed", {})[shape] = self.starter_failed[shape]
                return
            raise _Verdict(self.receipt("incorrect", reason, checks=checks))
        checks["bar_unavailable"] = {"side": side, "shapes": [shape], "reason": reason}
        raise _Verdict(self.receipt("unscorable", f"bar_unavailable: {reason}", checks=checks))

    def _device_health(self) -> dict:
        """The post-kill device health probe (`flybench/concurrency.py::device_health`), recorded in the receipt."""
        probe = self.gates.device_health
        if probe is None:
            return {"checked": False, "reason": "the device health probe is not wired"}
        try:
            found = probe()
        except Exception as exc:  # noqa: BLE001 - a probe failure is a recorded result
            return {"checked": True, "ok": False, "reason": f"{type(exc).__name__}: {exc}"}
        return dict(found) if isinstance(found, dict) else {"checked": True, "ok": bool(found)}

    @staticmethod
    def _correctness_state(checks: dict) -> dict:
        checks["trials"] = {"run": 0, "failed": 0}
        return {"results": []}

    def _correctness_done(self, state: dict, checks: dict) -> None:
        results = state["results"]
        checks["worst"] = worst_by_shape(results)

    def _correctness(self, lanes: dict[str, Lane], requests: Sequence[Request], checks: dict,
                     state: dict | None = None) -> None:
        """Per request, the bars are checked before the candidate, the launch and external sides on the shapes they
        run. A bar failing a timed shape is dropped (production's own kernel) or fails the evaluation. With a `state`
        (`_correctness_pass`'s groups) the results gather there and are summed up once at the end."""
        own = state is None
        state = self._correctness_state(checks) if own else state
        oracle = self.oracle()
        results = state["results"]
        order = [side for side in lanes if not candidate_code(side)] + [side for side in lanes if candidate_code(side)]
        for request in requests:
            for side in order:
                if not self.serves(side, request.shape):
                    continue
                result = self._checked(lanes, oracle, side, request, "trial", 0)
                results.append(result)
                checks["trials"]["run"] += side == "candidate"
                if result.ok:
                    continue
                if is_external(side) or self.calibrate and not candidate_code(side):
                    # production's own kernel failing a timed shape (in a calibration run, its launch too): dropped
                    self.drop(request.shape, result.reason, checks, side=side, call=result.request_id, what="trial",
                              seed=result.seed, sample_seed=result.sample_seed, worst=result.worst)
                    continue
                if self.calibrate and candidate_code(side) and request.shape in self.task.timed_shapes:
                    # a validation run goes on without the shape: the starting code's failure is the task's defect
                    self.starter_failed.setdefault(request.shape, f"{result.request_id}: {result.reason}"[:300])
                    checks.setdefault("starter_failed", {})[request.shape] = self.starter_failed[request.shape]
                    break
                checks["trials"]["failed"] += candidate_code(side)
                raise self._wrong(side, request, result, "trial", checks)
        if own:
            self._correctness_done(state, checks)

    def _frozen_side(self, shape: str) -> str | None:
        """The evaluation side the shape's bars entry freezes as its bar (`bar.side`: launch or external), or None
        where the shape has no bar (it is unjudged)."""
        entry = (self.bars.entries.get(shape) if self.bars else None) or {}
        if entry.get("unjudged"):
            return None
        side = (entry.get("bar") or {}).get("side")
        if side == "launch":
            return "production"
        if side == "external":
            return next((name for name, group in self.external_groups.items() if shape in group), "external")
        return None

    def _attribute(self, lanes: Sequence[Lane], checks: dict) -> list:
        """End `lanes`, then judge every call they traced; foreign work refuses the candidate here, and so does
        harness work outside its call windows that is not the evaluator's (`_outside`).

        Under `timing.compile_cache` a bar side's timing workers read and write its correctness worker's cache, so a
        code object any worker of the side compiled through FlyDSL's own compile path is FlyDSL's in each of them.
        One that reached the cache any other way is in no worker's record and still foreign. The candidate's workers
        share no live cache: each timing worker starts from a private copy of the evaluator's sealed snapshot of the
        correctness worker's cache (`runner.seeded_cache`), and is held to its own compile record and the correctness
        worker's, whose process ended under the same guards before the snapshot was taken."""
        for lane in lanes:
            self._end(lane)
        traces = []
        for lane in lanes:
            try:
                trace = lane.worker.trace()
            except attribution.TraceError as exc:
                raise _Verdict(self.receipt("unscorable", f"trace: {lane.side}: {exc}", checks=checks))
            self._record_grids(lane, trace)
            if trace.flydsl_code_objects is not None and candidate_code(lane.side):
                if lane.index == 0:
                    self.seeded[lane.side] = trace.flydsl_code_objects
            elif trace.flydsl_code_objects is not None and (
                    lane.index == 0 or self.task.settings["timing"]["compile_cache"]):
                self.compiled[lane.side] = self.compiled.get(lane.side, frozenset()) | trace.flydsl_code_objects
            traces.append((lane, trace))
        judged = []
        for lane, trace in traces:
            try:
                if lane.index and self.task.settings["timing"]["compile_cache"] and trace.flydsl_code_objects is not None:
                    admitted = (self.seeded if candidate_code(lane.side) else self.compiled).get(lane.side, frozenset())
                    trace = dataclasses.replace(trace, flydsl_code_objects=trace.flydsl_code_objects | admitted)
                verdicts = attribution.judge_all(trace, self.rules, marker=MARKER, expected=len(lane.calls),
                                                 harness=lane.harness,
                                                 attribute=lane.side != "torch" and not is_external(lane.side))
            except attribution.TraceError as exc:
                raise _Verdict(self.receipt("unscorable", f"trace: {lane.side}: {exc}", checks=checks))
            if is_external(lane.side) or lane.side == "torch":
                # production's own kernel whose work ran before its call's window opened: in a calibration its
                # shape's bar is dropped and listed; in any other run the evaluation fails closed, unscorable: no
                # shape leaves the mean
                for (purpose, shape, block, _), verdict in zip(lane.calls, verdicts):
                    if not verdict.escapes:
                        continue
                    why = f"timing: {verdict.escapes[0]}"
                    if self.calibrate:
                        self.drop(shape, why, checks, side=lane.side, call=f"in lane {lane.index}",
                                  what=f"a {purpose} call")
                        continue
                    checks["baseline_failure"] = baseline_failure(lane.side, shape, f"in lane {lane.index}",
                                                                  f"a {purpose} call", why,
                                                                  public=shape in self.task.timed_shapes)
                    raise _Verdict(self.receipt("unscorable", f"the {self.side_name(lane.side)}'s work runs before "
                                                              f"its call's window opens on {shape}: {why}", checks=checks))
            problems = attribution.violations(verdicts)
            if candidate_code(lane.side) and problems:
                checks["attribution"] = {"foreign": problems[:20]}
                raise _Verdict(self.receipt("foreign_kernels", problems[0], checks=checks))
            if role(lane.side) == "production" and problems:
                # A call whose window held no FlyDSL dispatch cannot be timed from this trace: the bar's own kernel is
                # the only work the window must hold, and a profiler can drop one call's record out of thousands
                # (rsi01470: call 2310 of 2,359 in moe.a16w4.muse-spark-open's launch bar, while the same patch
                # scored in job and every other bar call was clean). Re-measure it once in a fresh process; if the
                # lane has any other problem or the fresh trace is not clean, it stays the bar's failure below.
                unmeasured = attribution.unmeasured_calls(verdicts, problems)
                if unmeasured:
                    fresh = self._remeasure(lane, verdicts, unmeasured, checks)
                    verdicts = [fresh.get(position, verdict) for position, verdict in enumerate(verdicts)]
                    problems = attribution.violations(verdicts)
                if problems:
                    # A launch bar whose work the trace cannot time is the bar's failure, never the candidate's: the
                    # run is unscorable with a distinct `bar_unavailable` (as a bar that cannot prepare is), so a
                    # driver or an analyzer can retry it on another card instead of filing it as the candidate's.
                    raise _Verdict(self._bar_unavailable(lane, checks, problems[0]))
            judged.append((lane, verdicts))
            if candidate_code(lane.side):
                self.attributed = True
                checks["attribution_checked"] = True
        self._outside(traces, checks)
        return judged

    def _request(self, request_id: str, shape: str, block: int) -> Request:
        """The `Request` `request_id` names (`purpose:shape:block:index`), as `requests` builds it: the same seeds
        and limits, so a re-measured call draws the inputs the failed one did."""
        purpose = request_id.split(":", 1)[0]
        index = int(request_id.rsplit(":", 1)[1])
        return Request(request_id, shape, self.secrets.seed(purpose, shape, block, index),
                       self.secrets.seed("sample", purpose, shape, block, index),
                       full_limit(self.task, purpose), graph=self.task.is_graph(shape))

    def _bar_unavailable(self, lane: Lane, checks: dict, why: str, remeasure: dict | None = None) -> Receipt:
        """The bar side's own attribution failure: `unscorable` with a distinct `bar_unavailable` (side, shapes,
        reason and, where one was made, the re-measure record), as a bar that cannot prepare is, so a driver or an
        analyzer can retry it on another card instead of filing it as the candidate's result."""
        unavailable = {"side": lane.side, "shapes": sorted({shape for _, shape, _, _ in lane.calls}), "reason": why}
        if remeasure is not None:
            unavailable["remeasure"] = remeasure
        checks["bar_unavailable"] = unavailable
        return self.receipt("unscorable", f"bar_unavailable: the {self.side_name(lane.side)} fails attribution: "
                                          f"{why}", checks=checks)

    def _remeasure(self, lane: Lane, verdicts: Sequence[attribution.CallVerdict], positions: Sequence[int],
                   checks: dict) -> dict[int, attribution.CallVerdict]:
        """Re-measure once, in one fresh worker process, the bar calls whose trace window held no FlyDSL dispatch.

        The same request and seed run again in a fresh process of the same side and pair (after the shape's warmup
        call where the lane is a timing lane, as the loop gives every shape), and the fresh trace is judged the same
        way: its span replaces the empty window's, so the sample is re-measured, never dropped (D5, D7, D8). A fresh
        trace that is not clean, or a worker that cannot run the calls, raises `bar_unavailable` (`_bar_unavailable`)
        with the record kept beside it. Returns the replacement verdicts by the position they replace."""
        plan: list[tuple[int | None, Request]] = []
        planned: set[str] = set()
        for position in positions:
            request_id, _ = lane.requests[position]
            purpose, shape, block, _ = lane.calls[position]
            if lane.index and purpose == "timed" and int(self.task.settings["timing"]["warmup_calls"]):
                warm = self.requests("warmup", shape, 1, block=block)[0]
                if warm.request_id not in planned:
                    planned.add(warm.request_id)
                    plan.append((None, warm))
            plan.append((position, self._request(request_id, shape, block)))
            planned.add(request_id)
        shapes = list(dict.fromkeys(request.shape for _, request in plan))
        record = {"side": lane.side, "shapes": shapes,
                  "calls": [{"call": position, "request": lane.requests[position][0],
                             "violations": list(verdicts[position].violations)} for position in positions]}
        checks.setdefault("attribution_remeasure", []).append(record)
        self.remeasured.update(lane.requests[position][0] for position in positions)
        try:
            worker = self.workers(lane.side, REMEASURE_LANE + lane.index)
        except Exception as exc:  # noqa: BLE001 - a bar-side tool failure is never the candidate's
            raise _Verdict(self._bar_unavailable(lane, checks, f"a fresh worker did not start: {exc}", record))
        fresh = Lane(lane.side, REMEASURE_LANE + lane.index, worker)
        try:
            worker.prepare(shapes)
            for position, request in plan:
                reply = worker.call(request)
                fresh.calls.append((request.request_id.split(":", 1)[0], request.shape,
                                    int(request.request_id.rsplit(":", 2)[-2]), 1))
                fresh.requests.append((request.request_id, True))
                fresh.online.append({"event_us": reply.get("event_us")} if isinstance(reply, dict) else {})
                self.order.append(f"remeasure:{lane.side}:{request.request_id}")
            self._end(fresh)
            trace = worker.trace()
        except Exception as exc:  # noqa: BLE001 - a bar-side tool failure is never the candidate's
            raise _Verdict(self._bar_unavailable(lane, checks, f"the fresh-worker re-measure failed: {exc}", record))
        finally:
            self._stop([fresh])
        if trace.flydsl_code_objects is not None and fresh.index and self.task.settings["timing"]["compile_cache"]:
            # the bar side's caches are shared with its correctness worker, which compiled the kernel: a fresh
            # process loads it from the cache, and its own compile record may hold nothing
            admitted = self.compiled.get(lane.side, frozenset())
            trace = dataclasses.replace(trace, flydsl_code_objects=trace.flydsl_code_objects | admitted)
        if trace.flydsl_code_objects is not None:
            self.compiled[lane.side] = self.compiled.get(lane.side, frozenset()) | trace.flydsl_code_objects
        try:
            judged = attribution.judge_all(trace, self.rules, marker=MARKER, expected=len(fresh.calls),
                                           harness=fresh.harness, attribute=True)
        except attribution.TraceError as exc:
            raise _Verdict(self._bar_unavailable(lane, checks, f"the fresh-worker re-measure's trace: {exc}", record))
        problems = attribution.violations(judged)
        if problems:
            raise _Verdict(self._bar_unavailable(lane, checks, f"{problems[0]} (after a fresh-worker re-measure)",
                                                 record))
        return {position: dataclasses.replace(verdict, index=position)
                for (position, _), verdict in zip(plan, judged) if position is not None}

    def _outside(self, traces: Sequence[tuple[Lane, attribution.Trace]], checks: dict) -> None:
        """The harness's GPU work outside the candidate's call windows, read from its worker's trace
        (`attribution.outside`), where the candidate's code cannot reach it: code in the worker's process can stop the
        flush, or compute its outputs between the call and the dump. Before every flushed call the candidate's worker
        must have run a full flush like the one in its first fence (`attribution.flush_missing`); and before every
        call that the bar's worker of the same task layer (the launch side, in the same lane) also ran right after the
        same call, the same work: as many kernels, copies and bytes copied each way (`attribution.footprint`). Any
        difference is the candidate's capability violation. `checks.outside` counts what was checked."""
        record = checks.setdefault("outside", {"flushes": 0, "compared": 0})
        lanes: dict[int, dict[str, tuple[Lane, attribution.Trace]]] = {}
        for lane, trace in traces:
            lanes.setdefault(lane.index, {})[lane.side] = (lane, trace)
        for index in sorted(lanes):
            sides = lanes[index]
            if "candidate" not in sides:
                continue
            try:
                found = {side: (lane, attribution.outside(trace, MARKER, lane.harness))
                         for side, (lane, trace) in sides.items()
                         if side in ("candidate", "production")}
            except attribution.TraceError as exc:
                raise _Verdict(self.receipt("unscorable", f"trace: {exc}", checks=checks))
            for side, (lane, laid) in found.items():
                if len(laid.before) != len(lane.requests):
                    raise _Verdict(self.receipt("unscorable", f"trace: {side}: {len(laid.before)} call windows, "
                                                              f"{len(lane.requests)} calls asked for", checks=checks))
            why = self._flushed(*found["candidate"], record)
            if why is None and "production" in found:
                why = self._same_work(found["candidate"], found["production"], record)
            if why:
                record["why"] = why
                raise _Verdict(self.receipt("capability_violation", f"outside the call windows, {why}", checks=checks))

    @staticmethod
    def _flushed(lane: Lane, laid: attribution.Outside, record: dict) -> str | None:
        """Why a flushed call of the candidate's lane was not preceded by a full flush, or None."""
        for (request, flushed), work in zip(lane.requests, laid.before):
            if not flushed:
                continue
            record["flushes"] += 1
            why = attribution.flush_missing(work, laid.reference)
            if why:
                return f"before {request} the candidate's worker ran {why}"
        return None

    def _same_work(self, mine: tuple[Lane, attribution.Outside], theirs: tuple[Lane, attribution.Outside],
                   record: dict) -> str | None:
        """Why the candidate's worker ran other work than the bar's before a call both ran after the same call, or
        None."""
        (lane, laid), (bar, bar_laid) = mine, theirs
        position = {request: index for index, (request, _) in enumerate(bar.requests)}
        remeasured = {index for index, (request, _) in enumerate(bar.requests) if request in self.remeasured}
        for index, (request, _) in enumerate(lane.requests):
            other = position.get(request)
            if other is None:
                continue
            if other in remeasured or other - 1 in remeasured:
                # the bar's trace around a re-measured call is defective (its window held no FlyDSL dispatch): what
                # it shows before that call, or before the call after it, is no base for the candidate's footprint
                continue
            previous = lane.requests[index - 1][0] if index else None
            if (bar.requests[other - 1][0] if other else None) != previous:
                continue
            record["compared"] += 1
            graph = self.task.is_graph(shape_of(request))
            found = attribution.footprint(laid.before[index], graph=graph)
            expected = attribution.footprint(bar_laid.before[other], graph=graph)
            if found != expected:
                return (f"before {request} the candidate's worker ran {attribution.described(found)}, and the bar's "
                        f"worker {attribution.described(expected)} before the same call")
        return None

    def _intact(self, checks: dict) -> None:
        """What the baselines load is what it was before any candidate code ran, or the evaluation is unscorable."""
        now = self.gates.need("baselines")()
        changed = sorted(path for path in set(self.baselines) | set(now) if self.baselines.get(path) != now.get(path))
        record = checks.setdefault("baseline_tree", {
            "roots": sorted({path.split("/", 1)[0] for path in self.baselines}), "files": len(self.baselines),
            "checked": 0, "changed": []})
        record["checked"] += 1
        if changed:
            record["changed"], record["count"] = changed[:20], len(changed)
            raise _Verdict(self.receipt(
                "unscorable", f"the baseline tree changed during the evaluation: {', '.join(changed[:3])}", checks=checks))


    def _timing(self, timed: Sequence[str], checks: dict) -> None:
        """`timing.pairs` alternating pairs of fresh processes (AB, BA, ...). In each pair each side's process runs
        alone (`timing.solo`: on MI355X the process that opened the GPU first runs a one-workgroup kernel some 15%
        slower while another holds it) and runs every timed shape through `_loop`. The baselines' files are checked
        before the first pair and after each.

        A worker-reported accelerator/HIP runtime failure during a timing call is a device failure of that process, not
        a wrong output (F318): the group's processes are replaced by fresh ones drawing fresh seeds (`_retry_block`)
        and its timed shapes run again; a recovered retry is kept in `checks.timing_retry`, and only a second failure
        is `accelerator_failure` on the candidate or `bar_unavailable` on a bar side (`unscorable`, never `incorrect`).
        A wrong output or a child that dies stays the side's failed check (D3)."""
        oracle = self.oracle()
        counts = {purpose: {"run": 0, "failed": 0} for purpose in ("warmup", "timed")}
        checks["warmup_calls"], checks["timed_calls"] = counts["warmup"], counts["timed"]
        settings = self.task.settings["timing"]
        solo = settings["solo"]
        pairs = int(settings["pairs"])
        self._intact(checks)
        for pair, order in enumerate(stats.abba(pairs)):
            for group in self._groups(order, pair, solo):
                started = self.clock()
                seed_block = pair
                retry: dict | None = None
                while True:
                    lanes = self._lanes(1 + pair, timed, checks, sides=group, flip=pair % 2 == 1)
                    if not lanes:
                        break
                    try:
                        self._time_group(lanes, group, pair, timed, oracle, counts, checks, seed_block)
                    except WorkerFailed as exc:
                        if not self._timing_accelerator(exc):
                            raise
                        attempt = self._timing_attempt(exc, 1 if retry is None else 2)
                        if retry is not None:
                            # The fresh process failed the same way: the device failure is the run's verdict, with
                            # both attempts kept (F318).
                            retry["attempts"].append(attempt)
                            raise _Verdict(self.receipt("unscorable", self._timing_failed(exc, retry, checks),
                                                        checks=checks))
                        retry = {"side": getattr(exc, "side", None) or "candidate", "lane": 1 + pair,
                                 "shape": attempt.get("shape"), "request": attempt.get("request"),
                                 "seed": attempt.get("seed"), "seed_block": self._retry_block(pair, pairs),
                                 "attempts": [attempt]}
                        for lane in lanes.values():
                            lane.replaced = True
                        self._stop(lanes.values(), unwinding=False)
                        seed_block = retry["seed_block"]
                        continue
                    break
                if not lanes:
                    continue
                if retry is not None:
                    checks.setdefault("timing_retry", []).append({**retry, "ok": True})
                for lane in lanes.values():
                    self._end(lane)
                key = "+".join(sorted(lanes))
                self.group_s[key] = self.group_s.get(key, 0.0) + self.clock() - started
            self._intact(checks)
        checks["recheck"] = {"timed": self.recheck}
        checks["sampling"] = self._sampling()

    def _time_group(self, lanes: dict[str, Lane], group: Sequence[str], pair: int, timed: Sequence[str], oracle,
                    counts: dict, checks: dict, seed_block: int) -> None:
        """One timing group's shape loops: each timed shape, each side of the group that serves it, through `_loop`
        (a bar side's failed check drops that shape, `_Dropped`). A retry calls this again on fresh lanes with a fresh
        `seed_block` (F318)."""
        for shape in timed:
            for side in [side for side in group if side in lanes and self.serves(side, shape)]:
                try:
                    self._loop(lanes, oracle, side, shape, pair, counts, checks, seed_block=seed_block)
                except _Dropped as item:
                    self.drop(item.shape, item.why, checks, side=item.side, call=item.call, what=item.what,
                          seed=item.seed, sample_seed=item.sample_seed, worst=item.worst)

    @staticmethod
    def _retry_block(pair: int, pairs: int) -> int:
        """The request block a timing retry draws its fresh seeds from: past the pair's own blocks (0..pairs-1), so a
        fresh process never repeats the failed call's inputs (F318, D11)."""
        return pairs + pair

    @staticmethod
    def _timing_accelerator(exc: BaseException) -> bool:
        """Whether a timing-loop failure is a worker-reported accelerator/HIP runtime failure of its process (F318):
        `WorkerFailed` kind `error` whose message names `AcceleratorError`/`HIP error:`. A wrong output is a `_Verdict`
        and a child that dies is kind `crash`: neither is retried here (D3)."""
        return (isinstance(exc, WorkerFailed) and exc.kind == "error" and accelerator_failure(exc)
                and getattr(exc, "side", None) is not None)

    @staticmethod
    def _timing_attempt(exc: Exception, attempt: int) -> dict:
        """One timing-call attempt's failure: its kind, the call it was running (request, shape, call index, seed,
        sample seed) and the child's own exit, traceback and log tail where its handle kept them (F318)."""
        diagnostic = dict(getattr(exc, "diagnostic", None) or {})
        diagnostic.setdefault("reason", str(exc))
        diagnostic.setdefault("exit", None)
        diagnostic.setdefault("traceback", "")
        diagnostic.setdefault("log_tail", "")
        if "command" not in diagnostic and diagnostic.get("request") is not None:
            diagnostic["command"] = {"op": "run", "request": {"id": diagnostic["request"]}}
        return {"attempt": attempt, "side": getattr(exc, "side", None), "kind": getattr(exc, "kind", "error"),
                **diagnostic}

    def _timing_failed(self, exc: Exception, retry: dict, checks: dict) -> str:
        """The receipt reason, and the receipt/result.json record, of a timing accelerator failure that a fresh process
        repeated (F318): the candidate's is `accelerator_failure`, a bar side's `bar_unavailable`; both are `unscorable`
        (a device failure is not a wrong output, D3) with both attempts kept."""
        side = getattr(exc, "side", None) or retry.get("side") or "candidate"
        attempts = [dict(item) for item in retry["attempts"]]
        first = attempts[0].get("reason") or ""
        if candidate_code(side):
            checks["accelerator_failure"] = {"side": side, "shape": retry.get("shape"),
                                             "request": retry.get("request"), "reason": str(exc),
                                             "attempts": attempts}
            return (f"accelerator_failure: the candidate failed while running {first}; "
                    f"a fresh process failed again: {exc}")
        checks["bar_unavailable"] = {"side": side, "shapes": [retry.get("shape")], "reason": str(exc),
                                     "attempts": attempts}
        return (f"bar_unavailable: the {self.side_name(side)} failed while running {first}; "
                f"a fresh process failed again: {exc}")

    def _groups(self, order: Sequence[str], pair: int, solo: bool) -> list[list[str]]:
        """The sides of one pair, in the order they run, grouped by the workers alive at once: every side together
        without `timing.solo`; with it the candidate alone and each bar side alone (production's launch side, its
        external sides, and in a validation run their replicas), in reverse order on odd pairs, so a bar and its replica
        alternate like the candidate and the bars do."""
        groups: list[list[str]] = []
        for kind in order:
            if kind == "candidate":
                groups.extend([side] for side in self.sides if candidate_code(side))
                continue
            split = [[side] for side in self.sides if is_own(side)]
            groups.extend(split if pair % 2 == 0 else split[::-1])
        return groups if solo else [[side for group in groups for side in group]]

    def _block_requests(self, shape: str, pair: int,
                        seed_block: int | None = None) -> tuple[list[Request], list[Request]]:
        """A shape's calls in one process of pair `pair`: its warmup calls, and the timed calls its loop may run (at
        most `timing.max_calls`), in order. Every side of the pair gets the same requests. `seed_block` draws a retried
        process's fresh inputs (`_retry_block`, F318) while the pair's spans stay keyed by `pair`."""
        block = pair if seed_block is None else seed_block
        warmup = self.requests("warmup", shape, int(self.task.settings["timing"]["warmup_calls"]), block=block)
        timed = self.requests("timed", shape, int(self.task.settings["timing"]["max_calls"]), block=block)
        return warmup, timed

    def _loop(self, lanes: dict[str, Lane], oracle, side: str, shape: str, pair: int, counts: dict,
              checks: dict, seed_block: int | None = None) -> None:
        """One side's calls of one shape in one process (RULES D7, D8): the warmup calls, each checked whole, then GPU
        MODE 2026's loop of timed calls, each on fresh inputs and checked whole: at least `min_calls` and at most
        `max_calls`, stopping once the standard error of the kept samples' mean is under `rel_err` of it, their GPU time
        reaches `kernel_s`, or the shape's calls here took `wall_s`. A sample is the worker's event time of the call,
        for this rule only (the score reads the call's span from the trace). GPU MODE has no clock rule: every sample
        the stop rule sees is kept."""
        settings = self.task.settings["timing"]
        lane = lanes[side]
        warmup, timed = self._block_requests(shape, pair, seed_block)
        began = self.clock()
        for request in warmup:
            result = self._checked(lanes, oracle, side, request, "warmup", pair)
            self._judged(lanes, oracle, side, request, result, pair, counts, checks)
        least, most = int(settings["min_calls"]), int(settings["max_calls"])
        kept: list[float] = []
        record = {"calls": 0, "kept": 0, "stop": "max_calls"}
        for request in timed[:most]:
            result = self._checked(lanes, oracle, side, request, "timed", pair)
            self._judged(lanes, oracle, side, request, result, pair, counts, checks)
            online, position = lane.online[-1], len(lane.calls) - 1
            record["calls"] += 1
            lane.kept[position] = True
            record["kept"] += 1
            event = online.get("event_us")
            if isinstance(event, (int, float)) and event > 0:
                kept.append(float(event))
            if self.clock() - began >= float(settings["wall_s"]):
                record["stop"] = "wall_s"
                break
            if record["kept"] >= least and len(kept) >= 2:
                if stats.rel_err(kept) < float(settings["rel_err"]):
                    record["stop"] = "rel_err"
                    break
                if sum(kept) >= float(settings["kernel_s"]) * 1e6:
                    record["stop"] = "kernel_s"
                    break
        if kept:
            record["event_mean_us"] = round(statistics.fmean(kept), 4)
            record["event_rel_err"] = round(stats.rel_err(kept), 6) if len(kept) >= 2 else None
        self.loops.setdefault(shape, {}).setdefault(side, {})[pair] = record

    def _sampling(self) -> dict:
        """`checks.sampling`: per side, its loops (one per shape and process) and timed calls, why the loops stopped,
        and the loops that kept fewer than `min_calls` samples."""
        least = int(self.task.settings["timing"]["min_calls"])
        out: dict[str, dict] = {}
        for shape, sides in self.loops.items():
            for side, pairs in sides.items():
                found = out.setdefault(side, {"loops": 0, "calls": 0, "kept": 0, "stop": {}, "short": []})
                for pair, record in pairs.items():
                    found["loops"] += 1
                    for key in ("calls", "kept"):
                        found[key] += record[key]
                    found["stop"][record["stop"]] = found["stop"].get(record["stop"], 0) + 1
                    if record["kept"] < least:
                        found["short"].append({"shape": shape, "pair": pair, "kept": record["kept"]})
        return out

    def _judged(self, lanes: dict[str, Lane], oracle, side: str, request: Request, result: Check, block: int,
                counts: dict, checks: dict) -> None:
        """Count one timing-pair check; a failed one ends the evaluation, the baselines judged first."""
        purpose = request.request_id.split(":", 1)[0]
        counts[purpose]["run"] += side == "candidate"
        if result.ok:
            self.passed.add((side, request.request_id))
            return
        counts[purpose]["failed"] += side == "candidate"
        if is_external(side):
            raise _Dropped(request.shape, result.reason, side=side, call=result.request_id, what=f"{purpose} call",
                           seed=result.seed, sample_seed=result.sample_seed, worst=result.worst)
        if candidate_code(side):
            self._baselines_first(lanes, oracle, request, purpose, block, checks)
        raise self._wrong(side, request, result, f"{purpose} call", checks)

    def _timed_calls(self, checks: dict) -> tuple[dict[str, dict], dict[str, set]]:
        """End the timing pairs' workers and read their traces: per side, shape and pair, the spans (ns) of the timed
        calls the loop kept (`_loop`); and per shape the kernels its external bar dispatched. Attribution is settled
        here, and the advisories beside it (`code_objects`, `host_us`, `cost`).

        A call's time is its span (`attribution.judge_all`): its first dispatch's raw start to its last dispatch's
        end, gaps between the call's kernels included; early work is timed, never hidden."""
        spans: dict[str, dict] = {side: {} for side in self.sides}
        kernels: dict[str, set] = {}
        specializations: dict[str, set] = {}
        cost: dict[str, dict] = {}
        judged = self._attribute([lane for lane in self.lanes
                                  if lane.index and lane.index != CONCURRENCY_LANE and not lane.replaced], checks)
        for lane, verdicts in judged:
            groups: dict[tuple, list] = {}
            for position, ((purpose, shape, block, _), verdict) in enumerate(zip(lane.calls, verdicts)):
                if purpose != "timed" or lane.index >= 100:
                    continue
                groups.setdefault((shape, block), []).append((lane.kept.get(position, False), verdict))
                profile = self.call_profile.setdefault(shape, {}).setdefault(
                    lane.side, {"span_ns": [], "busy_ns": [], "dispatches": []})
                profile["span_ns"].append(round(verdict.span_ns))
                profile["busy_ns"].append(round(verdict.busy_ns))
                profile["dispatches"].append(len(verdict.intervals))
                spent = cost.setdefault(lane.side, {"calls": 0, "span_s": 0.0})
                spent["calls"] += 1
                spent["span_s"] += verdict.span_ns / 1e9
                if lane.side == "candidate":
                    specializations.setdefault(lane.side, set()).update(verdict.kernels)
                if is_external(lane.side):
                    kernels.setdefault(shape, set()).update(verdict.kernels)
                    if not verdict.kernels:
                        self.drop(shape, "it dispatched no kernel", checks, side=lane.side, call=f"in pair {block}",
                                  what="a timed call")
            for (shape, block), items in groups.items():
                spans[lane.side].setdefault(shape, {})[block] = [verdict.span_ns for keep, verdict in items if keep]
        checks["attribution"] = {"foreign": []}
        # advisory: distinct FlyDSL kernels (code object and symbol) the timed calls of the timed shapes dispatched
        checks["code_objects"] = {side: len(found) for side, found in specializations.items()}
        checks["cost"] = {side: {"calls": item["calls"], "span_s": round(item["span_s"], 3)}
                          for side, item in cost.items()}
        self._host_advisory(list(self.task.timed_shapes), checks)
        return spans, kernels

    def _shape_row(self, shape: str, spans: Mapping[str, dict]) -> tuple[dict, dict[str, float]]:
        """One timed shape's receipt row and, per side, its time (us): the mean over its processes of each process's
        mean kept span (`pairs_us`, by pair; `samples`, the spans each process kept). `median_us` and
        `mean_over_median` sit beside it as diagnostics, never gates: the score is the mean (D3), every sample is
        kept (D8), and a single slow sample can inflate it (F213)."""
        pairs = int(self.task.settings["timing"]["pairs"])
        row: dict = {"shape": shape, "kind": "timed", "exec_mode": "cold-graph" if self.task.is_graph(shape) else
                     "cold-eager", "t_us": {}, "median_us": {}, "mean_over_median": {}, "pairs_us": {},
                     "samples": {}}
        times: dict[str, float] = {}
        for side in self.sides:
            if not self.serves(side, shape):
                continue
            found = (spans.get(side) or {}).get(shape) or {}
            means = [statistics.fmean(found[pair]) / 1000 for pair in range(pairs) if found.get(pair)]
            if not means:
                continue
            times[side] = statistics.fmean(means)
            kept = [value / 1000 for pair in range(pairs) for value in (found.get(pair) or ())]
            median = statistics.median(kept)
            row["t_us"][side] = round(times[side], 4)
            row["median_us"][side] = round(median, 4)
            row["mean_over_median"][side] = round(times[side] / median, 4) if median > 0 else None
            row["pairs_us"][side] = [round(value, 4) for value in means]
            row["samples"][side] = [len(found.get(pair) or ()) for pair in range(pairs)]
        self.block_times[shape] = row["pairs_us"]
        return row, times

    def _bars_record(self) -> dict | None:
        if not self.bars:
            return None
        return {**self.bars.summary(), **({"degraded": dict(self.degraded)} if self.degraded else {}),
                **({"dropped": {k: v for k, v in self.dropped.items() if k not in self.degraded}}
                   if set(self.dropped) - set(self.degraded) else {})}

    def _score(self, timed: Sequence[str], checks: dict) -> Receipt:
        """Scores the submission (RULES D3): per timed shape, each side's time is the mean over its processes of each
        process's mean kept span; the shape's speedup is the bar's time over the candidate's, and the score is the
        geometric mean of the speedups over every timed shape. A timed shape whose bar did not run makes the
        evaluation unscorable (a calibration run leaves it unjudged). In a validation run (`replicas`) each bar side's
        replica is timed too: the row's `aa` is the bar's time over its replica's, and the receipt's `speedup.aa` their
        geometric mean (the task's A/A reading)."""
        spans, kernels = self._timed_calls(checks)
        rows: list[dict] = []
        speedups: list[float] = []
        readings: list[float] = []
        unjudged: dict[str, str] = {}
        for shape in timed:
            row, times = self._shape_row(shape, spans)
            side = self._bar_row(shape, row, times, kernels)
            rows.append(row)
            if side is None or row.get("speedup") is None:
                if side is not None:
                    row.update(unjudged="no_samples", unjudged_reason="a side kept no timed sample")
                unjudged[shape] = str(row.get("unjudged_reason") or "the bar did not run")
                if self.calibrate or self.diagnostic:
                    continue
                return self.receipt(
                    "unscorable", f"timing: the bar of the timed shape {shape} did not run or kept no sample "
                                  f"({row.get('unjudged_reason')}): no score over fewer shapes",
                    checks=checks, per_shape=rows, bars=self._bars_record())
            speedups.append(row["speedup"])
            if row.get("aa"):
                readings.append(row["aa"])
        if unjudged and self.diagnostic:
            return self.receipt(
                "unscorable", "timing: no bar for " + "; ".join(f"{shape} ({why})" for shape, why in unjudged.items())
                + ": the candidate was timed; the official score stays unscorable (no score over fewer shapes)",
                checks=checks, per_shape=rows, bars=self._bars_record())
        if not speedups:
            return self.receipt("unscorable", "timing: no timed shape was judged", checks=checks, per_shape=rows,
                                bars=self._bars_record())
        pairs = int(self.task.settings["timing"]["pairs"])
        score = stats.geomean(speedups)
        speedup = {"geomean": score, "shapes": len(speedups), "pairs": pairs}
        if readings:
            speedup["aa"] = stats.geomean(readings)
            speedup["aa_shapes"] = len(readings)
        reasons = [f"speedup {score:.4f}x vs bar (geometric mean over {len(speedups)} of {len(timed)} timed shapes, "
                   f"{pairs} process pair(s))"]
        if readings:
            reasons.append(f"A/A (the bar against itself) {speedup['aa']:.4f}x")
        remeasured = sum(len(record.get("calls") or ()) for record in checks.get("attribution_remeasure") or ())
        if remeasured:
            reasons.append(f"{remeasured} bar call(s) re-measured in a fresh process after a trace window held no "
                           f"FlyDSL dispatch")
        retried = len(checks.get("timing_retry") or ())
        if retried:
            reasons.append(f"{retried} timing group(s) re-timed in fresh processes with fresh seeds after a worker's "
                           f"accelerator/HIP runtime failure")
        if self.calibrate:
            reasons.append("a calibration run: the starting code against the bars, not a score")
        elif not self.isolated():
            reasons.append(UNISOLATED)
        return self.receipt("scored", "; ".join(reasons), checks=checks, per_shape=rows, speedup=speedup,
                            bars=self._bars_record())

    def _bar_row(self, shape: str, row: dict, times: Mapping[str, float], kernels: Mapping[str, set]) -> str | None:
        """The bar side of one shape, written into `row` with the candidate's speedup over it (`speedup`: the bar's
        time over the candidate's), who set the bar (`bar_expected`: the entry's `set_by`; `launch_from` for a launch
        bar), whether the bar is the starting code itself (`same_code`) and, with replicas, the bar against its replica
        (`aa`); None where the shape is unjudged (its bar side did not run or failed)."""
        entry = (self.bars.entries.get(shape) if self.bars else None) or {}
        bar = entry.get("bar") or {}
        if bar.get("set_by"):
            row["bar_expected"] = bar["set_by"]
        if bar.get("side") == "launch" and entry.get("launch_from"):
            row["launch_from"] = entry["launch_from"]
        if same_code(entry):
            row["same_code"] = True
        if shape in self.unjudged:
            row.update(bar_side=None, unjudged="bar_unjudged", unjudged_reason=self.unjudged[shape])
            return None
        if shape in self.starter_failed:
            row.update(bar_side=None, unjudged="starter_failed", unjudged_reason=self.starter_failed[shape])
            return None
        frozen = self._frozen_side(shape)
        if frozen is None:
            row.update(bar_side=None, unjudged="bar_unjudged", unjudged_reason="the bars file names no bar here")
            return None
        if frozen not in times or (is_external(frozen) and shape in self.dropped):
            why = self.degraded.get(shape) or self.dropped.get(shape) or f"the bar side {frozen} did not run"
            row.update(bar_side=None, unjudged="bar_dropped", unjudged_reason=why)
            return None
        row["bar_side"] = frozen
        if times.get("candidate"):
            row["speedup"] = times[frozen] / times["candidate"]
        if times.get(frozen + "_replica"):
            row["aa"] = times[frozen] / times[frozen + "_replica"]
        if is_external(frozen):
            row["bar_kernels"] = sorted(kernels.get(shape, ()))
        return frozen


def shape_of(request_id: str) -> str:
    return request_id.split(":")[1] if request_id.count(":") >= 2 else "*"


def check_worst(item: Check) -> float:
    """A check's worst error over its bound, where a failed check counts at least as a failure: a non-finite or missing
    worst, or a failed check without a measure (a non-finite output, a missing output), is inf (1e300)."""
    worst = float(item.worst)
    if not math.isfinite(worst) or (not item.ok and worst <= 1.0):
        return 1e300
    return worst


def worst_by_shape(results: Sequence[Check]) -> dict[str, dict[str, float]]:
    """Per side, per shape: the largest error relative to its bound, the tolerance margin; a failed check without a
    measure counts as inf (`check_worst`), never dropped."""
    out: dict[str, dict[str, float]] = {}
    for item in results:
        shape = shape_of(item.request_id)
        bucket = out.setdefault(item.side, {})
        bucket[shape] = max(bucket.get(shape, 0.0), check_worst(item))
    return out
