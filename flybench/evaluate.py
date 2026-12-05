"""The evaluator driver: trusted, CPU-only, and the only place a verdict is formed.

Process model. The candidate runs only inside a candidate worker process; GPU times come only from that worker's
rocprofv3 kernel trace; the fp64 reference runs only in the oracle process, and only for inputs whose outputs every
worker has already produced. The driver never imports torch, FlyDSL, `kernels.*` or candidate code.

Calls. A worker gets one call at a time: the seed of a call reaches it only after the oracle has checked the previous
call's outputs, warmup calls included. Only the candidate and the bars run: on each shape the faster of
production's kernel (its launch on the task's FlyDSL code, or its own kernel in its environment) and the task's
starting code at its default launch, as frozen in the bars file. On every input a bar runs, the bar is judged before
the candidate: an input the bar fails never makes the candidate incorrect. A held-out shape whose bar fails is set
aside; a public timed shape whose bar fails makes the task `baseline_broken` (out of N), and one whose bar cannot run
here (its environment missing or unproven) makes the evaluation unscorable: never scored over fewer timed shapes.
Candidate code runs only in isolated processes (`flybench/sandbox.py`).

Timing. After the correctness pass, every timed shape inside the declared dispatch range D runs in paired ABBA blocks
(`timing.pairs`), each half of a pair in fresh worker processes; a timed shape outside D routes to production and is
not timed. The task's execution mode decides each call: `cold-graph` (decode kernels that read weights or a KV cache)
reads a 512 MiB flush buffer, then captures the call in a HIP graph and replays it once; `cold-eager` (prefill kernels
that read weights) reads the flush buffer before an eager call; `fresh-eager` (activation-only kernels: norms,
reductions) writes the call's inputs right before it and does not flush. A shape whose bar runs in
less than `timing.batch_target_us` (outside graph replay) is timed as windows of calls back to back, each call on its
own inputs. A call's time is its span in the trace (first kernel start to last kernel end); a window's is the mean
of its calls' spans. Every
timed call outside a window is checked against the reference, and `timing.batch_checked` calls of each window drawn
from the secret (the same ones for every side); every call of a batched window must dispatch the same FlyDSL kernels
as the block's first call, so no call can reuse another's work. Before timing, the node-health gate compares the bars'
times in the correctness pass with the release's reference times; the candidate's extra device memory over the bar's
call is capped on every timed shape and every held-out shape in D. Advisories beside the score (never gates): each
timed shape's compile time, the FlyDSL kernels the candidate dispatched, its extra device memory and, under eager
timing, the host-side time of its timed calls (`host_us`).

Attribution. Only code objects the candidate's FlyDSL compile produced may run in a candidate call; a host sync, a
second stream or any other process's kernel is caught in the trace. What the baselines load is hashed before any
candidate code runs and after every timing pair.

Scoring rules (`Evaluation._score`, `_gate`):

1. Each shape's bar is frozen offline in the task's bars file: the faster of production's dispatch at its pin (its
   launch on the task's FlyDSL code, or its own kernel) and the starting code at its default launch, under the same
   execution mode and the same bound as the candidate. A
   public timed shape whose bar cannot run is never scored against a softer bar nor dropped from K: the evaluation is
   unscorable (`baseline_broken` where the bar failed a check).
2. A submission is a patch and the dispatch range D it declares (`flybench/dispatch.py`; the whole task by default).
   Per pair p and judged timed shape i, r = log(t_bar / t_candidate) inside D and 0 outside; y_p is the mean of r
   over the K judged timed shapes, and the speedup is exp(mean y) with a 95% t-interval over the pairs.
3. A counted win requires: the interval's lower bound clears 1 + `scoring.margin` (0.02); the held-out shapes inside
   D (at least one; interpolated where fewer than two real ones lie there) clear the same bound, their y_p the mean
   over them; and no shape inside D, timed or held out, has an upper bound below 1 - margin. The task score is the
   speedup if counted, else 1. Without a held-out pool the run is unofficial: the timed shapes are scored, the gate
   is not run, and the submission never counts.
4. Determinism: on every timed shape the candidate runs twice more on one input set and every repeat is checked;
   where the task states `bitwise` and the bar writes the same bytes each time, the candidate must too.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import math
import os
import random
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from . import attribution, paths, sandbox, stats
from .bars import Bars, external_sides, is_external, is_twin, role
from .dispatch import Dispatch
from .catalog import Task
from .score import UNOFFICIAL, Receipt

MARKER = "spin_kernel"
#: The dump limit: every output of every checked call is dumped and checked whole.
WHOLE_ELEMENTS = 1 << 62
#: Same-seed repeats of every timed shape's first trial (the determinism check).
REPEATS = 3
_ASIDE = re.compile(r"^the (\S+) baseline fails ")


def aside_why(side: str, what: str, reason: str) -> str:
    """A `checks.set_aside` entry: which baseline failed which call, and how (in a calibration run, the starting code
    as the candidate may set a held-out shape aside too)."""
    if side == "candidate":
        return f"the starting code fails {what}: {reason}"
    return f"the {side} baseline fails {what}: {reason}"


def aside_side(why: str) -> str | None:
    """The side a `checks.set_aside` entry (`aside_why`) names."""
    found = _ASIDE.match(str(why))
    return found.group(1) if found else None


def baseline_failure(side: str, shape: str, call: str, what: str, reason: str, *, public: bool) -> dict:
    """A `checks.baseline_failure` entry: which baseline failed which call on which shape, and how.

    `public` is whether the shape is one of the task's public timed shapes: the shapes its score is made of. A
    held-out shape a baseline fails is set aside and costs nothing; a public one that a baseline fails is the task's
    own defect (`baseline_broken`: out of N, never the candidate's failure).
    """
    return {"side": side, "shape": shape, "call": call, "what": what, "reason": reason, "public": bool(public)}


def broken_baseline(receipt, task: Task) -> dict | None:
    """The baseline failure that makes `receipt` `baseline_broken`, or None: a side that is not the candidate failed
    a call on one of the task's public timed shapes."""
    found = (getattr(receipt, "checks", None) or {}).get("baseline_failure")
    if not isinstance(found, dict) or found.get("side") == "candidate" or not found.get("shape"):
        return None
    if found["shape"] not in task.timed_shapes:
        return None
    return {**found, "public": True}


def is_own(side: str) -> bool:
    """A bar side: a launch bar (the task's FlyDSL code at its frozen launch), or production's own kernel (or their
    twins)."""
    return role(side) == "production" or is_external(side)


def full_limit(task: Task, purpose: str) -> int:
    """The largest output a call dumps whole: every output of every checked call is checked whole."""
    return WHOLE_ELEMENTS


class NotWired(RuntimeError):
    """A stage this evaluation needs has no implementation installed."""


class WorkerFailed(RuntimeError):
    """A worker answered, and the answer was a failure of the code it runs."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class Secrets:
    master: bytes
    #: The evaluator seed the run was pinned to (`None`: fresh per evaluation).
    seed_value: str | None = None

    #: A run may pin every correctness and timing seed (`FLYBENCH_EVALUATOR_SEED`, or a file named by
    #: `FLYBENCH_EVALUATOR_SEED_FILE`): calibration and a re-run then draw the same shapes and inputs. Unset, the
    #: master is fresh `os.urandom`, as every scored evaluation runs.
    SEED_ENV = "FLYBENCH_EVALUATOR_SEED"
    SEED_FILE_ENV = "FLYBENCH_EVALUATOR_SEED_FILE"

    @classmethod
    def draw(cls) -> "Secrets":
        seed = os.environ.get(cls.SEED_ENV)
        if not seed and os.environ.get(cls.SEED_FILE_ENV):
            try:
                seed = Path(os.environ[cls.SEED_FILE_ENV]).read_text().strip() or None
            except OSError:
                seed = None
        return cls(hashlib.sha256(seed.encode()).digest() if seed else os.urandom(32), seed or None)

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
    threads: int = 8,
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
    worker's of the same side.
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
        "OMP_NUM_THREADS": str(threads),
        "XDG_CACHE_HOME": str(cache),
        # aiter merges its tuned tables into $TMPDIR/aiter_configs: each worker its own, so no side reads the tables
        # another merged (an external environment's aiter at another pin, a candidate's edited rows).
        "TMPDIR": str(scratch / "tmp"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
        "FLYDSL_RUNTIME_CACHE_DIR": str(flydsl / "flydsl"),
        # An aiter tree's JIT outputs stay in the side's own cache, so no side reuses another's; a side's timing
        # workers load its correctness worker's, as FlyDSL's launchers (each would otherwise rebuild aiter's core
        # module, some 20 s a worker).
        "AITER_JIT_DIR": str(flydsl / "aiter-jit"),
        "FLYDSL_AUTOTUNE_CACHE_DIR": str(flydsl / "autotune"),
        "FLYDSL_RUNTIME_ENABLE_CACHE": "1" if persistent_cache else "0",
        "FLYDSL_RUNTIME_RUN_ONLY": "0",
        "FLYDSL_COMPILE_OPT_LEVEL": "2",
        "PYTORCH_TUNABLEOP_ENABLED": "0",
    }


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
    reference_sweep: bool = False,
    graph: bool = False,
) -> list[str]:
    """A worker's command line: the isolated interpreter (`flybench/sandbox.py`) under the profiler, its import path
    `path` an argument rather than a `PYTHONPATH`."""
    return [
        rocprof,
        "--kernel-trace",
        "--memory-copy-trace",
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
        *(["--reference-sweep"] if reference_sweep else []),
        *(["--graph"] if graph else []),
    ]


@dataclass(frozen=True)
class Request:
    """One call a worker makes: which shape, which distribution, which secret seed.

    `sample_seed` picks the checked elements of an output too large to dump
    whole; the worker learns it only after the call. A call without `flush`
    (an activation-only task's) reads inputs written right before it, as a
    kernel reads the activation the kernel before it wrote.
    """

    request_id: str
    shape: str
    distribution: str
    seed: int
    sample_seed: int = 0
    full_limit: int = 1 << 26
    flush: bool = True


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
    #: sha256 of the side's output bytes, for a request whose check asks for it (`_determinism`); "" otherwise.
    digest: str = ""


class Worker(Protocol):
    """`prepare` compiles between the two fences; `call` runs one marked call and dumps its outputs."""

    side: str

    def prepare(self, shapes: Sequence[str], distributions: Sequence[str]) -> None: ...

    def call(self, request: Request) -> None: ...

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

    def need(self, name: str):
        stage = getattr(self, name)
        if stage is None:
            raise NotWired(f"the {name} stage is not wired into this evaluator")
        return stage


@dataclass
class Lane:
    """One worker process and, in order, the windows it was asked to run as (purpose, shape, block, calls), so trace
    windows map back to purposes; a window holds one call unless it is batched."""

    side: str
    index: int
    worker: Worker
    calls: list[tuple[str, str, int, int]] = field(default_factory=list)


class _Verdict(Exception):
    """Unwinds a measurement with the receipt it ends in."""

    def __init__(self, receipt: Receipt):
        super().__init__(receipt.reason)
        self.receipt = receipt


class _SetAside(Exception):
    """Unwinds one shape's timing blocks: a baseline failed a call on a hidden shape, which is set aside."""

    def __init__(self, shape: str, why: str):
        super().__init__(why)
        self.shape, self.why = shape, why


class _Dropped(Exception):
    """Unwinds the external side's blocks of one shape: its kernel failed a check there, so it is no baseline."""

    def __init__(self, shape: str, why: str, *, side: str = "external", call: str = "", what: str = "call"):
        super().__init__(why)
        self.shape, self.why, self.side, self.call, self.what = shape, why, side, call, what


class Evaluation:
    def __init__(
        self,
        task: Task,
        *,
        gates: Gates,
        workers: Callable[[str, int], Worker],
        oracle: Callable[[], Oracle],
        secrets: Secrets,
        drawn_shapes: Sequence[str],
        patch_sha256: str,
        rules: attribution.Rules,
        clock: Callable[[], float] = time.monotonic,
        bars: Bars | None = None,
        unavailable: Mapping[str, str] | None = None,
        hidden_in: Mapping[str, dict] | None = None,
        hidden_info: Mapping[str, Any] | None = None,
        locality: dict | None = None,
        provenance: Mapping[str, Any] | None = None,
        dispatch: Dispatch | None = None,
        reference_us: Mapping[str, float] | None = None,
        interpolated: Sequence[str] = (),
        isolation: Mapping[str, Any] | None = None,
        twins: bool = False,
        calibrate: bool = False,
    ):
        self.task = task
        #: Validation only (`bar_aa`): every production and external bar side also runs as a fresh-process twin in
        #: each timing pair, so the bar can be held to itself. Twins never set a bar.
        self.twins = twins
        #: Validation only (`flybench validate --scenario calibrate`): the starting code is the candidate and every
        #: held-out shape is timed against its bar; a held-out shape the starting code fails is set aside like one a
        #: bar fails, and the receipt holds times, not a score (`_calibration`).
        self.calibrate = calibrate

        #: The task's bars (`flybench/bars.py`): launch bars (the task's FlyDSL code at production's, upstream's or the
        #: starting code's launch) run as the `production` side on the shapes whose bar is one, production's own
        #: kernels as external sides on the shapes whose bar is one, until one of its calls
        #: there fails a check (`dropped`). A shape whose environment is `unavailable` starts out dropped.
        self.bars = bars if bars and bars.entries else None
        self.production = self.bars
        self.production_shapes = frozenset(self.bars.launches) if self.bars else frozenset()
        entries = self.bars.entries if self.bars else {}
        self.unjudged: dict[str, str] = {shape: str(entry["unjudged"]) for shape, entry in entries.items()
                                         if entry.get("unjudged")}
        self.dropped: dict[str, str] = {shape: why for shape, why in (unavailable or {}).items()
                                        if self.bars and shape in self.bars.externals}
        #: Shapes whose production kernel's environment is missing or unproven here: unjudged, and said so.
        self.degraded: dict[str, str] = dict(self.dropped)
        #: Held-out shapes whose external bar a call dropped during this evaluation: unjudged, never scored against
        #: another (on a public timed shape the evaluation is unscorable instead, `drop`).
        self.bar_dropped: dict[str, str] = {}
        self.external_groups: dict[str, frozenset[str]] = {
            side: shapes - set(self.dropped)
            for side, (_, shapes) in (external_sides(self.bars.externals) if self.bars else {}).items()}
        self.gates = gates
        self.workers = workers
        self.oracle = oracle
        self.secrets = secrets
        self.drawn = tuple(drawn_shapes)
        #: Held-out shapes (`flybench/hidden.py`): checked, the first `hidden_timed` of them timed against their
        #: bars; the gate reads them.
        self.pool = {shape: dict(params) for shape, params in (hidden_in or {}).items()}
        #: Held-out shapes the runner interpolated in D (`hidden.interpolate`), fewer than two real ones lying there.
        self.interpolated = frozenset(interpolated)
        self.isolation = dict(isolation) if isolation is not None else sandbox.describe(False, "not wired")
        self.hidden_info = dict(hidden_info) if hidden_info else None
        self.provenance = dict(provenance or {})
        #: The submission's declared dispatch range (`flybench/dispatch.py`); the whole task when none is declared.
        self.dispatch = dispatch or Dispatch()
        #: Per timed shape, its bar's reference time (us) in the release's correctness pass: the node-health gate.
        self.reference_us = dict(reference_us or {})
        #: Per side and shape, the largest device memory (MiB) a correctness call allocated beyond what was allocated
        #: when it started (its workspace).
        self.workspace: dict[str, dict[str, float]] = {}
        #: Per side and shape, the seconds its build (compile) took in the correctness worker.
        self.compile_s: dict[str, dict[str, float]] = {}
        #: Per side and shape, the host-side time (us) of each timed eager call in the timing pairs, as its worker
        #: measured it around the call's launch (an advisory, `host_us`).
        self.host_us: dict[str, dict[str, list[float]]] = {}
        #: Shapes no side runs any more.
        self.unbuilt: set[str] = set()
        #: Per shape, `cold` or `both`.
        self.cache: dict[str, str] = {}
        self.patch_sha256 = patch_sha256
        self.rules = rules
        self.clock = clock
        self.locality = locality
        self.lanes: list[Lane] = []
        #: Per side, the code objects FlyDSL's compile path made in its correctness worker (and, under
        #: `timing.compile_cache`, in any of its timing workers, which share that worker's cache).
        self.compiled: dict[str, frozenset[str]] = {}
        self.order: list[str] = []
        self.baselines: dict[str, str] = {}
        #: Bytes of one call's inputs and outputs per shape, as a bar side's worker drew them.
        self.sizes: dict[str, int] = {}
        #: Per timed shape: its bar's time in the correctness pass and the calls per window (`calls`).
        self.plan: dict[str, dict] = {}
        #: Per timed shape, block and side: the block times of every pair, in nanoseconds per call.
        self.block_times: dict[str, dict] = {}

    @property
    def sides(self) -> tuple[str, ...]:
        own = (("production",) if self.production_shapes else ()) + tuple(
            side for side, shapes in self.external_groups.items() if shapes)
        return ("candidate",) + own + (tuple(side + "_twin" for side in own) if self.twins else ())

    def serves(self, side: str, shape: str) -> bool:
        """Whether `side` runs `shape`: the candidate runs every shape; the production side the shapes
        whose bar entry states a launch; an external side the shapes that name its kernel and have not dropped it."""
        if shape in self.unbuilt:
            return False
        side = role(side)
        if side == "production":
            return shape in self.production_shapes
        if is_external(side):
            return shape in self.external_groups.get(side, ()) and shape not in self.dropped
        return True

    def drop(self, shape: str, why: str, checks: dict, *, side: str = "external", call: str = "",
             what: str = "call") -> None:
        """Production's own kernel (an external side) failed a check on `shape`, or cannot run it. On a held-out
        shape it runs there no more and the shape is unjudged (`bar_dropped`; `degraded` where its environment was
        unavailable from the start). On a public timed shape the bar is broken: the evaluation ends unscorable with
        `checks.baseline_failure` (the runner makes it `baseline_broken`), never scored over fewer timed shapes."""
        where = f"{what} {call}".strip()
        if shape in self.task.timed_shapes:
            checks["baseline_failure"] = baseline_failure(side, shape, call, what, why, public=True)
            raise _Verdict(self.receipt(
                "unscorable", f"the {side} baseline fails {where} on the public timed shape {shape}: {why}",
                checks=checks))
        self.dropped.setdefault(shape, f"{where}: {why}")
        if shape not in self.degraded:
            self.bar_dropped.setdefault(shape, f"{where}: {why}")

    def _bars_ready(self, checks: dict) -> None:
        """Before any worker starts: every public timed shape has a frozen bar that can run here. A missing bar, or
        one whose environment is missing or unproven, makes the evaluation unscorable: the score is over all K timed
        shapes or none."""
        for shape in self.task.timed_shapes:
            entry = (self.bars.entries.get(shape) if self.bars else None) or {}
            if self._frozen_side(shape) is None:
                why = entry.get("unjudged") or "the bars file names no bar here"
                raise _Verdict(self.receipt("unscorable", f"the public timed shape {shape} has no bar: {why}",
                                            checks=checks))
            if shape in self.degraded:
                raise _Verdict(self.receipt(
                    "unscorable", f"the bar of the public timed shape {shape} cannot run here: {self.degraded[shape]}",
                    checks=checks))

    @staticmethod
    def side_name(side: str) -> str:
        """A bar side in a reason: production's own kernel, or the task's FlyDSL code at a launch bar's launch
        (production's, upstream's or the starting code's: the bars entry says whose)."""
        if is_external(side):
            return "production kernel" + ("" if side == "external" else f" ({side})")
        return {"production": "launch bar", "production_twin": "launch bar (twin)"}.get(side, side)

    def receipt(self, verdict: str, reason: str, **fields) -> Receipt:
        return Receipt(
            task=self.task.task_id,
            verdict=verdict,
            reason=reason,
            patch_sha256=self.patch_sha256,
            seeds_sha256=self.secrets.digest(),
            hidden=dict(self.hidden_info) if self.hidden_info else None,
            provenance=self.provenance or None,
            **fields,
        )

    def run(self, patch: bytes, *, time_empty: bool = False) -> Receipt:
        """The evaluation of `patch`. An empty patch is `unchanged` (production keeps its kernels) unless
        `time_empty`, which evaluates the starting code itself against the bars (the agent's `--time` before any edit,
        and the release's check of the starting code)."""
        if not patch.strip() and not time_empty:
            return self.receipt("unchanged", "the patch is empty: production keeps its kernels", counted=False)
        self.baselines = self.gates.need("baselines")()
        checks: dict = {"stripped": []}
        if patch.strip():
            ok, reason, stripped = self.gates.need("stage")(self.task, patch)
            checks["stripped"] = stripped
            if not ok:
                return self.receipt("refused_patch", reason, checks=checks)
        tests = self.gates.need("visible_tests")(self.task)
        if tests is None:
            checks["visible_tests"] = {"run": False}
            return self.measure(checks)
        checks["visible_tests"] = tests
        if {k: tests.get(k) for k in ("passed", "skipped")} != self.task.tests_expect:
            return self.receipt("tests_failed", f"the visible tests gave {tests}, the task expects "
                                                f"{self.task.tests_expect}", checks=checks)
        if tests.get("failed"):
            return self.receipt("tests_failed", f"{tests['failed']} visible test(s) failed", checks=checks)
        return self.measure(checks)

    def requests(self, purpose: str, shape: str, count: int, *, distribution: str, block: int = 0,
                 flush: bool = True) -> list[Request]:
        return [
            Request(
                f"{purpose}:{shape}:{distribution}:{block}:{index}",
                shape,
                distribution,
                self.secrets.seed(purpose, shape, distribution, block, index),
                self.secrets.seed("sample", purpose, shape, distribution, block, index),
                full_limit(self.task, purpose),
                flush=flush,
            )
            for index in range(count)
        ]

    def windows(self, shape: str, calls: int, *, distribution: str, block: int) -> list[list[Request]]:
        """A batched shape's block: windows of `calls` calls, each call on inputs of its own. The first window is a
        single call, the reference every later window's FlyDSL kernels are held to; the block's warmup windows
        precede its timed ones, as many as in a block of single calls."""
        protocol = self.task.timing
        purposes = ["warmup"] * protocol["warmup_calls"] + ["timed"] * protocol["calls_per_block"]
        out = []
        for window, purpose in enumerate(purposes):
            out.append([
                Request(f"{purpose}:{shape}:{distribution}:{block}:{window}.{index}", shape, distribution,
                        self.secrets.seed(purpose, shape, distribution, block, window, index),
                        self.secrets.seed("sample", purpose, shape, distribution, block, window, index),
                        full_limit(self.task, purpose))
                for index in range(1 if window == 0 else calls)
            ])
        return out

    def checked_calls(self, window: Sequence[Request]) -> list[Request]:
        """The calls of a window the oracle checks, drawn from the secret and the window's first id: every call of a
        single-call window, `timing.batch_checked` of a batched one, the same ones for every side."""
        count = self.task.settings["timing"]["batch_checked"]
        if len(window) == 1 or count >= len(window):
            return list(window)
        chosen = random.Random(self.secrets.seed("checked", window[0].request_id)).sample(range(len(window)), count)
        return [window[index] for index in sorted(chosen)]

    def measure(self, checks: dict) -> Receipt:
        """Every worker process this starts has ended when it returns or raises.

        Correctness runs in one process per side. Timing then starts fresh processes for every ABBA pair: on MI355X
        an identical kernel times differently from one process to another, by tens of percent for a microsecond
        kernel, so one process per side would be a bias the pairing cannot remove; per pair it becomes variance the
        interval holds.
        """
        try:
            return self._measure(checks)
        except _Verdict as verdict:
            return verdict.receipt
        except WorkerFailed as exc:
            failed = getattr(exc, "side", "candidate")
            verdict = "capability_violation" if exc.kind == "capability" else "incorrect"
            return self._failed(failed, verdict, f"{failed} failed while running: {exc}", checks)
        finally:
            self._stop(self.lanes)

    def _measure(self, checks: dict) -> Receipt:
        if self.locality is not None:
            checks["locality"] = self.locality
        checks["isolation"] = self.isolation
        checks["graph"] = self.task.graph
        self._bars_ready(checks)
        timed = list(self.task.timed_shapes)
        shapes = list(dict.fromkeys([s.shape_id for s in self.task.visible_shapes] + list(self.drawn)
                                    + list(self.pool) + timed))
        lanes = self._lanes(0, shapes, self.task.distributions, checks)
        trials = [
            request
            for shape in shapes
            for distribution in self.task.distributions
            for request in self.requests("trial", shape, 3, distribution=distribution)
        ]
        repeats = [
            Request(f"repeat:{index}", trials[0].shape, trials[0].distribution, trials[0].seed,
                    self.secrets.seed("sample", "repeat", index), full_limit(self.task, "repeat"))
            for index in range(3)
        ]
        self._correctness(lanes, [*trials, *repeats], checks)
        self._determinism(lanes, trials, checks, bitwise=self.task.determinism == "bitwise")
        bar_us = self._bar_us(self._attribute(list(lanes.values()), checks))
        # the bars' correctness-pass times on the timed shapes: the release's node-health reference (`times.json`)
        checks["bar_check_us"] = {shape: us for shape, us in bar_us.items() if shape in timed}
        self._resources(checks)
        self._node_health(bar_us, checks)
        drawn = self._drawn_timing(bar_us, checks)
        # a timed shape outside D routes to production: its ratio is 1 and nothing of it is timed
        inside = [shape for shape in timed if self.dispatch.contains(self.task.params(shape))]
        self.cache = {shape: self.task.exec_mode for shape in [*inside, *drawn]}
        self.plan = self._batching([*inside, *drawn], bar_us, checks)
        self._timing([*inside, *drawn], checks)
        aside = checks.get("set_aside") or {}
        kept = [shape for shape in drawn if shape not in aside]
        return self._calibration(timed, kept, checks) if self.calibrate else self._score(timed, kept, checks)

    def _resources(self, checks: dict) -> None:
        """The hard workspace cap, from the correctness calls, on every timed shape and every held-out shape inside D:
        the device memory a candidate call allocates beyond what it started with may exceed the bar's call on the
        shape (whichever side its bars entry freezes: production's launch, the starting code's or production's own
        kernel) by at most max(`extra_floor_mib`, `extra_ratio` x the bar's peak for the call: its inputs, outputs and
        workspace), and never by more than `extra_ceiling_mib`; where the bar's own allocation is not measured
        (production's kernel in its environment reports none), the candidate's whole extra allocation is held to that
        cap over the call's inputs and outputs. Where the candidate is the starting code (a validation run) an overrun
        is recorded, not refused. Advisories beside it: the seconds each timed shape's build took."""
        limits = self.task.settings["resources"]
        mine = self.workspace.get("candidate") or {}
        extra: dict[str, float] = {}
        held_out = [shape for shape in self.pool if self.dispatch.contains(self.pool[shape])]
        for shape in [*self.task.timed_shapes, *held_out]:
            if shape not in mine:
                continue
            bar = self.workspace.get(self._frozen_side(shape) or "") or {}
            theirs = bar.get(shape, 0.0)
            peak = theirs + self.sizes.get(shape, 0) / 2**20
            cap = min(float(limits["extra_ceiling_mib"]), max(float(limits["extra_floor_mib"]),
                                                              float(limits["extra_ratio"]) * peak))
            extra[shape] = round(mine[shape] - theirs, 1)
            if extra[shape] <= cap:
                continue
            if self.twins or self.calibrate:
                # the candidate is the starting code, which only has to be correct: its overrun is recorded (the
                # timed shapes' for the task page) and the timing goes on
                key = "starter_over_cap" if shape in self.task.timed_shapes else "starter_over_cap_held_out"
                checks.setdefault(key, {})[shape] = {"extra_mib": extra[shape], "cap_mib": round(cap)}
                continue
            checks["extra_vram_mib"] = extra
            kind = "timed" if shape in self.task.timed_shapes else "held-out"
            raise _Verdict(self.receipt(
                "resource_exceeded", f"on the {kind} shape {shape} a candidate call allocates {extra[shape]:.0f} MiB "
                                     f"more device memory than the bar's call; the cap there is {cap:.0f} MiB",
                checks=checks))
        checks["extra_vram_mib"] = extra
        timed = set(self.task.timed_shapes)
        checks["compile_s"] = {side: round(sum(value for shape, value in found.items() if shape in timed), 2)
                               for side, found in self.compile_s.items() if side == "candidate"}

    def _node_health(self, bar_us: Mapping[str, float], checks: dict) -> None:
        """Before timing: the bars' times on this GPU in the correctness pass (each timed shape's frozen bar) against
        the release's reference. A median ratio off by more than `timing.node_gap` means a contended or throttled
        GPU, and the evaluation is unscorable rather than timed there. Shapes under 5 us (launch-noise dominated)
        are not compared."""
        ratios = [bar_us[shape] / self.reference_us[shape] for shape in self.task.timed_shapes
                  if self.reference_us.get(shape) and bar_us.get(shape) and self.reference_us[shape] >= 5.0]
        if len(ratios) < 3:
            checks["node_health"] = {"checked": False, "shapes": len(ratios)}
            return
        median = statistics.median(ratios)
        gap = float(self.task.settings["timing"]["node_gap"])
        checks["node_health"] = {"checked": True, "shapes": len(ratios), "median_ratio": round(median, 4),
                                 "limit": gap}
        if abs(math.log(median)) > math.log1p(gap):
            raise _Verdict(self.receipt(
                "unscorable", f"node health: the bars run at {median:.2f}x their reference time on this "
                              f"GPU (over {len(ratios)} timed shapes; the limit is {gap:.0%}); run on a quiet MI355X",
                checks=checks))

    def _bar_us(self, judged: Sequence) -> dict[str, float]:
        """Per shape, its bar side's median time over the correctness calls, in microseconds."""
        busy: dict[str, list[int]] = {}
        for lane, verdicts in judged:
            if lane.side == "candidate" or is_twin(lane.side):
                continue
            for (purpose, shape, *_), verdict in zip(lane.calls, verdicts):
                if self._frozen_side(shape) == lane.side:
                    busy.setdefault(shape, []).append(verdict.span_ns)
        return {shape: round(statistics.median(values) / 1000, 3) for shape, values in busy.items() if values}

    def _drawn_timing(self, bar_us: Mapping[str, float], checks: dict) -> list[str]:
        """The held-out shapes to time: the first `hidden_timed` (in the seed's order) inside the dispatch range that
        the correctness pass did not set aside and whose bar ran there. A held-out shape outside D scores nothing,
        so it is only checked."""
        count = self.task.settings["timing"]["hidden_timed"]
        aside = checks.get("set_aside") or {}
        inside = [shape for shape in self.pool if self.dispatch.contains(self.pool[shape])]
        chosen = [shape for shape in inside if shape not in aside and shape in bar_us][:count]
        checks["hidden_timing"] = {"timed": chosen, "in_dispatch": len(inside), "pool": len(self.pool)}
        return chosen

    def _batching(self, shapes: Sequence[str], bar_us: Mapping[str, float], checks: dict) -> dict[str, dict]:
        """Calls per window for each timed shape: enough for the shape's bar to fill
        `batch_target_us`, at most `batch_max`, and no more than `batch_bytes` of inputs and outputs per window; one
        call is a single-call shape. Fixed from the bar alone, so every side runs the same windows. A task whose
        calls replay a HIP graph runs one call per replay, never batched."""
        timing = self.task.settings["timing"]
        plan = {}
        for shape in shapes:
            entry: dict = {"bar_us": bar_us.get(shape), "bytes": self.sizes.get(shape), "calls": 1}
            target, us, size = timing["batch_target_us"], bar_us.get(shape), self.sizes.get(shape)
            if target and us and size and not self.task.graph:
                calls = min(timing["batch_max"], math.ceil(target / us), timing["batch_bytes"] // size)
                entry["calls"] = max(1, calls)
            plan[shape] = entry
        if timing["batch_target_us"]:
            checks["batching"] = {"target_us": timing["batch_target_us"], "max": timing["batch_max"],
                                  "bytes": timing["batch_bytes"], "checked": timing["batch_checked"],
                                  "shapes": {shape: entry["calls"] for shape, entry in plan.items()},
                                  "bar_us": {shape: entry["bar_us"] for shape, entry in plan.items()}}
        return plan

    def _lanes(self, index: int, shapes: Sequence[str], distributions: Sequence[str], checks: dict,
               sides: Sequence[str] | None = None) -> dict[str, Lane]:
        """Start one worker per side (`sides`, by default every side), then build every shape outside any call.

        Baselines start first, except that every other timing pair reverses the
        order of both steps: which side creates its GPU queues first is not
        neutral for a microsecond kernel, so it alternates like the blocks do.
        """
        chosen = list(self.sides) if sides is None else [side for side in self.sides if side in sides]
        # twins run in the timing pairs only: the correctness pass has judged their bar side's code already
        chosen = [side for side in chosen if any(self.serves(side, shape) for shape in shapes)
                  and not (index == 0 and is_twin(side))]
        baselines = [side for side in chosen if side != "candidate"]
        starts, builds = baselines + (["candidate"] if "candidate" in chosen else []), list(chosen)
        if index and index % 2 == 0:
            starts, builds = starts[::-1], builds[::-1]
        lanes: dict[str, Lane] = {}
        for side in starts:
            try:
                worker = self.workers(side, index)
            except Exception as exc:
                raise _Verdict(self.receipt("unscorable", f"the {side} worker did not start: {exc}", checks=checks))
            lanes[side] = Lane(side, index, worker)
            self.lanes.append(lanes[side])
        budget = self.task.timing["compile_budget_s"]
        for side in builds:
            started = self.clock()
            while True:
                try:
                    built = lanes[side].worker.prepare([shape for shape in shapes if self.serves(side, shape)],
                                                       distributions)
                    # the calls' input and output bytes, from the evaluator's own draw in a bar side's worker
                    if side != "candidate" and isinstance(built, dict):
                        self.sizes.update({shape: int(size) for shape, size in (built.get("bytes") or {}).items()
                                           if shape not in self.sizes})
                    if index == 0 and isinstance(built, dict) and built.get("compile_s"):
                        self.compile_s[side] = {shape: float(value) for shape, value in built["compile_s"].items()}
                    break
                except Exception as exc:  # noqa: BLE001 - every failure is a verdict below
                    hidden = self._unbuildable_hidden(side, exc)
                    if hidden is None:
                        verdict = "capability_violation" if isinstance(exc, WorkerFailed) and \
                            exc.kind == "capability" else "compile_failed"
                        raise _Verdict(self._failed(side, verdict, f"{side} failed to compile: {exc}", checks))
                    # production's kernel cannot run this hidden shape (its dispatch takes another path there): the
                    # shape's bar is dropped and the shape unjudged; the side is rebuilt without it
                    self.drop(hidden, str(exc)[:300], checks, side=side, what="build")
                    lanes[side].worker.stop()
                    if not any(self.serves(side, shape) for shape in shapes):
                        del lanes[side]
                        break
                    lanes[side] = Lane(side, index, self.workers(side, index))
                    self.lanes.append(lanes[side])
            spent = self.clock() - started
            if spent > budget:
                raise _Verdict(self._failed(side, "compile_timeout", f"{side} compiled for more than {budget}s", checks))
        return {side: lanes[side] for side in chosen if side in lanes}

    def _unbuildable_hidden(self, side: str, exc: Exception) -> str | None:
        """The held-out shape an external side's build failure names: production's kernel does not run there,
        so its bar is dropped rather than the evaluation being unscorable. A timed shape's failure is unscorable."""
        if not is_external(side):
            return None
        found = re.search(r"\bshape ([A-Za-z0-9_.-]+): ", str(exc))
        shape = found.group(1) if found else None
        if shape is None or shape not in self.pool or shape in self.task.timed_shapes or not self.serves(side, shape):
            return None
        return shape

    def _failed(self, side: str, verdict: str, reason: str, checks: dict) -> Receipt:
        if side != "candidate":
            return self.receipt("unscorable", reason, checks=checks)
        return self.receipt(verdict, reason, checks=checks)

    @staticmethod
    def _stop(lanes: Sequence[Lane]) -> None:
        for lane in lanes:
            try:
                lane.worker.stop()
            except Exception:
                pass

    def _checked(self, lanes: dict[str, Lane], oracle, side: str, request: Request, purpose: str, block: int) -> Check:
        """One call, then its check; the next seed is revealed only after this returns."""
        lane = lanes[side]
        self.order.append(f"{side}:{purpose}:{request.shape}:{block}")
        try:
            reply = lane.worker.call(request)
            if isinstance(reply, dict) and reply.get("workspace_mib") is not None and lane.index == 0:
                seen = self.workspace.setdefault(side, {})
                seen[request.shape] = max(seen.get(request.shape, 0.0), float(reply["workspace_mib"]))
            if purpose == "timed" and lane.index:
                self._host(side, request.shape, reply)
        except WorkerFailed as exc:
            failed = WorkerFailed(exc.kind, f"{request.request_id}: {exc}")
            failed.side = side
            raise failed from exc
        lane.calls.append((purpose, request.shape, block, 1))
        self.order.append(f"oracle:{side}:{request.request_id}")
        (result,) = oracle.check([request], [side])
        return result

    def _windowed(self, lanes: dict[str, Lane], oracle, side: str, window: Sequence[Request], block: int, *,
                  flush: bool) -> list[tuple[Request, Check]]:
        """One window of a batched shape, then the checks of the calls chosen after it ran."""
        lane = lanes[side]
        purpose = window[0].request_id.split(":", 1)[0]
        self.order.append(f"{side}:{purpose}:{window[0].shape}:{block}:x{len(window)}")
        checked = self.checked_calls(window)
        try:
            reply = lane.worker.window(list(window), flush=flush, checked=checked)
            if purpose == "timed" and lane.index:
                self._host(side, window[0].shape, reply)
        except WorkerFailed as exc:
            failed = WorkerFailed(exc.kind, f"{window[0].request_id}: {exc}")
            failed.side = side
            raise failed from exc
        lane.calls.append((purpose, window[0].shape, block, len(window)))
        self.order.extend(f"oracle:{side}:{request.request_id}" for request in checked)
        found = {item.request_id: item for item in oracle.check(checked, [side])}
        return [(request, found[request.request_id]) for request in checked]

    def _host(self, side: str, shape: str, reply: Any) -> None:
        """Keep a timed call's host-side time (a window's mean per call) where its worker measured one: eager calls
        only, an advisory."""
        if isinstance(reply, dict) and reply.get("host_us") is not None and not self.task.graph:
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
        `checks.baseline_failure` behind; on a public timed shape the runner makes it `baseline_broken`, never the
        candidate's failure."""
        if side == "candidate":
            return _Verdict(self.receipt("incorrect", f"{what} {result.request_id} returned wrong outputs: {result.reason}", checks=checks))
        checks["baseline_failure"] = baseline_failure(side, request.shape, result.request_id, what, result.reason,
                                                      public=request.shape in self.task.timed_shapes)
        return _Verdict(self.receipt("unscorable", f"the {side} baseline fails {what} {result.request_id}: {result.reason}", checks=checks))

    def _wrong_in_pair(self, side: str, request: Request, result: Check, what: str, checks: dict) -> Exception:
        """A failed check in a timing pair: a baseline that fails a hidden shape sets that shape aside, as in the
        correctness pass; any other failure ends the evaluation (`_wrong`)."""
        if request.shape in self.pool and (side != "candidate" or self.calibrate):
            return _SetAside(request.shape, aside_why(side, f"{what} {result.request_id}", result.reason))
        return self._wrong(side, request, result, what, checks)

    def _baselines_first(self, lanes: dict[str, Lane], oracle, request: Request, purpose: str, block: int,
                         checked: set, checks: dict) -> None:
        """The baselines on a timed input the candidate failed before them: if one fails it too, it is unscorable,
        or on a drawn shape under `correctness.set_aside` the shape is set aside. A baseline whose worker is not
        running (its half of the pair runs alone) is started for the check."""
        for side in [side for side in self.sides if side != "candidate" and not is_twin(side)]:
            if (side, request.request_id) in checked or not self.serves(side, request.shape):
                continue
            if side not in lanes:
                lanes = {**lanes, **self._lanes(100 + block, [request.shape], [request.distribution], checks,
                                                sides=[side])}
            result = self._checked(lanes, oracle, side, request, purpose, block)
            if not result.ok and is_external(side):
                self.drop(request.shape, result.reason, checks, side=side, call=result.request_id,
                          what=f"{purpose} call")
            elif not result.ok:
                raise self._wrong_in_pair(side, request, result, f"{purpose} call", checks)

    def _correctness(self, lanes: dict[str, Lane], requests: Sequence[Request], checks: dict) -> None:
        """Per request, the bars are checked before the candidate, the launch and external sides on the shapes they
        run. A held-out or drawn shape a launch bar fails is set aside: no further request of it runs, and it is not
        timed (in a calibration run, a held-out shape the starting code fails too). Production's own kernel failing a
        held-out shape drops it there; failing a public timed shape, it ends the evaluation (`drop`)."""
        oracle = self.oracle()
        checks["trials"] = {"run": 0, "failed": 0}
        results = []
        order = [side for side in lanes if side != "candidate"] + ["candidate"]
        drawn = set(self.drawn) | set(self.pool)
        aside: dict[str, str] = {}
        for request in requests:
            if request.shape in aside:
                continue
            for side in order:
                if not self.serves(side, request.shape):
                    continue
                result = self._checked(lanes, oracle, side, request, "trial", 0)
                results.append(result)
                checks["trials"]["run"] += side == "candidate"
                if result.ok:
                    continue
                if is_external(side):
                    self.drop(request.shape, result.reason, checks, side=side, call=result.request_id, what="trial")
                    continue
                if request.shape in drawn and (side != "candidate" or self.calibrate and request.shape in self.pool):
                    aside[request.shape] = aside_why(side, result.request_id, result.reason)
                    break
                checks["trials"]["failed"] += side == "candidate"
                raise self._wrong(side, request, result, "trial", checks)
        if aside:
            checks["set_aside"] = aside
            self.pool = {shape: params for shape, params in self.pool.items() if shape not in aside}
        checks["worst"] = worst_by_shape(results)

    def _determinism(self, lanes: dict[str, Lane], trials: Sequence[Request], checks: dict, *,
                     bitwise: bool = True) -> None:
        """On every public timed shape the candidate runs `REPEATS` more times on the inputs of the shape's first
        trial, each call checked against the reference (a race that leaves a few elements wrong on some calls passes a
        tolerance check now and then). Under `bitwise` (outputs replicated across ranks) the shape's bar runs them
        too, and the candidate's calls must write the same output bytes on every repeat wherever the bar's do; a bar
        that fails one of its repeats is broken there (`baseline_broken`)."""
        oracle = self.oracle()
        first = {}
        for request in trials:
            first.setdefault(request.shape, request)
        found: dict[str, Any] = {"shapes": 0, "bar_differs": [], "candidate_differs": []}
        for shape in self.task.timed_shapes:
            if shape not in first:
                continue
            base = first[shape]
            repeats = [dataclasses.replace(base, request_id=f"determinism:{shape}:{base.distribution}:{index}")
                       for index in range(REPEATS)]
            bar = self._frozen_side(shape)
            sides = [*([bar] if bitwise and bar else []), "candidate"]
            digests: dict[str, list[str]] = {}
            for side in sides:
                if side not in lanes or not self.serves(side, shape):
                    continue
                for request in repeats:
                    result = self._checked(lanes, oracle, side, request, "trial", 0)
                    if not result.ok:
                        # a bar that fails a repeat of an input it passed is broken on a public timed shape
                        raise self._wrong(side, request, result, "determinism call", checks)
                    digests.setdefault(side, []).append(result.digest)
            found["shapes"] += 1
            if not bitwise:
                continue
            theirs, mine = digests.get(bar or "") or [], digests.get("candidate") or []
            if len(theirs) >= 2 and (len(set(theirs)) > 1 or not all(theirs)):
                found["bar_differs"].append(shape)
                continue
            if len(set(mine)) > 1 or not all(mine):
                found["candidate_differs"].append(shape)
        checks["determinism"] = {"mode": "bitwise" if bitwise else "repeat", **found}
        if found["candidate_differs"]:
            shapes = ", ".join(found["candidate_differs"])
            raise _Verdict(self.receipt(
                "incorrect", f"nondeterministic: calls on the same inputs wrote different outputs at {shapes} "
                             f"(the bar's did not)", checks=checks))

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
        """End `lanes`, then judge every call they traced; foreign work refuses the candidate here.

        Under `timing.compile_cache` a side's timing workers read and write its correctness worker's cache, so a
        code object any worker of the side compiled through FlyDSL's own compile path is FlyDSL's in each of them.
        One that reached the cache any other way is in no worker's record and still foreign."""
        for lane in lanes:
            lane.worker.stop()
        traces = []
        for lane in lanes:
            try:
                trace = lane.worker.trace()
            except attribution.TraceError as exc:
                raise _Verdict(self.receipt("unscorable", f"trace: {lane.side}: {exc}", checks=checks))
            if trace.flydsl_code_objects is not None and (
                    lane.index == 0 or self.task.settings["timing"]["compile_cache"]):
                self.compiled[lane.side] = self.compiled.get(lane.side, frozenset()) | trace.flydsl_code_objects
            traces.append((lane, trace))
        judged = []
        for lane, trace in traces:
            try:
                if lane.index and self.task.settings["timing"]["compile_cache"] \
                        and trace.flydsl_code_objects is not None:
                    trace = dataclasses.replace(trace, flydsl_code_objects=trace.flydsl_code_objects
                                                | self.compiled.get(lane.side, frozenset()))
                verdicts = attribution.judge_all(trace, self.rules, marker=MARKER, expected=len(lane.calls),
                                                 attribute=lane.side != "torch" and not is_external(lane.side))
            except attribution.TraceError as exc:
                raise _Verdict(self.receipt("unscorable", f"trace: {lane.side}: {exc}", checks=checks))
            problems = attribution.violations(verdicts)
            if lane.side == "candidate" and problems:
                checks["attribution"] = {"foreign": problems[:20]}
                raise _Verdict(self.receipt("foreign_kernels", problems[0], checks=checks))
            if role(lane.side) == "production" and problems:
                raise _Verdict(self.receipt("unscorable", f"the {self.side_name(lane.side)} fails attribution: "
                                            f"{problems[0]}", checks=checks))
            judged.append((lane, verdicts))
        return judged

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
        """Timed inputs come from the task's first distribution: the one the kernel's own test draws.

        Per shape and side, one block of calls, each on fresh inputs: under the `cold` mode a flush before every
        call, under `fresh` none (the inputs, written right before the call, stay where the GPU wrote them); a
        batched shape runs its block as windows of calls (`windows`). Under
        `timing.solo` each half of a pair runs its own workers alone: on MI355X the process that opened the GPU
        first runs a one-workgroup kernel some 15% slower while another holds it, so two workers alive at once
        make the start order a bias, and alternating it a spread of tens of percent between pairs. The
        baselines' files are checked before the first pair and after each. Under `correctness.set_aside` a drawn
        shape a bar fails in any pair is set aside (`checks.set_aside`): none of its blocks runs after that
        call, in that pair or a later one, and it is not scored or reported. Under `timing.solo` each bar side
        runs alone, never beside another worker.
        """
        protocol = self.task.timing
        distribution = self.task.distributions[0]
        oracle = self.oracle()
        batching = bool(self.task.settings["timing"]["batch_target_us"])
        counts = {purpose: {"run": 0, "failed": 0, **({"calls": 0} if batching else {})}
                  for purpose in ("warmup", "timed")}
        checks["warmup_calls"], checks["timed_calls"] = counts["warmup"], counts["timed"]
        solo = self.task.settings["timing"]["solo"]
        aside = checks.get("set_aside") or {}
        self._intact(checks)
        for pair, order in enumerate(stats.abba(protocol["pairs"])):
            checked: dict[str, set] = {shape: set() for shape in timed}
            for group in self._groups(order, pair, solo):
                lanes = self._lanes(1 + pair, [shape for shape in timed if shape not in aside], [distribution],
                                    checks, sides=group)
                if not lanes:
                    continue
                for shape in timed:
                    if shape in aside:
                        continue
                    try:
                        for side in [side for side in group if side in lanes and self.serves(side, shape)]:
                            try:
                                self._blocks(lanes, oracle, side, shape, pair, counts, checked[shape], checks)
                            except _Dropped as item:
                                self.drop(item.shape, item.why, checks, side=item.side, call=item.call,
                                          what=item.what)
                    except _SetAside as item:
                        aside[item.shape] = item.why
                        checks["set_aside"] = aside
                for lane in lanes.values():
                    lane.worker.stop()
            self._intact(checks)

    def _groups(self, order: Sequence[str], pair: int, solo: bool) -> list[list[str]]:
        """The sides of one pair, in the order they run, grouped by the workers alive at once: every side together
        without `timing.solo`; with it the candidate alone and each bar side alone (production's launch side, its
        external sides, and in a bar-vs-bar run their twins), in reverse order on odd pairs, so a bar and its twin
        alternate like the candidate and the bars do."""
        groups: list[list[str]] = []
        for kind in order:
            if kind == "candidate":
                groups.append(["candidate"])
                continue
            split = [[side] for side in self.sides if is_own(side)]
            groups.extend(split if pair % 2 == 0 else split[::-1])
        return groups if solo else [[side for group in groups for side in group]]

    def _blocks(self, lanes: dict[str, Lane], oracle, side: str, shape: str, pair: int, counts: dict, checked: set,
                checks: dict) -> None:
        """One side's block of one shape in one pair: single calls, or windows of calls for a batched shape."""
        protocol, timing = self.task.timing, self.task.settings["timing"]
        flush = self.task.flush
        batching = bool(timing["batch_target_us"])
        distribution = self.task.distributions[0]
        calls = (self.plan.get(shape) or {}).get("calls", 1)
        if calls > 1:
            for window in self.windows(shape, calls, distribution=distribution, block=pair):
                counts[window[0].request_id.split(":", 1)[0]]["calls"] += len(window) if side == "candidate" else 0
                for request, result in self._windowed(lanes, oracle, side, window, pair, flush=flush):
                    self._judged(lanes, oracle, side, request, result, pair, counts, checked, checks)
            return
        block = [
            *self.requests("warmup", shape, protocol["warmup_calls"], distribution=distribution, block=pair,
                           flush=flush),
            *self.requests("timed", shape, protocol["calls_per_block"], distribution=distribution, block=pair,
                           flush=flush),
        ]
        for request in block:
            result = self._checked(lanes, oracle, side, request, request.request_id.split(":", 1)[0], pair)
            if batching:
                counts[request.request_id.split(":", 1)[0]]["calls"] += side == "candidate"
            self._judged(lanes, oracle, side, request, result, pair, counts, checked, checks)

    def _judged(self, lanes: dict[str, Lane], oracle, side: str, request: Request, result: Check, block: int,
                counts: dict, checked: set, checks: dict) -> None:
        """Count one timing-pair check; a failed one ends the evaluation, the baselines judged first."""
        purpose = request.request_id.split(":", 1)[0]
        checked.add((side, request.request_id))
        counts[purpose]["run"] += side == "candidate"
        if not result.ok:
            counts[purpose]["failed"] += side == "candidate"
            if is_external(side):
                raise _Dropped(request.shape, result.reason, side=side, call=result.request_id,
                               what=f"{purpose} call")
            if side == "candidate":
                self._baselines_first(lanes, oracle, request, purpose, block, checked, checks)
            raise self._wrong_in_pair(side, request, result, f"{purpose} call", checks)

    def _repeatable(self, judged: Sequence, checks: dict) -> None:
        """Every window of a batched block dispatches its calls' count times the kernels of the block's first,
        single-call window, so no call skipped its work or took it from another."""
        for lane, verdicts in judged:
            if lane.side == "torch" or is_external(lane.side):
                continue
            blocks: dict[tuple[str, int], list] = {}
            for (purpose, shape, block, calls), verdict in zip(lane.calls, verdicts):
                if (self.plan.get(shape) or {}).get("calls", 1) > 1 and purpose in ("warmup", "timed"):
                    blocks.setdefault((shape, block), []).append((calls, verdict.kernels))
            for (shape, block), windows in sorted(blocks.items()):
                first = windows[0][1]
                odd = next((index for index, (calls, kernels) in enumerate(windows)
                            if tuple(sorted(first * calls)) != kernels), None)
                if odd is None:
                    continue
                calls, kernels = windows[odd]
                why = (f"window {odd} of {shape} in pair {block} dispatched {len(kernels)} FlyDSL kernel(s) "
                       f"for {calls} calls where one call of the block dispatched {len(first)}: a call skipped "
                       f"its work or took it from another")
                if lane.side == "candidate":
                    checks["attribution"] = {"foreign": [why]}
                    raise _Verdict(self.receipt("foreign_kernels", why, checks=checks))
                checks["baseline_failure"] = baseline_failure(
                    lane.side, shape, f"{odd} of pair {block}", "batched block", why,
                    public=shape in self.task.timed_shapes)
                raise _Verdict(self.receipt("unscorable", f"the {self.side_name(lane.side)}'s {why}", checks=checks))

    def _timed_calls(self, timed: Sequence[str], checks: dict) -> tuple[dict[str, dict], dict[str, set]]:
        """End the timing pairs' workers and read their traces: per side, each (shape, pair)'s timed call times (ns),
        and per shape the kernels its external bar dispatched. Attribution and the batched blocks' kernel counts are
        settled here, and the advisories beside them (`code_objects`, `host_us`).

        A call's time is its span: its first kernel's start to its last kernel's end (gaps between one call's kernels
        count); a batched window's is the mean of its calls' spans (gaps between calls do not count): one measure
        for both."""
        times: dict[str, dict] = {side: {} for side in self.sides}
        kernels: dict[str, set] = {}
        specializations: dict[str, set] = {}
        judged = self._attribute([lane for lane in self.lanes if lane.index], checks)
        for lane, verdicts in judged:
            for (purpose, shape, block, calls), verdict in zip(lane.calls, verdicts):
                if purpose != "timed":
                    continue
                times[lane.side].setdefault((shape, block), []).append(verdict.call_span_ns(calls))
                if shape in timed and lane.side == "candidate":
                    specializations.setdefault(lane.side, set()).update(verdict.kernels)
                if is_external(lane.side):
                    kernels.setdefault(shape, set()).update(verdict.kernels)
                    if not verdict.kernels:
                        self.drop(shape, "it dispatched no kernel", checks, side=lane.side, call=f"in pair {block}",
                                  what="a timed call")
        self._repeatable(judged, checks)
        checks["attribution"] = {"foreign": []}
        # advisory: distinct FlyDSL kernels (code object and symbol) the timed calls of the timed shapes dispatched
        checks["code_objects"] = {side: len(found) for side, found in specializations.items()}
        self._host_advisory(timed, checks)
        return times, kernels

    def _shape_row(self, shape: str, kind: str, times: Mapping[str, dict]) -> tuple[dict, dict[str, list[float]]]:
        """One timed shape's receipt row and its block times per side and pair (kept in `block_times`): per shape
        and pair, a side's block time is the median call time of its block."""
        pairs = range(self.task.timing["pairs"])
        block = {side: [stats.block_time(times[side][(shape, pair)]) for pair in pairs]
                 for side in self.sides if self.serves(side, shape)}
        self.block_times[shape] = block
        params = self.task.params(shape) if kind == "timed" else dict(self.pool[shape])
        row: dict = {"shape": shape, "kind": kind, "exec_mode": self.task.exec_mode,
                     "in_dispatch": self.dispatch.contains(params),
                     "t_us": {side: round(statistics.median(values) / 1000, 3) for side, values in block.items()}}
        if kind == "hidden" and shape in self.interpolated:
            row["interpolated"] = True
        if self.task.settings["timing"]["batch_target_us"]:
            row["calls"] = (self.plan.get(shape) or {}).get("calls", 1)
        return row, block

    def _bars_record(self) -> dict | None:
        if not self.bars:
            return None
        return {**self.bars.summary(), **({"degraded": dict(self.degraded)} if self.degraded else {}),
                **({"dropped": dict(self.bar_dropped)} if self.bar_dropped else {})}

    def _score(self, timed: Sequence[str], drawn: Sequence[str], checks: dict) -> Receipt:
        """Scores the submission (module docstring, scoring rules).

        Each shape's bar is the side its bars entry freezes (`_timed_calls` says how a call is timed). A public timed
        shape whose bar did not run makes the evaluation unscorable: K is every timed shape. In a bar-vs-bar
        validation run (`twins`) each bar side's twin is timed too and kept in `block_times`."""
        times, kernels = self._timed_calls(timed, checks)
        rows: list[dict] = []
        series: dict[str, tuple[list[float], list[float]]] = {}
        outside = []
        try:
            for shape in [*timed, *drawn]:
                kind = "timed" if shape in timed else "hidden"
                if kind == "timed" and not self.dispatch.contains(self.task.params(shape)):
                    rows.append({"shape": shape, "kind": kind, "in_dispatch": False})
                    outside.append(shape)
                    continue
                row, block = self._shape_row(shape, kind, times)
                side = self._bar_row(shape, row, block, kernels)
                rows.append(row)
                if side is not None:
                    series[shape] = (block[side], block["candidate"])
                elif kind == "timed":
                    return self.receipt(
                        "unscorable", f"timing: the bar of the public timed shape {shape} did not run "
                                      f"({row.get('unjudged_reason')}): no score over fewer timed shapes",
                        checks=checks, per_shape=rows, bars=self._bars_record())
        except stats.StatsError as exc:
            return self.receipt("unscorable", f"timing: {exc}", checks=checks, per_shape=rows)
        margin = float(self.task.settings["scoring"]["margin"])
        threshold = 1.0 + margin
        for row in rows:
            estimate = row.get("vs_bar")
            row["regressed"] = bool(row["in_dispatch"] and estimate and estimate["ci95"][1] < 1.0 - margin)
        timed_rows = [row for row in rows if row["kind"] == "timed" and row["shape"] in series]
        if not timed_rows:
            return self.receipt("unscorable", "timing: the declared dispatch range D contains no timed shape",
                                checks=checks, per_shape=rows)
        judged = len(timed_rows) + len(outside)
        try:
            speedup = stats.per_pair([series[row["shape"]] for row in timed_rows], judged)
        except stats.StatsError as exc:
            return self.receipt("unscorable", f"timing: {exc}", checks=checks, per_shape=rows)
        regressions = [self._regression(row) for row in rows if row["regressed"]]
        # no held-out pool at all: score the timed shapes, skip the held-out gate, mark the result unofficial and
        # never count it
        unofficial = bool(self.hidden_info) and not self.hidden_info.get("evaluated", True)
        gate = ({"evaluated": False, "passed": None, "why": UNOFFICIAL} if unofficial
                else self._gate(rows, series, threshold))
        clears = speedup.low > threshold
        counted = bool(clears and not regressions and not unofficial and gate.get("passed"))
        reasons = [f"speedup {speedup.ratio:.4f}x vs bar (95% CI {speedup.low:.4f}-{speedup.high:.4f}) over "
                   f"{len(timed_rows)} of {judged} timed shapes in D, threshold {threshold:.4f}x"]
        if not clears:
            reasons.append("the interval's lower bound does not clear the threshold")
        if regressions:
            reasons.append(f"{len(regressions)} shape(s) in D significantly slower than the bar: "
                           f"{', '.join(item['shape'] for item in regressions)}")
        if unofficial:
            reasons.append(UNOFFICIAL)
        elif not gate.get("passed"):
            reasons.append(f"held-out gate: {gate.get('why')}")
        return self.receipt(
            "scored", "; ".join(reasons), checks=checks, per_shape=rows,
            speedup=speedup.as_dict(), counted=counted, official=not unofficial,
            threshold=round(threshold, 6), regressions=regressions, gate=gate, dispatch=self.dispatch.as_dict(),
            bars=self._bars_record())

    def _calibration(self, timed: Sequence[str], drawn: Sequence[str], checks: dict) -> Receipt:
        """A calibration run's receipt (`calibrate`): per timed shape in D and per held-out shape timed, each side's
        median block time over the pairs (`t_us`) and its frozen bar's side (`bar_side`, None where the bar did not
        run); no estimate, no gate, never counted. The held-out shapes the starting code or a bar failed are in
        `checks.set_aside`."""
        times, _ = self._timed_calls(timed, checks)
        rows: list[dict] = []
        try:
            for shape in [*timed, *drawn]:
                kind = "timed" if shape in timed else "hidden"
                if kind == "timed" and not self.dispatch.contains(self.task.params(shape)):
                    continue
                row, block = self._shape_row(shape, kind, times)
                frozen = self._frozen_side(shape)
                entry = (self.bars.entries.get(shape) if self.bars else None) or {}
                row["bar_side"] = frozen if frozen in block and "candidate" in block else None
                if (entry.get("bar") or {}).get("set_by"):
                    row["bar_expected"] = entry["bar"]["set_by"]
                if row["bar_side"] is None:
                    row.update(unjudged="bar_dropped", unjudged_reason=self.bar_dropped.get(shape)
                               or self.degraded.get(shape) or self.unjudged.get(shape) or "the bar did not run")
                rows.append(row)
        except stats.StatsError as exc:
            return self.receipt("unscorable", f"timing: {exc}", checks=checks, per_shape=rows)
        held_out = sum(1 for row in rows if row["kind"] == "hidden" and row["bar_side"])
        why = "calibration: held-out shapes timed against their bars, not gated"
        return self.receipt(
            "scored", f"{why}: {held_out} of {len(self.pool)} held-out shape(s) over {self.task.timing['pairs']} "
                      f"pair(s), the starting code as the candidate; not a score",
            checks=checks, per_shape=rows, counted=False, official=False,
            gate={"evaluated": False, "passed": None, "why": why}, dispatch=self.dispatch.as_dict(),
            bars=self._bars_record())

    def _bar_row(self, shape: str, row: dict, block: Mapping[str, list[float]],
                 kernels: Mapping[str, set]) -> str | None:
        """The bar side of one shape, written into `row` with the candidate's estimate against it and who set the
        bar (`bar_expected`: the entry's `set_by`; `launch_from` for a launch bar); None where the shape is
        unjudged (its bar side did not run or failed, or the held-out row keeps it out)."""
        entry = (self.bars.entries.get(shape) if self.bars else None) or {}
        bar = entry.get("bar") or {}
        if bar.get("set_by"):
            row["bar_expected"] = bar["set_by"]
        if bar.get("side") == "launch" and entry.get("launch_from"):
            row["launch_from"] = entry["launch_from"]
        if shape in self.unjudged:
            row.update(bar_side=None, unjudged="bar_unjudged", unjudged_reason=self.unjudged[shape])
            return None
        frozen = self._frozen_side(shape)
        if frozen is None:
            row.update(bar_side=None, unjudged="bar_unjudged", unjudged_reason="the bars file names no bar here")
            return None
        if frozen not in block or (is_external(frozen) and shape in self.dropped):
            why = self.bar_dropped.get(shape) or self.degraded.get(shape) or self.dropped.get(shape) or \
                f"the bar side {frozen} did not run"
            row.update(bar_side=None, unjudged="bar_dropped", unjudged_reason=why)
            return None
        row["bar_side"] = frozen
        row["vs_bar"] = stats.paired(block[frozen], block["candidate"]).as_dict()
        if is_external(frozen):
            row["bar_kernels"] = sorted(kernels.get(shape, ()))
        return frozen

    @staticmethod
    def _regression(row: Mapping[str, Any]) -> dict:
        return {"shape": row["shape"], "kind": row["kind"], "vs_bar": row.get("vs_bar")}

    def _gate(self, rows: Sequence[dict], series: Mapping[str, tuple], threshold: float) -> dict:
        """The held-out gate on the held-out shapes inside D: their per-pair mean log ratio over their bars must
        clear the threshold. Shapes significantly slower than their bars are caught with the timed ones. With no
        judged held-out shape in D the gate is not evaluated and fails closed."""
        inside = [row for row in rows if row["kind"] == "hidden" and row["in_dispatch"]]
        valid = [row for row in inside if row["shape"] in series]
        if not valid:
            why = ("no held-out shape lies in D" if not inside else "no held-out shape's bar in D could be timed")
            if not [row for row in rows if row["kind"] == "hidden"] and self.hidden_info \
                    and not self.hidden_info.get("evaluated", True):
                why = self.hidden_info.get("why") or why
            return {"evaluated": False, "passed": False, "why": why, "n": len(inside)}
        estimate = stats.per_pair([series[row["shape"]] for row in valid], len(valid))
        passed = estimate.low > threshold
        why = "" if passed else (f"held-out speedup {estimate.ratio:.4f}x (95% CI {estimate.low:.4f}-"
                                 f"{estimate.high:.4f}) does not clear {threshold:.4f}x")
        return {"evaluated": True, "passed": bool(passed), "why": why, "n": len(valid),
                "interpolated": sum(1 for row in valid if row.get("interpolated")),
                "excluded": [row["shape"] for row in inside if row["shape"] not in series],
                "ratio": estimate.ratio, "ci95": [estimate.low, estimate.high], "threshold": threshold}


def worst_by_shape(results: Sequence[Check]) -> dict[str, dict[str, float]]:
    """Per side, per shape: the largest error relative to its bound, the tolerance margin."""
    out: dict[str, dict[str, float]] = {}
    for item in results:
        shape = item.request_id.split(":")[1] if item.request_id.count(":") >= 2 else "*"
        bucket = out.setdefault(item.side, {})
        bucket[shape] = max(bucket.get(shape, 0.0), item.worst)
    return out
