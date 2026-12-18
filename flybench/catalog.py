"""The task catalog: one flat directory per task under `tasks/`, and the suite file that pins the toolchain.

A task is one operator in one data format for one model (`<kernel>.<format>.<model>`), across deployments,
parallelism, engines and bars: the unit an agent works on, the evaluation scores and an upstream pull request would
carry. Its shapes are its timed shapes, every one scored. Several tasks may share one starter file.

`tasks/<id>/` holds:

- `task.json`: the starter (entry point, editable files and the source subtree a patch may touch), the visible tests,
  the element-wise bound (one for every side), the timed deployment shapes (with where production serves them), the
  execution mode (`cold-graph` or `cold-eager`, see `EXEC_MODES`) and the starter patches the starter tree carries;
  a direct-upstream task's other-backend served shapes are under `shapes.excluded` (`flybench/reach.py`);
- `bars.json`: per timed shape, the bar: the faster of production's dispatch there (its launch on the task's FlyDSL
  code, or its own kernel) and the starting code at its default launch, frozen to one side (`launch` or `external`)
  and how the evaluator runs it (`flybench/bars.py`);
- `task.py`: the task layer (input generator, fp32 reference, the starter's adapter, production's kernels);
- `interface.md`: the contract in prose; `visible_test.py` where the task ships its own test.

`suite.json` pins the FlyDSL release every starter tree is built from and the protocol shared by every task.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths, residency

TASK_SCHEMA = "flybench.task/1"
SUITE_SCHEMA = "flybench.suite/1"
#: Every call is cold (RULES D6): a 768 MiB read flush before it. `cold-graph`: the call captured in a HIP graph and
#: replayed once (decode); `cold-eager`: the call run eagerly (prefill); `cold`: each shape by its phase (`shapes.phase`,
#: a task that holds decode and prefill shapes: D14).
EXEC_MODES = ("cold-graph", "cold-eager", "cold")
#: Decode calls are replayed as HIP graphs; prefill calls run eagerly.
GRAPH_SCENARIOS = ("decode",)
PHASES = ("decode", "prefill")


def exec_mode_for(scenario: str) -> str:
    """The phase decides graph or eager: decode calls are graph-captured, prefill calls eager."""
    return "cold-graph" if scenario in GRAPH_SCENARIOS else "cold-eager"


ORIGINS = ("upstream", "adoption")
SCENARIOS = ("decode", "prefill")
EDITABLE_ROOT = "kernels/"
EDITABLE_SUFFIXES = (".py", ".json", ".csv")
TOLERANCE_METRICS = ("max_abs", "max_rel", "allclose", "exact", "cosine", "task")
#: Every field a task.json may state (F21: an allowlist, not a bag of accepted extras).
TASK_FIELDS = frozenset({
    "schema", "id", "title", "family", "starter_origin", "models", "entry", "editable", "subtree", "source_files",
    "stock_patches", "requires", "tests", "dtypes", "tolerance", "exec_mode", "attribution", "shapes", "starter",
    "concurrency",
})
#: Every field a tolerance block may state (F11: the family, base, level and source come from `flybench/tolerance.py`).
TOLERANCE_FIELDS = frozenset({"metric", "values", "family", "base", "level", "ladder", "source", "whole", "cosine"})
#: The tests block: visible tests are the agent's self-test (D1), reported, never a gate (F13).
TESTS_FIELDS = frozenset({"visible", "expect", "own", "markers"})
#: `<op>.<format>.<scenario>`, or `<kernel>.<format>.<model>` (D14), where a model's name may hold dots (glm-5.3).
_ID = re.compile(r"^[a-z0-9][a-z0-9-]*\.[a-z0-9][a-z0-9-]*\.[a-z0-9][a-z0-9.-]*[a-z0-9]$")
_SHAPE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")

#: The protocol every task runs under unless `suite.json` states otherwise.
PROTOCOL: dict[str, dict[str, Any]] = {
    "correctness": {
        # the correctness pass runs with FlyDSL's on-disk compile cache on
        "persistent_cache": True,
    },
    "timing": {
        # one fresh-process pair (AB) per evaluation: GPU MODE runs one process; the bar's process and the
        # candidate's never share code (D7)
        "pairs": 1,
        # untimed calls before each shape's timed calls in each process, for every task alike: one, which keeps the
        # first call's JIT compile out of timing (D7)
        "warmup_calls": 1,
        # GPU MODE 2026's loop per shape and process (reference-kernels problems/amd_202602/eval.py@5b8c7e9): at least
        # `min_calls` and at most `max_calls` timed calls, stopping once the standard error of the mean is under
        # `rel_err` of the mean, the timed calls' GPU time reaches `kernel_s`, or the shape's calls took `wall_s`
        "min_calls": 3,
        "max_calls": 1000,
        "rel_err": 0.001,
        "kernel_s": 50.0,
        "wall_s": 120.0,
        # evaluator processes run on the CPUs of the GPU's NUMA node: on a two-socket MI355X host a worker on the far
        # socket runs a multi-workgroup kernel of a few microseconds about 15% slower for its whole life
        "numa_local": True,
        # each half of a timing pair runs its own workers alone (D7: the bar's process and the candidate's are never
        # one, and on MI355X a process that opened the GPU first runs a one-workgroup kernel slower while another holds
        # it): a measurement isolation the evaluator needs to compare the two sides on the same card
        "solo": True,
        # a side's timing workers reuse its correctness worker's compile cache: an implementation detail, no effect on
        # the measured kernel (the build runs outside every call window)
        "compile_cache": True,
    },
    #: The concurrency gate (owner decisions 81, 82 and 91, RULES "Concurrency"): every candidate evaluation runs it
    #: after the correctness pass, at the task's gate shapes (per phase and per distinct dispatch/launch row, the
    #: smallest and largest timed shape, at most `max_shapes`). 3 concurrent launches on 3 fresh streams released
    #: together by a stream blocker while a background kernel sized from the candidate kernel's occupancy holds the
    #: CUs a grid barrier needs free; 2 graphs captured on one stream, replayed together on 2 streams for 8 rounds
    #: with the inputs mutated and the outputs poisoned every round, then graph-pool reuse and the pool-wrap probe
    #: (up to 129 captures, the first replayed against each later one at the shape's stored residency level with
    #: the background sized for one grid; graph-mode shapes only);
    #: a 30 s deadline on every wait on candidate work (the sequential baselines and the concurrent launches and
    #: replays); and a source + ISA scan for cross-CTA spin waits whose flagged kernels also pass a
    #: partial-residency stress (3 concurrent launches of the shape's grid over a background leaving at most
    #: `1 - stress_background_fraction` of the CUs free). `grid == 1` is exempt from the stress.
    "concurrency": {
        "streams": 3,
        "graphs": 2,
        "replays": 8,
        "hang_s": 30.0,
        "background_fraction": 0.5,
        "stress_background_fraction": 0.8,
        "stress_launches": 3,
        "max_shapes": 24,
    },
    #: One compile, one test, one reference and one call timeout (F13), generous enough that production and the
    #: starting code never hit them; the values are in the constants table.
    "limits": {
        "compile_s": 1800,
        "test_s": 1800,
        "reference_s": 900,
        "call_s": 300,
    },
}


class CatalogError(ValueError):
    """A task or suite file is malformed."""


@dataclass(frozen=True)
class Shape:
    shape_id: str
    params: dict[str, Any]


@dataclass(frozen=True)
class Suite:
    name: str
    version: str
    flydsl: dict[str, str]
    hardware: dict[str, str]
    image: dict | str | None
    protocol: dict[str, dict[str, Any]]
    #: The 0.2.0 realignment scope (owner decision 80): models whose tasks must carry the served/dispatch records.
    realignment: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Task:
    task_id: str
    op: str
    format: str
    scenario: str
    title: str
    family: str
    #: `upstream`: the starting code is the upstream target's FlyDSL source; `adoption`: written for this benchmark
    #: where production runs no FlyDSL kernel for the format. The brief says "a win is a change to it" (upstream) or
    #: "a win is an adoption" only where the starting code sets every bar.
    starter_origin: str
    models: tuple[str, ...]
    entry: dict[str, Any]
    editable: tuple[str, ...]
    subtree: tuple[str, ...]
    source_files: tuple[str, ...]
    stock_patches: tuple[dict[str, str], ...]
    requires: dict[str, str]
    visible_tests: tuple[str, ...]
    tests_expect: dict[str, int]
    tests_markers: str | None
    own_test: dict[str, str] | None
    dtypes: tuple[str, ...]
    tolerance: dict[str, Any]
    exec_mode: str
    allowed_foreign: tuple[str, ...]
    visible_shapes: tuple[Shape, ...]
    timed_shapes: tuple[str, ...]
    provenance: dict[str, list]
    directory: Path
    suite: Suite
    raw: dict[str, Any] = field(compare=False, repr=False, default_factory=dict)
    #: Per shape, the serving phase it comes from (`shapes.phase`; D14: a task holds decode and prefill shapes).
    phases: dict[str, str] = field(default_factory=dict)
    #: 0.2.0 provenance (owner decision 80): starter source/win/reach, served configurations and production dispatch.
    starter: dict[str, Any] = field(default_factory=dict)
    served: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    dispatch: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Served shapes a direct-upstream task does not time (owner decision 93): `shape -> reason string` or, for a
    #: shape production sends to another backend, `{dispatch, reason, adoption}` (`flybench/reach.py`).
    excluded: dict[str, Any] = field(default_factory=dict)
    #: Gate exceptions the task records (`concurrency` in task.json): currently `pool_wrap`, a reason string when the
    #: starting code itself wraps a per-call workspace pool, so the pool-wrap probe is not run on the task's shapes
    #: (the starting code is the reference; the 2-graph, pool-reuse, 3-stream and stress tests still run).
    concurrency: dict[str, Any] = field(default_factory=dict)
    #: Owner decision 95: per gate shape, the residency level measured on the starter at freeze and stored with the
    #: task (`residency.json`): {"schema", "task", "protocol", "fingerprint", "shapes": {...}}. Empty before the
    #: freeze; `flybench check` holds a task to a present and current record.
    residency: dict[str, Any] = field(compare=False, repr=False, default_factory=dict)

    @property
    def settings(self) -> dict[str, dict[str, Any]]:
        return {part: {**values, **self.suite.protocol.get(part, {})} for part, values in PROTOCOL.items()}

    @property
    def task_py(self) -> Path:
        return self.directory / "task.py"

    @property
    def bars_path(self) -> Path:
        return self.directory / "bars.json"

    def params(self, shape_id: str) -> dict[str, Any]:
        for shape in self.visible_shapes:
            if shape.shape_id == shape_id:
                return dict(shape.params)
        raise KeyError(shape_id)

    def phase(self, shape_id: str) -> str:
        """The serving phase a shape comes from: its `shapes.phase` entry, else the task's scenario (a phase-split
        task), else prefill."""
        return self.phases.get(shape_id) or (self.scenario if self.scenario in PHASES else "prefill")

    def is_graph(self, shape_id: str) -> bool:
        """Whether a call of this shape is captured in a HIP graph and replayed once (a decode shape, as serving replays
        decode steps); else it runs eagerly."""
        return self.phase(shape_id) in GRAPH_SCENARIOS

    @property
    def graph(self) -> bool:
        """Whether any timed shape's calls are graph-captured (its workers must be able to capture)."""
        return self.exec_mode == "cold-graph" or any(self.is_graph(shape) for shape in self.timed_shapes)

    def with_timed(self, shape_ids) -> "Task":
        """This task timing only `shape_ids` (a diagnostic subset), in the task's order."""
        wanted = set(shape_ids)
        return dataclasses.replace(self, timed_shapes=tuple(s for s in self.timed_shapes if s in wanted))


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{what} must be a non-empty string")
    return value


def _texts(value: Any, what: str, *, nonempty: bool = False) -> tuple[str, ...]:
    if value is None:
        value = []
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise CatalogError(f"{what} must be a list of strings")
    if nonempty and not value:
        raise CatalogError(f"{what} must not be empty")
    return tuple(value)


def _relative(value: str, what: str) -> str:
    if value.startswith("/") or ".." in Path(value).parts:
        raise CatalogError(f"{what}: {value!r} must be a relative path inside the tree")
    return value


def _origin(value: Any, what: str) -> str:
    if value not in ORIGINS:
        raise CatalogError(f"{what}.starter_origin must be one of {ORIGINS}")
    return value


def load_suite(path: Path | None = None) -> Suite:
    path = path or paths.suite_file()
    raw = json.loads(Path(path).read_text())
    if raw.get("schema") != SUITE_SCHEMA:
        raise CatalogError(f"{path}: schema must be {SUITE_SCHEMA!r}")
    protocol = raw.get("protocol") or {}
    for part, values in protocol.items():
        if part not in PROTOCOL or not isinstance(values, dict):
            raise CatalogError(f"{path}: protocol.{part} is not a protocol section")
        unknown = sorted(set(values) - set(PROTOCOL[part]))
        if unknown:
            raise CatalogError(f"{path}: protocol.{part} states unknown settings {unknown}")
    flydsl = raw.get("flydsl") or {}
    for key in ("version", "commit"):
        _text(flydsl.get(key), f"{path}: flydsl.{key}")
    realignment = raw.get("realignment") or {}
    if not isinstance(realignment, dict):
        raise CatalogError(f"{path}: realignment must be an object")
    unknown = sorted(set(realignment) - {"version", "models"})
    if unknown:
        raise CatalogError(f"{path}: realignment states unknown fields {unknown}")
    if realignment:
        _text(realignment.get("version"), f"{path}: realignment.version")
        _texts(realignment.get("models"), f"{path}: realignment.models", nonempty=True)
    return Suite(name=_text(raw.get("name"), "suite.name"), version=_text(raw.get("version"), "suite.version"),
                 flydsl=dict(flydsl), hardware=dict(raw.get("hardware") or {}), image=raw.get("image"),
                 protocol={part: dict(values) for part, values in protocol.items()},
                 realignment=dict(realignment))


def parse_task(raw: dict[str, Any], directory: Path, suite: Suite) -> Task:
    if raw.get("schema") != TASK_SCHEMA:
        raise CatalogError(f"{directory}: schema must be {TASK_SCHEMA!r}")
    unknown_fields = sorted(set(raw) - TASK_FIELDS)
    if unknown_fields:
        raise CatalogError(f"{directory}: task.json states fields outside the allowlist: {unknown_fields}")
    task_id = _text(raw.get("id"), "id")
    if not _ID.match(task_id) or task_id != directory.name:
        raise CatalogError(f"{directory}: id {task_id!r} must be <op>.<format>.<scenario> and match its directory")
    what = task_id
    op, fmt, scenario = task_id.split(".", 2)
    phases = dict(((raw.get("shapes") or {}).get("phase")) or {})
    if not phases and scenario not in SCENARIOS:
        raise CatalogError(f"{what}: scenario must be one of {SCENARIOS}, or the task states each shape's phase "
                           f"(`shapes.phase`)")
    bad = sorted(shape for shape, phase in phases.items() if phase not in PHASES)
    if bad:
        raise CatalogError(f"{what}.shapes.phase: {bad} must be one of {PHASES}")
    entry = raw.get("entry") or {}
    _text(entry.get("module"), f"{what}.entry.module")
    _texts(entry.get("symbols"), f"{what}.entry.symbols", nonempty=True)
    if entry.get("call", "builder") not in ("builder", "direct"):
        raise CatalogError(f"{what}.entry.call must be 'builder' (returns a launch) or 'direct' (runs the kernel)")
    editable = _texts(raw.get("editable"), f"{what}.editable", nonempty=True)
    for item in editable:
        _relative(item, f"{what}.editable")
        if not item.startswith(EDITABLE_ROOT) or not item.endswith(EDITABLE_SUFFIXES):
            raise CatalogError(f"{what}.editable: {item} must be a {EDITABLE_SUFFIXES} file under {EDITABLE_ROOT}")
    subtree = _texts(raw.get("subtree"), f"{what}.subtree", nonempty=True)
    for item in subtree:
        if not item.startswith(EDITABLE_ROOT) or not item.endswith("/"):
            raise CatalogError(f"{what}.subtree: {item} must be a directory under {EDITABLE_ROOT}")
    if not all(any(path.startswith(root) for root in subtree) for path in editable):
        raise CatalogError(f"{what}: every editable file must lie in the subtree")
    dtypes = _texts(raw.get("dtypes"), f"{what}.dtypes", nonempty=True)
    tolerance = raw.get("tolerance")
    if not isinstance(tolerance, dict):
        raise CatalogError(f"{what}.tolerance must be an object")
    unknown = sorted(set(tolerance) - TOLERANCE_FIELDS)
    if unknown:
        raise CatalogError(f"{what}.tolerance states fields outside the allowlist: {unknown}")
    if tolerance.get("metric") not in TOLERANCE_METRICS:
        raise CatalogError(f"{what}.tolerance.metric must be one of {TOLERANCE_METRICS}")
    if not isinstance(tolerance.get("values"), dict) or not tolerance["values"]:
        raise CatalogError(f"{what}.tolerance.values must map dtypes to bounds")
    for key in ("family", "source"):
        _text(tolerance.get(key), f"{what}.tolerance.{key}")
    if tolerance["metric"] == "exact":
        if tolerance.get("level") is not None or tolerance.get("base") is not None:
            raise CatalogError(f"{what}.tolerance: an exact check has no tolerance level")
    else:
        if not isinstance(tolerance.get("base"), (int, float)) or isinstance(tolerance.get("base"), bool):
            raise CatalogError(f"{what}.tolerance.base must be a number")
        if not isinstance(tolerance.get("level"), (int, float)) or isinstance(tolerance.get("level"), bool):
            raise CatalogError(f"{what}.tolerance.level must be a number")
    tests = raw.get("tests") or {}
    unknown = sorted(set(tests) - TESTS_FIELDS)
    if unknown:
        raise CatalogError(f"{what}.tests states fields outside the allowlist: {unknown}")
    visible_tests = _texts(tests.get("visible"), f"{what}.tests.visible", nonempty=True)
    expect = tests.get("expect")
    if not isinstance(expect, dict) or set(expect) != {"passed", "skipped"}:
        raise CatalogError(f"{what}.tests.expect must state passed and skipped")
    own = tests.get("own")
    if own is not None and not (isinstance(own, dict) and own.get("file") == "visible_test.py"):
        raise CatalogError(f"{what}.tests.own must name visible_test.py")
    exec_mode = raw.get("exec_mode")
    if exec_mode not in EXEC_MODES:
        raise CatalogError(f"{what}.exec_mode must be one of {EXEC_MODES}")
    if phases and exec_mode != "cold":
        raise CatalogError(f"{what}.exec_mode is {exec_mode}; a task that states its shapes' phases runs `cold` (each "
                           f"shape by its phase)")
    if not phases and exec_mode != exec_mode_for(scenario):
        raise CatalogError(f"{what}.exec_mode is {exec_mode}; a {scenario} op runs {exec_mode_for(scenario)}")
    raw_shapes = raw.get("shapes") or {}
    visible = []
    for item in raw_shapes.get("visible") or []:
        if not isinstance(item, dict) or not _SHAPE_ID.match(str(item.get("id"))):
            raise CatalogError(f"{what}.shapes.visible entries must be objects with a simple id")
        params = {key: value for key, value in item.items() if key != "id"}
        if "dtype" in params and params["dtype"] not in dtypes:
            raise CatalogError(f"{what}: shape {item['id']} uses undeclared dtype {params['dtype']!r}")
        visible.append(Shape(item["id"], params))
    ids = [shape.shape_id for shape in visible]
    if len(set(ids)) != len(ids):
        raise CatalogError(f"{what}.shapes.visible has duplicate ids")
    timed = _texts(raw_shapes.get("timed"), f"{what}.shapes.timed", nonempty=True)
    unknown = sorted(set(timed) - set(ids))
    if unknown:
        raise CatalogError(f"{what}.shapes.timed names {unknown}, which are not visible shapes")
    if phases and (set(phases) - set(ids) or set(timed) - set(phases)):
        raise CatalogError(f"{what}.shapes.phase must name visible shapes and every timed one")
    unknown = sorted(set(raw_shapes) - {"visible", "timed", "phase", "provenance", "excluded", "served", "dispatch"})
    if unknown:
        raise CatalogError(f"{what}.shapes states fields outside the allowlist: {unknown}")
    stock_patches = []
    for item in raw.get("stock_patches") or []:
        if not (isinstance(item, dict) and re.fullmatch(r"[A-Za-z0-9_.-]+\.patch", str(item.get("file")))
                and re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256")))):
            raise CatalogError(f"{what}.stock_patches entries are {{file, sha256}}")
        stock_patches.append({"file": item["file"], "sha256": item["sha256"]})
    requires = raw.get("requires") or {}
    if not isinstance(requires, dict) or not all(re.fullmatch(r"[0-9a-f]{40}", str(v)) for v in requires.values()):
        raise CatalogError(f"{what}.requires maps checkout names to 40-character commits")
    allowed = _texts((raw.get("attribution") or {}).get("allowed_foreign"), f"{what}.attribution.allowed_foreign")
    for pattern in allowed:
        re.compile(pattern)
    task = Task(
        task_id=task_id, op=op, format=fmt, scenario=scenario, title=_text(raw.get("title"), f"{what}.title"),
        family=_text(raw.get("family"), "family"), starter_origin=_origin(raw.get("starter_origin"), what),
        models=_texts(raw.get("models"), f"{what}.models"),
        entry={"module": entry["module"], "symbols": list(entry["symbols"]),
               **({"call": entry["call"]} if entry.get("call") else {})}, editable=editable, subtree=subtree,
        source_files=_texts(raw.get("source_files"), f"{what}.source_files"), stock_patches=tuple(stock_patches),
        requires=dict(requires), visible_tests=visible_tests,
        tests_expect={"passed": int(expect["passed"]), "skipped": int(expect["skipped"])},
        tests_markers=tests.get("markers"), own_test=dict(own) if own else None, dtypes=dtypes,
        tolerance=tolerance, exec_mode=exec_mode, allowed_foreign=allowed,
        visible_shapes=tuple(visible), timed_shapes=timed,
        provenance=dict(raw_shapes.get("provenance") or {}), directory=directory, suite=suite, raw=raw, phases=phases,
        starter=dict(raw.get("starter") or {}),
        served={shape: list(entries) for shape, entries in (raw_shapes.get("served") or {}).items()},
        dispatch={shape: dict(entry) for shape, entry in (raw_shapes.get("dispatch") or {}).items()},
        excluded=dict(raw_shapes.get("excluded") or {}),
        concurrency=dict(_task_concurrency(raw.get("concurrency"), what)),
        residency=residency.load(directory))
    if task.starter or task.served or task.dispatch or task.excluded:
        from . import reach
        found: list[str] = []
        reach._structural(task, found)
        if found:
            raise CatalogError("; ".join(found))
    return task


def _task_concurrency(raw: Any, what: str) -> dict[str, str]:
    """The task's `concurrency` block: the gate exceptions it records, each with its reason."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise CatalogError(f"{what}.concurrency must be an object")
    unknown = sorted(set(raw) - {"pool_wrap"})
    if unknown:
        raise CatalogError(f"{what}.concurrency states fields outside the allowlist: {unknown}")
    out: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(value, str) or not value.strip():
            raise CatalogError(f"{what}.concurrency.{key} must be a non-empty reason string")
        out[key] = value.strip()
    return out


def load_task(task_id: str, *, root: Path | None = None, suite: Suite | None = None) -> Task:
    directory = (root or paths.tasks()) / task_id
    if not (directory / "task.json").is_file():
        raise CatalogError(f"no task {task_id!r} under {directory.parent}")
    return parse_task(json.loads((directory / "task.json").read_text()), directory, suite or load_suite())


def task_ids(root: Path | None = None) -> list[str]:
    base = root or paths.tasks()
    return sorted(path.name for path in base.iterdir() if (path / "task.json").is_file())


def load_all(root: Path | None = None) -> list[Task]:
    suite = load_suite()
    return [load_task(task_id, root=root, suite=suite) for task_id in task_ids(root)]


# ---- the catalog's fingerprint --------------------------------------------------------------------------------------
#
# The task tree and the evaluator are the benchmark, not the candidate. A workspace records their sha256 when it is
# laid out; every later evaluation in it proves the files are still those bytes. That is the flybench-side half of the
# workspace rule: the launcher also mounts the release read-only, but a job that stages it under the agent's writable
# directory gets the same guarantee from this check. (RULES: a patch may change only the task's kernel subtree.)

CATALOG_SCHEMA = "flybench.catalog/1"
CATALOG_IGNORED_DIRS = frozenset({"__pycache__", ".git", ".pytest_cache"})
CATALOG_IGNORED_SUFFIXES = (".pyc", ".pyo")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(path: Path) -> str:
    """A file's sha256, or a symlink as `link:<target>` plus the target's content when it is a readable file: a
    symlink is never followed out of the catalog silently."""
    link = f"link:{os.readlink(path)}" if path.is_symlink() else ""
    if path.is_file():
        return f"{link}:sha256:{_file_sha256(path)}" if link else f"sha256:{_file_sha256(path)}"
    return link or "missing"


def _catalog_roots(task: Task, root: Path) -> list[Path]:
    """The paths under `root` an evaluation of `task` reads: the evaluator itself, the task layer, shared helpers,
    suite.json and the stock patches. A path outside `root` is not part of this catalog (a test fixture's task
    directory, or an installed package beside it)."""
    candidates = [paths.PACKAGE, task.directory, task.directory.parent / "_shared", root / "suite.json",
                  root / "patches"]
    found: list[Path] = []
    for candidate in candidates:
        if not candidate.exists() and not candidate.is_symlink():
            continue
        try:
            relative = candidate.resolve().relative_to(root)
        except (OSError, ValueError):
            continue
        if relative not in [item.relative_to(root) for item in found]:
            found.append(root / relative)
    return found


def _catalog_files(root: Path, roots: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for base in roots:
        if base.is_symlink():
            if base.is_file():
                out[base.relative_to(root).as_posix()] = _digest(base)
            continue
        if base.is_file():
            out[base.relative_to(root).as_posix()] = _digest(base)
            continue
        if not base.is_dir():
            continue
        for directory, directories, files in os.walk(base):
            directories[:] = [name for name in directories
                              if name not in CATALOG_IGNORED_DIRS and not (Path(directory) / name).is_symlink()]
            for name in files:
                path = Path(directory) / name
                if path.suffix in CATALOG_IGNORED_SUFFIXES:
                    continue
                out[path.relative_to(root).as_posix()] = _digest(path)
    return dict(sorted(out.items()))


def fingerprint(task: Task, root: Path | None = None) -> dict[str, Any]:
    """The sha256 of every file an evaluation of `task` reads from the release tree.

    The record is stored in the workspace (`/job/.flybench/workspace.json`) and checked before every evaluation; a
    run after a changed task, bar or evaluator file is refused instead of timing against a substituted bar.
    """
    base = (root or paths.root()).resolve()
    roots = _catalog_roots(task, base)
    files = _catalog_files(base, roots)
    canonical = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema": CATALOG_SCHEMA, "task": task.task_id, "root": str(base),
            "roots": [item.relative_to(base).as_posix() for item in roots],
            "files": files, "sha256": canonical}


def _catalog_problem(record: Any, expected_root: Path | None = None) -> str | None:
    """Why `record` no longer matches the tree under its root, or None."""
    if not isinstance(record, dict) or record.get("schema") != CATALOG_SCHEMA:
        return "the workspace has no catalog fingerprint (rerun `flybench workspace` to lay it out again)"
    try:
        root = Path(str(record["root"]))
    except (KeyError, TypeError):
        return "the workspace's catalog fingerprint has no root"
    if expected_root is not None:
        try:
            same = root.resolve() == expected_root.resolve()
        except OSError:
            same = False
        if not same:
            return (f"the workspace was laid out from {root}, but this evaluator reads {expected_root}; "
                    "the catalog cannot be proven")
    if not root.is_dir():
        return f"the task catalog {root} is gone; the workspace cannot be evaluated"
    files = record.get("files")
    if not isinstance(files, dict) or not all(isinstance(key, str) and isinstance(value, str)
                                              for key, value in files.items()):
        return "the workspace's catalog fingerprint is malformed (rerun `flybench workspace`)"
    changed = []
    for relative, expected in sorted(files.items()):
        path = root / relative
        try:
            found = _digest(path) if (path.is_symlink() or path.is_file()) else None
        except OSError as exc:
            found = f"unreadable: {exc.strerror}"
        if found != expected:
            changed.append(f"{relative} (expected {expected[:20]}, found {str(found)[:20]})")
    roots = record.get("roots") if isinstance(record.get("roots"), list) else []
    for relative in roots:
        if not isinstance(relative, str) or not relative or relative.startswith("/") or ".." in Path(relative).parts:
            return "the workspace's catalog fingerprint has an unsafe root (rerun `flybench workspace`)"
        base = root / relative
        if not base.exists() and not base.is_symlink():
            changed.append(f"{relative} (missing)")
            continue
        for directory, directories, names in os.walk(base):
            directories[:] = [name for name in directories
                              if name not in CATALOG_IGNORED_DIRS and not (Path(directory) / name).is_symlink()]
            for name in names:
                path = Path(directory) / name
                if path.suffix in CATALOG_IGNORED_SUFFIXES:
                    continue
                item = path.relative_to(root).as_posix()
                if item not in files:
                    changed.append(f"{item} (a file the workspace did not lay out)")
    if not changed:
        return None
    shown = ", ".join(changed[:4]) + (f" and {len(changed) - 4} more" if len(changed) > 4 else "")
    return (f"the task catalog changed since the workspace was laid out: {shown}; /job/evaluate refuses a run on a "
            "modified task or bar (restore the file, or lay the workspace out again)")


def workspace_problem(job: Path, *, expected_root: Path | None = None,
                      required: bool = False) -> str | None:
    """Why the workspace at `job` no longer matches the catalog it was laid out from, or None.

    A directory without `.flybench/workspace.json` is not a flybench workspace (official scoring runs without one);
    a workspace whose record has no fingerprint fails closed, so deleting the fingerprint cannot turn the check off.
    `required` makes a job directory that looks like a workspace without its record fail too.
    """
    state = Path(job) / ".flybench"
    path = state / "workspace.json"
    try:
        info = json.loads(path.read_text())
    except FileNotFoundError:
        if state.is_dir() or (required and (Path(job) / "TASK.md").is_file()):
            return f"{path} is missing; the workspace cannot be proven (rerun `flybench workspace`)"
        return None
    except (OSError, json.JSONDecodeError) as exc:
        return f"{path} cannot be read ({exc}); the workspace cannot be proven"
    if not isinstance(info, dict):
        return f"{path} is not a workspace record"
    return _catalog_problem(info.get("catalog"), expected_root)


def record_workspace_problem(job: Path, problem: str) -> None:
    """Keep the refusal in the job's artifacts, so a restored tree does not hide that a run was attempted."""
    out = Path(job) / "artifacts" / "catalog-changed.json"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"checked_at": time.time(), "problem": problem}, indent=1) + "\n")
    except OSError:
        pass
