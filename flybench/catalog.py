"""The task catalog: one flat directory per task under `tasks/`, and the suite file that pins the toolchain.

A task is one operator in one data format for one model (`<kernel>.<format>.<model>`), across deployments,
parallelism, engines and bars: the unit an agent works on, the evaluation scores and an upstream pull request would
carry. Its shapes are its timed shapes, every one scored. Several tasks may share one starter file.

`tasks/<id>/` holds:

- `task.json`: the starter (entry point, editable files and the source subtree a patch may touch), the visible tests,
  the element-wise bound (one for every side), the timed deployment shapes (with where production serves them), the
  execution mode (`cold-graph` or `cold-eager`, see `EXEC_MODES`) and the starter patches the starter tree carries;
- `bars.json`: per timed shape, the bar: the faster of production's dispatch there (its launch on the task's FlyDSL
  code, or its own kernel) and the starting code at its default launch, frozen to one side (`launch` or `external`)
  and how the evaluator runs it (`flybench/bars.py`);
- `task.py`: the task layer (input generator, fp32 reference, the starter's adapter, production's kernels);
- `interface.md`: the contract in prose; `visible_test.py` where the task ships its own test.

`suite.json` pins the FlyDSL release every starter tree is built from and the protocol shared by every task.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths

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
    "stock_patches", "requires", "tests", "dtypes", "tolerance", "exec_mode", "attribution", "shapes",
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


@dataclass(frozen=True)
class Task:
    task_id: str
    op: str
    format: str
    scenario: str
    title: str
    family: str
    #: `upstream`: the starting code is the upstream target's FlyDSL source (a win is a change to it); `adoption`:
    #: written for this benchmark where production runs no FlyDSL kernel for the format (a win is an adoption).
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
    return Suite(name=_text(raw.get("name"), "suite.name"), version=_text(raw.get("version"), "suite.version"),
                 flydsl=dict(flydsl), hardware=dict(raw.get("hardware") or {}), image=raw.get("image"),
                 protocol={part: dict(values) for part, values in protocol.items()})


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
    unknown = sorted(set(raw_shapes) - {"visible", "timed", "phase", "provenance", "excluded"})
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
    return Task(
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
        provenance=dict(raw_shapes.get("provenance") or {}), directory=directory, suite=suite, raw=raw, phases=phases)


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
