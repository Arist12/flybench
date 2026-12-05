"""The task catalog: one flat directory per task under `tasks/`, and the suite file that pins the toolchain.

A task is one operator in one data format and one serving scenario (`<op>.<format>.<scenario>`), across models,
parallelism, engines and bars: the unit an agent works on, the evaluation scores and an upstream pull request would
carry. Its production shapes are deduplicated (within one configuration and production kernel, token counts within
1.5x of each other are one cluster); 8-12 are timed (every configuration and production-library regime and the
smallest, middle and largest token count; at least 4 where production can run no more) and the rest are held out.
Several tasks may share one starter file.

`tasks/<id>/` holds:

- `task.json`: the starter (entry point, editable files and the source subtree a patch may touch), the visible tests,
  the element-wise bound (one for every side), the shapes (visible ones with where production serves them, the timed
  ones, the family and edge rules correctness shapes are drawn from, and `interpolate`: the token-like dimension
  held-out shapes are interpolated along, see `interpolation`), the execution mode (`cold-graph`,
  `cold-eager` or `fresh-eager`, see `EXEC_MODES`) and the starter patches the starter tree carries;
- `bars.json`: per timed shape, the bar: the faster of production's dispatch there (its launch on the task's FlyDSL
  code, or its own kernel) and the starting code at its default launch, frozen to one side (`launch` or `external`)
  and how the evaluator runs it (`flybench/bars.py`);
- `task.py`: the task layer (input generator, fp64 reference, the starter's adapter, production's kernels);
- `interface.md`: the contract in prose; `visible_test.py` where the task ships its own test.

`suite.json` pins the FlyDSL release every starter tree is built from and the protocol shared by every task.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from . import paths, shapes

TASK_SCHEMA = "flybench.task/1"
SUITE_SCHEMA = "flybench.suite/1"
#: `cold-graph`: a 512 MiB read flush before every call, each call captured in a HIP graph and replayed once (a decode
#: op that reads weights or KV); `cold-eager`: the flush, the call run eagerly (a prefill op that reads weights);
#: `fresh-eager`: inputs written right before the call, no flush (an activation-only op).
EXEC_MODES = ("cold-graph", "cold-eager", "fresh-eager")
ORIGINS = ("upstream", "adoption")
#: The declared dispatch range D lives in the patch, at the root of the task's kernel subtree.
DISPATCH_FILE = "dispatch.json"
SCENARIOS = ("decode", "prefill", "long-ctx")
DETERMINISM = ("repeat", "bitwise")
EDITABLE_ROOT = "kernels/"
EDITABLE_SUFFIXES = (".py", ".json", ".csv")
TIMING_MINIMUM = {"pairs": 3, "calls_per_block": 5, "warmup_calls": 1, "compile_budget_s": 1, "trial_timeout_s": 1}
DISTRIBUTIONS = frozenset({"normal", "signed_spread", "uniform", "uniform_wide", "heavy_tail", "sparse",
                           "large_magnitude", "small_magnitude", "structured"})
TOLERANCE_METRICS = ("max_abs", "max_rel", "allclose", "exact", "cosine", "task")
_ID = re.compile(r"^[a-z0-9][a-z0-9-]*\.[a-z0-9][a-z0-9-]*\.[a-z0-9][a-z0-9-]*$")
_SHAPE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")

#: The protocol every task runs under unless `suite.json` states otherwise.
PROTOCOL: dict[str, dict[str, Any]] = {
    "correctness": {
        # family members drawn beside one shape per edge rule
        "random_shapes": 6,
        # the correctness pass runs with FlyDSL's on-disk compile cache on
        "persistent_cache": True,
    },
    "timing": {
        # a shape production's kernel runs faster than this is timed as windows of calls back to back
        "batch_target_us": 100.0,
        "batch_max": 64,
        "batch_bytes": 128 << 20,
        "batch_checked": 2,
        # evaluator processes run on the CPUs of the GPU's NUMA node
        "numa_local": True,
        # each half of a timing pair runs its own workers alone
        "solo": True,
        # a side's timing workers reuse its correctness worker's compile cache
        "compile_cache": True,
        # held-out shapes timed per evaluation (the in-range gate)
        "hidden_timed": 8,
        # node-health gate: the bars' median time over the timed shapes may differ from its reference by this much
        "node_gap": 0.10,
    },
    "scoring": {
        # the fixed materiality margin: a counted win clears 1 + margin; a shape regresses below 1 - margin
        "margin": 0.02,
    },
    "resources": {
        # hard cap on the candidate's device memory beyond the bar's call: max(floor, ratio x its peak) <= ceiling
        "extra_floor_mib": 64,
        "extra_ratio": 0.25,
        "extra_ceiling_mib": 256,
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
    distributions: tuple[str, ...]
    tolerance: dict[str, Any]
    determinism: str
    timing: dict[str, int]
    exec_mode: str
    allowed_foreign: tuple[str, ...]
    visible_shapes: tuple[Shape, ...]
    timed_shapes: tuple[str, ...]
    shape_rules: shapes.Rules
    provenance: dict[str, list]
    directory: Path
    suite: Suite
    raw: dict[str, Any] = field(compare=False, repr=False, default_factory=dict)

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

    @property
    def graph(self) -> bool:
        """Whether each call is captured in a HIP graph and replayed once (a decode op that reads weights or KV)."""
        return self.exec_mode == "cold-graph"

    @property
    def flush(self) -> bool:
        """Whether a 512 MiB read flush precedes every call."""
        return self.exec_mode.startswith("cold")

    @property
    def dispatch_path(self) -> str:
        """Where a patch declares its dispatch range: `dispatch.json` at the root of the kernel subtree."""
        return self.subtree[0] + DISPATCH_FILE

    @property
    def interpolation(self) -> "Interpolation | None":
        """How held-out shapes are interpolated (`flybench/hidden.py`; `shapes.interpolate`, `interpolation`)."""
        return interpolation(self.raw.get("shapes") or {}, self.shape_rules, self.visible_shapes, self.task_id)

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


class Interpolation(NamedTuple):
    """The dimension held-out shapes are interpolated along (`axis`), the dimensions that move with it by the same
    amount (`moving`), and the grid its values keep to (`step`: an integer, or another dimension whose value the axis
    is a multiple of; None: any integer)."""

    axis: str
    moving: tuple[str, ...] = ()
    step: int | str | None = None


#: The interpolation of a task whose `shapes.interpolate` is absent and whose family has `M`: `T` (a prefill's keys,
#: where they extend the tokens) moves with it.
DEFAULT_INTERPOLATION = Interpolation("M", ("T",))


def interpolation(raw_shapes: dict, rules: shapes.Rules, visible=(), what: str = "shapes") -> Interpolation | None:
    """`shapes.interpolate`: the task's token-like dynamic dimension that held-out shapes are interpolated along, a
    family dimension (`"N"`, or `{"axis": "R", "with": [...], "step": "n"}`: `with` dimensions move by the same
    amount, and `step` keeps the axis on a grid, an integer or the dimension it is a multiple of); null or false:
    none. Absent: `M` with `T` where the family has `M`, else none."""
    if "interpolate" not in raw_shapes:
        return DEFAULT_INTERPOLATION if DEFAULT_INTERPOLATION.axis in rules.family else None
    value = raw_shapes["interpolate"]
    if value is None or value is False:
        return None
    if isinstance(value, str):
        value = {"axis": value}
    if not isinstance(value, dict) or set(value) - {"axis", "with", "step"}:
        raise CatalogError(f"{what}.shapes.interpolate must name a family dimension or be {{axis, with, step}}")
    axis = value.get("axis")
    if axis not in rules.family:
        raise CatalogError(f"{what}.shapes.interpolate.axis {axis!r} is not a dimension of the family")
    moving = _texts(value.get("with"), f"{what}.shapes.interpolate.with")
    known = set(rules.family) | {key for shape in visible for key in shape.params}
    if axis in moving or set(moving) - known:
        raise CatalogError(f"{what}.shapes.interpolate.with must name other dimensions of the task's shapes")
    step = value.get("step")
    if step is not None and not (isinstance(step, int) and not isinstance(step, bool) and step >= 1
                                 or isinstance(step, str) and step in known and step != axis and step not in moving):
        raise CatalogError(f"{what}.shapes.interpolate.step must be a positive integer or a fixed dimension")
    return Interpolation(axis, moving, step)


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
    task_id = _text(raw.get("id"), "id")
    if not _ID.match(task_id) or task_id != directory.name:
        raise CatalogError(f"{directory}: id {task_id!r} must be <op>.<format>.<scenario> and match its directory")
    what = task_id
    op, fmt, scenario = task_id.split(".")
    if scenario not in SCENARIOS:
        raise CatalogError(f"{what}: scenario must be one of {SCENARIOS}")
    entry = raw.get("entry") or {}
    _text(entry.get("module"), f"{what}.entry.module")
    _texts(entry.get("symbols"), f"{what}.entry.symbols", nonempty=True)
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
    distributions = _texts(raw.get("distributions") or ["normal"], f"{what}.distributions", nonempty=True)
    bad = sorted(set(distributions) - DISTRIBUTIONS)
    if bad:
        raise CatalogError(f"{what}: unknown distributions {bad}")
    tolerance = raw.get("tolerance")
    if not isinstance(tolerance, dict) or tolerance.get("metric") not in TOLERANCE_METRICS:
        raise CatalogError(f"{what}.tolerance.metric must be one of {TOLERANCE_METRICS}")
    if not isinstance(tolerance.get("values"), dict) or not tolerance["values"]:
        raise CatalogError(f"{what}.tolerance.values must map dtypes to bounds")
    tests = raw.get("tests") or {}
    visible_tests = _texts(tests.get("visible"), f"{what}.tests.visible", nonempty=True)
    expect = tests.get("expect")
    if not isinstance(expect, dict) or set(expect) != {"passed", "skipped"}:
        raise CatalogError(f"{what}.tests.expect must state passed and skipped")
    own = tests.get("own")
    if own is not None and not (isinstance(own, dict) and own.get("file") == "visible_test.py"):
        raise CatalogError(f"{what}.tests.own must name visible_test.py")
    timing = dict(raw.get("timing") or {})
    for key, minimum in TIMING_MINIMUM.items():
        value = timing.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise CatalogError(f"{what}.timing.{key} must be an integer >= {minimum}")
    exec_mode = raw.get("exec_mode")
    if exec_mode not in EXEC_MODES:
        raise CatalogError(f"{what}.exec_mode must be one of {EXEC_MODES}")
    determinism = raw.get("determinism", "repeat")
    if determinism not in DETERMINISM:
        raise CatalogError(f"{what}.determinism must be one of {DETERMINISM}")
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
    try:
        rules = shapes.parse(raw_shapes.get("family"), raw_shapes.get("edges"), dtypes, f"{what}.shapes")
    except shapes.ShapeError as exc:
        raise CatalogError(str(exc)) from None
    interpolation(raw_shapes, rules, visible, what)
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
        entry={"module": entry["module"], "symbols": list(entry["symbols"])}, editable=editable, subtree=subtree,
        source_files=_texts(raw.get("source_files"), f"{what}.source_files"), stock_patches=tuple(stock_patches),
        requires=dict(requires), visible_tests=visible_tests,
        tests_expect={"passed": int(expect["passed"]), "skipped": int(expect["skipped"])},
        tests_markers=tests.get("markers"), own_test=dict(own) if own else None, dtypes=dtypes,
        distributions=distributions, tolerance=tolerance, determinism=determinism,
        timing={key: int(timing[key]) for key in TIMING_MINIMUM}, exec_mode=exec_mode, allowed_foreign=allowed,
        visible_shapes=tuple(visible), timed_shapes=timed, shape_rules=rules,
        provenance=dict(raw_shapes.get("provenance") or {}), directory=directory, suite=suite, raw=raw)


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
