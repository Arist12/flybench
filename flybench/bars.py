"""Per-shape bars: what the candidate is timed against on each shape, and how the evaluator runs it.

The bar on a shape is the faster of production's dispatched kernel (at production's pin and launch, never a launch
found by a sweep) and the task's FlyDSL starting code at its default launch; `bars.json` freezes the choice for every
timed shape (`bar.side`):

- `launch`: the task's FlyDSL code runs as the bar (the evaluator's `production` side; `launch` holds the launch
  arguments, `{}` for the tree's own dispatch). `launch_from` says whose dispatch it is: `production` (production
  runs this FlyDSL kernel, at the pinned images' launch), `starter` (the task's FlyDSL starting code at its default launch beats production's dispatched kernel, on an
  upstream or an adoption task; `bar.set_by` is then `starting code`). A change that only re-picks a launch is a
  tuned-row pull request and counts.
- `external`: production's own kernel (CK, asm, HIP, Triton, hipBLASLt or FlyDSL at production's version), called
  through a task-layer function `external_<name>` in its external environment (`flybench/xenv.py`): production's code
  at its pin with its compiled modules, proven by the manifest's sha256 before it runs. A launch bar's entry may keep
  production's kernel for provenance; only an `external` side runs it.

Only the bar sides run beside the candidate, and a bar's time is never scaled. The `bar` object's times are informational (the agent's
table); the evaluator never reads a stored time as a score.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "flybench.bars/1"
LIBRARIES = ("hipblaslt", "triton", "gluon", "ck", "asm", "hip", "flydsl", "opus", "tilelang")
EXTERNAL = re.compile(r"^external_[a-z0-9_]+$")
SET_BY = ("production launch", "starting code", "production kernel")
SIDES = ("launch", "external")
LAUNCH_FROM = ("production", "starter")


class BarsError(ValueError):
    """A bars file is malformed or does not match its task."""


#: A bar side's fresh-process replica in a bar-vs-bar validation run (`external_replica`, `production_replica`): the same role.
REPLICA = "_replica"


def role(side: str) -> str:
    """The side whose code `side` runs: a replica runs its bar side's."""
    return side[:-len(REPLICA)] if side.endswith(REPLICA) else side


def is_replica(side: str) -> bool:
    return side.endswith(REPLICA)


def is_external(side: str) -> bool:
    """Whether an evaluation side runs production's own kernel (`external`, `external2`, ...: one per environment;
    their replicas too)."""
    side = role(side)
    return side == "external" or bool(re.fullmatch(r"external[2-9][0-9]*|external1[0-9]+", side))


def external_sides(externals: Mapping[str, Mapping[str, Any]]) -> dict[str, tuple[str | None, frozenset[str]]]:
    """The external sides an evaluation runs, each with its environment (None: the evaluator's own image) and the
    shapes it times: one process imports one copy of production's libraries, so shapes on different environments run
    on different sides: `external`, `external2`, ... (no environment first, then by name)."""
    groups: dict[str | None, set[str]] = {}
    for shape, entry in externals.items():
        groups.setdefault((entry.get("environment") or {}).get("name"), set()).add(shape)
    names = sorted(groups, key=lambda name: (name is not None, name or ""))
    return {("external" if index == 0 else f"external{index + 1}"): (name, frozenset(groups[name]))
            for index, name in enumerate(names)}


def same_code(entry: Mapping[str, Any] | None) -> bool:
    """Whether a shape's bar runs the starting code itself: the starting code at its default launch
    (`launch_from: starter`), or production's launch where it is the tree's own dispatch (`launch_from: production`,
    `launch: {}`). The unchanged starting code as the candidate is the same code as such a bar."""
    entry = entry or {}
    if (entry.get("bar") or {}).get("side") != "launch":
        return False
    return entry.get("launch_from") == "starter" or (entry.get("launch_from") == "production"
                                                     and entry.get("launch") == {})


@dataclass(frozen=True)
class Bars:
    task_id: str
    entries: dict[str, dict[str, Any]]
    sha256: str = ""
    launches: dict[str, dict[str, Any]] = field(default_factory=dict)
    externals: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def build(cls, task_id: str, entries: Mapping[str, Mapping[str, Any]], sha256: str = "") -> "Bars":
        checked = {shape: _entry(entry, f"{task_id}.bars.{shape}") for shape, entry in entries.items()}
        launches = {shape: entry["launch"] for shape, entry in checked.items()
                    if not entry.get("unjudged") and (entry.get("bar") or {}).get("side") == "launch"}
        externals = {shape: entry["external"] for shape, entry in checked.items()
                     if not entry.get("unjudged") and (entry.get("bar") or {}).get("side") == "external"}
        bars = cls(task_id, checked, sha256, launches, externals)
        bars.environments()
        return bars

    def environments(self) -> dict[str, str]:
        """Per external environment the entries name, the sha256 of its manifest."""
        out: dict[str, str] = {}
        for shape, entry in sorted(self.externals.items()):
            environment = entry.get("environment")
            if environment and out.setdefault(environment["name"], environment["manifest"]) != environment["manifest"]:
                raise BarsError(f"{self.task_id}.{shape}: environment {environment['name']} is named with two "
                                f"manifests")
        return out

    def summary(self) -> dict[str, Any]:
        """What a receipt keeps about the bars file: its digest and, per shape, who is expected to set the bar (the
        external callable only where the frozen side is `external`: a launch bar's entry may still name production's
        kernel for provenance, which never runs)."""
        out = {}
        for shape, entry in self.entries.items():
            bar = entry.get("bar") or {}
            external = entry.get("external") if bar.get("side") == "external" else None
            out[shape] = {"side": bar.get("side"), "set_by": bar.get("set_by"),
                          # which side ran, also where two share a callable (tools/freeze_sides.py matches all three)
                          **({"external": external["callable"],
                              "environment": (external.get("environment") or {}).get("name"),
                              **({"kwargs": external["kwargs"]} if external.get("kwargs") else {})}
                             if external else {}),
                          **({"launch_from": entry["launch_from"]}
                             if bar.get("side") == "launch" and entry.get("launch_from") else {})}
        return {"sha256": self.sha256, "shapes": out}


def _scalars(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not value:
        raise BarsError(f"{what} must be a non-empty object of keyword arguments")
    for key, item in value.items():
        if not (item is None or isinstance(item, (bool, int, float, str))):
            raise BarsError(f"{what}.{key} must be a scalar")
    return json.loads(json.dumps(value))


def _external(raw: Any, what: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or not EXTERNAL.match(str(raw.get("callable"))):
        raise BarsError(f"{what}.callable must name a task-layer function external_<name>")
    if raw.get("library") not in LIBRARIES:
        raise BarsError(f"{what}.library must be one of {LIBRARIES}")
    if raw.get("kwargs") is not None:
        _scalars(raw["kwargs"], f"{what}.kwargs")
    environment = raw.get("environment")
    if environment is not None and not (isinstance(environment, dict) and re.fullmatch(
            r"[a-z0-9][a-z0-9._-]*", str(environment.get("name"))) and re.fullmatch(
            r"[0-9a-f]{64}", str(environment.get("manifest")))):
        raise BarsError(f"{what}.environment must name an external environment and its manifest's sha256")
    if (raw.get("toolchain") or {}).get("scale") is not None:
        raise BarsError(f"{what}.toolchain.scale: a bar's time is never scaled; production's kernel runs at its pin")
    return raw


def _entry(raw: Any, what: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise BarsError(f"{what} must be an object")
    launch = raw.get("launch")
    if launch is not None:
        launch = _scalars(launch, f"{what}.launch") if launch else {}
    r = raw.get("R", 1)
    if not isinstance(r, int) or isinstance(r, bool) or r < 1:
        raise BarsError(f"{what}.R must be an integer >= 1")
    _external(raw.get("external"), f"{what}.external")
    if raw.get("unjudged") is not None and not (isinstance(raw["unjudged"], str) and raw["unjudged"].strip()):
        raise BarsError(f"{what}.unjudged must say why the shape cannot be judged")
    bar = raw.get("bar") or {}
    if bar.get("set_by") is not None and bar["set_by"] not in SET_BY:
        raise BarsError(f"{what}.bar.set_by must be one of {SET_BY}")
    side = bar.get("side")
    if side is not None and side not in SIDES:
        raise BarsError(f"{what}.bar.side must be one of {SIDES}")
    if raw.get("unjudged") is None:
        if side not in SIDES:
            raise BarsError(f"{what}.bar.side must be one of {SIDES}: every judged shape's bar is frozen to one side")
        if side == "launch" and (launch is None or raw.get("launch_from") not in LAUNCH_FROM):
            raise BarsError(f"{what}: a launch bar needs its `launch` ({{}} for the tree's own dispatch) and "
                            f"`launch_from` in {LAUNCH_FROM}")
        if side == "external" and not raw.get("external"):
            raise BarsError(f"{what}: the external side needs its `external` entry")
    return json.loads(json.dumps({**raw, "launch": launch, "R": r}))


def load(task) -> Bars | None:
    """The task's bars (None where it has no bars file; a release task always has one)."""
    path: Path = task.bars_path
    if not path.is_file():
        return None
    import hashlib

    raw = path.read_bytes()
    document = json.loads(raw)
    if document.get("schema") != SCHEMA or document.get("task") != task.task_id:
        raise BarsError(f"{path}: schema {SCHEMA!r} for task {task.task_id}")
    shapes = document.get("shapes") or {}
    missing = [shape for shape in task.timed_shapes if shape not in shapes]
    if missing:
        raise BarsError(f"{task.task_id}: timed shapes {missing} have no bar entry")
    unknown = sorted(set(shapes) - {shape.shape_id for shape in task.visible_shapes})
    if unknown:
        raise BarsError(f"{task.task_id}: bars name {unknown}, which are not visible shapes")
    timed = {shape: shapes[shape] for shape in task.timed_shapes}
    return Bars.build(task.task_id, timed, hashlib.sha256(raw).hexdigest())
