"""Freeze-time reach check (owner decisions 80 and 93): a 0.2.0 task's shapes and bars still name the deployment that
serves them and the production dispatch the bar was pinned to, and a direct-upstream task times only the shapes
production dispatches its editable kernel at.

A realigned task states in `task.json`:

- `starter`: where the starting code comes from (`origin`, `repo`, `path`, `commit`), whether a win is a direct
  upstream diff or an adoption (`win`), and the per-shape production reach of the kernel (`production_reach`);
- `shapes.served`: per served shape, every served configuration (`config`, `engine`, `tp`, `ep`, `recipe`, `m_range`,
  and the engine/aiter commits the deployment pin records);
- `shapes.dispatch`: per timed shape, the production dispatch the bar was re-pinned to (`config`, `engine` and its
  commit, `aiter_commit`, `library`, `kernel`, the tuned `table` and `row` where one applies, and `launch`);
- `shapes.excluded`: the served shapes a direct-upstream task does not time because production sends the op to another
  backend there (`starter.production_reach` other-backend): an object with the production `dispatch` (the record
  `shapes.dispatch` carries), the `reason` and an `adoption` pointer to the adoption coverage (`docs/ADOPTION.md`).

`bars.json` carries the same production dispatch on every timed shape (`production`; `production_kernel` for the
kernel/library) and the frozen side (`bar.side`). The check fails when a timed shape has no served configuration or
no recorded dispatch, when a served/dispatch/reach entry names a shape that is not a visible shape, when a bar's
production dispatch disagrees with the task record, or when the frozen side cannot run the recorded dispatch.

Owner decision 93 (0.2.2): a `direct-upstream-diff` task times only shapes at which production dispatches the task's
editable kernel (`starter.production_reach == "production"`). A served shape at which production sends the op to
another backend (reach `other-backend`) or replaces it with another kernel (`replaced`) is not timed: it stays in
`shapes.excluded` as an object with its production dispatch, its reason and an adoption pointer, and belongs to
adoption coverage (`docs/ADOPTION.md`), where 0.3.0's adoption tasks take it up. A shape production no longer calls
the kernel at (`moved`, `none`) has no production kernel to dispatch: it is not timed either and is excluded with a
reason string. `problems()` refuses a direct-upstream task that times a shape whose reach is not `production`, a
served shape with no recorded reach (shapes.served, starter.production_reach and shapes.provenance name the same
shapes), and an excluded served other-backend shape without its dispatch, reason or adoption pointer;
`flybench check` and `flybench freeze` both run it.

`flybench check` calls `problems()` for every task; `flybench freeze` refuses to write a receipt while it reports a
problem. Tasks outside the suite's `realignment.models` are checked only where they carry the records (backward
compatibility with a tree that has not been realigned).
"""

from __future__ import annotations

import re
from typing import Any

from . import bars
from .catalog import Task

SCHEMA_FIELDS = ("starter", "served", "dispatch")
REACH = ("production", "other-backend", "replaced", "moved", "none")
WINS = ("direct-upstream-diff", "adoption")
LIBRARIES = set(bars.LIBRARIES) | {"torch"}
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SERVED_FIELDS = frozenset({"config", "engine", "engine_commit", "aiter_commit", "tp", "ep", "recipe", "m_range",
                            "image", "chosen", "source"})
_DISPATCH_FIELDS = frozenset({"config", "engine", "engine_commit", "aiter_commit", "library", "kernel", "table", "row",
                              "launch", "image", "repository"})
_STARTER_FIELDS = frozenset({"origin", "repo", "path", "commit", "win", "production_reach"})
_EXCLUDED_FIELDS = frozenset({"dispatch", "reason", "adoption"})


def adoption_anchor(task_id: str) -> str:
    """The GitHub anchor of a task's section in `docs/ADOPTION.md` (dots dropped, as GitHub renders headings)."""
    return "".join(ch for ch in task_id.lower() if ch.isalnum() or ch in "-_")


def has_records(task: Task) -> bool:
    """Whether the task carries any of the 0.2.0 provenance records."""
    return bool(task.starter or task.served or task.dispatch)


def required(task: Task) -> bool:
    """Whether the task's suite makes the 0.2.0 provenance records mandatory for this task's model."""
    models = (task.suite.realignment or {}).get("models") or []
    return bool(models and set(task.models) & set(models))


def _commit(value: Any, optional: bool = False) -> bool:
    if value is None:
        return optional
    return isinstance(value, str) and bool(_COMMIT.match(value))


def _shape_set(problems: list[str], what: str, keys, within: set[str], required: set[str], task_id: str, *,
               label: str = "visible") -> None:
    """`what` may name only shapes in `within` and must name every shape in `required` (the timed ones)."""
    for shape in sorted(set(keys) - within):
        problems.append(f"{task_id}: {what} names {shape}, which is not a {label} shape")
    for shape in sorted(required - set(keys)):
        problems.append(f"{task_id}: timed shape {shape} has no {what}")


def _dispatch_record(problems: list[str], where: str, entry: dict) -> None:
    """A production dispatch record (`shapes.dispatch[shape]` or an excluded shape's `dispatch`)."""
    unknown = sorted(set(entry) - _DISPATCH_FIELDS)
    if unknown:
        problems.append(f"{where} states fields outside the allowlist: {unknown}")
    for key in ("config", "engine"):
        if not isinstance(entry.get(key), str) or not entry[key].strip():
            problems.append(f"{where}.{key} must be a non-empty string")
    if not _commit(entry.get("engine_commit")):
        problems.append(f"{where}.engine_commit must be a 40-character commit")
    if not _commit(entry.get("aiter_commit"), optional=True):
        problems.append(f"{where}.aiter_commit must be a 40-character commit or null")
    if entry.get("library") is not None and entry.get("library") not in LIBRARIES:
        problems.append(f"{where}.library must be one of {sorted(LIBRARIES)} or null")
    if entry.get("kernel") is not None and (not isinstance(entry["kernel"], str) or not entry["kernel"].strip()):
        problems.append(f"{where}.kernel must be a non-empty string or null")
    if entry.get("table") is not None and not isinstance(entry["table"], str):
        problems.append(f"{where}.table must be a string or null")
    if entry.get("row") is not None and not isinstance(entry["row"], dict):
        problems.append(f"{where}.row must be an object or null")
    if entry.get("launch") is not None and not isinstance(entry["launch"], dict):
        problems.append(f"{where}.launch must be an object or null")


def _structural(task: Task, problems: list[str]) -> None:
    """Record-shape checks that do not need bars.json (also used by the catalog at parse time)."""
    task_id = task.task_id
    visible = {shape.shape_id for shape in task.visible_shapes}
    starter = task.starter or {}
    if starter:
        unknown = sorted(set(starter) - _STARTER_FIELDS)
        if unknown:
            problems.append(f"{task_id}.starter states fields outside the allowlist: {unknown}")
        if starter.get("origin") not in ("upstream", "adoption"):
            problems.append(f"{task_id}.starter.origin must be upstream or adoption")
        elif starter.get("origin") != task.starter_origin:
            problems.append(f"{task_id}.starter.origin {starter.get('origin')!r} is not starter_origin "
                            f"{task.starter_origin!r}")
        for key in ("repo", "path"):
            if not isinstance(starter.get(key), str) or not starter[key].strip():
                problems.append(f"{task_id}.starter.{key} must be a non-empty string")
        if not _commit(starter.get("commit"), optional=True):
            problems.append(f"{task_id}.starter.commit must be a 40-character commit or null")
        if starter.get("win") not in WINS:
            problems.append(f"{task_id}.starter.win must be one of {list(WINS)}")
        reach = starter.get("production_reach")
        if not isinstance(reach, dict) or not reach:
            problems.append(f"{task_id}.starter.production_reach must map every timed shape to its reach")
        else:
            for shape, value in reach.items():
                if shape not in visible:
                    problems.append(f"{task_id}.starter.production_reach names {shape}, which is not a visible shape")
                if value not in REACH:
                    problems.append(f"{task_id}.starter.production_reach[{shape}] must be one of {list(REACH)}")

    served = task.served or {}
    for shape in sorted(set(served) - visible):
        problems.append(f"{task_id}.shapes.served names {shape}, which is not a visible shape")
    for shape, entries in served.items():
        if not isinstance(entries, list) or not entries:
            problems.append(f"{task_id}.shapes.served[{shape}] must be a non-empty list of configurations")
            continue
        for index, entry in enumerate(entries):
            where = f"{task_id}.shapes.served[{shape}][{index}]"
            if not isinstance(entry, dict):
                problems.append(f"{where} must be an object")
                continue
            unknown = sorted(set(entry) - _SERVED_FIELDS)
            if unknown:
                problems.append(f"{where} states fields outside the allowlist: {unknown}")
            if not isinstance(entry.get("config"), str) or not entry["config"].strip():
                problems.append(f"{where}.config must be a non-empty string")
            if not isinstance(entry.get("engine"), str) or not entry["engine"].strip():
                problems.append(f"{where}.engine must be a non-empty string")
            if not _commit(entry.get("engine_commit")):
                problems.append(f"{where}.engine_commit must be a 40-character commit")
            if not _commit(entry.get("aiter_commit"), optional=True):
                problems.append(f"{where}.aiter_commit must be a 40-character commit or null")
            for key in ("tp", "ep"):
                value = entry.get(key)
                if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                    problems.append(f"{where}.{key} must be a positive integer")
            if not isinstance(entry.get("recipe"), str) or not entry["recipe"].strip():
                problems.append(f"{where}.recipe must be a non-empty string")
            span = entry.get("m_range")
            if not (isinstance(span, list) and len(span) == 2
                    and all(isinstance(v, int) and not isinstance(v, bool) for v in span)
                    and 0 <= span[0] <= span[1]):
                problems.append(f"{where}.m_range must be [min, max] with 0 <= min <= max")

    dispatch = task.dispatch or {}
    for shape in sorted(set(dispatch) - visible):
        problems.append(f"{task_id}.shapes.dispatch names {shape}, which is not a visible shape")
    for shape, entry in dispatch.items():
        where = f"{task_id}.shapes.dispatch[{shape}]"
        if not isinstance(entry, dict):
            problems.append(f"{where} must be an object")
            continue
        _dispatch_record(problems, where, entry)

    excluded = task.excluded or {}
    for shape, entry in excluded.items():
        where = f"{task_id}.shapes.excluded[{shape}]"
        if isinstance(entry, str):
            if not entry.strip():
                problems.append(f"{where} must be a non-empty reason string")
            continue
        if not isinstance(entry, dict):
            problems.append(f"{where} must be a reason string or an object with dispatch, reason and adoption")
            continue
        unknown = sorted(set(entry) - _EXCLUDED_FIELDS)
        if unknown:
            problems.append(f"{where} states fields outside the allowlist: {unknown}")
        if not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
            problems.append(f"{where}.reason must be a non-empty string")
        if not isinstance(entry.get("adoption"), str) or not entry["adoption"].strip():
            problems.append(f"{where}.adoption must name the adoption coverage (a non-empty string)")
        elif entry["adoption"] != f"docs/ADOPTION.md#{adoption_anchor(task_id)}":
            problems.append(f"{where}.adoption must be docs/ADOPTION.md#{adoption_anchor(task_id)} (the task's "
                            f"adoption-coverage section), not {entry['adoption']!r}")
        if not isinstance(entry.get("dispatch"), dict):
            problems.append(f"{where}.dispatch must be the production dispatch record")
        else:
            _dispatch_record(problems, f"{where}.dispatch", entry["dispatch"])


def _same(problems: list[str], where: str, what: str, got: Any, want: Any) -> None:
    if got != want:
        problems.append(f"{where}: {what} {got!r} does not match the recorded dispatch {want!r}")


def _served_match(problems: list[str], where: str, served: list[dict], dispatch: dict) -> None:
    """The dispatch names one of the shape's served configurations, with that configuration's engine and commits."""
    match = [item for item in served if item.get("config") == dispatch.get("config")]
    if not match:
        problems.append(f"{where}: dispatch config {dispatch.get('config')!r} is not one of the shape's served "
                        f"configurations {[item.get('config') for item in served]}")
        return
    config = match[0]
    for key in ("engine", "engine_commit", "aiter_commit"):
        if dispatch.get(key) != config.get(key):
            problems.append(f"{where}: dispatch {key} {str(dispatch.get(key))[:12]} is not served configuration "
                            f"{config.get('config')}'s {str(config.get(key))[:12]}")


def problems(task: Task, table: bars.Bars | None = None) -> list[str]:
    """Every reason the task's recorded configuration/commits and its frozen bars no longer match, or []."""
    if not has_records(task):
        return [f"{task.task_id}: the 0.2.0 catalog requires starter, shapes.served and shapes.dispatch provenance "
                f"for this model"] if required(task) else []
    if table is None:
        try:
            table = bars.load(task)
        except bars.BarsError as exc:
            return [str(exc)]
        if table is None:
            return [f"{task.task_id}: no bars.json to check the recorded production dispatch against"]

    found: list[str] = []
    _structural(task, found)
    visible = {shape.shape_id for shape in task.visible_shapes}
    timed = set(task.timed_shapes)
    served_map = task.served or {}
    starter = task.starter or {}
    reach_map = starter.get("production_reach") or {}
    _shape_set(found, "shapes.served", served_map.keys(), visible, timed, task.task_id)
    _shape_set(found, "shapes.dispatch", (task.dispatch or {}).keys(), timed, timed, task.task_id,
               label="timed")
    _shape_set(found, "starter.production_reach", reach_map.keys(), visible, timed, task.task_id)
    # Every served shape records its production reach: a shape cannot leave `shapes.timed` (or be downgraded to a
    # reason string in `shapes.excluded`) without its reach still being on record (owner decision 93).
    for shape in sorted(set(served_map) - set(reach_map)):
        found.append(f"{task.task_id}.{shape}: shapes.served names the shape but starter.production_reach records "
                     f"no reach for it")
    for shape in sorted(set(reach_map) - set(served_map)):
        found.append(f"{task.task_id}.{shape}: starter.production_reach names the shape but shapes.served records "
                     f"no served configuration")
    # A shape's provenance record is its derivation record: a shape that carries one is served, so it cannot be
    # dropped from shapes.served and starter.production_reach while its provenance stays behind.
    for shape in sorted(set(task.provenance) - set(served_map)):
        found.append(f"{task.task_id}.{shape}: shapes.provenance names the shape but shapes.served records no "
                     f"served configuration")
    excluded = task.excluded or {}
    direct = starter.get("win") == "direct-upstream-diff"
    if direct:
        if starter.get("origin") != "upstream":
            found.append(f"{task.task_id}.starter.win is direct-upstream-diff but origin is {starter.get('origin')!r}")
        if not _commit(starter.get("commit")):
            found.append(f"{task.task_id}.starter.win is direct-upstream-diff without a starter commit")
        if not any(value == "production" for value in reach_map.values()):
            found.append(f"{task.task_id}.starter.win is direct-upstream-diff but no shape records production reach")
        # Owner decision 93: a direct-upstream task times only the shapes production dispatches its editable kernel
        # at (`production_reach == production`). A served shape production sends to another backend (or replaces
        # with another kernel) stays in `shapes.excluded` with its dispatch, its reason and an adoption pointer.
        for shape in task.timed_shapes:
            if reach_map.get(shape) != "production":
                found.append(
                    f"{task.task_id}.{shape}: starter.win is direct-upstream-diff but production_reach is "
                    f"{reach_map.get(shape)!r}, not production: a direct-upstream task times only shapes at which "
                    f"production dispatches the task's editable kernel (RULES D14; owner decision 93) - move the "
                    f"shape to shapes.excluded with its dispatch, its reason and an adoption pointer")
    for shape, entry in sorted(excluded.items()):
        where = f"{task.task_id}.{shape}"
        reach = reach_map.get(shape)
        if shape in timed:
            found.append(f"{where}: is timed and also in shapes.excluded")
            continue
        if not isinstance(entry, dict):
            if direct and reach in ("other-backend", "replaced"):
                found.append(f"{where}: production_reach is {reach!r}: a served shape production sends to another "
                             f"backend records its dispatch, its reason and an adoption pointer (an object in "
                             f"shapes.excluded), not a reason string (RULES D14; owner decision 93)")
            continue
        if shape not in visible:
            found.append(f"{task.task_id}: shapes.excluded names {shape}, which is not a visible shape")
            continue
        if reach is None:
            found.append(f"{where}: shapes.excluded records no production_reach: an excluded served shape records "
                         f"the reach production has at it (other-backend or replaced)")
        elif reach == "production":
            found.append(f"{where}: is in shapes.excluded but production_reach is production: a direct-upstream "
                         f"task times every shape production dispatches its editable kernel at (RULES D14; owner "
                         f"decision 93)")
        elif reach in ("moved", "none"):
            found.append(f"{where}: production_reach is {reach!r}: a shape production no longer calls the kernel at "
                         f"has no production kernel to dispatch, so it is excluded with a reason string, not a "
                         f"dispatch record")
        served = served_map.get(shape) or []
        if not served:
            found.append(f"{where}: shapes.excluded records no served configuration (shapes.served)")
        dispatch = entry.get("dispatch") or {}
        if isinstance(dispatch, dict) and dispatch:
            if not dispatch.get("kernel"):
                found.append(f"{where}: shapes.excluded dispatch names no production kernel")
            if not dispatch.get("library"):
                found.append(f"{where}: shapes.excluded dispatch names no production library")
            if served:
                _served_match(found, f"{where} shapes.excluded", served, dispatch)
    if direct:
        for shape, value in sorted(reach_map.items()):
            if shape in timed:
                continue
            entry = excluded.get(shape)
            if value == "production":
                found.append(
                    f"{task.task_id}.{shape}: production_reach is production but the shape is not timed: a "
                    f"direct-upstream task times every shape production dispatches its editable kernel at (RULES "
                    f"D14; owner decision 93)")
            elif entry is None:
                found.append(
                    f"{task.task_id}.{shape}: production_reach is {value!r} and the shape is not timed: a "
                    f"direct-upstream task records it in shapes.excluded - with its dispatch, its reason and an "
                    f"adoption pointer when production sends the op to another backend, or with its reason when "
                    f"production no longer calls the kernel there (RULES D14; owner decision 93)")

    for shape in task.timed_shapes:
        served = (task.served or {}).get(shape) or []
        dispatch = (task.dispatch or {}).get(shape) or {}
        entry = table.entries.get(shape) or {}
        reach = reach_map.get(shape)
        where = f"{task.task_id}.{shape}"
        if not dispatch:
            continue
        if served:
            _served_match(found, where, served, dispatch)
        if reach in ("moved", "none"):
            if dispatch.get("kernel"):
                found.append(f"{where}: reach is {reach} but the dispatch names kernel {dispatch.get('kernel')!r}")
        elif not dispatch.get("kernel"):
            found.append(f"{where}: reach is {reach} but the dispatch names no production kernel")
        if reach == "production" and dispatch.get("library") != "flydsl":
            found.append(f"{where}: reach is production but dispatch library is {dispatch.get('library')!r}, not "
                         f"flydsl")

        bar = entry.get("bar") or {}
        side = bar.get("side")
        launch_from = entry.get("launch_from")
        production = entry.get("production") or {}
        kernel = entry.get("production_kernel") or {}
        external = entry.get("external") or {}
        for key in ("config", "engine", "engine_commit", "aiter_commit", "library", "kernel"):
            if key not in production:
                found.append(f"{where}: bars.json production has no {key}")
            else:
                _same(found, where, f"bar production.{key}", production.get(key), dispatch.get(key))
        for key in ("table", "row"):
            if key in dispatch and dispatch.get(key) is not None:
                _same(found, where, f"bar production.{key}", production.get(key), dispatch.get(key))
        if dispatch.get("launch") is not None:
            if "launch" not in production:
                found.append(f"{where}: bars.json production has no launch")
            else:
                _same(found, where, "bar production.launch", production.get("launch"), dispatch.get("launch"))
        for key in ("kernel", "library"):
            if key in kernel:
                _same(found, where, f"bar production_kernel.{key}", kernel.get(key), dispatch.get(key))
        for key, want in (("commit", dispatch.get("aiter_commit")),
                          ("aiter_commit", dispatch.get("aiter_commit")),
                          ("engine_commit", dispatch.get("engine_commit"))):
            if key in kernel:
                _same(found, where, f"bar production_kernel.{key}", kernel.get(key), want)
        if reach in ("moved", "none") and (side != "launch" or launch_from != "starter"):
            found.append(f"{where}: reach is {reach}, so the bar must be the starting code (launch/start), not "
                         f"{side!r}/{launch_from!r}")
        if side == "launch" and launch_from == "production":
            if dispatch.get("library") != "flydsl":
                found.append(f"{where}: launch_from production needs production's dispatch to be the task's FlyDSL "
                             f"kernel, not {dispatch.get('library')!r}")
            want = dispatch.get("launch")
            if want is not None:
                _same(found, where, "production launch", entry.get("launch"), want)
        elif side == "external":
            if external.get("library") != dispatch.get("library"):
                found.append(f"{where}: external.library {external.get('library')!r} is not the recorded dispatch "
                             f"library {dispatch.get('library')!r}")
    return found


def assert_ok(task: Task, table: bars.Bars | None = None) -> None:
    """Raise ValueError naming the first reach problems; used before freezing a task's times."""
    found = problems(task, table)
    if found:
        shown = "; ".join(found[:4]) + (f"; and {len(found) - 4} more" if len(found) > 4 else "")
        raise ValueError(f"{task.task_id}: reach check failed: {shown}")
