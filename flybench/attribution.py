"""Per-call GPU time and kernel attribution from profiler dispatch records.

The records come from rocprofiler-sdk (`rocprofv3 --kernel-trace
--memory-copy-trace`) and are normalised into `Trace` by the worker; nothing
the candidate prints or returns is read here.

The evaluator's marker kernels cut a worker's trace into windows: two empty
fences (before the code under test is imported, and after it has compiled),
then one window per call. Every dispatch that overlaps a call belongs to it:
it is timed, and it must come from a code object whose content hash is in
the worker's FlyDSL compile record. After the second fence, work outside the
calls may only use code objects the evaluator ran before the first fence.
Missing evidence is never read as FlyDSL.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

TRACE_SCHEMA = "flybench.trace/1"
KINDS = frozenset({"kernel", "copy", "memset"})
STORAGE = frozenset({"file", "memory"})
DIRECTIONS = frozenset({"h2d", "d2h", "d2d", "h2h"})
DEFAULT_ALLOWED_FOREIGN = ("FillFunctor", "__amd_rocclr_fillBuffer")
FENCES = 2


class TraceError(ValueError):
    """The trace is malformed, so no time or attribution can be read from it."""


@dataclass(frozen=True)
class CodeObject:
    code_object_id: int
    uri: str
    storage: str
    sha256: str | None = None


@dataclass(frozen=True)
class Dispatch:
    kind: str
    name: str
    start_ns: int
    end_ns: int
    queue: int = 0
    code_object_id: int | None = None
    direction: str | None = None


@dataclass(frozen=True)
class Trace:
    dispatches: tuple[Dispatch, ...]
    code_objects: dict[int, CodeObject] = field(default_factory=dict)
    flydsl_code_objects: frozenset[str] | None = None


def load(path: Path | str) -> Trace:
    return parse(json.loads(Path(path).read_text()))


def parse(document: dict) -> Trace:
    if document.get("schema") != TRACE_SCHEMA:
        raise TraceError(f"trace schema must be {TRACE_SCHEMA!r}")
    objects = {}
    for raw in document.get("code_objects") or []:
        item = CodeObject(
            code_object_id=int(raw["code_object_id"]),
            uri=str(raw["uri"]),
            storage=str(raw["storage"]),
            sha256=raw.get("sha256"),
        )
        if item.storage not in STORAGE:
            raise TraceError(f"code object {item.code_object_id} has storage {item.storage!r}")
        objects[item.code_object_id] = item
    dispatches = []
    for raw in document.get("dispatches") or []:
        item = Dispatch(
            kind=str(raw["kind"]),
            name=str(raw.get("name") or ""),
            start_ns=int(raw["start_ns"]),
            end_ns=int(raw["end_ns"]),
            queue=int(raw.get("queue") or 0),
            code_object_id=raw.get("code_object_id"),
            direction=raw.get("direction"),
        )
        if item.kind not in KINDS or item.end_ns < item.start_ns:
            raise TraceError(f"malformed dispatch {raw!r}")
        if item.kind == "copy" and item.direction not in DIRECTIONS:
            raise TraceError(f"copy without a direction: {raw!r}")
        dispatches.append(item)
    compiled = document.get("flydsl_code_objects")
    return Trace(
        dispatches=tuple(sorted(dispatches, key=lambda item: (item.start_ns, item.end_ns))),
        code_objects=objects,
        flydsl_code_objects=None if compiled is None else frozenset(compiled),
    )


@dataclass(frozen=True)
class Rules:
    """`allowed_foreign` admits fills by name, and only from code objects the evaluator ran first."""

    allowed_foreign: tuple[str, ...] = DEFAULT_ALLOWED_FOREIGN
    allow_d2d: bool = False

    def foreign_allowed(self, name: str) -> bool:
        return any(re.search(pattern, name) for pattern in self.allowed_foreign)


@dataclass(frozen=True)
class Window:
    """From the opening marker's end to the closing marker's start; `opened_ns` is the opening marker's start."""

    index: int
    begin_ns: int
    end_ns: int
    opened_ns: int = 0


@dataclass(frozen=True)
class CallVerdict:
    """`kernels`: the call's FlyDSL dispatches as `<code object sha256>:<kernel name>`, sorted; unattributed, every
    kernel dispatch as `<code object file or memory>:<kernel name>`. `busy_ns` is the union of the window's dispatch
    intervals, `span_ns` the first start to the last end, `sum_ns` the sum of their durations (equal when none
    overlap), `intervals` every dispatch's (start, end) in start order."""

    index: int
    ok: bool
    busy_ns: int
    span_ns: int
    flydsl_dispatches: int
    violations: tuple[str, ...]
    kernels: tuple[str, ...] = ()
    sum_ns: int = 0
    intervals: tuple[tuple[int, int], ...] = ()

    def call_span_ns(self, calls: int) -> float:
        """The time per call of a window of `calls` calls back to back: each call's span (its first kernel's start to
        its last kernel's end, so gaps between one call's kernels count and gaps between calls do not), averaged. The
        window's dispatches split into `calls` consecutive groups of equal size (every call dispatches the same
        kernels, `Evaluation._repeatable`); a window that does not split evenly counts its whole span."""
        if calls <= 1 or not self.intervals:
            return float(self.span_ns)
        if len(self.intervals) % calls:
            return self.span_ns / calls
        size = len(self.intervals) // calls
        groups = [self.intervals[index:index + size] for index in range(0, len(self.intervals), size)]
        return sum(max(end for _, end in group) - min(start for start, _ in group) for group in groups) / calls


def windows(trace: Trace, marker: str) -> tuple[list[Window], int | None]:
    """The marker-delimited windows, and the markers' code object: the first marker's.

    Markers match by substring, since profilers report mangled or demangled
    names; a kernel of that name from another code object is not a marker.
    """
    named = [item for item in trace.dispatches if item.kind == "kernel" and marker in item.name]
    if not named:
        raise TraceError("the trace holds no marker kernel")
    code = named[0].code_object_id
    markers = [item for item in named if item.code_object_id == code]
    if len(markers) % 2:
        raise TraceError(f"{len(markers)} marker kernels do not pair into windows")
    return [Window(i // 2, markers[i].end_ns, markers[i + 1].start_ns, markers[i].start_ns)
            for i in range(0, len(markers), 2)], code


def busy_ns(dispatches: Iterable[Dispatch]) -> int:
    total = 0
    current_start = current_end = None
    for item in sorted(dispatches, key=lambda value: value.start_ns):
        if current_end is None or item.start_ns > current_end:
            if current_end is not None:
                total += current_end - current_start
            current_start, current_end = item.start_ns, item.end_ns
        else:
            current_end = max(current_end, item.end_ns)
    if current_end is not None:
        total += current_end - current_start
    return total


def _label(item: Dispatch) -> str:
    return f"{item.kind} {item.name or item.direction}"


def _attribute(item: Dispatch, trace: Trace, rules: Rules, evaluator: set) -> tuple[bool, str | None]:
    """(is a FlyDSL kernel, violation) for a dispatch inside a call."""
    if item.kind == "copy":
        return False, None if item.direction == "d2d" and rules.allow_d2d else f"{item.direction} copy inside the call"
    if item.kind == "memset":
        return False, None
    code = trace.code_objects.get(item.code_object_id) if item.code_object_id is not None else None
    if code is None:
        return False, f"kernel {item.name} has no code object record"
    if code.sha256 is not None and code.sha256 in trace.flydsl_code_objects:
        return True, None
    if item.code_object_id in evaluator and rules.foreign_allowed(item.name):
        return False, None
    if code.sha256 is None and code.storage == "memory":
        return False, f"kernel {item.name}: code object {code.code_object_id} has no content hash, so it is not FlyDSL's"
    return False, f"kernel {item.name} from {code.uri} was not compiled by FlyDSL in this worker"


def _where(item: Dispatch, trace: Trace) -> str:
    code = trace.code_objects.get(item.code_object_id) if item.code_object_id is not None else None
    if code is None or code.storage != "file":
        return "memory"
    return code.uri.split("#", 1)[0].rsplit("/", 1)[-1]


def judge_all(trace: Trace, rules: Rules, *, marker: str, expected: int, attribute: bool = True,
              after_marker: bool = False) -> list[CallVerdict]:
    """One verdict per call. With `attribute` off (the torch and external baselines) only time and the kernels'
    names are read. With `after_marker` (calls that are one graph replayed after the opening marker on the same
    stream) a dispatch belongs to a call only if it started no earlier than the call's opening marker:
    one that started before it was queued before it (the evaluator's own lead-in kernel, whose recorded end can pass
    the marker's), so it is judged as work outside every call window instead."""
    found, marker_code = windows(trace, marker)
    if len(found) != FENCES + expected:
        raise TraceError(f"the trace holds {len(found) - FENCES} calls, the worker was asked for {expected}")
    if attribute and trace.flydsl_code_objects is None:
        raise TraceError("the worker reported no FlyDSL compile record")
    fence, prepared, calls = found[0], found[1], found[FENCES:]
    others = [
        item for item in trace.dispatches
        if not (item.kind == "kernel" and item.code_object_id == marker_code and marker in item.name)
    ]
    evaluator = {marker_code} | {item.code_object_id for item in others if item.kind == "kernel" and item.end_ns <= fence.begin_ns}
    inside: dict[int, list[Dispatch]] = {call.index: [] for call in calls}
    outside: dict[int, list[str]] = {call.index: [] for call in calls}
    for item in others:
        overlapped = [call for call in calls if item.start_ns < call.end_ns and item.end_ns > call.begin_ns
                      and not (after_marker and item.start_ns < call.opened_ns)]
        for call in overlapped:
            inside[call.index].append(item)
        if overlapped or not calls or item.end_ns <= prepared.end_ns:
            continue
        if item.kind == "kernel" and item.code_object_id not in evaluator:
            after = next((call for call in calls if call.begin_ns >= item.end_ns), calls[-1])
            outside[after.index].append(f"{_label(item)} ran outside every call window")
    verdicts = []
    for call in calls:
        items = inside[call.index]
        violations = list(outside[call.index]) if attribute else []
        flydsl = 0
        kernels = []
        for item in items if attribute else ():
            is_flydsl, problem = _attribute(item, trace, rules, evaluator)
            flydsl += is_flydsl
            if is_flydsl:
                kernels.append(f"{trace.code_objects[item.code_object_id].sha256}:{item.name}")
            if problem:
                violations.append(problem)
        if attribute and flydsl == 0:
            violations.append("no FlyDSL kernel ran in the call")
        if not attribute:
            kernels = [f"{_where(item, trace)}:{item.name}" for item in items if item.kind == "kernel"]
        times = [item.start_ns for item in items] + [item.end_ns for item in items]
        verdicts.append(
            CallVerdict(
                index=call.index - FENCES,
                ok=not violations,
                busy_ns=busy_ns(items),
                span_ns=(max(times) - min(times)) if times else 0,
                flydsl_dispatches=flydsl,
                violations=tuple(violations),
                kernels=tuple(sorted(kernels)),
                sum_ns=sum(item.end_ns - item.start_ns for item in items),
                intervals=tuple(sorted((item.start_ns, item.end_ns) for item in items)),
            )
        )
    return verdicts


def violations(verdicts: Sequence[CallVerdict]) -> list[str]:
    return sorted({f"call {item.index}: {reason}" for item in verdicts for reason in item.violations})
