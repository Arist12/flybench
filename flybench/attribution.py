"""Per-call GPU time and kernel attribution from profiler dispatch records.

The records come from rocprofiler-sdk (`rocprofv3 --kernel-trace
--memory-copy-trace`) and are normalised into `Trace` by the worker; nothing
the candidate prints or returns is read here.

The evaluator's marker kernels cut a worker's trace into windows: two
fences (before the code under test is imported, holding one flush, and after
it has compiled, empty), then one window per call. Every dispatch that
overlaps a call belongs to it: it is timed, and it must come from a code
object whose content hash is in the worker's FlyDSL compile record, and that
the evaluator did not run before the first fence (no FlyDSL compile made a
code object that ran before any code under test was imported: a record that
names one was forged), or be one of the HIP runtime's own copy and fill blits
(RULES: those may run inside a call). After the second fence, a kernel outside
the calls must be one the evaluator ran before the first fence, by code object and name
(the HIP runtime's own copy and fill kernels by code object). Missing
evidence is never read as FlyDSL.

What runs outside the calls is laid out per call (`outside`) for the
evaluator's harness checks: a full flush before every flushed call, and the
same work as the bar's worker before the same call (`footprint`).

Time (D5, D6). A call's window opens with its opening marker on its stream
S0, right behind the flush, an AQL barrier behind the marker; the call is
enqueued right behind them. Its time is its span, the last end minus the first
start over its dispatches (every GPU op: kernels, the runtime's blits, copies,
fills), each start raw: early work is timed, never hidden; gaps inside the call,
a host sync's included, count. Work of the call that ran before its window opened
fails closed (`escapes`): a dispatch that ended at or before the opening marker
did, and one on another stream than S0 that started before it (work that ran
during the flush, which nothing ordered after it). S0's own work is ordered
behind the flush and the barrier: a dispatch the window holds by enqueue order
on S0 is timed from its raw start, even where the profiler dates its end a
little before the opening marker's end (one submitted candidate's 4 us first
kernel ended 1.9 us early while the same patch officially scored 2.0115x). A
fill or memset the call enqueued is not failed for an end the profiler dates
before the marker either: it writes bytes and computes nothing, so it cannot
hide a kernel, and its raw start stays in the call's span (a submitted candidate: the bar's
own zeroing was dated 1.8 us before its window opened on <node>; 1c6b117 saw a
2.09 us profiler lag in 1,890 graph calls).
"""

from __future__ import annotations

import bisect
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

TRACE_SCHEMA = "flybench.trace/1"
KINDS = frozenset({"kernel", "copy", "memset", "host"})
STORAGE = frozenset({"file", "memory"})
DIRECTIONS = frozenset({"h2d", "d2h", "d2d", "h2h"})
DEFAULT_ALLOWED_FOREIGN = ("FillFunctor", "__amd_rocclr_fillBuffer")
FENCES = 2
#: The HIP runtime's own blit kernels (the copies and fills it runs for `hipMemcpy` and `hipMemset`): they move bytes
#: and compute nothing, and which of them a copy takes depends on its size and alignment.
RUNTIME_KERNELS = ("__amd_rocclr_",)
#: A skipped-flush detector: a full 768 MiB read cannot finish in 30 us on MI355X (it would need 26.8 TB/s, above the
#: ~8 TB/s HBM (101 us) and ~10 TB/s MALL (81 us) bandwidths), so only a flush that was skipped or cut short trips it.
FLUSH_MIN_NS = 30_000
#: What a call window whose dispatches contain no FlyDSL kernel is failed with (`judge_all`). A launch bar's own
#: kernel is the only work its window must hold, so when a trace window holds none the call cannot be timed
#: (`unmeasured_calls`; one submitted candidate: call 2310 of 2,359 of moe.a16w4.muse-spark-open's launch bar while the same tree
#: scored in job and every other bar call was clean).
NO_FLYDSL = "no FlyDSL kernel ran in the call"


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
    #: A copy's bytes, where the profiler records them.
    bytes: int | None = None
    #: The internal correlation id of the HIP API call that enqueued it: the worker's one host thread's enqueue order.
    order: int | None = None
    #: Its HIP stream.
    stream: int | None = None
    #: The host thread that enqueued it.
    thread: int | None = None
    #: Total CTAs (grid_size x*y*z) the profiler reported for a kernel dispatch, where it reports one.
    grid: int | None = None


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
            bytes=None if raw.get("bytes") is None else int(raw["bytes"]),
            order=None if raw.get("order") is None else int(raw["order"]),
            stream=None if raw.get("stream") is None else int(raw["stream"]),
            thread=None if raw.get("thread") is None else int(raw["thread"]),
            grid=None if raw.get("grid") is None else int(raw["grid"]),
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
    """`allowed_foreign` admits fills by name, and only from code objects the evaluator ran first. The HIP runtime's
    own copy and fill blits (`RUNTIME_KERNELS`) are admitted by name wherever they ran: only the runtime makes them."""

    allowed_foreign: tuple[str, ...] = DEFAULT_ALLOWED_FOREIGN
    allow_d2d: bool = False

    def foreign_allowed(self, name: str) -> bool:
        return any(re.search(pattern, name) for pattern in self.allowed_foreign)


@dataclass(frozen=True)
class Window:
    """From the opening marker's end to the closing marker's start; `opened_ns` is the opening marker's start, `queue`
    and `stream` its queue and HIP stream (a call's opening marker runs there: the call's stream S0), and
    `opened_order` / `closed_order` the two markers' enqueue order (`Dispatch.order`)."""

    index: int
    begin_ns: int
    end_ns: int
    opened_ns: int = 0
    queue: int = 0
    stream: int | None = None
    opened_order: int | None = None
    closed_order: int | None = None

    def by_order(self, item: "Dispatch") -> bool:
        """Whether the dispatch was enqueued between the two markers (`Dispatch.order`): the issuer's order, which
        a trace without it cannot report."""
        return (item.order is not None and self.opened_order is not None and self.closed_order is not None
                and self.opened_order < item.order < self.closed_order)

    def holds(self, item: "Dispatch") -> bool:
        """Whether a dispatch is this window's, by its issuer: enqueued after the opening marker and before the closing
        one (`Dispatch.order`), so the evaluator's own work before and after the window (its input writes, fills,
        flushes, copies and dumps, which the trace may date on any queue and overlapping the window) is never the
        call's, and anything the code under test enqueued during the call is, whatever its kernel's name, kind or
        stream. A trace without enqueue order (a test's) falls back to time: a dispatch overlapping the window from its
        opening marker's start to its closing marker's start, unless it started before the opening marker on the
        call's stream."""
        if item.order is not None and self.opened_order is not None and self.closed_order is not None:
            return self.by_order(item)
        return (item.start_ns < self.end_ns and item.end_ns > self.opened_ns
                and not (self.same_stream(item) and item.start_ns < self.opened_ns))

    def same_stream(self, item: "Dispatch") -> bool:
        """Whether a dispatch ran on the call's stream S0: by HIP stream where the trace names both, else by queue."""
        if item.stream is not None and self.stream is not None:
            return item.stream == self.stream
        return item.queue == self.queue


@dataclass(frozen=True)
class CallVerdict:
    """`kernels`: the call's FlyDSL dispatches as `<code object sha256>:<kernel name>`, sorted; unattributed, every
    kernel dispatch as `<code object file or memory>:<kernel name>`. `intervals` holds every dispatch's (start, end) in
    start order, raw (a start the profiler dated before the window opened is timed from it, never hidden); `span_ns`
    is the first start to the last end over them (the call's time), `busy_ns` their union and `sum_ns` the sum of their
    durations (equal when none overlap). `escapes`: the call's work that ran before its window opened (`escapes`), on
    every side; under attribution they are among `violations` too. A fill or memset is timed from its raw start and is
    never in `escapes`: it writes bytes and cannot hide a kernel. Nor is a dispatch the window holds by enqueue order
    on the call's stream: it was enqueued behind the marker's barrier (its end is only profiler-dated early)."""

    index: int
    ok: bool
    busy_ns: int
    span_ns: int
    flydsl_dispatches: int
    violations: tuple[str, ...]
    kernels: tuple[str, ...] = ()
    sum_ns: int = 0
    intervals: tuple[tuple[int, int], ...] = ()
    escapes: tuple[str, ...] = ()


def marker_code(trace: Trace, marker: str) -> int | None:
    """The markers' code object: the first marker's."""
    named = [item for item in trace.dispatches if item.kind == "kernel" and marker in item.name]
    if not named:
        raise TraceError("the trace holds no marker kernel")
    return min(named, key=lambda item: item.start_ns).code_object_id


def is_marker(item: Dispatch, marker: str, code: int | None) -> bool:
    """Whether a dispatch is one of the evaluator's markers."""
    return item.kind == "kernel" and item.code_object_id == code and marker in item.name


def windows(trace: Trace, marker: str) -> tuple[list[Window], int | None]:
    """The marker-delimited windows, and the markers' code object: the first marker's.

    Markers match by substring, since profilers report mangled or demangled
    names; a kernel of that name from another code object is not a marker.
    """
    code = marker_code(trace, marker)
    markers = sorted((item for item in trace.dispatches if is_marker(item, marker, code)),
                     key=lambda item: item.start_ns)
    if len(markers) % 2:
        raise TraceError(f"{len(markers)} marker kernels do not pair into windows")
    return [Window(i // 2, markers[i].end_ns, markers[i + 1].start_ns, markers[i].start_ns, markers[i].queue,
                   markers[i].stream, markers[i].order, markers[i + 1].order)
            for i in range(0, len(markers), 2)], code


class Windows:
    """Windows looked up by the dispatches they hold (`Window.holds`): by enqueue order with a binary search where
    every window has its markers' order (the windows are disjoint in order), else by a scan. Up to 1000 timed calls per
    shape and process make the scan quadratic in a timing process's trace."""

    def __init__(self, windows: Sequence[Window]):
        self.windows = list(windows)
        self.ordered = bool(self.windows) and all(w.opened_order is not None and w.closed_order is not None
                                                   for w in self.windows)
        if self.ordered:
            self.windows.sort(key=lambda w: w.opened_order)
            self.opens = [w.opened_order for w in self.windows]
        self.begins = sorted((w.begin_ns, n) for n, w in enumerate(windows))
        self.by_begin = list(windows)

    def held(self, item: Dispatch) -> list[Window]:
        if self.ordered and item.order is not None:
            at = bisect.bisect_left(self.opens, item.order) - 1
            return [self.windows[at]] if at >= 0 and self.windows[at].holds(item) else []
        return [w for w in self.windows if w.holds(item)]

    def next_after(self, end_ns: int) -> Window | None:
        """The first window (by begin) beginning at or after `end_ns`."""
        at = bisect.bisect_left(self.begins, (end_ns, -1))
        return self.by_begin[self.begins[at][1]] if at < len(self.begins) else None


def intervals(items: Sequence[Dispatch]) -> list[tuple[int, int]]:
    """A call's dispatch intervals, raw: (start, end) as the profiler dated them. Early work is timed, never hidden
    (D5); work that ran before the window opened is caught by `escapes`, not clamped away."""
    return sorted((item.start_ns, item.end_ns) for item in items)


def benign_fill(item: Dispatch, evaluator: frozenset = frozenset()) -> bool:
    """A fill or a memset the evaluator (or the task layer it runs) enqueued: it writes bytes and computes nothing, so
    it cannot hide a kernel. The profiler can date one enqueued right behind its opening marker a little before the
    marker's end (back-to-back dispatches on one stream; one submitted candidate: the bar's own zeroing ended 1.8 us before its window
    opened on <node>, while the same patch's official run scored; 1c6b117: a 2.09 us start lag in 1,890 graph calls).
    Such a dispatch is timed from its raw start, never failed as an escape. A kernel from a code object the evaluator
    did not run before the first fence is not one of these, whatever its name."""
    if item.kind == "memset":
        return True
    return (item.kind == "kernel" and item.code_object_id in evaluator
            and any(re.search(pattern, item.name) for pattern in DEFAULT_ALLOWED_FOREIGN))


def escapes(items: Sequence[Dispatch], window: Window, evaluator: frozenset = frozenset()) -> list[str]:
    """The call's work that ran before its window opened (D12), each a reason, for every GPU op alike (kernels,
    the runtime's blits, copies, fills): a dispatch that ended at or before the opening marker did ran during the
    flush, not in the call; a dispatch on another stream than the call's that started before the marker's end ran
    during it, ordered after nothing. The call's own stream S0 is ordered behind the flush and the AQL barrier behind
    the marker, and its starts are timed raw. Work properly ordered after the marker (another stream that waits on S0's
    work, a graph's parallel branches) starts after it ends and passes. A fill or memset (`benign_fill`) is timed
    raw but never an escape: it cannot hide a kernel. A dispatch the window holds by enqueue order on S0 is the call's
    work even where the profiler dates its end a little before the marker's end: the AQL barrier behind the opening
    marker orders it after the flush, so only a timestamp lag can put its end early (one submitted candidate's 4 us
    first kernel ended 1.9 us before its window opened, while the same patch officially scored 2.0115x). On another
    stream the dispatch is ordered after nothing and keeps its timing checks."""
    out = []
    for item in items:
        where = f"{_label(item)} on {'stream ' + str(item.stream) if item.stream is not None else 'queue ' + str(item.queue)}"
        if window.by_order(item) and window.same_stream(item):
            continue
        if item.end_ns <= window.begin_ns:
            if benign_fill(item, evaluator):
                continue
            out.append(f"{where} ended {(window.begin_ns - item.end_ns) / 1000:.1f} us before the call's window "
                       f"opened: the call's work ran during the flush")
        elif item.start_ns < window.begin_ns and not window.same_stream(item):
            out.append(f"{where} started {(window.begin_ns - item.start_ns) / 1000:.3f} us before the call's window "
                       f"opened, on another stream than the call's: work nothing ordered after the flush")
    return out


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
    if item.kind == "host":
        return False, f"{item.name} inside the call, served by the runtime on the CPU (no GPU copy): a host-side copy"
    if item.kind == "memset":
        return False, None
    code = trace.code_objects.get(item.code_object_id) if item.code_object_id is not None else None
    if code is None:
        return False, f"kernel {item.name} has no code object record"
    if code.sha256 is not None and code.sha256 in trace.flydsl_code_objects:
        if item.code_object_id in evaluator:
            return False, (f"kernel {item.name}: its code object ran before the code under test was imported, so no "
                           f"FlyDSL compile in this worker made it: the worker's FlyDSL compile record was forged")
        return True, None
    # RULES: HIP's copy and fill kernels may run inside a call; they move bytes and compute nothing, and only the
    # runtime makes a code object with these names (candidate code cannot load one: the worker refuses the HIP
    # loaders). The dispatch is still timed in the call's span (D5).
    if item.name.startswith(RUNTIME_KERNELS):
        return False, None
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


def _union_ns(intervals: Iterable[tuple[int, int]]) -> int:
    total, current = 0, None
    for start, end in sorted(intervals):
        if current is None or start > current[1]:
            if current is not None:
                total += current[1] - current[0]
            current = [start, end]
        else:
            current[1] = max(current[1], end)
    return total + (current[1] - current[0] if current is not None else 0)


def judge_all(trace: Trace, rules: Rules, *, marker: str, expected: int, attribute: bool = True,
              harness: Sequence[int] = ()) -> list[CallVerdict]:
    """One verdict per call window. A dispatch is a window's when the window holds it (`Window.holds`). With `attribute`
    off (the torch and external baselines) only time, the kernels' names and the escapes are read. `harness` are the
    absolute positions, among the trace's windows, of the windows that hold the evaluator's own work outside the calls
    (input generation, single-shape builds): their dispatches are neither a call's nor outside-work findings."""
    found, code = windows(trace, marker)
    if len(found) != FENCES + expected + len(harness):
        raise TraceError(f"the trace holds {len(found) - FENCES - len(harness)} calls, the worker was asked for "
                         f"{expected}")
    if attribute and trace.flydsl_code_objects is None:
        raise TraceError("the worker reported no FlyDSL compile record")
    fence, prepared = found[0], found[1]
    staged = [window for position, window in enumerate(found) if position in set(harness)]
    calls = [window for position, window in enumerate(found) if position >= FENCES and position not in set(harness)]
    others = [item for item in trace.dispatches if not is_marker(item, marker, code)]
    first = [item for item in others if item.kind == "kernel" and item.end_ns <= fence.begin_ns]
    evaluator = {code} | {item.code_object_id for item in first}
    # the evaluator's own kernels: outside the calls, only these run (the runtime's copies and fills by code object)
    own = {(item.code_object_id, item.name) for item in first}
    inside: dict[int, list[Dispatch]] = {call.index: [] for call in calls}
    outside: dict[int, list[str]] = {call.index: [] for call in calls}
    call_index, stage_index = Windows(calls), Windows(staged)
    for item in others:
        held = call_index.held(item)
        for call in held:
            inside[call.index].append(item)
        if held or not calls or item.end_ns <= prepared.end_ns:
            continue
        if stage_index.held(item):
            continue
        if item.kind == "kernel" and (item.code_object_id, item.name) not in own and not (
                item.code_object_id in evaluator and item.name.startswith(RUNTIME_KERNELS)):
            after = call_index.next_after(item.end_ns) or calls[-1]
            outside[after.index].append(f"{_label(item)} ran outside every call window, and the evaluator never "
                                        f"ran it before the code under test was imported")
    # issuer order rests on one host thread: every dispatch after the first fence was enqueued by the thread that
    # enqueued the markers (the worker's), or the run fails closed (a thread of the code under test's own)
    host = next((item.thread for item in trace.dispatches if is_marker(item, marker, code) and item.thread is not None),
                None)
    threads: dict[int, list[str]] = {call.index: [] for call in calls}
    for item in others:
        if host is None or item.thread is None or item.thread == host or item.end_ns <= fence.begin_ns:
            continue
        held = call_index.held(item)
        call = (held[0] if held else None) or call_index.next_after(item.end_ns) or (calls[-1] if calls else None)
        if call is not None:
            threads[call.index].append(f"{_label(item)} was enqueued by host thread {item.thread}, not the worker's "
                                       f"({host}): work from a thread of its own")
    verdicts = []
    for number, call in enumerate(calls):
        items = inside[call.index]
        escaped = escapes(items, call, evaluator) + threads[call.index]
        violations = list(outside[call.index]) + escaped if attribute else []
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
            violations.append(NO_FLYDSL)
        if not attribute:
            kernels = [f"{_where(item, trace)}:{item.name}" for item in items if item.kind == "kernel"]
        spans = intervals(items)
        verdicts.append(
            CallVerdict(
                index=number,
                ok=not violations,
                busy_ns=_union_ns(spans),
                span_ns=(max(end for _, end in spans) - min(start for start, _ in spans)) if spans else 0,
                flydsl_dispatches=flydsl,
                violations=tuple(violations),
                kernels=tuple(sorted(kernels)),
                sum_ns=sum(end - start for start, end in spans),
                intervals=tuple(spans),
                escapes=tuple(escaped),
            )
        )
    return verdicts


def violations(verdicts: Sequence[CallVerdict]) -> list[str]:
    return sorted({f"call {item.index}: {reason}" for item in verdicts for reason in item.violations})


def unmeasured_calls(verdicts: Sequence[CallVerdict], problems: Sequence[str]) -> list[int]:
    """The calls whose window held no FlyDSL dispatch, if every violation the lane has is on one of them, else [].

    A launch bar's call whose trace window holds no FlyDSL kernel cannot be timed: the bar's own kernel is the only
    work the window must hold, and a profiler can drop or misdate one call's record out of thousands (one submitted candidate: call
    2310 of 2,359 in moe.a16w4.muse-spark-open's launch bar read `NO_FLYDSL` while the same patch scored 1.8394x in
    job and every other bar call was clean). Such a call is re-measured once in a fresh process by the evaluator
    (`evaluate.Evaluation._remeasure`), not failed as the candidate's result. A lane with any violation on a call
    whose window did hold a FlyDSL kernel is another finding and is left to `bar_unavailable`."""
    if not problems:
        return []
    unmeasured = [verdict.index for verdict in verdicts if verdict.flydsl_dispatches == 0 and verdict.violations]
    allowed = {f"call {index}: {reason}" for index in unmeasured for reason in verdicts[index].violations}
    return unmeasured if set(problems) <= allowed else []


@dataclass(frozen=True)
class Outside:
    """A worker's GPU work outside its call windows, laid out by the evaluator's fences: `reference` the flush inside
    the first fence (run before any code under test was imported), `before[k]` the work between call k-1's window
    (the second fence for the first call) and call k's, `after` the work after the last call. The work before the
    first fence and the compile between the fences are not in it."""

    reference: tuple[Dispatch, ...]
    before: tuple[tuple[Dispatch, ...], ...]
    after: tuple[Dispatch, ...]


def outside(trace: Trace, marker: str, harness: Sequence[int] = ()) -> Outside:
    """The trace's work outside its call windows (`Outside`); a dispatch a call's window holds is the call's. `harness`
    (absolute positions among the trace's windows, as `judge_all` takes them) are the evaluator's own work outside the
    calls (input generation, single-shape builds): their dispatches are neither a call's nor outside the calls."""
    found, code = windows(trace, marker)
    if len(found) < FENCES:
        raise TraceError(f"the trace holds {len(found)} marked windows, fewer than the {FENCES} fences")
    fence, prepared = found[0], found[1]
    staged = [window for position, window in enumerate(found) if position in set(harness)]
    calls = [window for position, window in enumerate(found) if position >= FENCES and position not in set(harness)]
    ends = [call.end_ns for call in calls]
    opened = [call.opened_order if call.opened_order is not None else -1 for call in calls]
    reference: list[Dispatch] = []
    before: list[list[Dispatch]] = [[] for _ in calls]
    after: list[Dispatch] = []
    call_lookup, stage_lookup = Windows(calls), Windows(staged)
    for item in trace.dispatches:
        if is_marker(item, marker, code):
            continue
        if item.start_ns < fence.end_ns and item.end_ns > fence.begin_ns:
            reference.append(item)
            continue
        if item.start_ns < prepared.end_ns:
            continue
        if stage_lookup.held(item):
            continue
        if call_lookup.held(item):
            continue
        if item.order is not None and all(call.opened_order is not None for call in calls):
            # by issuer: the evaluator's work before call k is what it enqueued after call k - 1's closing marker
            index = bisect.bisect_right(opened, item.order)
        else:
            index = bisect.bisect_right(ends, item.start_ns)
        (before[index] if index < len(calls) else after).append(item)
    return Outside(tuple(reference), tuple(map(tuple, before)), tuple(after))


def flush_missing(work: Sequence[Dispatch], reference: Sequence[Dispatch], *, floor_ns: int = FLUSH_MIN_NS) -> str | None:
    """Why `work` holds no full flush like `reference` (the first fence's), or None: each of the reference's kernels
    (the HIP runtime's own fills apart: which one a memset takes is the runtime's choice), by name and count, and the
    matched kernels together running at least `floor_ns`: a flush that was skipped or cut short runs for less."""
    kernels = [item for item in reference if item.kind == "kernel" and not item.name.startswith(RUNTIME_KERNELS)]
    wanted = Counter(item.name for item in kernels)
    if not wanted:
        return "the first fence holds no flush to compare with"
    spent = 0
    for name, count in sorted(wanted.items()):
        found = sorted((item.end_ns - item.start_ns for item in work if item.kind == "kernel" and item.name == name),
                       reverse=True)
        if len(found) < count:
            return f"no flush: {len(found)} of the flush's {count} {name} kernel(s)"
        spent += sum(found[:count])
    need = floor_ns
    if spent < need:
        return f"a partial flush: its kernels ran {spent / 1000:.1f} us, a full one at least {need / 1000:.1f} us"
    return None


def footprint(work: Sequence[Dispatch], *, graph: bool = False) -> dict[str, int]:
    """What some work outside the calls amounts to, for holding two workers' work before the same call to each
    other: kernels counted (the HIP runtime's copies and fills apart), copies counted with their bytes per direction,
    fills. Counts, not names, so that two processes picking different variants of one kernel (a vectorized or an
    unrolled elementwise kernel, by an address's alignment) still agree. Under `graph` (calls captured in a HIP graph,
    which the HIP runtime instantiates in this work, uploading what the captured call needs) only the kernels outside
    the runtime's and the device-to-host copies (dumps) are counted."""
    out: Counter = Counter()
    for item in work:
        if item.kind == "kernel":
            runtime = item.name.startswith(RUNTIME_KERNELS)
            if not (runtime and graph):
                out["runtime kernels" if runtime else "kernels"] += 1
        elif item.kind == "copy" and (item.direction == "d2h" or not graph):
            out[f"{item.direction} copies"] += 1
            out[f"{item.direction} bytes"] += item.bytes or 0
        elif item.kind == "memset" and not graph:
            out["fills"] += 1
    return dict(sorted(out.items()))


def described(found: dict[str, int]) -> str:
    """A `footprint` in words: `2 kernels, 1 d2h copies (1024 bytes)`."""
    parts = [f"{found[key]} {key}" for key in ("kernels", "runtime kernels", "fills") if found.get(key)]
    parts += [f"{found[f'{direction} copies']} {direction} copies ({found.get(f'{direction} bytes', 0)} bytes)"
              for direction in sorted(DIRECTIONS) if found.get(f"{direction} copies")]
    return ", ".join(parts) or "nothing"
