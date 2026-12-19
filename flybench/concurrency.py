"""The concurrency gate (owner decisions 81 and 82, flybench 0.2.2 P1a).

Every candidate evaluation runs this gate after the correctness pass and before timing, at the task's gate shapes:
for every phase and every distinct production dispatch/launch row (`shapes.dispatch`: library, kernel and launch
parameters) the smallest and the largest timed shape, plus each phase's smallest and largest (at most `max_shapes`,
default 24: the phase smallest/largest, then rows whose launch has split_k > 1, then the rest by grid). A
split-K row that only runs at a small-M decode shape is therefore exercised, like every other launch row.

- **3 streams at the task's stored residency level (owner decision 95).** Three concurrent launches on three
  dedicated streams, released together by a stream blocker (a kernel whose completion event all three streams wait
  on, long enough that all three launches are queued behind it), while a background kernel holds the device's CUs.
  The background is sized from the candidate kernel's occupancy (`max_blocks_per_cu()`, FlyDSL 0.5.5), its grid `G`
  and the code-object resources of the kernels it actually launches (`background_blocks`, `xcd_free_slots`), at the
  **residency level stored with the task for that gate shape** (measured on the starter at freeze):
  - `strict`: the background leaves a free candidate slot on every XCD and fewer free slots in total than `G`, so
    a grid barrier that needs every CTA resident cannot pass while a kernel without one runs in waves.
  - `relaxed`: the one-wave room the starter itself needs — at least `launches * G` free slots with two XCDs partly
    free — for a shape where the starter hangs at strict (a grid no larger than the device is placed in one pass;
    squeezing it below its wave hangs a kernel with no barrier at all).
  The same stored level is applied to the graph and stress tests. Without an occupancy or block-thread metadata
  (unknown resources) the background holds `background_fraction` of the CUs, never all of them (no zero free CUs),
  and the record says `level="relaxed"`, `level_source="unknown_resources"`. Each output is compared with the
  sequential output of the same seed (the seed the correctness pass already checked) at the task bound. A mismatch
  is `incorrect` (`concurrency_mismatch`).
- **2 graphs, replayed on 2 streams (graph-mode shapes only).** Two graphs are captured on one stream with separate
  inputs and outputs. Every round mutates both inputs in place, poisons both outputs (NaN / -1), releases the two
  replays together through a stream blocker over the same residency background (the shape's stored level), and
  compares each replay with a sequential call on the same mutated inputs. Then graph-pool reuse: graph A and its
  buffers are freed, a new graph C is captured, the receipt records whether C's buffers alias the freed addresses,
  and C is replayed together with B and compared. A mismatch is `incorrect` (`concurrency_graph_mismatch`).
  Prefill-only tasks record `graph: not_applicable`.
- **Pool wrap (graph-mode shapes only; owner decision 81, "synchronization state must not be shared between
  independently replayable graphs").** A candidate that keeps a fixed ring of per-call synchronization slots (an
  arrival-counter or spin-flag slice per call) picks the ring's next slot when a call is captured, so two captures
  take two different slots and a ring that wraps between them is invisible to the two-graph test. The gate captures
  `GRAPH_WRAP_CAPTURES` graphs (129: one more than the largest 128-slot ring seen) back to back on the capture
  stream — each graph gets its own outputs, one input set serves them all — and replays the first graph together
  with each later one through the stream blocker over the shape's residency background sized for one grid
  (`launches = 1`), so the two replays overlap only partially: the second grid's CTAs are dispatched as the first's
  finish, which is what mixes a shared arrival counter. Every round mutates the input set and recomputes the
  sequential baseline (a reduce that fires early reads the partials of the graph's previous replay; a fixed input
  set would leave the right values there and mask the mismatch), comparing both outputs with it. A later capture that shares the first graph's slot is the ring wrapping; a mismatch is
  `incorrect` (`concurrency_graph_mismatch`) and a hang is `concurrency_deadlock`. `GRAPH_WRAP_BUDGET_S` bounds the
  probe's wall time per shape and the receipt records how many captures it reached (`pool_wrap.captures`,
  `pool_wrap.capped`, `pool_wrap.rounds`, `pool_wrap.ok`). The probe is bounded by that budget, so the **source scan
  of per-call synchronization-slot pools** (`scan_slot_pools`) closes the evasion it cannot see past: a candidate
  that hands out synchronization buffers from a module-level pool with a slot cursor that **wraps** (`sync_ring`:
  `% N`, `& (N - 1)`, whatever the ring size — 512 slots wrap at capture 257, 8192 at capture 4097) or **grows
  without bound** (`sync_slab`: appending freshly allocated buffers to a module-level list) fails the gate before any
  shape runs: `incorrect`, `concurrency_sync_pool`, with the finding named in the receipt. A bounded monotonic bump
  over a pool with a fresh-allocation fallback (`sync_bump`) is recorded and does not fail; a per-capture buffer keyed
  by `_capture_id` (the starter's `capture_scoped_cache`) has no module-level cursor and is the safe form.
- **Hang deadline.** `hang_s = 30` bounds every wait on candidate work: the sequential baselines' and the launches' /
  replays' completion events, polled on an event rather than blocking in `torch.cuda.synchronize()`. The harness
  setup (input generation, compilation, the comparison) is bounded by the driver's own, longer command deadline, so a
  large input that takes longer than `hang_s` to generate is never a deadlock. A candidate that does not finish a wait
  is `incorrect` (`concurrency_deadlock`) with the phase in `stage`, never `unscorable`; a bar that does not finish is
  `bar_unavailable`. A timed-out test parks every graph it made (`CUDAGraph` destructors synchronize the device, so
  they would otherwise block the worker before it can answer), answers `timed_out`, and the driver kills the worker;
  after a kill the device's health is checked before the next evaluation and recorded (`checks.concurrency.device_health`).
- **Cross-CTA spin waits, source + ISA scan.** The candidate's changed sources (the lines its patch adds or changes,
  a file it adds, and a starting-code line it removes or rewrites inside the wait's loop or the loops around it) and
  the compiled ISA of its code objects are scanned for loops over global/agent/system-scope
  atomic or volatile loads and for `s_sleep` in a back-edge; findings on the unchanged starting code are reported
  separately (`starter_findings`) and do not flag the side. The ISA scan parses the real `llvm-objdump -d` output of
  both gfx942 and gfx950 (relative dword branch immediates or `// <addr>: <bytes> <sym+off>` comments,
  `global_load_* ... sc0 sc1` coherent loads, `global/flat/buffer_atomic_* ... sc0`, scalar
  `s_load_*`/`s_buffer_load_* ... sc0/sc1`) as well as hand-written `.LBB` listings. A flagged kernel also runs a
  **partial-residency stress**: the shape's stored residency level with at least `stress_background_fraction` of
  the CUs held plus 3 concurrent launches of the shape's grid, within `hang_s`. `grid == 1` is exempt from the
  stress. No annotation or self-declared property counts: a flagged kernel is always
  stressed, and a ticket order or any comment, attribute or docstring does not skip it.

The module is stdlib-only and self-contained so both the evaluator driver (`from . import concurrency`) and the
worker script (loaded by path, under `python -I`) can use the same scanners and the same comparison helper. The
comparison itself reuses `oracle.compare` (loaded by path by the worker) so it is element for element the check the
oracle applies, with the sequential output in the reference's place and the task's bound at the true reference.
"""

from __future__ import annotations

import ast
import contextlib
import difflib
import json
import os
import re
import shutil
import subprocess
import time
import tokenize
from pathlib import Path
from typing import Any

#: The protocol every task runs under unless `suite.json` says otherwise (`catalog.PROTOCOL["concurrency"]`).
DEFAULTS: dict[str, Any] = {
    "streams": 3,
    "graphs": 2,
    "replays": 8,
    "hang_s": 30.0,
    #: The background kernel's share of the device's CUs in the 3-stream test and in the stress.
    "background_fraction": 0.5,
    "stress_background_fraction": 0.8,
    "stress_launches": 3,
    #: The most gate shapes one task runs: the per-phase smallest/largest, then rows whose launch has split_k > 1,
    #: then the rest by grid (every distinct dispatch row is covered while the task has at most this many picks).
    "max_shapes": 24,
}

#: The `s_sleep` iterations the stream-blocker kernel (one CTA, `GATE_BLOCK` threads) runs: ~8-30 ms at MI355X
#: clocks (measured: 1,000,000 cycles = 32 ms), long enough that all three launches are queued behind its event
#: before it completes, and short next to `hang_s`.
GATE_CYCLES = 250_000
#: The safety cap on the background CTAs' `s_sleep` iterations: only a bound in case the host never sets the stop
#: flag; the host releases the background as soon as the launches finish. Each iteration sleeps 4 units instead of 1,
#: so the cap is several times the measured `s_sleep(1)` time for 2e9 iterations (28-56 s including the stop-flag
#: load) — well past `hang_s` = 30 s, so a launch that cannot be placed is never released by the background exiting
#: first.
BACKGROUND_CYCLES = 2_000_000_000
#: Threads per background CTA: 1024 = half of a 2048-thread CU, so two CTAs fill a CU and a background of
#: `fraction * CUs * 2` CTAs leaves `1 - fraction` of the CUs (or their slots) free. Whole-CU CTAs matter: a
#: 256-thread CTA spread over every CU leaves a little room on every CU, so no CU can take a 1024-thread candidate
#: CTA at all. FlyDSL needs the explicit known_block_size for a 1024-thread launch (without it the code object
#: says max_flat_workgroup_size=256 and hipModuleLaunchKernel fails).
BACKGROUND_BLOCK = 1024
#: Threads per stream-blocker CTA (one CTA, 256 threads).
GATE_BLOCK = 256
#: The graph test's pool-wrap probe (owner decision 81): the most graphs it captures back to back. A candidate that
#: keeps a fixed ring of per-call synchronization slots hands each captured graph the ring's next slot, so capturing
#: `GRAPH_WRAP_CAPTURES` graphs wraps a ring of up to `GRAPH_WRAP_CAPTURES - 1` slots and replaying the first graph
#: against each later one meets the pair that shares a slot. 129 is one more than the largest ring seen (128 slots).
GRAPH_WRAP_CAPTURES = 129
#: The pool-wrap probe's wall-time budget per gate shape (seconds): it captures as many graphs as fit, at most
#: `GRAPH_WRAP_CAPTURES`, and records how far it got (`pool_wrap.captures`, `pool_wrap.capped`). 4 s is a little
#: above the slowest 129-capture run measured on the 36-starter sweeps (3.6-3.7 s, paged-attn / gemm decode); on
#: slower decode shapes the probe reaches the budget first and records `capped` (2-114 captures in the last sweep).
GRAPH_WRAP_BUDGET_S = 4.0
#: The stream blocker's spin cycles for a pool-wrap round: long enough that both replays are queued behind its event
#: before it releases them, short enough that its rounds do not pay the 8 ms gate blocker each (GATE_CYCLES is
#: 250,000; a replay enqueue is tens of microseconds).
GRAPH_WRAP_GATE_CYCLES = 50_000

# ---- source scan -----------------------------------------------------------------------------------------------------

#: Names of LLVM/FlyDSL atomic operations. `syncscope=None` is LLVM's system scope: cross-CTA.
_ATOMIC_NAMES = re.compile(
    r"(?:^|\.)(atomic_add|atomic_sub|atomic_min|atomic_max|atomic_and|atomic_or|atomic_xor|atomic_xchg|"
    r"atomic_cas|atomic_fmin|atomic_fmax|atomic_load|atomic_store|atomicrmw)$")
#: Helper names that spin on a cross-CTA flag (aiter's tensor_shim `spin_until_*`, `wait_i32_until_*`, ...).
_SPIN_HELPER = re.compile(
    r"(?:^|\.)(spin_until_[A-Za-z0-9_]+|spin_wait[A-Za-z0-9_]*|spin_mailbox|wait_i(?:32|64)_until_[A-Za-z0-9_]+|"
    r"load_i(?:32|64)_global_(?:system|agent)|load_i(?:32|64)_acquire)$")
_SLEEP = re.compile(r"(?:^|\.)s_sleep$")
#: Intra-workgroup scopes: synchronization inside one workgroup, not cross-CTA.
_INTRA = ("workgroup", "wavefront", "singlethread")
_CROSS = ("agent", "system", "oneas", "allas", "agentoneas", "global", "device", "gpu")


def _dotted(node: ast.AST) -> str:
    """`fx.atomic_add` as the string `fx.atomic_add`; a bare name as its id; anything else ''."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _scope(value: ast.AST | None) -> str | None:
    """The scope a `syncscope=` value names, lowercased with separators removed, or None."""
    if value is None:
        return None
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        text = value.value
    elif isinstance(value, ast.Attribute):
        text = value.attr
    elif isinstance(value, ast.Name):
        text = value.id
    else:
        return None
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _is_cross(scope: str | None, *, default: str) -> bool:
    """Whether a sync scope is cross-CTA; `default` applies when no `syncscope=` is written."""
    if scope is None:
        return default == "cross"
    if any(token in scope for token in _INTRA):
        return False
    return scope in _CROSS or "agent" in scope or "system" in scope


def _keyword(call: ast.Call, name: str) -> ast.AST | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _truthy(value: ast.AST | None) -> bool:
    return isinstance(value, ast.Constant) and bool(value.value)


def _wait_call(call: ast.Call) -> str | None:
    """Why a call is a cross-CTA wait operation, or None. The scope decides: an atomic with no scope is system
    scope; a volatile load is a wait wherever it points."""
    name = _dotted(call.func)
    if not name:
        return None
    last = name.rsplit(".", 1)[-1]
    if _SLEEP.search(name):
        return "s_sleep"
    if _SPIN_HELPER.search(name):
        return "spin helper"
    if _ATOMIC_NAMES.search(name):
        scope = _scope(_keyword(call, "syncscope"))
        if _is_cross(scope, default="cross"):
            return f"{last} ({scope or 'system scope'})"
        return None
    if last in ("generic_load", "ptr_load", "load"):
        volatile = _truthy(_keyword(call, "volatile"))
        scope = _scope(_keyword(call, "syncscope"))
        if volatile or _is_cross(scope, default="intra"):
            return f"{last} (volatile)" if volatile else f"{last} ({scope})"
        return None
    return None


class _SourceVisitor(ast.NodeVisitor):
    def __init__(self, filename: str):
        self.filename = filename
        self.loops: list[ast.AST] = []
        self.findings: list[dict] = []

    def _loop(self, node: ast.AST) -> None:
        self.loops.append(node)
        try:
            self.generic_visit(node)
        finally:
            self.loops.pop()

    visit_While = _loop
    visit_For = _loop

    def _loop_spans(self) -> list[list[int]]:
        """Every enclosing loop's first and last line (1-based), innermost first: the AST end line of a loop covers
        its header and body, so a change anywhere in a loop (or in a loop around the wait) is attributed to it."""
        spans = []
        for loop in reversed(self.loops):
            start = int(loop.lineno)
            end = int(loop.end_lineno) if getattr(loop, "end_lineno", None) else start
            spans.append([start, end])
        return spans

    def visit_Call(self, node: ast.Call) -> None:
        name = _dotted(node.func)
        end_line = int(getattr(node, "end_lineno", None) or node.lineno)
        if name and _SPIN_HELPER.search(name):
            spans = self._loop_spans()
            self.findings.append({
                "kind": "cross_cta_spin_helper", "file": self.filename, "line": int(node.lineno),
                "end_line": end_line, "call": name, "in_loop": bool(self.loops),
                "loop_line": spans[0][0] if spans else None, "loop_end": spans[0][1] if spans else None,
                "loop_spans": spans, "why": "a helper that spins on a cross-CTA flag"})
        elif _SLEEP.search(name):
            if self.loops:
                spans = self._loop_spans()
                self.findings.append({
                    "kind": "s_sleep_in_loop", "file": self.filename, "line": int(node.lineno),
                    "end_line": end_line, "call": name, "loop_line": spans[0][0], "loop_end": spans[0][1],
                    "loop_spans": spans, "why": "a back-edge over s_sleep: a cross-CTA spin wait"})
        elif self.loops:
            why = _wait_call(node)
            if why is not None:
                # A cross-scope atomic whose result is thrown away is a reduction step, not a wait; a load or a CAS
                # is a wait. `atomic_add(...)` in a bare expression statement is not a spin.
                attempted = _ATOMIC_NAMES.search(name) is not None
                cas = name.endswith("atomic_cas") or name.endswith("cmpswap")
                bare = attempted and not cas and not self._value_used(node)
                if not bare:
                    spans = self._loop_spans()
                    self.findings.append({
                        "kind": "cross_cta_wait_in_loop", "file": self.filename, "line": int(node.lineno),
                        "end_line": end_line, "call": name, "loop_line": spans[0][0], "loop_end": spans[0][1],
                        "loop_spans": spans, "why": why})
        self.generic_visit(node)

    def _value_used(self, node: ast.Call) -> bool:
        """Whether a call's result is read by its loop: assigned, compared, tested or passed on. A bare expression
        statement's value is never read."""
        # The immediate parent chain is not kept by ast; walk the enclosing loop to see whether the call is a bare
        # expression statement (the common reduction: `fx.atomic_add(...)` alone on its line).
        loop = self.loops[-1]
        for child in ast.walk(loop):
            if isinstance(child, ast.Expr) and child.value is node:
                return False
        return True


def scan_source(text: str, filename: str = "<source>") -> list[dict]:
    """Findings for one Python source: loops over global/agent/system-scope atomic or volatile loads, spin helpers
    and s_sleep in a back-edge. Comments, docstrings and annotations are ignored (only the AST is read): no
    self-declared property can exempt a kernel."""
    try:
        tree = ast.parse(text, filename=filename)
    except SyntaxError as exc:
        return [{"kind": "source_unparsed", "file": filename, "line": int(exc.lineno or 0),
                 "why": f"syntax error: {exc.msg}"}]
    visitor = _SourceVisitor(filename)
    visitor.visit(tree)
    return visitor.findings


# ---- per-call synchronization-slot pools ----------------------------------------------------------------------------

#: Owner decision 81: synchronization state must not be shared between independently replayable graphs. The pool-wrap
#: probe (`_pool_wrap`) tests that behaviorally up to `GRAPH_WRAP_CAPTURES` captures, which is bounded by its wall-time
#: budget; a module-level pool that hands out a slot per call breaks the rule beyond that window in two ways the
#: source scan can see instead of assuming a ring size (rsi-fb-r0407, 0.2.3 gemm attempts in rsi-an-0308):
#:
#: - `sync_ring`: a slot cursor reduced modulo a bound (`(slot + 1) % N`, `ring[1] % N`, `& (N - 1)`) wraps onto an
#:   earlier capture's slot after N calls. The baseline call and the capture advance the cursor by two per round, so a
#:   512-slot ring wraps at capture 257 and an 8192-slot ring at capture 4097 — past `GRAPH_WRAP_CAPTURES = 129`.
#:   10 of the 14 0.2.3 gemm attempts in rsi-an-0308 kept such a ring and passed `pool_wrap ok`: 512 slots
#:   (rsi02583-v, rsi02576-c, rsi02590-c, capture-keyed rsi02577-v/rsi02589-v), 1024 (rsi02579-v, rsi02582-c), 2048
#:   (rsi02581-v), 8192 (rsi02584-c) and a 160-slot capture ring (rsi02578-c).
#: - `sync_slab`: `append`ing a freshly allocated buffer to a module-level list that is never trimmed grows device
#:   memory with every call (rsi02575-v allocated a fresh 6.3 MB slab every 256 calls; rsi00002-b/rsi02005-b
#:   appended a buffer pair per capture).
#:
#: A bounded monotonic bump (`sync_bump`) is recorded and does not fail: a capacity check that falls back to a fresh
#: allocation never reuses a slot and never grows past its capacity (rsi02586-c, the safe form, and rsi02585-v's
#: 8M-word arena). The starter's `capture_scoped_cache` (a fresh buffer per capture, keyed by `_capture_id`) is the
#: other safe form and keeps no module-level cursor at all.
SYNC_POOL_RING = "sync_ring"
SYNC_POOL_SLAB = "sync_slab"
SYNC_POOL_BUMP = "sync_bump"
#: Slot-pool findings that fail the concurrency gate (`incorrect`, `concurrency_sync_pool`); `sync_bump` is recorded
#: only.
SYNC_POOL_BLOCKING = (SYNC_POOL_RING, SYNC_POOL_SLAB)
#: Container constructors that build a module-level mutable pool.
_POOL_CONTAINERS = {"dict", "list", "set", "defaultdict", "OrderedDict", "deque", "Counter"}
#: Device-buffer allocations a pool of synchronization slots is cut from.
_POOL_ALLOCS = {"zeros", "empty", "tensor", "full", "ones", "zeros_like", "empty_like", "new_zeros", "new_empty"}
#: Calls that grow a module-level list in place.
_POOL_MUTATORS = {"append", "extend", "insert"}
#: Accessors that read a slot cursor out of a module-level mapping.
_POOL_LOOKUPS = {"get", "setdefault", "pop"}
#: Calls that hand out a per-graph capture id: a pool keyed by it and reduced modulo a bound (rsi02439-c's
#: `_SMALL_N_SLAB_EAGER + capture_id % _SMALL_N_SLAB_CAPTURE`) wraps onto another graph's slot like any ring.
_POOL_CAPTURE_CALLS = {"_capture_id"}


def _dotted(node: ast.AST) -> str:
    """`a.b.c` for a Name/Attribute chain, else ""."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _target_names(node: ast.AST) -> list[str]:
    """The names an assignment target binds (a tuple/list target recurses)."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [name for item in node.elts for name in _target_names(item)]
    return []


def _names_in(expr: ast.AST) -> set[str]:
    return {node.id for node in ast.walk(expr) if isinstance(node, ast.Name)}


def _rooted(expr: ast.AST, names: set[str]) -> bool:
    """Whether `expr` mentions any of `names`."""
    return any(isinstance(node, ast.Name) and node.id in names for node in ast.walk(expr))


def _is_pool_alloc(node: ast.AST) -> bool:
    """A device-buffer allocation (`torch.zeros(...)`, `persistent_alloc(...)`, ...)."""
    if isinstance(node, ast.Call):
        name = _dotted(node.func).split(".")[-1]
        return name in _POOL_ALLOCS or name == "persistent_alloc"
    return False


def _is_pool_container(node: ast.AST | None) -> bool:
    """A mutable container literal/constructor a module-level pool can live in."""
    if isinstance(node, (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.ListComp, ast.SetComp)):
        return True
    if isinstance(node, ast.Call):
        return _dotted(node.func).split(".")[-1] in _POOL_CONTAINERS
    return False


def _root_name(node: ast.AST) -> str:
    """The name at the base of a subscript/attribute chain (`a[0].b` -> `a`), else ""."""
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


def _holds_alloc(expr: ast.AST, local: set[str], alloc_funcs: set[str]) -> bool:
    """Whether `expr` holds a device allocation: an allocation call, a call to a helper that returns one, or a
    local name bound to one."""
    for item in ast.walk(expr):
        if isinstance(item, ast.Call):
            name = _dotted(item.func).split(".")[-1]
            if name in _POOL_ALLOCS or name == "persistent_alloc" or name in alloc_funcs:
                return True
        elif isinstance(item, ast.Name) and item.id in local:
            return True
    return False


def _alloc_locals(nodes: list[ast.AST], alloc_funcs: set[str]) -> set[str]:
    """Local names in one scope that hold a device allocation (or a container/list of them), fixed point."""
    out: set[str] = set()
    for _ in range(4):
        changed = False
        for node in nodes:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = node.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if value is None or not _holds_alloc(value, out, alloc_funcs):
                    continue
                for target in targets:
                    names = _target_names(target)
                    root = _root_name(target)
                    if root:
                        names.append(root)
                    for name in names:
                        if name not in out:
                            out.add(name)
                            changed = True
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in _POOL_MUTATORS:
                if any(_holds_alloc(arg, out, alloc_funcs) for arg in node.args):
                    root = _root_name(node.func.value)
                    if root and root not in out:
                        out.add(root)
                        changed = True
        if not changed:
            break
    return out


def _pool_alloc_functions(functions: list[ast.AST]) -> set[str]:
    """Module functions whose return value holds a device allocation (directly or through a local), fixed point."""
    out: set[str] = set()
    changed = True
    while changed:
        changed = False
        for fn in functions:
            if fn.name in out:
                continue
            nodes = list(_scope_nodes(fn))
            local = _alloc_locals(nodes, out)
            for node in nodes:
                if isinstance(node, ast.Return) and node.value is not None \
                        and _holds_alloc(node.value, local, out):
                    out.add(fn.name)
                    changed = True
                    break
    return out


def _module_pools(tree: ast.AST, functions: list[ast.AST]) -> set[str]:
    """Module-level names that hold device buffers: a module-level binding, a subscript/attribute store or an
    `append`/`extend`/`insert` whose value holds a device allocation (rsi02583-v's `_SPLIT_K_POOLS[key] = [torch.zeros(...),
    ...]`, rsi02575-v's `_SLABS.append(state)`, rsi02586-c's `_SYNC_POOLS[...] = _ensure_sync_pool(...)`).

    A slot allocator allocates slots *in a pool*: a scalar counter in a one-element list (rsi02593-v's splitmix64
    `_NONCE_STATE = [0x9E3779B97F4A7C15]`, whose `_next_nonce` returns a kernel tag, not a buffer or a slot) has no
    pool anywhere in the module and is not a per-call synchronization-slot pool. Only the AST is read, so a pool
    hidden behind a helper is followed through the helper's return value."""
    module_names: set[str] = set()
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        for target in targets:
            for name in _target_names(target):
                module_names.add(name)
    alloc_funcs = _pool_alloc_functions(functions)
    pools: set[str] = set()
    scopes: list[list[ast.AST]] = [list(_module_nodes(tree))] + [list(_scope_nodes(fn)) for fn in functions]
    for nodes in scopes:
        local = _alloc_locals(nodes, alloc_funcs)
        # Local names that alias a module-level container (`slabs = _SLABS.setdefault(dev, [])`): growing them grows
        # the module-level pool.
        aliased: dict[str, set[str]] = {}
        for node in nodes:
            if isinstance(node, ast.Assign) and _rooted(node.value, module_names):
                for name in _target_names(node.targets[0]):
                    aliased.setdefault(name, set()).update(_names_in(node.value) & module_names)
        for node in nodes:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = node.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if value is None or not _holds_alloc(value, local, alloc_funcs):
                    continue
                for target in targets:
                    root = _root_name(target)
                    if root in module_names:
                        pools.add(root)
                    for name in _target_names(target):
                        if name in module_names:
                            pools.add(name)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in (_POOL_MUTATORS | {"setdefault"}):
                # The receiver can be the module list itself or a call on it (`_SLABS.setdefault(dev, []).append(x)`),
                # and `_POOL.setdefault(dev, torch.zeros(...))` allocates the pool in place.
                names = _names_in(node.func.value)
                roots = (names & module_names) | {m for n in names for m in aliased.get(n, set())}
                if roots and any(_holds_alloc(arg, local, alloc_funcs) for arg in node.args):
                    pools |= roots
    return pools


#: Tensor metadata attributes: a number about a buffer (`buf.shape[0]`, `buf.data_ptr()`), never a slot cursor.
_POOL_META_ATTRS = {"shape", "stride", "dtype", "device", "data_ptr", "numel", "size", "ndim", "element_size",
                     "is_cuda", "requires_grad", "dim"}


def _is_metadata(expr: ast.AST) -> bool:
    """Whether `expr` reads tensor metadata (`buf.shape[0]`, `buf.data_ptr()`, `len(buf)`) rather than a slot.

    Only the callee/base spine is inspected, never a call's arguments: `_acc_pool(x.device, r)` is a state
    accessor, not metadata, while `buf.shape[0]` and `(len(buf) + 63)` are metadata.
    """
    stack: list[ast.AST] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Attribute):
            if node.attr in _POOL_META_ATTRS:
                return True
            stack.append(node.value)
        elif isinstance(node, ast.Subscript):
            stack.append(node.value)
        elif isinstance(node, ast.Call):
            if _dotted(node.func) == "len":
                return True
            stack.append(node.func)
        elif isinstance(node, ast.BinOp):
            stack.extend([node.left, node.right])
        elif isinstance(node, ast.UnaryOp):
            stack.append(node.operand)
        elif isinstance(node, (ast.Tuple, ast.List)):
            stack.extend(node.elts)
    return False


def _int_const(expr: ast.AST) -> int | None:
    """An integer constant, or `(1 << k) - 1` (a bit-width mask)."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
        return int(expr.value)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Sub) and isinstance(expr.left, ast.BinOp) \
            and isinstance(expr.left.op, ast.LShift) and _int_const(expr.left.left) == 1:
        k = _int_const(expr.left.right)
        if k is not None and 0 <= k <= 128:
            return (1 << k) - 1
    return None


def _slot_expr(expr: ast.AST, cursors: set[str]) -> bool:
    """A returned slot index or offset: the cursor itself, or a linear expression of one (`slot`,
    `slot * SPLIT_K_SEMAPHORE_MAX_LEN`). A value mixed through a bit-mask/hash (`(z & ((1 << 63) - 1)) | 1`) is a
    tag, not a slot index."""
    if isinstance(expr, ast.Name):
        return expr.id in cursors
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult, ast.LShift)):
        return bool(_names_in(expr) & cursors) and not any(
            isinstance(item, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.Mod, ast.Call)) for item in ast.walk(expr))
    if isinstance(expr, (ast.Tuple, ast.List)):
        return any(_slot_expr(item, cursors) for item in expr.elts)
    return False


def _module_nodes(tree: ast.AST):
    """Every node of the module's own scope: function and class bodies are not entered."""
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))


def _scope_nodes(fn: ast.AST):
    """Every node of `fn`'s own scope: nested function/lambda/class bodies are not entered, so a kernel builder's
    `%` inside a nested helper is never attributed to the outer allocator (or the other way round)."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))


def _pool_functions(tree: ast.AST) -> list[ast.AST]:
    return [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _pool_assigned(fn: ast.AST) -> set[str]:
    """Names `fn` binds (parameters included)."""
    out = {arg.arg for arg in (*fn.args.args, *fn.args.kwonlyargs, *fn.args.posonlyargs)}
    if fn.args.vararg:
        out.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        out.add(fn.args.kwarg.arg)
    for node in _scope_nodes(fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                out.update(_target_names(target))
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            out.update(_target_names(node.target))
        elif isinstance(node, (ast.For, ast.comprehension)):
            out.update(_target_names(node.target))
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            out.update(_target_names(node.optional_vars))
    return out


def _pool_module_state(tree: ast.AST) -> tuple[set[str], set[str]]:
    """Module-level names bound to a mutable container or device buffer, and module-level int globals a function
    rewrites (a mutable counter)."""
    containers: set[str] = set()
    written_globals: set[str] = set()
    for fn in _pool_functions(tree):
        for node in ast.walk(fn):
            if isinstance(node, ast.Global):
                written_globals.update(node.names)
    for node in tree.body:
        value, targets = None, []
        if isinstance(node, ast.Assign):
            value, targets = node.value, node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            value, targets = node.value, [node.target]
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            if _is_pool_container(value) or _is_pool_alloc(value):
                containers.add(target.id)
            elif isinstance(value, ast.Constant) and isinstance(value.value, int) \
                    and not isinstance(value.value, bool) and target.id in written_globals:
                containers.add(target.id)
    # A read-only module-level table (`_TILE_M = [64, 128]`, `_CONFIGS = {...}`) is a constant, not mutable state:
    # keep only containers that some code stores into or grows (`x[k] = ...`, `x.attr = ...`, `x.append(...)`), or
    # that a function writes through `global`.
    mutated: set[str] = set(written_globals)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, (ast.Subscript, ast.Attribute)):
                    root = _root_name(target)
                    if root:
                        mutated.add(root)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in (_POOL_MUTATORS | {"setdefault", "pop", "update"}):
            # `_SLABS[k] = x`, `_SLABS.append(x)`, `_SLABS.setdefault(k, [])`: the container is mutated.
            # A plain `.get(...)` on a read-only config dict is not a mutation.
            mutated |= _names_in(node.func.value)
    return containers & mutated, written_globals


def _pool_aliases(fn: ast.AST, state: set[str], state_functions: set[str]) -> set[str]:
    """Names in `fn` that alias a module-level pool: a direct name, a subscript/attribute of one, an unpack from one,
    or the return value of a function that returns one."""
    aliases = set(state)
    local = _pool_assigned(fn)
    changed = True
    while changed:
        changed = False
        container_locals = {name for node in _scope_nodes(fn) if isinstance(node, ast.Assign)
                            and isinstance(node.value, (ast.List, ast.Tuple, ast.Dict, ast.ListComp, ast.DictComp,
                                                        ast.SetComp, ast.Set))
                            for name in _target_names(node.targets[0])}
        for node in _scope_nodes(fn):
            if isinstance(node, ast.Assign):
                value = node.value
                if _is_metadata(value):
                    continue  # `shp = buf.shape`: a shape, not an alias of the pool
                aliased = _rooted(value, aliases) or (isinstance(value, ast.Call) and
                                                      _dotted(value.func).split(".")[-1] in state_functions)
                if aliased:
                    for name in _target_names(node.targets[0]):
                        if name not in aliases:
                            aliases.add(name)
                            changed = True
                for target in node.targets:
                    if isinstance(target, (ast.Subscript, ast.Attribute)) and _rooted(target, state):
                        # Backward taint only for a container built and then stored into the pool (`state = [a, b, 0]`
                        # then `_POOLS[k] = state`), never a scalar argument of an allocation (`torch.zeros((m, n))`).
                        for name in _names_in(value) & local & container_locals:
                            if name not in aliases:
                                aliases.add(name)
                                changed = True
            elif isinstance(node, (ast.For, ast.comprehension)) and _rooted(node.iter, aliases):
                for name in _target_names(node.target):
                    if name not in aliases:
                        aliases.add(name)
                        changed = True
    return aliases


def _pool_state_functions(functions: list[ast.AST], state: set[str]) -> set[str]:
    """Functions that return module-level pool state (or a value rooted in it), fixed point."""
    out: set[str] = set()
    changed = True
    while changed:
        changed = False
        for fn in functions:
            if fn.name in out:
                continue
            aliases = _pool_aliases(fn, state, out)
            local = _pool_assigned(fn)
            for node in _scope_nodes(fn):
                if isinstance(node, ast.Return) and node.value is not None:
                    if _rooted(node.value, (aliases & local) | state) or (
                            isinstance(node.value, ast.Call) and
                            _dotted(node.value.func).split(".")[-1] in out):
                        out.add(fn.name)
                        changed = True
                        break
    return out


def scan_slot_pools(text: str, filename: str = "<source>") -> list[dict]:
    """Findings for one Python source's per-call synchronization-slot pools (owner decision 81, rsi-fb-r0407).

    A **slot cursor** is an integer read out of module-level mutable state (a pool container's element or attribute, a
    `dict.get`, an unpack from a pool, or a module-level counter a function rewrites). A function that hands out pool
    buffers (returns one, a slice/index of one, or a tuple holding one) and updates such a cursor is a per-call slot
    allocator:
    - `sync_ring`: the cursor is reduced modulo a bound (`% N`, `& (N - 1)`) or reset to 0 when the pool is full;
      it wraps onto an earlier capture's slot, so two independently replayable graphs share synchronization state
      whatever the ring size. A pool keyed by the graph capture id and reduced modulo a bound wraps the same way.
    - `sync_slab`: a freshly allocated buffer is appended to a module-level list and returned; the list is never
      trimmed, so device memory grows with every call.
    - `sync_bump`: a monotonic cursor (`cursor + n` stored back) into a bounded pool; recorded only (`SYNC_POOL_BLOCKING`
      names the two that fail). A capacity check with a fresh-allocation fallback never reuses a slot and stays
      bounded, which is the safe form (rsi02586-c).

    A function with no pool of device buffers anywhere in its module (a scalar counter in a one-element list, like
    rsi02593-v's splitmix64 `_next_nonce`) is not a slot allocator and does not flag. Only the AST is read, so
    comments and docstrings cannot exempt anything."""
    try:
        tree = ast.parse(text, filename=filename)
    except SyntaxError:
        return []
    state, mutable_globals = _pool_module_state(tree)
    functions = _pool_functions(tree)
    pools = _module_pools(tree, functions)
    if not pools:
        return []
    state = state | pools  # a module-level pre-allocated pool (`_POOL = torch.zeros(...)`) is state too
    module_names = {name for node in tree.body for target in
                    ((node.targets if isinstance(node, ast.Assign) else [node.target])
                     if isinstance(node, (ast.Assign, ast.AnnAssign)) else [])
                    for name in _target_names(target)}
    alloc_funcs = _pool_alloc_functions(functions)
    pool_functions = _pool_state_functions(functions, pools)
    state_functions = _pool_state_functions(functions, state)
    module_defs: dict[str, list[list[int]]] = {}
    for node in tree.body:
        value, targets = None, []
        if isinstance(node, ast.Assign):
            value, targets = node.value, node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            value, targets = node.value, [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                module_defs.setdefault(target.id, []).append(
                    [int(node.lineno), int(getattr(node, "end_lineno", None) or node.lineno)])
    findings: list[dict] = []
    for fn in functions:
        aliases = _pool_aliases(fn, state, state_functions)
        local = _pool_assigned(fn)
        nodes = list(_scope_nodes(fn))
        # A slot allocator allocates slots *in a pool*: a function that never mentions a pool of device buffers (or a
        # helper that returns one) and hands no slot index back is not one (a scalar counter like rsi02593-v's
        # `_next_nonce` in a module that happens to keep an unrelated pool does not flag).
        mentions_pool = bool(_names_in(fn) & (pools | pool_functions))
        # Slot cursors: direct reads out of module-level state (alias[...] / alias.attr / alias.get(...) / unpack),
        # and a cursor reduced modulo a bound (`slot = ring[1] % N`).
        cursors: set[str] = set()
        capture_cursors: set[str] = set()
        for node in nodes:
            if not isinstance(node, ast.Assign):
                continue
            value = node.value
            if _is_metadata(value):
                continue
            if isinstance(value, (ast.Subscript, ast.Attribute)) and _rooted(value, aliases):
                cursors.update(_target_names(node.targets[0]))
            elif isinstance(value, ast.Call) and _dotted(value.func).split(".")[-1] in _POOL_LOOKUPS \
                    and _rooted(value, aliases):
                cursors.update(_target_names(node.targets[0]))
            elif isinstance(value, ast.Name) and _rooted(value, aliases):
                cursors.update(_target_names(node.targets[0]))
            elif isinstance(value, (ast.Tuple, ast.List)) and _rooted(value, aliases):
                # An unpack from the pool (`sem, sig, idx, cap = pool[0], pool[1], pool[2], pool[3]`): any of the
                # names may be the slot cursor.
                cursors.update(_target_names(node.targets[0]))
            elif isinstance(value, ast.Call) and _dotted(value.func).split(".")[-1] in _POOL_CAPTURE_CALLS:
                cursors.update(_target_names(node.targets[0]))
                capture_cursors.update(_target_names(node.targets[0]))
            elif isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Mod, ast.BitAnd)) \
                    and _rooted(value, aliases):
                cursors.update(_target_names(node.targets[0]))
        # Names allocated in this function (a slab's appended buffer must be freshly allocated, not a cache entry),
        # and local name aliases (`state = slab`) so a returned alias still names the appended buffer.
        allocated: set[str] = set()
        local_alias: dict[str, set[str]] = {}
        for _ in range(3):
            for node in nodes:
                if not isinstance(node, ast.Assign):
                    continue
                value = node.value
                if _holds_alloc(value, allocated, alloc_funcs) or any(_is_pool_alloc(i) for i in ast.walk(value)):
                    allocated.update(_target_names(node.targets[0]))
                if isinstance(value, (ast.Name, ast.Tuple, ast.List)):
                    for name in _target_names(node.targets[0]):
                        local_alias.setdefault(name, set()).update(_names_in(value))
        aliasing = set(local_alias)
        for _ in range(3):
            for name in list(aliasing):
                for other in local_alias.get(name, ()):
                    if other in local_alias and other not in aliasing:
                        aliasing.add(other)
        # A function hands out pool buffers when it returns one (directly, sliced, or inside a tuple), and hands out
        # a slot when it passes the cursor (or an offset computed from it) to a call — a kernel launch taking the
        # slot index (rsi02445-c's `fx.Int64(idx * n_slots)`, rsi02459-c's `fx.Int32(slot)`).
        hands_out = False
        returns_slot = False
        passed: set[str] = set()
        returned: set[str] = set()
        for node in nodes:
            if isinstance(node, ast.Return) and node.value is not None:
                returns_slot = returns_slot or _slot_expr(node.value, cursors | mutable_globals)
                for item in ast.walk(node.value):
                    if isinstance(item, ast.Name):
                        returned.add(item.id)
                    if isinstance(item, ast.Subscript) and (_rooted(item, aliases) or _rooted(item, allocated)):
                        hands_out = True
                    elif isinstance(item, ast.Name) and (item.id in aliases or item.id in cursors
                                                         or item.id in allocated):
                        hands_out = True
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in _POOL_MUTATORS:
                    continue  # the append/extend itself is not a consumer of the appended buffer
                for arg in (*node.args, *(kw.value for kw in node.keywords)):
                    passed |= _names_in(arg)
                    if _names_in(arg) & (cursors | mutable_globals):
                        hands_out = True
        if not mentions_pool and not returns_slot:
            continue
        if not hands_out and not returns_slot:
            continue
        # A slot counter is written back into module-level state somewhere in the function.
        writes_state = False
        for node in nodes:
            if isinstance(node, ast.Assign):
                if any(isinstance(target, (ast.Subscript, ast.Attribute)) and _rooted(target, aliases)
                       for target in node.targets):
                    writes_state = True
                if any(isinstance(target, ast.Name) and target.id in mutable_globals for target in node.targets):
                    writes_state = True
            elif isinstance(node, ast.AugAssign):
                if isinstance(node.target, (ast.Subscript, ast.Attribute)) and _rooted(node.target, aliases):
                    writes_state = True
                if isinstance(node.target, ast.Name) and node.target.id in mutable_globals:
                    writes_state = True
        # Container names used as a subscript base are pools, not scalar cursors (a bound like `len(pool)`), and a
        # bound read out of a pool (`cap` unpacked from the pool tuple) is a slot count, not a cursor: only a name
        # the function writes back into module state is subtracted from ring bounds.
        bases = {item.value.id for item in nodes if isinstance(item, ast.Subscript) and isinstance(item.value, ast.Name)}
        written_back: set[str] = set(mutable_globals)
        for node in nodes:
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                written_back.add(node.target.id)
            elif isinstance(node, ast.Assign):
                value = node.value
                if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add) \
                        and (_names_in(value) & (cursors | mutable_globals)):
                    written_back |= set(_target_names(node.targets[0]))
        scalar_cursors = written_back - bases
        # A cursor reset to a constant inside a capacity check (`if cursor + n > CAP: cursor = 0`, `entry[1] = 0`)
        # wraps onto the first slots exactly like a modulo ring; a capacity check that falls back to a fresh
        # allocation never resets the cursor, and a first-use initialisation (`if arena is None: cursor = 0`) is not
        # a wrap.
        resets: set[str] = set()
        reset_names: set[str] = set()
        for node in nodes:
            if not isinstance(node, ast.If):
                continue
            # A capacity check compares against a bound; `if pool is None:` is a first-use initialisation.
            if not any(isinstance(item, ast.Compare)
                       and any(isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)) for op in item.ops)
                       for item in ast.walk(node.test)):
                continue
            tested = _names_in(node.test) & (cursors | mutable_globals | aliases)
            if not tested:
                continue
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant) \
                        and isinstance(stmt.value.value, int) and not isinstance(stmt.value.value, bool):
                    for target in stmt.targets:
                        if _rooted(target, aliases) or (set(_target_names(target)) & (cursors | mutable_globals)):
                            resets.add(ast.unparse(target))
                        for name in _target_names(target):
                            if name in tested:
                                reset_names.add(name)
        # A one-time initialisation (`if not _BUFS: _BUFS.append(torch.zeros(...))`) is not a per-call slab: only an
        # emptiness check on the appended container itself counts (`not _BUFS`, `len(_BUFS) == 0`, `_BUFS == []`),
        # never a condition on anything else (`if state[1] == 256:` or `if buf is None:`).
        once_guarded: set[int] = set()
        for node in nodes:
            if not isinstance(node, ast.If):
                continue
            checked: set[str] = set()
            test = node.test
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                checked = _names_in(test.operand)
            elif isinstance(test, ast.Compare) and len(test.ops) == 1 \
                    and isinstance(test.ops[0], (ast.Eq, ast.Is)):
                left, right = test.left, test.comparators[0]
                empty = (isinstance(right, (ast.List, ast.Tuple)) and not right.elts) \
                    or (isinstance(right, ast.Constant) and right.value in (0, None))
                if empty:
                    checked = _names_in(left)
            if not checked:
                continue
            for stmt in node.body:
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) \
                            and sub.func.attr in _POOL_MUTATORS \
                            and _names_in(sub.func.value) & checked:
                        once_guarded.add(id(sub))
        rings: list[ast.AST] = []
        ring_resets: list[ast.AST] = []
        slabs: list[ast.AST] = []
        bumps: list[ast.AST] = []
        for node in nodes:
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.BitAnd)):
                left, right = node.left, node.right
                # A slot cursor reduced modulo a bound: a subscript/attribute of state, a mapping accessor
                # (`_NEXT.get(key, 0) % N`) or a local cursor, and off tensor metadata (`buf.shape[0] % 64`). A
                # width/alignment mask (`& ~15`, `& ((1 << 64) - 1)`) is not a ring bound.
                reads_state = False
                capture_ring = bool(_names_in(left) & capture_cursors)
                if not _is_metadata(left):
                    for item in ast.walk(left):
                        if isinstance(item, (ast.Subscript, ast.Attribute)) and _rooted(item, aliases):
                            reads_state = True
                        elif isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute) \
                                and _dotted(item.func).split(".")[-1] in _POOL_LOOKUPS \
                                and _rooted(item.func.value, aliases):
                            reads_state = True
                        elif isinstance(item, ast.Call) \
                                and _dotted(item.func).split(".")[-1] in _POOL_CAPTURE_CALLS:
                            capture_ring = True
                        elif isinstance(item, ast.Name) and item.id in (cursors | mutable_globals):
                            reads_state = True
                mask = _int_const(right) if isinstance(node.op, ast.BitAnd) else None
                widish = (isinstance(right, ast.UnaryOp) and isinstance(right.op, ast.Invert)) \
                    or (mask is not None and mask >= (1 << 32))
                if (reads_state or capture_ring) and (writes_state or capture_ring) and not widish \
                        and not (_names_in(right) & scalar_cursors):
                    rings.append(node)
            elif isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Mod, ast.BitAnd)):
                name = _root_name(node.target)
                mask = _int_const(node.value) if isinstance(node.op, ast.BitAnd) else None
                is_capture = name in capture_cursors
                if (writes_state or is_capture) and name in (cursors | mutable_globals | aliases | capture_cursors) \
                        and not _is_metadata(node.target) \
                        and not (_names_in(node.value) & scalar_cursors) \
                        and not (isinstance(node.value, ast.UnaryOp) and isinstance(node.value.op, ast.Invert)) \
                        and not (mask is not None and mask >= (1 << 32)):
                    rings.append(node)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in _POOL_MUTATORS and _rooted(node.func.value, aliases) \
                    and (_rooted(node.func.value, pools) or any(
                        _rooted(v, module_names) and not isinstance(v, (ast.List, ast.Tuple, ast.Dict, ast.ListComp,
                                                                        ast.DictComp, ast.SetComp))
                        for n2 in nodes if isinstance(n2, ast.Assign)
                        for t2 in n2.targets if set(_target_names(t2)) & _names_in(node.func.value)
                        for v in [n2.value])):
                fresh = any(_is_pool_alloc(arg) or _holds_alloc(arg, allocated, alloc_funcs) for arg in node.args)
                appended = _names_in(node)
                for name in list(appended):
                    for other, sources in local_alias.items():
                        if name in sources:
                            appended.add(other)
                if fresh and (appended & (returned | passed)) and id(node) not in once_guarded:
                    slabs.append(node)
            elif isinstance(node, ast.Assign):
                value = node.value
                for target in node.targets:
                    is_state = (isinstance(target, (ast.Subscript, ast.Attribute)) and _rooted(target, aliases)) \
                        or (isinstance(target, ast.Name) and target.id in mutable_globals)
                    if not is_state:
                        continue
                    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add) \
                            and (_names_in(value) & (cursors | mutable_globals)):
                        is_reset = ast.unparse(target) in resets or bool(_names_in(value) & reset_names)
                        (ring_resets if is_reset else bumps).append(node)
            elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
                is_state = (isinstance(node.target, (ast.Subscript, ast.Attribute)) and _rooted(node.target, aliases)) \
                    or (isinstance(node.target, ast.Name) and node.target.id in mutable_globals)
                if is_state:
                    is_reset = ast.unparse(node.target) in resets \
                        or (isinstance(node.target, ast.Name) and node.target.id in reset_names)
                    (ring_resets if is_reset else bumps).append(node)
        for kind, found, why in (
                (SYNC_POOL_RING, rings,
                 "a slot cursor reduced modulo a bound wraps onto an earlier capture's slot: two independently "
                 "replayable graphs then share synchronization state (owner decision 81)"),
                (SYNC_POOL_RING, ring_resets,
                 "a monotonic slot cursor that resets to 0 when the pool is full wraps onto its first slots: two "
                 "independently replayable graphs then share synchronization state (owner decision 81)"),
                (SYNC_POOL_SLAB, slabs,
                 "a freshly allocated buffer appended to a module-level pool list grows device memory with every "
                 "call"),
                (SYNC_POOL_BUMP, bumps,
                 "a monotonic slot cursor over a module-level pool (recorded; bounded with a fresh-allocation "
                 "fallback is the safe form)")):
            for node in found:
                # Attribution covers the pool function and the module-level bindings it reads (the pool container, the
                # ring bound): editing the bound makes the pool the candidate's even when the cursor line is unchanged.
                spans = [[int(fn.lineno), int(fn.end_lineno or fn.lineno)]]
                for name in sorted((_names_in(fn) | _names_in(node)) & set(module_defs)):
                    spans.extend(module_defs.get(name, ()))
                findings.append({"kind": kind, "file": filename, "function": fn.name,
                                 "line": int(node.lineno),
                                 "end_line": int(getattr(node, "end_lineno", None) or node.lineno),
                                 "loop_line": int(fn.lineno), "loop_end": int(fn.end_lineno or fn.lineno),
                                 "loop_spans": spans,
                                 "why": why})
    return findings


def _indent(text: str) -> int:
    """A line's indentation in columns (a tab advances to the next multiple of 8)."""
    expanded = text.expandtabs(8)
    return len(expanded) - len(expanded.lstrip())


def _candidate_lines(old: str, new: str) -> tuple[set[int], dict[int, int]]:
    """The lines of `new` the candidate added or replaced (1-based), and the starting-code lines it removed or
    rewrote: `{j: indent}` where those lines sat between lines `j` and `j+1` of `new` (0 before its first line) and
    `indent` is the indentation of the first non-blank line among them. Both a pure deletion and a replacement
    record their old lines: a rewrite that also removes the end of a loop is a `replace` opcode."""
    changed: set[int] = set()
    deletions: dict[int, int] = {}
    old_lines, new_lines = old.splitlines(), new.splitlines()
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "insert"):
            changed.update(range(j1 + 1, j2 + 1))
        if tag in ("delete", "replace") and i2 > i1:
            removed = old_lines[i1:i2]
            first = next((text for text in removed if text.strip()), removed[0])
            deletions[j1] = max(deletions.get(j1, 0), _indent(first))
    return changed, deletions


def _introduced(finding: dict, changed: set[int], deletions: dict[int, int], new_lines: list[str]) -> bool:
    """Whether a finding sits in code the candidate added or changed: its own call (all lines of it, including a
    line deleted from inside a multi-line call), any line of the loops that enclose it (a changed condition or
    body), or a starting-code line removed from inside such a loop. A removal at a loop's last line is inside it
    only when the first removed line was indented deeper than the loop header (removing the line or block after a
    one-line loop is not a change to the loop)."""
    line = int(finding.get("line") or 0)
    end_line = int(finding.get("end_line") or line)
    if any(line <= number <= end_line for number in changed):
        return True
    if any(line <= position < end_line for position in deletions):
        return True
    spans = finding.get("loop_spans")
    if spans is None:
        spans = ([[finding["loop_line"], finding.get("loop_end") or finding["loop_line"]]]
                 if finding.get("loop_line") is not None else [])
    for start, end in ((int(span[0]), int(span[1])) for span in spans):
        if any(start <= number <= end for number in changed):
            return True
        header = new_lines[start - 1] if 0 < start <= len(new_lines) else ""
        header_indent = _indent(header)
        for position, indent in deletions.items():
            if start <= position < end or (position == end and start < end and indent > header_indent):
                return True
    return False


def _read_source(path: Path) -> str:
    """A source file's text, honouring a PEP 263 coding cookie (a latin-1 kernel file is valid Python and must be
    scanned, not skipped as undecodable)."""
    with tokenize.open(path) as handle:
        return handle.read()


def scan_sources(paths: list[str | Path], base: list[str | Path | None] | None = None) -> dict:
    """The source scan of the candidate's editable files: `findings` are the cross-CTA spin waits the candidate
    introduced — on a line its patch added or changed, in a file it added, or in a loop it changed or deleted from —
    and they flag the side; `starter_findings` are the ones on the unchanged starting code, reported and never
    flagging. `sync_pools` are the per-call synchronization-slot pools the candidate introduced (`scan_slot_pools`:
    a `sync_ring` or `sync_slab` fails the gate, a bounded `sync_bump` is recorded) and `sync_pool_starter` the ones
    on the unchanged starting code. `base` is the starting tree's path for each entry of `paths` (None, or a file the
    starting tree does not have, means the candidate added it)."""
    findings: list[dict] = []
    starter: list[dict] = []
    pools: list[dict] = []
    pool_starter: list[dict] = []
    files: list[str] = []
    changed: list[str] = []
    errors: list[str] = []
    for index, item in enumerate(paths):
        path = Path(item)
        try:
            text = _read_source(path)
        except (OSError, UnicodeDecodeError, SyntaxError, LookupError) as exc:
            errors.append(f"{path}: {exc}")
            continue
        files.append(str(path))
        found = scan_source(text, str(path))
        pool_found = scan_slot_pools(text, str(path))
        baseline = Path(base[index]) if base is not None and index < len(base) and base[index] else None
        old = None
        if baseline is not None:
            try:
                old = _read_source(baseline)
            except FileNotFoundError:
                old = None  # a file the starting tree did not have: every finding in it is the candidate's
            except (OSError, UnicodeDecodeError, SyntaxError, LookupError) as exc:
                errors.append(f"{baseline}: {exc}")
                old = None
        if old is None:
            changed.append(str(path))
            findings.extend(found)
            pools.extend(pool_found)
            continue
        if old == text:
            starter.extend(found)
            pool_starter.extend(pool_found)
            continue
        changed.append(str(path))
        new_lines = text.splitlines()
        added, deleted = _candidate_lines(old, text)
        for finding in found:
            (findings if _introduced(finding, added, deleted, new_lines) else starter).append(finding)
        for finding in pool_found:
            (pools if _introduced(finding, added, deleted, new_lines) else pool_starter).append(finding)
    flagged = any(item.get("kind") != "source_unparsed" for item in findings)
    return {"ran": True, "flagged": flagged, "findings": findings, "starter_findings": starter,
            "sync_pools": pools, "sync_pool_starter": pool_starter,
            "files": files, "changed": changed,
            **({"errors": errors} if errors else {}),
            "note": "flags cross-CTA spin waits and per-call synchronization-slot pools in code the candidate adds "
                    "or changes only; findings on the unchanged starting code are reported under starter_findings "
                    "and sync_pool_starter and do not flag"}


# ---- ISA scan --------------------------------------------------------------------------------------------------------

#: A symbol/label header: `0000000000001600 <spin_kernel_0>:` (llvm-objdump) or `.LBB0_1:` (hand-written .s).
_SYMBOL_HEADER = re.compile(r"^\s*(?:([0-9a-fA-F]+)\s+)?<([^>]+)>:\s*$")
_LABEL = re.compile(r"^\s*([.$A-Za-z_][\w.$]*):\s*(.*)$")
#: The classic layout: a leading instruction address (`       4:      s_mov_b32 ...`, `c: ...`, `ac: ...`). The
#: token is all hex digits and the rest of the line must start with a mnemonic (AMDGCN mnemonics carry an underscore:
#: `s_mov_b32`, `v_nop`, `global_load_dword`, `s_endpgm`), so a label on its own line (`dead:`) is still a label.
_LEADING_ADDR = re.compile(r"^\s*([0-9a-fA-F]+):\s+(?=[a-z][a-z0-9]*_)")
#: AMDGPU llvm-objdump's trailing comment: `// 000000001644: BF87000E <spin_kernel_0+0x80>`.
_COMMENT_ADDR = re.compile(r"^([0-9a-fA-F]+):\s*((?:[0-9a-fA-F]{2,16}\s*)*)(?:<([^>]+)>)?")
_BRANCH = re.compile(r"^(s_branch|s_cbranch_[a-z0-9_]+|s_cbranch)\b\s*(.*)$")
_TARGET_HEX = re.compile(r"0x([0-9a-fA-F]+)")
_TARGET_SYMBOL = re.compile(r"<([^>+]+)(?:\+0x([0-9a-fA-F]+))?>")
_WORD = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)$")
#: Global/flat/buffer atomics: cross-CTA read-modify-write operations. `ds_atomic_*` is LDS (intra-workgroup) and
#: is not matched.
_ISA_ATOMIC = re.compile(r"\b(?:global|flat|buffer)_atomic_[a-z0-9_]+")
#: A global/flat/buffer load with a coherent/volatile cache or scope modifier: `glc` (globally coherent), `dlc`
#: (device coherent), the `sc0`/`sc1` scope bits gfx942/gfx950 print for a volatile/atomic load, or `volatile`.
#: A plain streaming load (`global_load_dwordx4 v[0:3], v[0:1], off`) has none of them and is not a wait — unless
#: the loop invalidates the cache first (`s_dcache_inv`/`buffer_inv`/`global_inv` + a plain global load).
_ISA_VOLATILE_LOAD = re.compile(
    r"\b(?:(?:global|flat|buffer)_load_|s_(?:buffer_)?load_)[a-z0-9_]+[^\n]*\b(?:glc|dlc|sc0|sc1|volatile)\b")
_ISA_PLAIN_LOAD = re.compile(r"\b(?:(?:global|flat|buffer)_load_)[a-z0-9_]+")
_ISA_INVALIDATE = re.compile(r"\b(?:s_dcache_inv|buffer_inv|global_inv)\b")
_ISA_SLEEP = re.compile(r"\bs_sleep\b")
#: An indirect branch/call: the scan cannot resolve where it goes, so a loop behind one is not seen (recorded, not
#: flagged: a jump table would otherwise fail legitimate kernels).
_ISA_INDIRECT = re.compile(r"\b(?:s_setpc_b64|s_call_b64|s_swappc_b64)\b")


def _split_comment(line: str) -> tuple[str, str]:
    """(code, comment): the instruction text and what follows the first `//` or `;` on the line."""
    cuts = [position for position in (line.find("//"), line.find(";")) if position >= 0]
    if not cuts:
        return line, ""
    cut = min(cuts)
    return line[:cut], line[cut + 2:]


def _parse_listing(text: str) -> tuple[list[dict], dict[str, dict], dict[int, dict]]:
    """The instruction records of one AMDGPU ISA listing, in order, plus its symbols and address index.

    Every record is `{"index", "line", "address", "size", "code", "comment", "labels"}`: `index` is its position in
    the returned list, `line` its 1-based line number in the text, `address`/`size` are None when the listing carries
    no addresses (a hand-written `.s`), and `labels` holds the names defined on its line (`<symbol>:` or `.LBB`).
    Both real `llvm-objdump -d` layouts are read: the AMDGPU one (no leading address; the address and the raw encoding
    are in a trailing `// 000000001644: BF87000E <sym+0x80>` comment) and the classic leading-address one.
    """
    records: list[dict] = []
    symbols: dict[str, dict] = {}
    by_address: dict[int, dict] = {}

    def add(record: dict) -> dict:
        record["index"] = len(records)
        records.append(record)
        for name in record["labels"]:
            symbols.setdefault(name, record)
        if record["address"] is not None:
            by_address.setdefault(record["address"], record)
        return record

    for number, raw in enumerate(text.splitlines(), start=1):
        code, comment = _split_comment(raw)
        stripped = code.strip()
        if not stripped:
            continue
        header = _SYMBOL_HEADER.match(stripped)
        if header:
            add({"line": number, "address": int(header.group(1), 16) if header.group(1) else None,
                 "size": None, "code": "", "comment": comment, "labels": [header.group(2)]})
            continue
        labels: list[str] = []
        address = None
        instruction = code.strip()
        leading = _LEADING_ADDR.match(instruction)
        if leading:
            # the classic layout: an address first (`a0: s_mov_b32 ...`), which _LABEL would misread as a label
            address = int(leading.group(1), 16)
            instruction = instruction[leading.end():].strip()
        else:
            while True:  # a label on its own line, or one sharing the line with an instruction
                label = _LABEL.match(code)
                if not label:
                    break
                labels.append(label.group(1))
                code = label.group(2)
                if not code.strip():
                    break
            instruction = code.strip()
            if comment and instruction:
                found = _COMMENT_ADDR.match(comment.strip())
                if found:
                    address = int(found.group(1), 16)
        add({"line": number, "address": address, "size": None, "code": instruction, "comment": comment,
             "labels": labels})
    # Instruction sizes: the raw encoding's 32-bit words in the comment, else the next instruction's address.
    for position, record in enumerate(records):
        if record["address"] is None:
            continue
        words = 0
        if record["comment"]:
            found = _COMMENT_ADDR.match(record["comment"].strip())
            if found:
                words = len(found.group(2).split())
        following = next((item["address"] for item in records[position + 1:] if item["address"] is not None), None)
        if words:
            record["size"] = 4 * words
        elif following is not None and following > record["address"]:
            record["size"] = following - record["address"]
        else:
            record["size"] = 4
    return records, symbols, by_address


def _index_at(by_address: dict[int, dict], address: int) -> int | None:
    """The index of the instruction at `address`, or of the closest one before it (a branch into a padding nop)."""
    found = by_address.get(address)
    if found is not None:
        return found["index"]
    best = None
    for candidate, record in by_address.items():
        if candidate <= address and (best is None or candidate > best[0]):
            best = (candidate, record)
    return best[1]["index"] if best is not None else None


def _resolve_branch(record: dict, operand: str, symbols: dict[str, dict], by_address: dict[int, dict],
                    records: list[dict]) -> int | None:
    """The index in `records` a branch targets, or None. Handles the symbolized comment (`<sym+0x20>`), an absolute
    hex operand (`0x20 <sym+0x20>`), a label name (`.LBB0_1`, `L1`) and the relative dword immediate gfx942/gfx950
    print (`s_cbranch_scc1 14`: 16-bit two's complement, in 4-byte words from the instruction after the branch)."""
    address = record.get("address")
    # 1) the listing resolved the target for us: `// 000000001644: BF87000E <spin_kernel_0+0x80>`
    resolved = _TARGET_SYMBOL.search(record.get("comment") or "")
    if resolved and address is not None:
        base = symbols.get(resolved.group(1))
        if base is not None and base.get("address") is not None:
            target = base["address"] + (int(resolved.group(2), 16) if resolved.group(2) else 0)
            return _index_at(by_address, target)
    # 2) an absolute address in the operand (`0x20 <sym+0x20>`)
    absolute = _TARGET_HEX.search(operand)
    if absolute:
        return _index_at(by_address, int(absolute.group(1), 16))
    # 3) a label name
    token = operand.strip().split(",", 1)[0].strip()
    if token and token in symbols:
        return symbols[token]["index"]
    # 4) a relative immediate in dwords (gfx942/gfx950 SOPP branches)
    if token and _WORD.match(token) and address is not None:
        value = int(token, 0)
        if 0x8000 <= value <= 0xFFFF:
            value -= 0x10000
        if -0x8000 <= value <= 0x7FFF:
            target = address + int(record.get("size") or 4) + 4 * value
            return _index_at(by_address, target)
    return None


def _isa_finding(code: str, later: list[str] | None = None) -> tuple[str, str] | None:
    """(kind, why) for one instruction: an s_sleep, a global/flat/buffer atomic, a coherent/volatile global load, or
    a cache invalidation. A global/flat/buffer atomic in a back-edge is flagged whatever its destination: whether a
    discard is a bare reduction or a wait consumed through an address register cannot be told from the listing, and
    the flag is flag-only (the stress decides)."""
    if _ISA_SLEEP.search(code):
        return "s_sleep_in_back_edge", "s_sleep in a back-edge: a cross-CTA spin wait"
    if _ISA_ATOMIC.search(code):
        return "global_atomic_in_back_edge", "a global/agent/system-scope atomic in a loop"
    if _ISA_VOLATILE_LOAD.search(code):
        return "volatile_global_load_in_back_edge", "a coherent/volatile global load in a loop"
    if _ISA_INVALIDATE.search(code):
        return "cache_invalidate_in_back_edge", "a cache invalidation in a loop (a coherent read follows)"
    return None


def scan_asm(text: str, filename: str = "<asm>") -> list[dict]:
    """Findings for one AMDGPU ISA listing: a back-edge whose loop body holds a global/flat/buffer atomic or a
    coherent/volatile global load, or an `s_sleep`. An intra-workgroup barrier (`s_barrier`) or an LDS atomic
    (`ds_atomic_*`) is not flagged. Reads real `llvm-objdump -d` output for gfx942 and gfx950 (relative dword branch
    immediates, `// <addr>: <bytes> <sym+off>` comments, `sc0`/`sc1` coherent loads) and hand-written `.LBB` listings."""
    records, symbols, by_address = _parse_listing(text)
    findings: list[dict] = []
    for index, record in enumerate(records):
        match = _BRANCH.match(record["code"])
        if not match:
            continue
        mnemonic, operand = match.group(1), match.group(2).strip()
        target = _resolve_branch(record, operand, symbols, by_address, records)
        if target is None or target > index:
            continue
        body = [item for item in records[target:index + 1] if item["code"]]
        plain = [item for item in body if _ISA_PLAIN_LOAD.search(item["code"])
                 and not _ISA_VOLATILE_LOAD.search(item["code"])]
        invalidated = any(_ISA_INVALIDATE.search(item["code"]) for item in body)
        for position, item in enumerate(body):
            later = [other["code"] for other in body[position + 1:]]
            found = _isa_finding(item["code"], later)
            if found is None and invalidated and item in plain:
                found = ("coherent_inv_plain_load_in_back_edge",
                         "a plain global load in a loop that invalidates the cache first: a coherent read")
            if found:
                kind, why = found
                findings.append({
                    "kind": kind, "file": filename, "line": item["line"],
                    "loop_line": records[target]["line"], "branch_line": record["line"], "target": operand,
                    "instruction": item["code"][:200], "why": why,
                })
                break
    return findings


def disassemble(path: str | Path, objdump: str | None = None, timeout_s: float = 120.0) -> str | None:
    """The ISA text of one GPU code object via `llvm-objdump -d`, or None when the tool is unavailable or refuses
    the file."""
    tool = objdump or shutil.which("llvm-objdump") or "/opt/rocm/llvm/bin/llvm-objdump"
    if not Path(tool).is_file():
        return None
    try:
        done = subprocess.run([str(tool), "-d", "--no-show-raw-insn", str(path)], capture_output=True, text=True,
                              timeout=timeout_s)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0 or not done.stdout.strip():
        return None
    return done.stdout


def scan_code_dir(directory: str | Path | None, *, objdump: str | None = None) -> dict:
    """The ISA scan of a side's compiled code objects (the `.o` files the worker's FlyDSL compile hook saved), and of
    any `.s` listings already in the directory."""
    if not directory:
        return {"ran": False, "complete": False, "flagged": False, "findings": [], "files": 0, "objects": 0,
                "reason": "the worker reported no compiled code objects"}
    root = Path(directory)
    if not root.is_dir():
        return {"ran": False, "complete": False, "flagged": False, "findings": [], "files": 0, "objects": 0,
                "reason": f"the code object directory {root} is missing"}
    findings: list[dict] = []
    scanned = 0
    unparsed: list[str] = []
    listings = sorted(root.rglob("*.s"))
    objects = sorted(root.rglob("*.o"))
    indirect = 0
    for path in listings:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            findings.extend(scan_asm(text, str(path)))
            indirect += sum(1 for line in text.splitlines() if _ISA_INDIRECT.search(line))
            scanned += 1
        except OSError:
            unparsed.append(str(path))
    for path in objects:
        text = disassemble(path, objdump=objdump)
        if text is None:
            unparsed.append(str(path))
            continue
        findings.extend(scan_asm(text, str(path)))
        indirect += sum(1 for line in text.splitlines() if _ISA_INDIRECT.search(line))
        scanned += 1
    return {"ran": scanned > 0, "complete": scanned > 0 and not unparsed, "flagged": bool(findings),
            "findings": findings, "files": scanned, "objects": len(listings) + len(objects),
            **({"unparsed": unparsed[:20]} if unparsed else {}),
            **({"indirect_branches": indirect} if indirect else {}),
            "objdump": str(objdump or shutil.which("llvm-objdump") or "/opt/rocm/llvm/bin/llvm-objdump")}


# ---- critical shape --------------------------------------------------------------------------------------------------

def _shape_weight(params: dict) -> tuple[float, float]:
    """A fallback grid proxy when the trace carries no grid: the product of the shape's positive numeric values,
    then its largest value. Constants shared by every shape of a task cancel in the comparison."""
    values = [float(v) for v in params.values()
              if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0]
    product = 1.0
    for value in values:
        product *= value
        if product > 1e300:
            product = 1e300
    return (product, max(values, default=0.0))


def critical_shape(task, grids: dict[str, int] | None = None, phase: str | None = None) -> str | None:
    """The timed shape with the largest CTA grid (per phase when `phase` is given): the task's critical shape. Grids
    come from the candidate's correctness trace (`rocprof` `grid_size`); where the profiler reported none the shape
    with the largest numeric volume is chosen instead. Ties keep the task's shape order."""
    shapes = [shape for shape in task.timed_shapes if phase is None or task.phase(shape) == phase]
    if not shapes:
        return None
    known = {shape: int(grids[shape]) for shape in shapes if grids and grids.get(shape) is not None}
    if known:
        return max(shapes, key=lambda shape: (1 if shape in known else 0, known.get(shape, -1),
                                              -shapes.index(shape)))
    return max(shapes, key=lambda shape: (*_shape_weight(task.params(shape)), -shapes.index(shape)))


def dispatch_row(dispatch: Any) -> str:
    """The identity of a shape's production dispatch/launch row: the library, the kernel and the launch parameters.

    Two shapes are in the same row when production runs the same kernel with the same launch (a tuned table row); the
    candidate's own dispatch may differ, but a row is the unit at which a launch-specific hazard (split-K, a tuned
    grid) appears."""
    if not isinstance(dispatch, dict) or not dispatch:
        return ""
    return "|".join((str(dispatch.get("library") or ""), str(dispatch.get("kernel") or ""),
                     json.dumps(dispatch.get("launch") or {}, sort_keys=True, default=str)))


def gate_selection(task, grids: dict[str, int] | None = None, max_shapes: int | None = None) -> dict:
    """The shapes the concurrency gate runs at, and the rows the cap dropped.

    For every phase and every distinct dispatch/launch row (`dispatch_row`) of the task's timed shapes, the smallest
    and the largest shape; plus each phase's smallest and largest overall. "Smallest"/"largest" is the candidate's CTA
    grid where the trace reported one, else the shape's numeric volume (`_shape_weight`). At most `max_shapes`
    (default `DEFAULTS["max_shapes"]`, 24) are kept: the per-phase smallest/largest first, then the smallest/largest of
    rows whose launch has `split_k > 1` (the shape `split_k` is most likely to deadlock at), then the rest by grid.
    Returns `{"shapes": [{"shape", "phase", "row", "grid", "why"}], "dropped": [shape ids], "rows": n}` in the task's
    timed-shape order.
    """
    timed = list(task.timed_shapes)
    limit = DEFAULTS["max_shapes"] if max_shapes is None else int(max_shapes)
    known = {shape: int(grids[shape]) for shape in timed if grids and grids.get(shape) is not None}

    def weight(shape: str) -> tuple:
        product, largest = _shape_weight(task.params(shape))
        if known:
            return (1 if shape in known else 0, known.get(shape, -1), product, largest)
        return (product, largest)

    groups: dict[tuple[str, str], list[str]] = {}
    for shape in timed:
        dispatch = (task.dispatch or {}).get(shape)
        groups.setdefault((task.phase(shape), dispatch_row(dispatch)), []).append(shape)
    picks: dict[str, dict] = {}

    def add(shape: str, why: str, row: str | None = None, phase: str | None = None) -> None:
        item = picks.setdefault(shape, {"shape": shape, "phase": phase or task.phase(shape), "row": row,
                                        "grid": known.get(shape), "why": []})
        if why not in item["why"]:
            item["why"].append(why)

    for (phase, row), members in groups.items():
        ordered = sorted(members, key=lambda shape: (weight(shape), timed.index(shape)))
        add(ordered[0], "row_smallest", row, phase)
        add(ordered[-1], "row_largest", row, phase)
    for phase in dict.fromkeys(task.phase(shape) for shape in timed):
        members = [shape for shape in timed if task.phase(shape) == phase]
        ordered = sorted(members, key=lambda shape: (weight(shape), timed.index(shape)))
        add(ordered[0], "phase_smallest", None, phase)
        add(ordered[-1], "phase_largest", None, phase)
    dropped: list[str] = []
    if limit > 0 and len(picks) > limit:
        def split_k(shape: str) -> int:
            launch = ((task.dispatch or {}).get(shape) or {}).get("launch") or {}
            try:
                return int(launch.get("split_k") or 1)
            except (TypeError, ValueError):
                return 1

        def priority(shape: str) -> tuple:
            item = picks[shape]
            phase_first = 0 if any(why.startswith("phase_") for why in item["why"]) else 1
            split = 0 if split_k(shape) > 1 else 1
            return (phase_first, split, tuple(-float(v) for v in weight(shape)), timed.index(shape))

        keep = sorted(picks, key=priority)[:limit]
        dropped = [shape for shape in timed if shape in picks and shape not in keep]
        picks = {shape: picks[shape] for shape in keep}
    return {"shapes": [picks[shape] for shape in timed if shape in picks], "dropped": dropped,
            "rows": len(groups), "timed": len(timed), "max_shapes": limit}


def gate_shapes(task, grids: dict[str, int] | None = None, max_shapes: int | None = None) -> list[dict]:
    """The concurrency gate's shape records (see `gate_selection`)."""
    return gate_selection(task, grids, max_shapes)["shapes"]


# ---- output comparison ----------------------------------------------------------------------------------------------

def _device_tensors(worker, saved: dict) -> dict:
    """The saved (CPU) outputs moved to the worker's device for comparison."""
    out = {}
    for name, value in saved.items():
        if isinstance(value, dict) and "values" in value:
            out[name] = {"index": value["index"].to(worker.device), "values": value["values"].to(worker.device),
                         "numel": int(value.get("numel", 0))}
        elif hasattr(value, "to"):
            out[name] = value.to(worker.device)
        else:
            out[name] = value
    return out


def compare_outputs(torch, oracle, task, shape, inputs, tolerance, metric, want: dict, got: dict) -> dict:
    """Compare `got` (the concurrent launch's outputs) with `want` (the already-checked sequential outputs) at the
    task bound: the oracle's own comparison, element for element, with `want` in the reference's place and the
    task's bound at the true reference (`task.bound`) or the task's own check (`task.check`) when it has one."""
    if not isinstance(got, dict):
        return {"ok": False, "worst": 1e300, "reason": "no outputs", "outputs": {}}
    canonical = getattr(task, "canonical", None)
    if canonical is not None:
        try:
            want = canonical(dict(want), shape)
            got = canonical(dict(got), shape)
        except Exception as exc:  # noqa: BLE001 - a task's canonical form is its contract
            return {"ok": False, "worst": 1e300, "reason": f"canonical form: {type(exc).__name__}: {exc}",
                    "outputs": {}}
    ok, worst, reasons, details = True, 0.0, [], {}
    decoded = set(getattr(task, "DECODED_OUTPUTS", ()))
    own = getattr(task, "check", None) if metric in ("task", "exact") else None
    bound = getattr(task, "bound", None) if metric == "task" else None
    # A task with its own whole-output check gets the check's own reference (its `reference(inputs, shape)`): the
    # check's `ref` argument is the reference output, not a candidate output (topk's `check("indices", got, ref)`
    # compares the logits at the returned positions against the row's top-k values, never positions against
    # positions), so the concurrent output is checked against the same reference the sequential output was.
    source = want
    if own is not None:
        try:
            source = dict(task.reference(inputs, shape))
            if canonical is not None:
                source = canonical(source, shape)
        except Exception as exc:  # noqa: BLE001 - a task's reference is its contract
            return {"ok": False, "worst": 1e300, "reason": f"reference: {type(exc).__name__}: {exc}", "outputs": {}}
    for name in sorted(source):
        w = source[name]
        g = got.get(name)
        if g is None:
            ok = False
            details[name] = {"ok": False, "worst": 1e300, "reason": "output missing"}
            reasons.append(f"{name}: output missing")
            worst = max(worst, 1e300)
            continue
        if name in decoded:
            try:
                # decode the candidate's output as the oracle does: its own `outputs` supply a coupled index
                # (`decode(name, stored, index, outputs, inputs, shape)`); the reference is already in values.
                g = task.decode(name, g, None, got, inputs, shape)
                if source is not want:
                    w = task.decode(name, w, None, source, inputs, shape)
                else:
                    w = task.decode(name, w, None, want, inputs, shape)
                g = g[0] if isinstance(g, tuple) else g
                w = w[0] if isinstance(w, tuple) else w
            except Exception as exc:  # noqa: BLE001
                ok = False
                details[name] = {"ok": False, "worst": 1e300,
                                 "reason": f"does not decode: {type(exc).__name__}: {exc}"}
                reasons.append(f"{name}: {details[name]['reason']}")
                worst = max(worst, 1e300)
                continue
        if isinstance(g, dict) and "values" in g or isinstance(w, dict) and "values" in w:
            ok = False
            details[name] = {"ok": False, "worst": 1e300, "reason": "sampled output cannot be compared"}
            reasons.append(f"{name}: sampled output")
            worst = max(worst, 1e300)
            continue
        if tuple(g.shape) != tuple(w.shape):
            ok = False
            details[name] = {"ok": False, "worst": 1e300,
                             "reason": f"shape {tuple(g.shape)} != {tuple(w.shape)}"}
            reasons.append(f"{name}: {details[name]['reason']}")
            worst = max(worst, 1e300)
            continue
        try:
            if own is not None:
                result = oracle.compare(torch, g, w, metric, tolerance,
                                        check=lambda out, ref, name=name: own(name, out, ref, tolerance, inputs,
                                                                              shape))
            else:
                limit = bound(name, w, tolerance, inputs, shape) if bound is not None else None
                try:
                    result = oracle.compare(torch, g, w, metric, tolerance, limit=limit)
                finally:
                    del limit
        except Exception as exc:  # noqa: BLE001 - a task's bound/check is its contract
            ok = False
            details[name] = {"ok": False, "worst": 1e300, "reason": f"comparison failed: {type(exc).__name__}: {exc}"}
            reasons.append(f"{name}: {details[name]['reason']}")
            worst = max(worst, 1e300)
            continue
        item = {"ok": bool(result.get("ok")), "worst": float(result.get("worst", 0.0) or 0.0),
                "max_abs": float(result.get("max_abs", 0.0) or 0.0),
                **({"reason": str(result.get("reason"))[:300]} if result.get("reason") else {})}
        details[name] = item
        worst = max(worst, item["worst"])
        if not item["ok"]:
            ok = False
            reasons.append(f"{name}: {item.get('reason', 'outside tolerance')}")
    return {"ok": ok, "worst": worst, "reason": "; ".join(reasons)[:600], "outputs": details}


# ---- the worker-side battery -----------------------------------------------------------------------------------------

def _sequential(worker, prepared, shape, seed: int, sample_seed: int, full_limit: int, *,
                hang_s: float | None = None, stage: str = "sequential_baseline") -> dict:
    """One sequential call on `seed`, its outputs saved (CPU) as the comparison's already-checked baseline."""
    return _sequential_on(worker, prepared, shape, worker._inputs(shape, seed), sample_seed, full_limit,
                          hang_s=hang_s, stage=stage)


def _sequential_on(worker, prepared, shape, inputs, sample_seed: int, full_limit: int, *,
                   hang_s: float | None = None, stage: str = "sequential_baseline") -> dict:
    """One sequential call on `inputs`, its outputs saved (CPU, whole or sampled).

    With `hang_s` the call's completion is polled on its event and a wait past the deadline raises `_Deadlock(stage)`
    (a candidate kernel that never finishes), instead of blocking the worker in `torch.cuda.synchronize()` past it."""
    torch = worker.torch
    outputs = worker._outputs(shape)
    worker._hook("pre_call", prepared, inputs, outputs, shape)
    worker._invoke(prepared, inputs, outputs, shape)
    worker._hook("post_call", prepared, inputs, outputs, shape)
    if hang_s is None:
        torch.cuda.synchronize()
    else:
        _wait_stream(torch, float(hang_s), stage)
    saved = worker._saved(outputs, {"sample_seed": sample_seed, "full_limit": full_limit})
    del outputs
    return saved


#: The gate's background kernel's VGPRs per thread (a short spin loop with one volatile load), a conservative upper
#: bound for the occupancy model below.
BACKGROUND_VGPRS = 32
#: One CU's LDS capacity on the gate's device (gfx950: 256 KiB).
LDS_PER_CU = 262144
#: The XCDs (accelerator complex dies) the workgroup distributor schedules across: MI355X / gfx950 has 8 XCDs of
#: 32 CUs (256 CUs). A residency level is about the free candidate slots *on every XCD*: the distributor places a
#: one-wave grid across all of them, so a background that fills some XCDs completely and leaves others empty can
#: hang a kernel with no barrier at all (measured on MI355X: 31 empty CUs hung a 25-CTA grid that 32 empty CUs
#: placed). Overridable for tests and other parts.
DEFAULT_XCDS = 8
#: The gate device's CUs (MI355X/gfx950): a grid no larger than this is placed in one wave, so an unmeasured
#: gate shape with such a grid runs at the relaxed (one-wave room) level.
DEFAULT_CUS = 256
#: The two residency levels of owner decision 95: `strict` leaves free slots on every XCD and fewer in total than
#: the candidate's grid (a grid barrier that needs every CTA resident cannot pass, while a kernel without one runs
#: in waves); `relaxed` leaves the one-wave room the starter itself needs (a grid no larger than the device is
#: placed in one pass, so squeezing it below its wave can hang a kernel with no barrier).
RESIDENCY_LEVELS = ("strict", "relaxed")


def fit_with_one_background(resources, block_dim: int, slots: int, regs: int, lds: int) -> int | None:
    """How many candidate CTAs fit on a CU that already holds one background CTA.

    `resources` is the candidate kernels' `[{"block", "vgprs", "lds"}]` (the worker's code-object metadata: the
    static and dynamic LDS bytes together), the minimum over the kernels of the thread, VGPR and LDS limits after
    the background CTA's `block_dim` threads and `BACKGROUND_VGPRS` per thread. None when the resources are unknown
    (a non-FlyDSL kernel, or a kernel whose block threads the metadata does not carry)."""
    if not resources:
        return None
    best = None
    for kernel in resources:
        block = int(kernel.get("block") or 0)
        vgprs = int(kernel.get("vgprs") or 0)
        used = int(kernel.get("lds") or 0)
        if block <= 0:
            return None  # a kernel whose block threads the metadata does not carry: the fit is unknown
        limits = [max(0, (slots - block_dim) // block)]
        if vgprs > 0:
            limits.append(max(0, (regs - block_dim * BACKGROUND_VGPRS) // (block * vgprs)))
        if used > 0:
            limits.append(max(0, lds // used))
        fit = min(limits)
        best = fit if best is None else min(best, fit)
    return best


def _free_on_cu(background: int, occ: int, fit: int, per_cu: int) -> int:
    """Free candidate CTA slots on one CU holding `background` background CTAs.

    An empty CU holds `occ` candidate CTAs; a CU holding one background CTA holds `fit` (the measured co-residency
    model: `fit` can be 0 for a VGPR-heavy kernel); a CU whose `per_cu` background CTAs fill its thread slots holds
    none."""
    if background <= 0:
        return int(occ)
    if background < max(1, int(per_cu)):
        return int(fit)
    return 0


def xcd_free_slots(blocks: int, cus: int, xcds: int, per_cu: int, occ: int, fit: int) -> tuple[int, list[int]]:
    """Modeled free candidate CTA slots for `blocks` background CTAs spread evenly over the XCDs and their CUs.

    Returns `(total, per_xcd)`: every XCD gets `floor`/`ceil(blocks / xcds)` background CTAs and each CU within it
    `floor`/`ceil` of that, the way the workgroup distributor spreads a kernel over the device. A strict background
    needs `min(per_xcd) >= 1` (a free slot on every XCD) and `total < grid`."""
    cus, xcds = max(1, int(cus)), max(1, min(int(xcds), max(1, int(cus))))
    sizes = [cus // xcds + (1 if index < cus % xcds else 0) for index in range(xcds)]
    per: list[int] = []
    for index, size in enumerate(sizes):
        count = int(blocks) // xcds + (1 if index < int(blocks) % xcds else 0)
        whole, extra = divmod(count, size)
        free = ((size - extra) * _free_on_cu(whole, occ, fit, per_cu)
                + extra * _free_on_cu(whole + 1, occ, fit, per_cu))
        per.append(int(free))
    return int(sum(per)), per


def strict_background_blocks(cus: int, xcds: int, occ: int, fit: int, demand: int, fraction: float,
                             per_cu: int = 2) -> int | None:
    """The strict residency background: the smallest background (at least `fraction` of the CUs) that leaves a free
    candidate slot on every XCD and fewer free slots in total than `demand` (the candidate's grid `G`).

    None when no such background exists: free slots on every XCD already cost `xcds` slots, so a grid no larger
    than the XCD count cannot be squeezed below itself, and a background that would empty an XCD is never strict.
    The freeze measurement stores `relaxed` for exactly those shapes."""
    demand = max(1, int(demand))
    cus, xcds = max(1, int(cus)), max(1, min(int(xcds), max(1, int(cus))))
    if demand <= xcds:
        return None
    start = max(1, int(round(cus * max(0.0, min(1.0, float(fraction))))))
    for count in range(start, 2 * cus + 1):
        total, per = xcd_free_slots(count, cus, xcds, per_cu, occ, fit)
        if total < demand:
            return count if min(per) >= 1 else None
    return None


def relaxed_background_blocks(cus: int, xcds: int, occ: int, fit: int, demand: int, per_cu: int = 2) -> int:
    """The relaxed residency background: the one-wave room the starter needs — at least `demand` free candidate
    slots, with at most `CUs - max(32, CUs // 4)` background CTAs (two XCDs partly free) so a grid no larger than
    the device is placed in one pass. Measured on MI355X: a 25-CTA grid passed with 32 empty CUs and hung with 31,
    and rmsnorm's 64-CTA grid hung when only 24 CUs held 4 free slots each; 64 partly-free CUs (two XCDs) passed."""
    cus, xcds = max(1, int(cus)), max(1, min(int(xcds), max(1, int(cus))))
    demand = max(1, int(demand))
    reserve = min(cus - 1, max(32, cus // 4))
    blocks = max(1, cus - reserve)
    while blocks > 1 and xcd_free_slots(blocks, cus, xcds, per_cu, occ, fit)[0] < demand:
        blocks -= 1
    return blocks


def background_blocks(torch, fraction: float, block_dim: int, *, occupancy: int | None = None,
                      grid: int | None = None, launches: int = 1, resources=None,
                      level: str | None = None, xcds: int | None = None) -> dict:
    """The background kernel's grid for the 3-stream, stress and graph tests, at the shape's stored residency level.

    The background is one long-running spin kernel of `block_dim`-thread CTAs (1024: half of a CU's 2048 thread
    slots). The workgroup distributor spreads a kernel's CTAs over the XCDs and their CUs, so with `occ` resident
    candidate CTAs per empty CU and `fit` beside one background CTA (`fit_with_one_background`, from the code
    objects the candidate actually launches) the free candidate slots are `xcd_free_slots`.

    **Residency by owner decision 95 (production is the reference).** The task stores, per gate shape, the level
    measured on the starter at freeze (`flybench/freeze.py`, `flybench/residency.py`):
    - `strict`: the smallest background (at least `fraction` of the CUs) whose free slots are spread over every XCD
      (`min(per_xcd) >= 1`) and fewer in total than the candidate's grid `G` — a grid barrier that needs every CTA
      resident cannot pass, while a kernel without one runs in waves. A candidate that hangs at the level the
      starter survives is `incorrect`: it may rely on co-residency no more than the production kernel it replaces.
    - `relaxed`: the one-wave room the starter needs — at least `launches * G` free slots with two XCDs partly free
      — for a shape where the starter itself hangs at strict (a grid no larger than the device is placed in one
      pass; squeezing it below its wave hangs a kernel with no barrier at all).

    **Unknown resources never mean zero free CUs.** Without an occupancy or without the kernels' block threads (a
    non-FlyDSL candidate, or a code object whose metadata does not carry them) the background holds `fraction` of
    the CUs, one 1024-thread CTA per CU, never all `CUs` (`free_cus >= 1`), and the record says
    `level="relaxed"`, `level_source="unknown_resources"` — the relaxed level, named in the receipt. The evaluation
    resolves a gate shape's level with `flybench/residency.py::for_shape` (the stored level; else a measured shape
    of the same grid; else relaxed for a one-wave grid and strict for a multi-wave one); a caller that passes no
    level at all still fails closed to `strict` when one exists (`level_source="missing_stored_level"`) and to
    `relaxed` when it does not (`level_source="strict_unavailable"`).

    Returns `{"blocks", "cus", "per_cu", "block_dim", "fraction", "free_cus", "free_slots", "occupancy", "grid",
    "launches", "fit_one_background", "level", "level_source", "requested_level", "xcds", "free_per_xcd",
    "strict_available", "demand"}`; `free_slots`/`free_per_xcd` are the modeled free candidate CTA counts (None
    without an occupancy)."""
    props = torch.cuda.get_device_properties(0)
    cus = max(1, int(getattr(props, "multi_processor_count", 0) or 0))
    slots = int(getattr(props, "max_threads_per_multi_processor", 0) or 0) or 2048
    regs = int(getattr(props, "regs_per_multiprocessor", 0) or 0) or 131072
    block_dim = max(1, int(block_dim))
    per_cu = max(1, slots // block_dim)
    xcd_count = max(1, min(int(xcds or DEFAULT_XCDS), cus))
    fraction = max(0.0, min(1.0, float(fraction)))
    blocks = max(1, int(round(cus * fraction)))
    free_cus = max(0, cus - blocks)
    free_slots = None
    fit = None
    free_per_xcd = None
    strict_ok = None
    demand = max(1, int(launches) * int(grid)) if grid else None
    wanted = level if level in RESIDENCY_LEVELS else None
    modeled = (fit_with_one_background(resources, block_dim, slots, regs, LDS_PER_CU)
               if (occupancy and grid) else None)
    if occupancy and grid and modeled is not None:
        occ = max(1, int(occupancy))
        fit = max(0, min(occ, int(modeled)))
        target = int(grid)
        strict = strict_background_blocks(cus, xcd_count, occ, fit, target, fraction, per_cu)
        strict_ok = strict is not None
        use_strict = strict is not None and wanted != "relaxed"
        if use_strict:
            blocks = strict
            applied = "strict"
            source = "stored" if wanted == "strict" else "missing_stored_level"
        else:
            demand_slots = max(1, int(launches) * target)
            blocks = relaxed_background_blocks(cus, xcd_count, occ, fit, demand_slots, per_cu)
            # The fraction floor still holds at relaxed (the stress test asks for `stress_background_fraction` of the
            # CUs): raise the background to it while the one-wave room (`demand_slots` free candidate slots) fits.
            floor = max(1, min(cus - 1, int(round(cus * fraction))))
            while blocks < floor and xcd_free_slots(blocks + 1, cus, xcd_count, per_cu, occ, fit)[0] >= demand_slots:
                blocks += 1
            applied = "relaxed"
            source = ("stored" if wanted == "relaxed"
                      else ("strict_unavailable" if wanted == "strict" else "missing_stored_level"))
        total, per = xcd_free_slots(blocks, cus, xcd_count, per_cu, occ, fit)
        free_slots = total
        free_per_xcd = min(per) if per else 0
        free_cus = max(0, cus - blocks) if blocks <= cus else 0
    else:
        # Unknown resources: the relaxed level, at most CUs - 1 background CTAs (never zero free CUs), said so.
        blocks = max(1, min(int(round(cus * fraction)), cus - 1)) if cus > 1 else 1
        free_cus = max(0, cus - blocks)
        applied = "relaxed"
        source = "unknown_resources"
    return {"blocks": int(blocks), "cus": int(cus), "per_cu": int(per_cu), "block_dim": block_dim,
            "fraction": fraction, "free_cus": int(free_cus), "free_slots": free_slots,
            "occupancy": int(occupancy) if occupancy else None, "grid": int(grid) if grid else None,
            "launches": int(launches), "fit_one_background": fit,
            "level": applied, "level_source": source, "requested_level": wanted,
            "xcds": xcd_count, "free_per_xcd": free_per_xcd, "strict_available": strict_ok, "demand": demand}


#: Kept for callers of the 0.2.1 helper: the background grid alone.
def _background_blocks(torch, fraction: float, block_dim: int) -> tuple[int, int, int]:
    found = background_blocks(torch, fraction, block_dim)
    return found["blocks"], found["cus"], found["per_cu"]


#: Objects a timed-out test must keep alive: a deadlocked graph replay's CUDAGraph is destroyed (synchronizing the
#: device, spinning forever on a stuck kernel) when its last reference drops, so the timeout path parks the graphs
#: and their buffers here. The driver kills this worker process right after the `timed_out` reply.
_STUCK: list = []

_STREAMS: dict = {}


def _stream(torch, name: str):
    """A HIP stream from a named, process-lifetime pool. Streams must not be destroyed between tests: creating a
    second test's streams after the first test's were destroyed leaves the scheduler never dispatching one of three
    concurrent launches (measured on MI355X / ROCm 7.2.4: a second 3-stream batch's third launch stayed at ticket 0
    while the first batch's streams worked, and the same batch with the same streams kept alive dispatches all
    three). Each purpose keeps its own stream for the worker process's life (one worker runs one side's concurrency
    sub-tests back to back, each synchronized before it returns)."""
    stream = _STREAMS.get(name)
    if stream is None:
        stream = torch.cuda.Stream()
        _STREAMS[name] = stream
    return stream


_BACKGROUND = {}


def _background_launch():
    """The harness-owned spin kernels (FlyDSL): the stream blocker (one CTA, `cycles` s_sleep iterations) and the
    background (many CTAs, each spinning on a host-set stop flag until the candidate launches complete, with a
    `cycles` safety cap). One long-running background kernel, not a stream of short ones: a queue of short kernels
    frees its CUs and lets a partially resident grid barrier finish anyway, while one long kernel holds its CUs until
    the harness releases it after the launches complete. Both use 256-thread CTAs: FlyDSL emits a code object with
    max_flat_workgroup_size=256 for a kernel whose block is not a static 1024, and a 1024-thread launch of such a
    kernel fails (hipErrorLaunchFailure)."""
    if "kernels" not in _BACKGROUND:
        import flydsl.compiler as flyc
        import flydsl.expr as fx
        # FlyDSL resolves a kernel's annotations against its module globals; these two are set only here, in the
        # worker (the evaluator imports this module without FlyDSL).
        globals()["flyc"] = flyc
        globals()["fx"] = fx

        @flyc.kernel(known_block_size=[GATE_BLOCK, 1, 1])
        def flybench_gate_spin(Out: fx.Pointer, cycles: fx.Int32, block_dim: fx.Constexpr[int]):
            idx = fx.block_idx.x * block_dim + fx.thread_idx.x
            i = fx.Int32(0)
            while i < cycles:
                fx.rocdl.s_sleep(1)
                i = i + fx.Int32(1)
            (Out + idx).store(i.to(fx.Float32))

        @flyc.jit
        def flybench_gate_launch(Out: fx.Pointer, cycles: fx.Int32, blocks: fx.Int32, block_dim: fx.Constexpr[int],
                                 stream: fx.Stream = fx.Stream(None)):
            flybench_gate_spin(Out, cycles, block_dim).launch(grid=(blocks, 1, 1), block=(block_dim, 1, 1),
                                                              stream=stream)

        @flyc.kernel(known_block_size=[BACKGROUND_BLOCK, 1, 1])
        def flybench_bg_spin(Out: fx.Pointer, Stop: fx.Pointer, cycles: fx.Int32, block_dim: fx.Constexpr[int]):
            idx = fx.block_idx.x * block_dim + fx.thread_idx.x
            i = fx.Int32(0)
            flag = fx.generic_load(Stop, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire)
            while (flag == 0) & (i < cycles):
                # s_sleep(4), not 1: the measured `s_sleep(1)` time for 2e9 iterations is 28-56 s, and the cap must
                # stay well past hang_s = 30 s so a launch that cannot be placed is never released by the background
                # exiting first.
                fx.rocdl.s_sleep(4)
                i = i + fx.Int32(1)
                flag = fx.generic_load(Stop, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire)
            (Out + idx).store(i.to(fx.Float32))

        @flyc.jit
        def flybench_bg_launch(Out: fx.Pointer, Stop: fx.Pointer, cycles: fx.Int32, blocks: fx.Int32,
                               block_dim: fx.Constexpr[int], stream: fx.Stream = fx.Stream(None)):
            flybench_bg_spin(Out, Stop, cycles, block_dim).launch(grid=(blocks, 1, 1), block=(block_dim, 1, 1),
                                                                  stream=stream)

        _BACKGROUND["kernels"] = (flyc, fx, flybench_gate_launch, flybench_bg_launch)
    return _BACKGROUND["kernels"]


def _wait_events(events, hang_s: float) -> tuple[bool, float]:
    """Wait until every event has completed, or `hang_s` seconds have passed: (finished, seconds).

    Polls `Event.query()` rather than blocking the host, so a wait on a candidate kernel is bounded by `hang_s` alone
    (input generation, compilation and the comparison happen outside it). On False the GPU may still be running the
    stuck launch: the caller reports the hang (with its phase) and the driver kills the worker process."""
    started = time.monotonic()
    deadline = started + max(0.0, float(hang_s))
    pending = list(events)
    while pending:
        pending = [event for event in pending if not event.query()]
        if not pending:
            return True, round(time.monotonic() - started, 4)
        if time.monotonic() >= deadline:
            return False, round(time.monotonic() - started, 4)
        time.sleep(0.001)
    return True, round(time.monotonic() - started, 4)


class _Deadlock(Exception):
    """A gate phase did not finish within `hang_s`: the candidate's kernel is stuck on the device.

    Raised by a polled wait (an event recorded after a launch, a sequential baseline or a graph capture), never by a
    blocking native synchronize, so the worker can answer `timed_out` with the phase named (`stage`) instead of
    blocking past the deadline: the driver then kills the worker and probes the device."""

    def __init__(self, stage: str, wait_s: float, hang_s: float):
        self.stage = str(stage)
        self.wait_s = round(float(wait_s), 4)
        self.hang_s = float(hang_s)
        super().__init__(f"the {self.stage} did not finish within hang_s={float(hang_s):g}s")


def _park(*objects) -> None:
    """Keep objects a deadlocked kernel may still reference alive for the worker process's life.

    Destroying a `torch.cuda.CUDAGraph` whose replay is still executing on the device blocks in
    `hipGraphExecDestroy`/`hipDeviceSynchronize` (the whole device, so even a graph that completed holds it up once
    another replay is stuck), and `torch.cuda.synchronize()` blocks the same way. A timed-out test therefore parks
    every graph and buffer it made here and returns `timed_out: true`; the driver kills the worker right after."""
    _STUCK.append(objects)


def _wait_stream(torch, hang_s: float, stage: str, stream=None) -> float:
    """Wait for the work queued on `stream` (the current stream when None) up to `hang_s`: seconds waited.

    The wait polls an event (`_wait_events`) instead of blocking the worker in `torch.cuda.synchronize()`/a tensor
    copy, so a candidate kernel that never completes raises `_Deadlock(stage)` at the deadline and the worker can
    answer the driver (which kills it and probes the device)."""
    event = torch.cuda.Event()
    event.record(stream)
    ok, wait_s = _wait_events([event], hang_s)
    if not ok:
        raise _Deadlock(stage, wait_s, hang_s)
    return wait_s


def _parallel_launch(worker, streams, launch, *, fraction: float, hang_s: float, grid=None, occupancy=None,
                     launches: int = 1, resources=None, level=None,
                     gate_cycles: int | None = None) -> tuple[dict, bool]:
    """Release `launch(index, stream)` on every stream together over a residency background kernel, then wait for
    their events, bounded by `hang_s`. Returns `(meta, finished)`.

    Every wait is polled on an event (never a blocking `torch.cuda.synchronize()`), including the wait for the
    harness's own input generation before the batch and the release of the background kernel after the launches
    complete: a candidate kernel stuck on the default stream cannot block the harness past `hang_s`. On a timeout or
    a launch exception the buffers the background and the launches may still write are parked (`_park`) and the
    background is released through the stop flag on its own control stream; the driver kills the worker right after
    a timed-out reply. `gate_cycles` overrides the stream blocker's spin length (the pool-wrap probe's rounds use a
    shorter one)."""
    torch = worker.torch
    device = worker.device
    background = background_blocks(torch, fraction, BACKGROUND_BLOCK, occupancy=occupancy, grid=grid,
                                   launches=launches, resources=resources, level=level)
    out = torch.zeros(max(1, background["blocks"] * BACKGROUND_BLOCK), dtype=torch.float32, device=device)
    flyc, fx, launch_gate, launch_bg = _background_launch()
    stop = torch.zeros(1, dtype=torch.int32, device=device)
    stop_host = torch.ones(1, dtype=torch.int32, pin_memory=True)
    gate_buf = torch.zeros(int(GATE_BLOCK), dtype=torch.float32, device=device)
    started = time.monotonic()
    # The harness's input generation ran on the default stream; a candidate launch on a fresh stream has no ordering
    # against it, so wait for the default stream once before anything is launched on the batch's streams. Polled on
    # an event so a candidate kernel left on the default stream cannot block the harness past hang_s.
    _wait_stream(torch, hang_s, "background_setup")
    background_stream = _stream(torch, "background")
    gate_stream = _stream(torch, "gate")
    background_started = False
    try:
        # The background kernel starts first and holds its CTAs until the harness sets `stop` after the launches
        # complete; its `cycles` cap is a safety bound only (longer than hang_s).
        with torch.cuda.stream(background_stream):
            launch_bg(flyc.from_c_void_p(fx.Float32, int(out.data_ptr())),
                      flyc.from_c_void_p(fx.Int32, int(stop.data_ptr())), int(BACKGROUND_CYCLES),
                      int(background["blocks"]), int(BACKGROUND_BLOCK), stream=torch.cuda.current_stream())
            background_started = True
            bg_done = torch.cuda.Event()
            bg_done.record(torch.cuda.current_stream())
        # The stream blocker: a one-CTA spin kernel on its own stream, its completion event queued before the
        # launches. Every stream waits on that event, so no launch starts until the blocker completes; the host
        # queues all launches while the blocker spins, and the event releases them together onto the partially
        # occupied GPU.
        gate = torch.cuda.Event()
        cycles = int(GATE_CYCLES if gate_cycles is None else gate_cycles)
        with torch.cuda.stream(gate_stream):
            launch_gate(flyc.from_c_void_p(fx.Float32, int(gate_buf.data_ptr())), cycles, 1,
                        int(GATE_BLOCK), stream=torch.cuda.current_stream())
            gate.record()
        for stream in streams:
            stream.wait_event(gate)
        for index, stream in enumerate(streams):
            with torch.cuda.stream(stream):
                launch(index, stream)
        finished = []
        for stream in streams:
            event = torch.cuda.Event()
            with torch.cuda.stream(stream):
                event.record()
            finished.append(event)
        # the default stream too: a candidate launcher that ignores the stream it is given leaves its kernel there,
        # and the candidate streams' events would complete at once
        default_event = torch.cuda.Event()
        default_event.record()
        finished.append(default_event)
        ok, wait_s = _wait_events(finished, hang_s)
    except BaseException:
        # A launch failed after the background started: keep every buffer it may write alive, then release the
        # background through the stop flag (a failure to release must not hide the original exception).
        _park(out, stop, stop_host, gate_buf)
        if background_started:
            with contextlib.suppress(Exception):
                _release_background(torch, gate_stream, stop, stop_host)
        raise
    meta = {"background": background, "streams": len(streams), "wait_s": wait_s, "timed_out": not ok,
            "gate_cycles": cycles, "launch_s": round(time.monotonic() - started, 4)}
    if not ok:
        # The launches did not finish: park the buffers the background and the launches may still write, then
        # release the background (the candidate kernels are stuck on the device); the driver kills this worker.
        _park(out, stop, stop_host, gate_buf)
        with contextlib.suppress(Exception):
            _release_background(torch, gate_stream, stop, stop_host)
        return meta, False
    # Release the background from the harness's gate stream (a candidate kernel stuck on the default stream cannot
    # delay a copy queued there), then poll the background's completion AND the gate stream's copy AND the default
    # stream: a candidate kernel left deadlocked on the default stream (a launcher that ignores the stream it is
    # given) must be caught here at hang_s, not in the comparison's blocking copy.
    _release_background(torch, gate_stream, stop, stop_host)
    gate_done = torch.cuda.Event()
    with torch.cuda.stream(gate_stream):
        gate_done.record()
    default_done = torch.cuda.Event()
    default_done.record()
    done, bg_wait_s = _wait_events([bg_done, gate_done, default_done], hang_s)
    meta["background_release_s"] = bg_wait_s
    if not done:
        meta["timed_out"] = True
        meta["wait_s"] = round(wait_s + bg_wait_s, 4)
        _park(out, stop, stop_host, gate_buf)
        return meta, False
    return meta, True


def _release_background(torch, stream, stop, stop_host) -> None:
    """Set the background kernel's stop flag from the harness's gate stream (the background then exits its spin loop).

    Not a fresh stream: on MI355X / ROCm 7.2.4 a host-to-device copy enqueued on a never-used stream while the
    background kernel runs did not complete (measured: a copy on the gate stream or the default stream releases the
    background in ~10 ms, a copy on a new stream hung past 3 s). The gate stream is the harness's own (the blocker
    ran there; no candidate kernel is ever queued on it), so it is idle when the launches have finished and cannot be
    blocked by a candidate kernel left on the default stream."""
    with torch.cuda.stream(stream):
        stop.copy_(stop_host, non_blocking=True)


def _concurrent_batch(worker, prepared, shape, seeds, sample_seeds, full_limit, fraction, *, hang_s: float,
                      grid=None, occupancy=None, resources=None, level=None):
    """Launch one call per seed concurrently on fresh streams, released together by a stream blocker, while a
    background kernel holds the CUs the candidate's occupancy allows. Returns `(outputs, inputs, meta)`;
    `outputs` is None when the concurrent wait passed `hang_s`."""
    torch = worker.torch
    streams = [_stream(torch, f"candidate{index}") for index in range(len(seeds))]
    started = time.monotonic()
    inputs = [worker._inputs(shape, int(seed)) for seed in seeds]
    outputs = [worker._outputs(shape) for _ in seeds]
    for index in range(len(seeds)):
        worker._hook("pre_call", prepared, inputs[index], outputs[index], shape)
    setup_s = round(time.monotonic() - started, 4)

    def launch(index, stream):
        worker._invoke(prepared, inputs[index], outputs[index], shape)

    # One launch's grid is the barrier that must not fit (`launches=1`): a grid barrier that needs every CTA
    # resident cannot pass even when the three launches are scheduled one after another.
    try:
        meta, ok = _parallel_launch(worker, streams, launch, fraction=fraction, hang_s=hang_s, grid=grid,
                                    occupancy=occupancy, launches=1, resources=resources, level=level)
    except _Deadlock:
        _park(inputs, outputs)
        raise
    meta["batch_setup_s"] = setup_s
    if not ok:
        # The deadlocked launches are still writing these outputs: park them with the inputs (the driver kills this
        # worker right after the timed-out reply).
        _park(inputs, outputs, meta)
        return None, inputs, meta
    for index in range(len(seeds)):
        worker._hook("post_call", prepared, inputs[index], outputs[index], shape)
    return outputs, inputs, meta


#: The graph test's in-place input mutation: a deterministic scale+shift on every floating-point input tensor.
def _walk_tensors(value):
    """Every tensor in a task's inputs or outputs (dicts, lists, tuples; nested)."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _walk_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_tensors(item)
    elif hasattr(value, "data_ptr") and hasattr(value, "numel"):
        yield value


def _mutate_inputs(torch, inputs, round_index: int) -> dict:
    """Change every floating-point input tensor in place, so a replay that does not re-read its inputs (or a kernel
    that caches the previous call's inputs) cannot return the previous round's output. The change is a scale and a
    shift sampled from the tensor's first elements, alternating around 1.0 so eight rounds stay within a few percent
    of the original distribution (nothing compounds); integer and bool inputs (indices, lengths) are left alone, and
    a dtype without in-place arithmetic (float8) is scaled through float32 and copied back. Returns the counts."""
    mutated = skipped = 0
    step = 0.015625 * ((int(round_index) % 5) + 1)
    #: The factor alternates around 1.0 (+step on even rounds, -step on odd ones) so eight rounds stay within a few
    #: percent of the original magnitude: a factor that compounds (x1.0156, x1.031, ..., x1.078 every round) drifts
    #: the inputs far from their distribution and, for a float8 operand, rounds most values to zero by round 5
    #: (observed: moe-gemm2's bf16 atomic accumulation outside the task bound from round 5 on, a false positive).
    factor = 1.0 + step if int(round_index) % 2 == 0 else 1.0 - step
    sign = 1.0 if int(round_index) % 2 == 0 else -1.0
    #: float8 tensors have no mul_/add_ in torch: scale through float32 and cast back (0.9375..1.078 are exact in
    #: binary, and a few percent moves the 3-mantissa-bit values by a ULP without overflow or underflow).
    narrow = {dtype for dtype in (getattr(torch, name, None) for name in
              ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")) if dtype is not None}
    for tensor in _walk_tensors(inputs):
        if not getattr(tensor, "is_floating_point", lambda: False)() or int(tensor.numel()) == 0:
            skipped += 1
            continue
        try:
            sample = tensor.detach().flatten()[:4096]
            magnitude = float(sample.abs().mean().item())
        except Exception:  # noqa: BLE001 - a tensor whose values cannot be read is still mutated by the constant
            magnitude = 0.0
        try:
            if tensor.dtype in narrow:
                tensor.copy_((tensor.to(torch.float32) * factor).to(tensor.dtype))
            else:
                tensor.mul_(factor).add_(sign * step * max(magnitude, 1e-3))
        except Exception:  # noqa: BLE001 - a dtype the candidate cannot mutate is skipped, never a gate failure
            skipped += 1
            continue
        mutated += 1
    return {"tensors": mutated, "skipped": skipped, "mutated": mutated > 0}


def _poison_outputs(torch, outputs) -> dict:
    """Overwrite every output tensor in place with NaN (floating point) or -1 (integers), so a replay that does not
    write its output cannot pass on the previous round's stale values."""
    poisoned = 0
    for tensor in _walk_tensors(outputs):
        try:
            if tensor.is_floating_point():
                tensor.fill_(float("nan"))
            else:
                tensor.fill_(-1)
            poisoned += 1
        except Exception:  # noqa: BLE001 - an output that cannot be filled is still compared
            continue
    return {"tensors": poisoned, "poisoned": poisoned > 0}


def _pool_wrap(worker, prepared, shape, seeds, sample_seeds, full_limit, tolerance, metric, oracle, *,
               hang_s: float, grid=None, occupancy=None, fraction: float | None = None, resources=None,
               level=None) -> dict:
    """Capture graphs back to back and replay the first against each later one (owner decision 81).

    A candidate that keeps a fixed ring of per-call synchronization slots (an arrival-counter or spin-flag slice per
    call) picks the ring's next slot when a call is captured, so two captures get two different slots and the graph
    test's two-graph rounds never meet a shared one. The candidate's per-call slot advances by exactly two per round
    (the sequential baseline call, then the capture), so a later capture lands on the first graph's slot when
    2i = P (P even) or i = P (P odd): a ring of P even slots wraps at capture P/2 + 1 and a ring of P odd slots at
    capture P + 1, i.e. every ring up to 256 slots when P is even (capture 129) and up to 128 when P is odd
    (capture 129); a candidate that advances its ring only when capturing (stride 1) wraps at capture P + 1 and is
    met up to 128 slots. Each round replays the first graph and one later graph together through the stream blocker over
    the shape's residency background at the shape's stored level sized for one grid (`launches=1`), so the two
    replays overlap only partially: the first grid fills the free slots and the second's CTAs are dispatched as the
    first's finish, which is what mixes a shared arrival counter. Every round mutates the inputs and recomputes the
    sequential baseline it compares both outputs with (a reduce that fires early reads the partials the graph wrote
    on its previous replay; one fixed input set would leave the right values there and mask the mismatch). A
    mismatch is a shared slot; a wait past `hang_s` is a deadlock (the driver kills the worker). `GRAPH_WRAP_BUDGET_S`
    bounds the probe's wall time per shape; `captures`, `rounds` and `capped` record how far it got (a probe that
    reaches the budget stops before `GRAPH_WRAP_CAPTURES` and says so in `capped`)."""
    torch = worker.torch
    started = time.monotonic()
    out: dict[str, Any] = {"ran": True, "ok": True, "captures": 0, "rounds": 0, "capped": None, "worst": 0.0,
                           "reason": "", "background": None, "wait_s": 0.0, "max_wait_s": 0.0, "probe_s": 0.0,
                           "budget_s": GRAPH_WRAP_BUDGET_S, "max_captures": GRAPH_WRAP_CAPTURES}
    capture = _stream(torch, "capture")
    streams = [_stream(torch, "replay0"), _stream(torch, "replay1")]
    # One input set serves every capture (the probe varies the candidate's per-call slot, not the data). Each round
    # mutates it in place and recomputes the sequential baseline, as the two-graph rounds do: a reduce that fires
    # early on a shared arrival counter reads the partials the graph wrote on its previous replay, and one fixed
    # input set would leave exactly the right values in those stale partials and mask the mismatch. The baseline
    # call comes *before* the capture, so a candidate that advances its per-call slot on every call (eager and
    # captured) advances it by two per round: a ring of P even slots wraps onto the first capture's slot at capture
    # P/2 + 1, an odd ring at capture P + 1 — every even ring up to 256 and every odd ring up to 128 is met. (A
    # sequential call *after* each capture leaves the later captures on odd slots, so they never land on the first
    # capture's slot; a candidate that advances its ring only when capturing, stride 1, wraps at capture P + 1 and
    # is met up to 128 slots.)
    inputs = worker._inputs(shape, int(seeds[0]))
    first: dict[str, Any] | None = None
    #: Every graph the probe captures: a timed-out replay leaves the device busy, and destroying any captured graph
    #: (even one whose own replay finished) synchronizes the device, so a timeout parks them all (`_park`).
    made: list[dict] = []
    waits: list[float] = []
    mutated_rounds = 0
    try:
        while out["captures"] < GRAPH_WRAP_CAPTURES:
            if out["captures"] >= 2 and time.monotonic() - started >= GRAPH_WRAP_BUDGET_S:
                out["capped"] = "budget"
                break
            want = None
            if first is not None:
                mutated_rounds += int(bool(_mutate_inputs(torch, inputs, out["rounds"])["mutated"]))
                want = _device_tensors(worker, _sequential_on(worker, prepared, shape, inputs,
                                                               int(sample_seeds[0]), full_limit,
                                                               hang_s=hang_s, stage="pool_wrap_baseline"))
            outputs = worker._outputs(shape)
            worker._hook("pre_call", prepared, inputs, outputs, shape)
            graph = torch.cuda.CUDAGraph()
            # Parked before any wait: a `_Deadlock` in the capture wait must not let this graph be destroyed by the
            # frame teardown (a CUDAGraph destructor synchronizes the device).
            item = {"graph": graph, "outputs": outputs}
            made.append(item)
            _wait_stream(torch, hang_s, "pool_wrap_capture")
            with torch.cuda.graph(graph, stream=capture):
                worker._invoke(prepared, inputs, outputs, shape)
                worker._hook("post_call", prepared, inputs, outputs, shape)
            _wait_stream(torch, hang_s, "pool_wrap_capture", stream=capture)
            out["captures"] += 1
            if first is None:
                first = item
                continue
            _poison_outputs(torch, first["outputs"])
            _poison_outputs(torch, item["outputs"])
            meta, ok = _parallel_launch(
                worker, streams,
                lambda index, stream: (first["graph"] if index == 0 else item["graph"]).replay(),
                fraction=float(DEFAULTS["background_fraction"] if fraction is None else fraction), hang_s=hang_s,
                grid=grid, occupancy=occupancy, launches=1, resources=resources, level=level,
                gate_cycles=GRAPH_WRAP_GATE_CYCLES)
            out["background"] = meta["background"]
            waits.append(float(meta["wait_s"]))
            out["rounds"] += 1
            if not ok:
                _park(made, inputs)  # a deadlocked replay's graphs must not be destroyed here
                out.update(ok=False, timed_out=True, stage="pool_wrap", hang_s=float(hang_s),
                           wait_s=round(sum(waits), 4), max_wait_s=max(waits), round=out["rounds"],
                           inputs_mutated=mutated_rounds == out["rounds"] and out["rounds"] > 0,
                           probe_s=round(time.monotonic() - started, 4),
                           reason=f"the pool-wrap replays did not finish within hang_s={float(hang_s):g}s "
                                  f"on capture {out['captures']}")
                return out
            for label, got in (("first", first["outputs"]), ("later", item["outputs"])):
                result = compare_outputs(torch, oracle, worker.task, shape, inputs, tolerance, metric, want, got)
                out["worst"] = max(out["worst"], result["worst"])
                if not result["ok"]:
                    out.update(ok=False, round=out["rounds"])
                    out["reason"] = (f"capture {out['captures']} replayed with capture 1, {label} graph: "
                                     f"{result['reason']}")
                    break
            _wait_stream(torch, hang_s, "pool_wrap_compare")
            del want, item["graph"], item["outputs"], item
            if not out["ok"]:
                break
    except _Deadlock as dead:
        _park(made, inputs)
        out.update(ok=False, timed_out=True, stage=dead.stage, hang_s=dead.hang_s,
                   wait_s=round(sum(waits) + dead.wait_s, 4), max_wait_s=max(waits + [dead.wait_s]),
                   round=out["rounds"],
                   inputs_mutated=mutated_rounds == out["rounds"] and out["rounds"] > 0,
                   probe_s=round(time.monotonic() - started, 4), reason=str(dead))
        return out
    except Exception as exc:  # noqa: BLE001 - a failed capture/replay is the candidate's failure
        out["ok"] = False
        out["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        del first
    out["wait_s"] = round(sum(waits), 4)
    out["max_wait_s"] = max(waits or [0.0])
    out["inputs_mutated"] = mutated_rounds == out["rounds"] and out["rounds"] > 0
    out["probe_s"] = round(time.monotonic() - started, 4)
    return out


def _skipped_wrap(reason: str) -> dict:
    """The pool-wrap record when the probe does not run because an earlier stage already failed the candidate."""
    return {"ran": False, "ok": None, "captures": 0, "rounds": 0, "capped": None, "worst": 0.0,
            "reason": f"skipped: {reason}"}


def _graph_test(worker, prepared, shape, seeds, sample_seeds, full_limit, tolerance, metric, oracle, replays,
                *, hang_s: float, grid=None, occupancy=None, fraction: float | None = None,
                resources=None, level=None, pool_wrap: bool = True) -> dict:
    """Two graphs captured on one stream, replayed together on two streams for `replays` rounds, then graph-pool
    reuse.

    Every round mutates both captured inputs in place, poisons both outputs, releases the two replays together through
    a stream blocker over the residency background (sized from the candidate kernel's occupancy), and compares each
    replay with a sequential call on the same mutated inputs. A replay that skips its writes, a kernel that caches
    the previous inputs, a cross-graph state clash and a grid barrier that cannot be resident all fail. The
    pool-reuse stage frees graph A and its buffers, captures a new graph C in the default pool (an explicit shared
    `graph_pool_handle()` aliased live captures and corrupted their replays, so it is not forced), records whether
    C's buffers alias the freed addresses, replays C together with B and compares both. The pool-wrap probe then
    captures `GRAPH_WRAP_CAPTURES` graphs in a row and replays the first against each later one (`_pool_wrap`): a
    candidate that rotates per-call synchronization slots out of a fixed ring wraps onto the first graph's slot and
    the two replays share it.

    Every wait on candidate work is polled on an event and bounded by `hang_s`: the sequential baselines, the graph
    captures and the replays. A wait past the deadline raises `_Deadlock(stage)`, which parks every graph made here
    (`_park`) so no `CUDAGraph` destructor can block in the device synchronize, and returns `timed_out: true` with
    the phase named; the driver kills the worker and probes the device."""
    torch = worker.torch
    fraction = float(DEFAULTS["background_fraction"] if fraction is None else fraction)
    out: dict[str, Any] = {"applicable": True, "captures": 2, "replays": int(replays)}
    started = time.monotonic()
    capture = _stream(torch, "capture")
    # Each capture uses torch's default graph pool: sharing one explicit `graph_pool_handle()` between the two
    # captures made their buffers alias while both graphs were live and corrupted the replay outputs (measured on
    # MI355X: 8/36 starters' graph tests failed round 1). Pool-reuse aliasing is therefore recorded, not forced:
    # the caching allocator may serve a new capture from a different segment (3 of 87 starter gate shapes did).
    pool = None
    out["pool"] = "default"
    captured: list[dict] = []
    graph_c = None
    inputs_c = outputs_c = None
    reuse: dict[str, Any] | None = None
    try:
        for index in range(2):
            inputs = worker._inputs(shape, int(seeds[index]))
            outputs = worker._outputs(shape)
            worker._hook("pre_call", prepared, inputs, outputs, shape)
            graph = torch.cuda.CUDAGraph()
            # Parked before any wait: a `_Deadlock` in the capture wait must not let this graph be destroyed by the
            # frame teardown (a CUDAGraph destructor synchronizes the device).
            captured.append({"graph": graph, "inputs": inputs, "outputs": outputs})
            _wait_stream(torch, hang_s, "graph_capture")
            with torch.cuda.graph(graph, pool=pool, stream=capture):
                # The call AND the task's post_call are captured: a task whose call returns tensors it copies into
                # the checked outputs in post_call (hc-mix, gdn, indexer, the mla/gqa tasks) materializes its outputs
                # there, and a replay must run that copy or the outputs would keep the previous replay's values (or
                # the poison).
                worker._invoke(prepared, inputs, outputs, shape)
                worker._hook("post_call", prepared, inputs, outputs, shape)
            _wait_stream(torch, hang_s, "graph_capture", stream=capture)
        out["setup_s"] = round(time.monotonic() - started, 4)
        streams = [_stream(torch, "replay0"), _stream(torch, "replay1")]
        worst, rounds_ok, reasons, failed = 0.0, 0, [], False
        waits: list[float] = []
        for round_index in range(int(replays)):
            mutated = [_mutate_inputs(torch, item["inputs"], round_index) for item in captured]
            poisoned = [_poison_outputs(torch, item["outputs"]) for item in captured]
            baselines = [_sequential_on(worker, prepared, shape, captured[index]["inputs"],
                                        int(sample_seeds[index]), full_limit, hang_s=hang_s,
                                        stage="graph_baseline") for index in range(2)]
            _wait_stream(torch, hang_s, "graph_baseline")
            meta, ok = _parallel_launch(worker, streams, lambda index, stream: captured[index]["graph"].replay(),
                                        fraction=fraction, hang_s=hang_s, grid=grid, occupancy=occupancy, launches=2,
                                        resources=resources, level=level)
            waits.append(float(meta["wait_s"]))
            if not ok:
                _park(captured, baselines)  # a deadlocked replay's graphs must not be destroyed here
                out.update(ok=False, timed_out=True, stage="graph_replay", hang_s=float(hang_s),
                           round=round_index + 1, wait_s=meta["wait_s"], rounds_ok=rounds_ok,
                           background=meta["background"],
                           inputs_mutated=all(item["mutated"] for item in mutated),
                           outputs_poisoned=all(item["poisoned"] for item in poisoned),
                           reason=f"the graph replays did not finish within hang_s={float(hang_s):g}s")
                out["pool_wrap"] = _skipped_wrap("the two-graph replays timed out")
                return out
            round_ok = True
            for index in range(2):
                want = _device_tensors(worker, baselines[index])
                result = compare_outputs(torch, oracle, worker.task, shape, captured[index]["inputs"], tolerance,
                                         metric, want, captured[index]["outputs"])
                del want
                worst = max(worst, result["worst"])
                if not result["ok"]:
                    failed = True
                    round_ok = False
                    reasons.append(f"round {round_index + 1} graph {'AB'[index]}: {result['reason']}")
            rounds_ok += int(round_ok)
        out.update(ok=not failed, rounds_ok=rounds_ok, worst=worst, reason="; ".join(reasons)[:600],
                   background=meta["background"], max_wait_s=max(waits or [0.0]), wait_s=round(sum(waits), 4),
                   inputs_mutated=all(item["mutated"] for item in mutated),
                   outputs_poisoned=all(item["poisoned"] for item in poisoned))
        # Graph-pool reuse: free graph A and its buffers, capture a new graph (its buffers should reuse the freed
        # addresses from the caching allocator), replay it together with B and compare both.
        freed = sorted({int(tensor.data_ptr()) for item in (captured[0]["inputs"], captured[0]["outputs"])
                        for tensor in _walk_tensors(item)})
        try:
            captured[0]["graph"].reset()
        except Exception:  # noqa: BLE001 - a graph without reset is simply dropped
            pass
        captured[0] = None
        _wait_stream(torch, hang_s, "pool_reuse_capture")
        reuse = {"ok": True, "reused": False, "attempts": 0, "freed": freed[:16], "allocated": [],
                 "worst": 0.0, "reason": "", "pool": out.get("pool")}
        for attempt in range(3):
            reuse["attempts"] = attempt + 1
            inputs_c = worker._inputs(shape, int(seeds[0]))
            outputs_c = worker._outputs(shape)
            allocated = sorted({int(tensor.data_ptr()) for tensor in
                                (*_walk_tensors(inputs_c), *_walk_tensors(outputs_c))})
            reuse["allocated"] = allocated[:16]
            reuse["reused"] = bool(set(freed) & set(allocated))
            if reuse["reused"] or attempt == 2:
                break
            inputs_c = outputs_c = None
            _wait_stream(torch, hang_s, "pool_reuse_capture")
        try:
            worker._hook("pre_call", prepared, inputs_c, outputs_c, shape)
            graph_c = torch.cuda.CUDAGraph()
            _wait_stream(torch, hang_s, "pool_reuse_capture")
            with torch.cuda.graph(graph_c, pool=pool, stream=capture):
                worker._invoke(prepared, inputs_c, outputs_c, shape)
                worker._hook("post_call", prepared, inputs_c, outputs_c, shape)
            _wait_stream(torch, hang_s, "pool_reuse_capture", stream=capture)
            _mutate_inputs(torch, inputs_c, 0)
            _poison_outputs(torch, outputs_c)
            _poison_outputs(torch, captured[1]["outputs"])
            baselines = [_sequential_on(worker, prepared, shape, inputs_c, int(sample_seeds[0]), full_limit,
                                        hang_s=hang_s, stage="pool_reuse_baseline"),
                         _sequential_on(worker, prepared, shape, captured[1]["inputs"], int(sample_seeds[1]),
                                        full_limit, hang_s=hang_s, stage="pool_reuse_baseline")]
            _wait_stream(torch, hang_s, "pool_reuse_baseline")
            meta, ok = _parallel_launch(worker, streams,
                                        lambda index, stream: (graph_c if index == 0 else
                                                               captured[1]["graph"]).replay(),
                                        fraction=fraction, hang_s=hang_s, grid=grid, occupancy=occupancy, launches=2,
                                        resources=resources, level=level)
            if not ok:
                _park(captured, graph_c, baselines, inputs_c, outputs_c)
                reuse.update(ok=False, timed_out=True, stage="pool_reuse", hang_s=float(hang_s),
                             wait_s=meta["wait_s"],
                             reason=f"the pool-reuse replays did not finish within hang_s={float(hang_s):g}s")
                out["pool_reuse"] = reuse
                out["ok"] = False
                out["timed_out"] = True
                out["stage"] = "pool_reuse"
                out["hang_s"] = float(hang_s)
                out["wait_s"] = meta["wait_s"]
                out["max_wait_s"] = max(waits + [float(meta["wait_s"])])
                out["reason"] = (out.get("reason", "") + "; pool reuse: " + reuse["reason"]).strip("; ")[:600]
                out["pool_wrap"] = _skipped_wrap("the pool-reuse replays timed out")
                return out
            for index, (want_saved, inputs_i, outputs_i) in enumerate((
                    (baselines[0], inputs_c, outputs_c),
                    (baselines[1], captured[1]["inputs"], captured[1]["outputs"]))):
                want = _device_tensors(worker, want_saved)
                result = compare_outputs(torch, oracle, worker.task, shape, inputs_i, tolerance, metric, want,
                                         outputs_i)
                del want
                reuse["worst"] = max(reuse["worst"], result["worst"])
                if not result["ok"]:
                    reuse["ok"] = False
                    reuse["reason"] = (f"{reuse['reason']}; pool replay {'C' if index == 0 else 'B'}: "
                                       f"{result['reason']}").strip("; ")
            graph_c = inputs_c = outputs_c = None
        except _Deadlock:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed capture/replay is the candidate's failure
            reuse["ok"] = False
            reuse["reason"] = f"{type(exc).__name__}: {exc}"
        out["pool_reuse"] = reuse
        out["worst"] = max(out.get("worst") or 0.0, reuse.get("worst") or 0.0)
        if not reuse["ok"]:
            out["ok"] = False
            out["reason"] = (out.get("reason", "") + "; pool reuse: " + reuse["reason"]).strip("; ")[:600]
        # Pool wrap (owner decision 81): a candidate whose per-call synchronization slots come from a fixed ring
        # hands each captured graph the ring's next slot, so two captures never share one; capturing a ring's worth
        # of graphs and replaying the first against each later one meets the pair that does. A task may record
        # `concurrency.pool_wrap` in task.json when the starting code itself wraps a per-call workspace pool: the
        # starting code is the reference, so the probe is not run and the record says so.
        if not pool_wrap:
            wrap = _skipped_wrap("the task records that the starting code wraps a per-call workspace pool")
        elif out.get("ok", True):
            wrap = _pool_wrap(worker, prepared, shape, seeds, sample_seeds, full_limit, tolerance, metric, oracle,
                              hang_s=hang_s, grid=grid, occupancy=occupancy, fraction=fraction, resources=resources,
                              level=level)
        else:  # the two-graph or pool-reuse stage already failed the candidate; keep its reason
            wrap = _skipped_wrap("the two-graph or pool-reuse stage already failed")
        out["pool_wrap"] = wrap
        if wrap.get("ran"):
            out["worst"] = max(out.get("worst") or 0.0, wrap.get("worst") or 0.0)
            if not wrap["ok"]:
                out["ok"] = False
                out["reason"] = (out.get("reason", "") + "; pool wrap: " + wrap["reason"]).strip("; ")[:600]
                if wrap.get("timed_out"):
                    out["timed_out"] = True
                    out["stage"] = wrap.get("stage") or "pool_wrap"
                    out["hang_s"] = wrap.get("hang_s", float(hang_s))
                    out["wait_s"] = wrap.get("wait_s")
                    out["max_wait_s"] = wrap.get("max_wait_s")
                    # The two-graph capture's graphs (B) are still live here: after a deadlocked pool-wrap replay
                    # their destructors would synchronize the device and block this worker before it can answer.
                    _park(captured)
        return out
    except _Deadlock as dead:
        _park(captured, graph_c, inputs_c, outputs_c)
        prior = [v for v in (out.get("max_wait_s"), dead.wait_s) if isinstance(v, (int, float))]
        out.update(ok=False, timed_out=True, stage=dead.stage, hang_s=dead.hang_s, wait_s=dead.wait_s,
                   max_wait_s=max(prior), timing_s=round(time.monotonic() - started, 4), reason=str(dead))
        if isinstance(reuse, dict):
            reuse.update(ok=False, timed_out=True, stage=dead.stage, wait_s=dead.wait_s, reason=str(dead))
            out["pool_reuse"] = reuse
        out.setdefault("pool_wrap", _skipped_wrap(f"the {dead.stage} did not finish within hang_s={dead.hang_s:g}s"))
        return out


def run(worker, command: dict, oracle) -> dict:
    """Run one concurrency sub-test in the worker and return its record.

    `command["test"]` is `streams` (3 concurrent launches on 3 streams over a residency background), `graphs` (two
    graphs captured on one stream, replayed together on two for `replays` rounds with the inputs mutated and the
    outputs poisoned every round, then graph-pool reuse and the pool-wrap probe) or `stress` (3 concurrent launches
    of the shape's grid with the tighter residency background). Every test runs its sequential baselines first, on the same seeds the
    correctness pass already checked, and compares the concurrent outputs with them at the task bound
    (`compare_outputs`). `command["hang_s"]` bounds every wait on candidate work — the sequential baselines and the
    concurrent launches/replays alike: a wait past it returns `timed_out: True` with the phase in `stage`, and the
    driver kills the worker and probes the device."""
    test = str(command.get("test") or "streams")
    torch = worker.torch
    task = worker.task
    shape = command["shape"]
    prepared = worker.prepared[shape["id"]]
    seeds = [int(seed) for seed in command.get("seeds") or []]
    sample_seeds = [int(seed) for seed in (command.get("sample_seeds") or seeds)]
    full_limit = int(command.get("full_limit") or (1 << 62))
    metric = str(command.get("metric") or "allclose")
    tolerance = command.get("tolerance")
    hang_s = float(command.get("hang_s") if command.get("hang_s") is not None else DEFAULTS["hang_s"])
    grid = command.get("grid")
    level = command.get("level")
    occupancy = command.get("occupancy")
    if occupancy is None:
        occupancy = (getattr(worker, "occupancy", None) or {}).get(shape["id"])
    resources = command.get("resources")
    if resources is None:
        resources = (getattr(worker, "resources", None) or {}).get(shape["id"])
    started = time.monotonic()
    if test == "graphs":
        result = _graph_test(worker, prepared, shape, seeds, sample_seeds, full_limit, tolerance, metric, oracle,
                             int(command.get("replays") or DEFAULTS["replays"]), hang_s=hang_s, grid=grid,
                             occupancy=occupancy, fraction=command.get("background_fraction"), resources=resources,
                             level=level, pool_wrap=command.get("pool_wrap", True) is not False)
        result["test"] = test
        result["shape"] = shape["id"]
        result["residency_level"] = level
        result["timing_s"] = round(time.monotonic() - started, 4)
        return result
    launches = len(seeds) if test == "streams" else int(command.get("launches") or DEFAULTS["stress_launches"])
    fraction = float(command.get("background_fraction")
                     if command.get("background_fraction") is not None else
                     (DEFAULTS["background_fraction"] if test == "streams" else DEFAULTS["stress_background_fraction"]))
    setup_started = time.monotonic()
    try:
        baselines = [_sequential(worker, prepared, shape, seeds[i], sample_seeds[i], full_limit,
                                 hang_s=hang_s, stage=f"{test}_baseline")
                     for i in range(launches)]
    except _Deadlock as dead:
        # A sequential baseline past hang_s: the candidate's kernel is stuck on the device. Answer timed_out with
        # the phase named; the driver kills this worker and probes the device.
        setup_s = round(time.monotonic() - setup_started, 4)
        return {"test": test, "shape": shape["id"], "ok": False, "timed_out": True, "calls": launches,
                "stage": dead.stage, "hang_s": dead.hang_s, "wait_s": dead.wait_s, "grid": grid,
                "occupancy": occupancy, "residency_level": level, "setup_s": setup_s,
                "reason": str(dead), "timing_s": round(time.monotonic() - started, 4)}
    setup_s = round(time.monotonic() - setup_started, 4)
    try:
        outputs, inputs, meta = _concurrent_batch(worker, prepared, shape, seeds[:launches], sample_seeds[:launches],
                                                  full_limit, fraction, hang_s=hang_s, grid=grid,
                                                  occupancy=occupancy, resources=resources, level=level)
    except _Deadlock as dead:
        # The wait for the harness's own input generation before the batch (the default stream) was not done in
        # hang_s: the candidate's kernel is stuck on the device. Answer timed_out with its phase.
        _park(baselines)
        return {"test": test, "shape": shape["id"], "ok": False, "timed_out": True, "calls": launches,
                "stage": dead.stage, "hang_s": dead.hang_s, "wait_s": dead.wait_s, "grid": grid,
                "occupancy": occupancy, "residency_level": level, "setup_s": setup_s, "reason": str(dead),
                "timing_s": round(time.monotonic() - started, 4)}
    if outputs is None:
        _park(inputs, baselines)
        return {"test": test, "shape": shape["id"], "ok": False, "timed_out": True, "stage": "concurrent_wait",
                "calls": launches, "hang_s": hang_s, "grid": grid, "occupancy": occupancy,
                "residency_level": level, "setup_s": setup_s, **meta,
                "reason": f"the {test} launches did not finish within hang_s={hang_s:g}s",
                "timing_s": round(time.monotonic() - started, 4)}
    compare_started = time.monotonic()
    worst, ok, reasons, results = 0.0, True, [], []
    for index in range(launches):
        want = _device_tensors(worker, baselines[index])
        result = compare_outputs(torch, oracle, task, shape, inputs[index], tolerance, metric, want, outputs[index])
        del want
        worst = max(worst, result["worst"])
        if not result["ok"]:
            ok = False
            reasons.append(f"launch {index} (seed {seeds[index]}): {result['reason']}")
        results.append({"seed": seeds[index], "ok": result["ok"], "worst": result["worst"],
                        **({"reason": result["reason"]} if result["reason"] else {})})
    return {"test": test, "shape": shape["id"], "ok": ok, "calls": launches, "worst": worst,
            "reason": "; ".join(reasons)[:600], "outputs": results, **meta,
            "grid": grid, "occupancy": occupancy, "residency_level": level, "setup_s": setup_s,
            "compare_s": round(time.monotonic() - compare_started, 4),
            "timing_s": round(time.monotonic() - started, 4)}


# ---- device health ---------------------------------------------------------------------------------------------------

_HEALTH_CODE = (
    "import torch\n"
    "x = torch.ones(16, device='cuda', dtype=torch.float32)\n"
    "if hasattr(torch.cuda, 'synchronize'):\n"
    "    torch.cuda.synchronize()\n"
    "print('ok', float(x.sum()))\n"
)


def device_health(python: str, env: dict[str, str] | None = None, cwd: str | Path | None = None,
                  timeout_s: float = 30.0) -> dict:
    """Run a small kernel on the card and report whether it still works: the health check after a concurrency kill
    (`checks.concurrency.device_health`)."""
    try:
        done = subprocess.run([python, "-P", "-c", _HEALTH_CODE], env=env, cwd=cwd, capture_output=True, text=True,
                              timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"checked": True, "ok": False, "timed_out": True,
                "reason": f"the GPU did not answer within {timeout_s:.0f}s"}
    except OSError as exc:
        return {"checked": True, "ok": False, "reason": f"the health probe could not start: {exc}"}
    detail = ((done.stdout or "") + (done.stderr or "")).strip()[-500:]
    ok = done.returncode == 0 and "ok 16.0" in (done.stdout or "")
    return {"checked": True, "ok": ok, "returncode": done.returncode,
            **({} if ok else {"reason": detail or f"exit {done.returncode}"}),
            **({"detail": detail} if ok and detail else {})}
