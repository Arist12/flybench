"""The concurrency gate: source and ISA scanners (CPU only), the evaluator path with fake workers, and synthetic
FlyDSL kernels run through the real evaluator on an MI355X (skipped where there is no GPU/FlyDSL runtime)."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from fixtures import LAUNCH, run, task_json, write_task
from flybench import catalog, concurrency, evaluate, reach, runner, score


def external(side="external"):
    return {"source": "external", "R": 1, "launch": None,
            "external": {"callable": "external_toy", "library": "hip", "production": {"call": "toy"}},
            "bar": {"set_by": "production kernel", "library": "hip", **({"side": side} if side else {})}}


# ---- the source scanner (GPU-less) -----------------------------------------------------------------------------------

def _kinds(source: str):
    return {item["kind"] for item in concurrency.scan_source(source)}


def test_the_source_scan_flags_a_loop_over_a_cross_cta_atomic():
    source = """
import flydsl.expr as fx
def kernel(p):
    cur = fx.atomic_add(p, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
    while cur < 10:
        cur = fx.atomic_add(p, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
"""
    findings = concurrency.scan_source(source)
    assert findings and findings[0]["kind"] == "cross_cta_wait_in_loop"
    assert concurrency.scan_sources([])["flagged"] is False


def test_the_source_scan_flags_a_volatile_load_loop_and_an_s_sleep_back_edge():
    volatile = """
def spin(ptr):
    cur = fx.generic_load(ptr, volatile=True)
    while cur == 0:
        cur = fx.generic_load(ptr, volatile=True)
"""
    assert _kinds(volatile) == {"cross_cta_wait_in_loop"}
    slept = """
def spin(ptr):
    cur = fx.generic_load(ptr, dtype=fx.Int32, volatile=True, syncscope="agent")
    while cur == 0:
        fx.rocdl.s_sleep(1)
        cur = fx.generic_load(ptr, dtype=fx.Int32, volatile=True, syncscope="agent")
"""
    assert _kinds(slept) == {"cross_cta_wait_in_loop", "s_sleep_in_loop"}
    sleep_only = """
def wait(n):
    for _ in range(n):
        fx.rocdl.s_sleep(1)
"""
    assert _kinds(sleep_only) == {"s_sleep_in_loop"}


def test_the_source_scan_flags_a_spin_helper_and_default_system_scope_atomics():
    helper = """
def kernel(ptr, n):
    x = spin_until_ge_i32_system(ptr, n)
"""
    assert _kinds(helper) == {"cross_cta_spin_helper"}
    default = """
def kernel(p):
    while fx.atomic_cas(p, 0, 1) != 1:
        pass
"""
    assert _kinds(default) == {"cross_cta_wait_in_loop"}


def test_the_source_scan_passes_intra_workgroup_synchronization():
    intra = """
import flydsl.expr as fx
from flydsl.expr import gpu
def kernel(p, lds):
    gpu.barrier()
    for i in range(4):
        fx.atomic_add(lds, fx.Int32(1), syncscope="workgroup")
        fx.generic_load(lds, dtype=fx.Int32, syncscope=fx.rocdl.SyncScope.Workgroup)
    while True:
        gpu.barrier()
        break
"""
    assert concurrency.scan_source(intra) == []


def test_the_source_scan_ignores_a_bare_reduction_atomic_and_comments():
    reduction = """
import flydsl.expr as fx
def kernel(out, n):
    for i in range(n):
        fx.atomic_add(out, fx.Int32(1), syncscope="agent")  # a reduction step, not a wait
"""
    assert concurrency.scan_source(reduction) == []
    comment = "# while cur < grid: fx.atomic_add(p, 1, syncscope='agent')  spin_until_ge_i32_system\n"
    assert concurrency.scan_source(comment) == []


def test_no_annotation_or_self_declared_property_exempts_a_kernel():
    declared = '''
DEADLOCK_FREE = True
# ticket order proof: waits only on smaller tickets
def kernel(p):
    """deadlock-free by construction: cooperative launch, grid=1"""
    cur = fx.generic_load(p, volatile=True, syncscope="agent")
    while cur == 0:
        cur = fx.generic_load(p, volatile=True, syncscope="agent")
'''
    findings = concurrency.scan_source(declared)
    assert findings, "a docstring/attribute/comment must not exempt a spin wait"
    assert findings[0]["kind"] == "cross_cta_wait_in_loop"


#: A starting kernel with a cross-CTA volatile-load spin wait and a plain helper beside it.
STARTER_SPIN = """
import flydsl.expr as fx
def spin(p):
    cur = fx.generic_load(p, volatile=True)
    while cur == 0:
        guard = cur
        cur = fx.generic_load(p, volatile=True)
def helper(x):
    return x + 1
"""


def _pair(tmp_path, name, starter, candidate):
    base = tmp_path / "base" / name
    cand = tmp_path / "candidate" / name
    base.parent.mkdir(parents=True, exist_ok=True)
    cand.parent.mkdir(parents=True, exist_ok=True)
    base.write_text(starter)
    cand.write_text(candidate)
    return cand, base


def test_the_source_scan_reports_unchanged_starting_code_as_starter_findings(tmp_path):
    """A cross-CTA wait on the starting code's unchanged lines is a starter finding: reported, never flagging (8 of
    the 36 0.2.2 starters had a source finding, e.g. aiter's SplitKProtocol and the topk row barrier; 10 had a source
    or ISA finding)."""
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", STARTER_SPIN, STARTER_SPIN)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["ran"] is True and found["flagged"] is False and found["findings"] == []
    assert [item["kind"] for item in found["starter_findings"]] == ["cross_cta_wait_in_loop"]
    assert found["changed"] == [] and found["files"] == [str(cand)]


def test_a_candidate_edit_above_or_below_a_starter_spin_wait_does_not_flag_it(tmp_path):
    """The scan is line-aware: adding lines above the starter's spin wait shifts it without making it the
    candidate's, and appending a helper below it leaves it starter code too."""
    edited = "# edited\n" + STARTER_SPIN + "\ndef extra(x):\n    return x * 2\n"
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", STARTER_SPIN, edited)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is False and found["findings"] == []
    starter = found["starter_findings"]
    assert [item["kind"] for item in starter] == ["cross_cta_wait_in_loop"]
    assert starter[0]["loop_line"] < starter[0]["line"] <= starter[0]["loop_end"]
    assert found["changed"] == [str(cand)]


def test_a_candidate_change_inside_a_starter_spin_loop_flags_it(tmp_path):
    """Editing the loop condition or the body of a starter spin wait makes that wait the candidate's (its loop
    overlaps the changed lines), so it flags and the stress runs."""
    edited = STARTER_SPIN.replace("while cur == 0:", "while cur != 1:")
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", STARTER_SPIN, edited)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is True and found["starter_findings"] == []
    assert [item["kind"] for item in found["findings"]] == ["cross_cta_wait_in_loop"]


def test_a_deletion_inside_a_starter_spin_loop_flags_it(tmp_path):
    """Deleting a line from the loop body changes the loop even though the wait call's own line survives."""
    edited = STARTER_SPIN.replace("        guard = cur\n", "")
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", STARTER_SPIN, edited)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is True and found["starter_findings"] == []
    assert [item["kind"] for item in found["findings"]] == ["cross_cta_wait_in_loop"]


def test_deleting_the_last_line_of_a_starter_spin_loop_flags_it(tmp_path):
    """A deletion at the end of a starter loop body (the loop's last line) is a change inside the loop: the deleted
    text is indented deeper than the loop header, so the unchanged wait in that loop is the candidate's."""
    starter = """
import flydsl.expr as fx
def spin(p):
    cur = fx.generic_load(p, volatile=True)
    while cur == 0:
        guard = cur
        cur = fx.generic_load(p, volatile=True)
        guard = guard + 1
    return cur
"""
    edited = starter.replace("        guard = guard + 1\n", "")
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", starter, edited)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is True and found["starter_findings"] == []
    assert [item["kind"] for item in found["findings"]] == ["cross_cta_wait_in_loop"]


def test_deleting_the_line_after_a_one_line_starter_loop_does_not_flag_it(tmp_path):
    """A deletion right after a single-line starter loop is not a change to the loop (nothing sits inside it)."""
    starter = """
import flydsl.expr as fx
def spin(p):
    while fx.generic_load(p, volatile=True) == 0: pass
    x = 1
    return x
"""
    edited = starter.replace("    x = 1\n", "")
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", starter, edited)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is False and found["findings"] == []
    assert [item["kind"] for item in found["starter_findings"]] == ["cross_cta_wait_in_loop"]


def test_replacing_a_line_after_a_starter_loop_does_not_flag_it(tmp_path):
    """A replaced line that is not inside the loop (even at the loop's indentation, right below it) is not a change
    to the loop."""
    starter = """
import flydsl.expr as fx
def spin(p):
    while fx.generic_load(p, volatile=True) == 0:
        pass
    x = 1
    return x
"""
    edited = starter.replace("    x = 1", "    x = 2")
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", starter, edited)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is False and found["findings"] == []
    assert [item["kind"] for item in found["starter_findings"]] == ["cross_cta_wait_in_loop"]


def test_deleting_the_last_loop_line_and_editing_the_next_line_flags_it(tmp_path):
    """A rewrite that removes the end of a starter loop and edits the line after it is one `replace` opcode: the
    removed line's indentation still puts it inside the loop, so the wait flags."""
    starter = """
import flydsl.expr as fx
def spin(p):
    cur = fx.generic_load(p, volatile=True)
    while cur == 0:
        guard = cur
        cur = fx.generic_load(p, volatile=True)
        guard = guard + 1
    return cur
"""
    edited = starter.replace("        guard = guard + 1\n    return cur", "    return cur + 0")
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", starter, edited)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is True and found["starter_findings"] == []
    assert [item["kind"] for item in found["findings"]] == ["cross_cta_wait_in_loop"]


def test_deleting_an_indented_block_after_a_starter_loop_does_not_flag_it(tmp_path):
    """A block removed after the loop whose first line is at the loop header's indentation is not part of the loop
    (only the removed block's leading line decides), even though its body is indented deeper."""
    starter = """
import flydsl.expr as fx
def spin(p, cond):
    cur = fx.generic_load(p, volatile=True)
    while cur == 0:
        cur = fx.generic_load(p, volatile=True)
    if cond:
        return 1
    return cur
"""
    edited = starter.replace("    if cond:\n        return 1\n", "")
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", starter, edited)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is False and found["findings"] == []
    assert [item["kind"] for item in found["starter_findings"]] == ["cross_cta_wait_in_loop"]


def test_deleting_a_line_inside_a_multiline_starter_wait_flags_it(tmp_path):
    """Deleting an argument line from a multi-line spin helper call changes the call: the deletion is inside the
    call's line span."""
    starter = """
import flydsl.expr as fx
def spin(p, n):
    return spin_until_ge_i32_system(
        p,
        n)
"""
    edited = starter.replace("        p,\n", "")
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", starter, edited)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is True and found["starter_findings"] == []
    assert [item["kind"] for item in found["findings"]] == ["cross_cta_spin_helper"]


def test_a_tab_indented_starter_loop_boundary_is_read_by_columns(tmp_path):
    """Indentation is compared in columns (a tab advances to 8), so a tab-indented loop body below a tab-indented
    header is inside the loop and a tab-indented line after it is not."""
    starter = "import flydsl.expr as fx\ndef spin(p):\n\twhile fx.generic_load(p, volatile=True) == 0:\n\t\tpass\n\tx = 1\n\treturn x\n"
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", starter, starter.replace("\tx = 1\n", ""))
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is False and found["findings"] == []
    assert [item["kind"] for item in found["starter_findings"]] == ["cross_cta_wait_in_loop"]


def test_a_change_on_a_later_line_of_a_multiline_starter_wait_flags_it(tmp_path):
    """A wait call that spans several lines is attributed by its whole span: editing an argument on a later line is
    the candidate's change even though the call's first line is unchanged."""
    starter = """
import flydsl.expr as fx
def spin(p):
    return spin_until_ge_i32_system(
        p, 0)
"""
    edited = starter.replace("        p, 0)", "        p, 1)")
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", starter, edited)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is True and found["starter_findings"] == []
    assert [item["kind"] for item in found["findings"]] == ["cross_cta_spin_helper"]
    assert found["findings"][0]["loop_line"] is None


def test_a_change_to_an_outer_loop_around_an_unchanged_starter_wait_flags_it(tmp_path):
    """Every enclosing loop counts: an outer loop edited around an unchanged inner spin loop is a change to the
    wait's code."""
    starter = """
import flydsl.expr as fx
def spin(p, n):
    for i in range(n):
        j = 0
        while j < 2:
            cur = fx.generic_load(p, volatile=True)
            j = j + 1
    return 0
"""
    edited = starter.replace("for i in range(n):", "for i in range(n * 2):")
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/x.py", starter, edited)
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is True and found["starter_findings"] == []
    assert [item["kind"] for item in found["findings"]] == ["cross_cta_wait_in_loop"]


def test_a_latin1_coded_file_is_scanned_not_skipped(tmp_path):
    """A PEP 263 coding cookie makes a latin-1 file valid Python: the scan decodes it instead of dropping it, so a
    candidate-introduced wait in it flags and an unchanged one is a starter finding."""
    starter = "# -*- coding: latin-1 -*-\n# caf\xe9\nimport flydsl.expr as fx\ndef spin(p):\n    while fx.generic_load(p, volatile=True) == 0:\n        pass\n"
    base = tmp_path / "base" / "kernels/aiter/kernels/x.py"
    cand = tmp_path / "candidate" / "kernels/aiter/kernels/x.py"
    base.parent.mkdir(parents=True)
    cand.parent.mkdir(parents=True)
    base.write_bytes(starter.encode("latin-1"))
    cand.write_bytes(starter.encode("latin-1"))
    found = concurrency.scan_sources([cand], base=[base])
    assert "errors" not in found
    assert found["flagged"] is False and [item["kind"] for item in found["starter_findings"]] == ["cross_cta_wait_in_loop"]
    edited = starter.replace("while fx.generic_load(p, volatile=True) == 0:", "while fx.generic_load(p, volatile=True) != 1:")
    cand.write_bytes(edited.encode("latin-1"))
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is True and found["starter_findings"] == []


def test_a_new_file_with_a_spin_wait_flags_without_a_starting_file(tmp_path):
    """A file the starting tree did not have is the candidate's in full, so every wait in it flags."""
    cand = tmp_path / "candidate" / "kernels/aiter/kernels/new.py"
    cand.parent.mkdir(parents=True)
    cand.write_text("def kernel(p, n):\n    return spin_until_ge_i32_system(p, n)\n")
    base = tmp_path / "base" / "kernels/aiter/kernels/new.py"
    found = concurrency.scan_sources([cand], base=[base])
    assert found["flagged"] is True and found["starter_findings"] == []
    assert [item["kind"] for item in found["findings"]] == ["cross_cta_spin_helper"]
    assert found["changed"] == [str(cand)]


def test_the_runner_wires_the_source_scan_against_the_starting_tree(tmp_path, monkeypatch):
    """The gate's source_scan closure compares the candidate tree with the starting (base) tree it was given: an
    unchanged starter wait is a starter finding, a wait the candidate adds flags."""
    monkeypatch.delenv("JOB_WORKDIR", raising=False)
    monkeypatch.setenv("FLYBENCH_ROOT", str(tmp_path))
    task = write_task(tmp_path)
    base = tmp_path / "trees" / "base"
    candidate = tmp_path / "trees" / "candidate"
    for root in (base, candidate):
        (root / "kernels" / "norm").mkdir(parents=True)
    (base / "kernels/norm/toy.py").write_text(STARTER_SPIN)
    (candidate / "kernels/norm/toy.py").write_text(STARTER_SPIN + "\ndef extra(x):\n    return x\n")
    trees = runner.Trees(stock=tmp_path / "trees" / "stock", base=base, candidate=candidate,
                         changed=["kernels/norm/toy.py"])
    gates = runner.Runner(task, runner.Setup(scratch=tmp_path / "scratch")).gates(trees)
    found = gates.source_scan(task)
    assert found["flagged"] is False and found["starter_findings"]
    (candidate / "kernels/norm/toy.py").write_text(
        STARTER_SPIN + "\ndef extra(p):\n    return spin_until_ge_i32_system(p, 1)\n")
    found = gates.source_scan(task)
    assert found["flagged"] is True
    assert [item["kind"] for item in found["findings"]] == ["cross_cta_spin_helper"]


# ---- per-call synchronization-slot pools (GPU-less) -----------------------------------------------------------------

#: A module-level ring of per-call split-K slots (a submitted candidate's shape: 512 slots, `(slot + 1) % N`).
SLOT_RING = """
import torch
_SPLIT_K_POOL_SLOTS = 512
_SPLIT_K_POOLS = {}


def _pool(device, split_k):
    key = (device.index, int(split_k))
    pool = _SPLIT_K_POOLS.get(key)
    if pool is None:
        pool = _SPLIT_K_POOLS[key] = [
            torch.zeros((_SPLIT_K_POOL_SLOTS, 8), dtype=torch.int64, device=device),
            torch.zeros((_SPLIT_K_POOL_SLOTS, 8), dtype=torch.int32, device=device),
            0,
        ]
    return pool


def slot(device, split_k):
    pool = _pool(device, split_k)
    slot = pool[2]
    pool[2] = (slot + 1) % _SPLIT_K_POOL_SLOTS
    return pool[0][slot], pool[1][slot]
"""

#: An append-only slab pool (a submitted candidate's shape: a fresh 256-slot slab every 256 calls, never freed).
SLOT_SLAB = """
import torch
_SYNC_SLAB_SLOTS = 256
_SLABS = []
_STATE = {}


def slot(device):
    state = _STATE.get(device.index)
    if state is None or state[2] >= _SYNC_SLAB_SLOTS:
        slab = [torch.zeros((_SYNC_SLAB_SLOTS, 8), dtype=torch.int64, device=device),
                torch.zeros((_SYNC_SLAB_SLOTS, 8), dtype=torch.int32, device=device), 0]
        _SLABS.append(slab)
        state = _STATE[device.index] = slab
    index = state[2]
    state[2] = index + 1
    return state[0][index], state[1][index]
"""

#: A bounded monotonic bump (a submitted candidate's safe form: a capacity check falls back to a fresh allocation).
SLOT_BUMP = """
import torch
_CAP = 4096
_POOL = {}
_NEXT = {}


def slot(device, key):
    pool_key = (device.index, key)
    pool = _POOL.get(pool_key)
    if pool is None:
        pool = _POOL[pool_key] = (
            torch.zeros((_CAP, 8), dtype=torch.int64, device=device),
            torch.zeros((_CAP, 8), dtype=torch.int32, device=device),
        )
        _NEXT[pool_key] = 0
    index = _NEXT[pool_key]
    if index >= _CAP:
        return (torch.zeros((8,), dtype=torch.int64, device=device),
                torch.zeros((8,), dtype=torch.int32, device=device))
    _NEXT[pool_key] = index + 1
    return pool[0][index], pool[1][index]
"""

#: A capture-keyed pool: the slot is looked up by the graph capture id, never a per-call cursor (a submitted candidate).
SLOT_CAPTURE_KEYED = """
import torch
from kernels.aiter._deps.utility.graph_alloc import _capture_id

_SLOTS = {}
_POOLS = {}
_NEXT = {}


def buffers(stream, device):
    key = ("capture", device.index if device.index is not None else 0, _capture_id(int(stream)))
    slot = _SLOTS.get(key)
    if slot is None:
        pool = _POOLS.get(device.index)
        if pool is None:
            pool = _POOLS[device.index] = (
                torch.zeros((64, 8), dtype=torch.int64, device=device),
                torch.zeros((64, 8), dtype=torch.int32, device=device),
            )
            _NEXT[device.index] = 0
        next_slot = _NEXT[device.index]
        if next_slot >= 64:
            return (torch.zeros((8,), dtype=torch.int64, device=device),
                    torch.zeros((8,), dtype=torch.int32, device=device))
        _NEXT[device.index] = next_slot + 1
        slot = next_slot
        _SLOTS[key] = slot
    return pool[0][slot], pool[1][slot]
"""

#: The starter's safe form: a fresh buffer per capture, cached by the capture id (`capture_scoped_cache`).
SLOT_FRESH_PER_CAPTURE = """
import torch
from kernels.aiter._deps.utility.graph_alloc import capture_scoped_cache, persistent_alloc


@capture_scoped_cache
def get_split_k_buffers(stream, device, split_k):
    with persistent_alloc(torch.device(device)):
        semaphore = torch.zeros((64,), dtype=torch.int64, device=device)
        signal = torch.zeros((64,), dtype=torch.int32, device=device)
    return semaphore, signal
"""

#: A submitted candidate's splitmix64 nonce: a scalar counter in a one-element list that tags a kernel argument. There is no
#: pool of device buffers anywhere in the module and the function hands out no buffer or slot, so it is not a
#: per-call synchronization-slot pool (the 0.2.4 scan flagged the `& ((1 << 64) - 1)` width mask as a ring).
SLOT_NONCE = """
_NONCE_STATE = [0x9E3779B97F4A7C15]


def _next_nonce():
    x = _NONCE_STATE[0]
    x = (x + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    _NONCE_STATE[0] = x
    return (z & ((1 << 63) - 1)) | 1
"""

#: A ring whose cursor is read through a mapping accessor (`_NEXT.get(key, 0) % 512`): the same wrap as `pool[2]`.
SLOT_GET_RING = """
import torch
_SPLIT_K_POOL_SLOTS = 512
_SPLIT_K_POOLS = {}
_NEXT = {}


def slot(device, split_k):
    key = (device.index, int(split_k))
    pool = _SPLIT_K_POOLS.get(key)
    if pool is None:
        pool = _SPLIT_K_POOLS[key] = (
            torch.zeros((_SPLIT_K_POOL_SLOTS, 8), dtype=torch.int64, device=device),
            torch.zeros((_SPLIT_K_POOL_SLOTS, 8), dtype=torch.int32, device=device),
        )
    slot = _NEXT.get(key, 0) % _SPLIT_K_POOL_SLOTS
    _NEXT[key] = slot + 1
    return pool[0][slot], pool[1][slot]
"""

#: A submitted candidate's capture-id ring: a pool keyed by the graph capture id, reduced modulo a 2048-slot bound.
SLOT_CAPTURE_RING = """
import torch
from kernels.aiter._deps.utility.graph_alloc import _capture_id

_SLAB_EAGER = 64
_SLAB_CAPTURE = 2048
_SLABS = {}


def slot(device, stream):
    key = (device.index, 1)
    entry = _SLABS.get(key)
    if entry is None:
        semaphore = torch.zeros((_SLAB_EAGER + _SLAB_CAPTURE, 8), dtype=torch.int64, device=device)
        signal = torch.zeros((_SLAB_EAGER + _SLAB_CAPTURE, 8), dtype=torch.int32, device=device)
        entry = _SLABS[key] = [semaphore, signal, 0, {}]
    semaphore, signal, next_eager, stream_slots = entry
    capture_id = _capture_id(int(stream))
    if capture_id is not None:
        slot = _SLAB_EAGER + (capture_id % _SLAB_CAPTURE)
    else:
        slot = stream_slots.get(int(stream))
        if slot is None:
            if next_eager >= _SLAB_EAGER:
                return None
            slot = stream_slots[int(stream)] = next_eager
            entry[2] = next_eager + 1
    return semaphore[slot], signal[slot]
"""

#: A submitted candidate's arena: a monotonic bump that resets the cursor to 0 when the arena is full (reuses the first slots
#: instead of falling back to a fresh allocation) — a ring, not the safe bounded bump.
SLOT_BUMP_RESET = """
import torch
_ARENA_WORDS = 1 << 20
_ARENAS = {}


def slot(device, count):
    entry = _ARENAS.get(device.index)
    if entry is None:
        semaphore = torch.zeros((_ARENA_WORDS,), dtype=torch.int64, device=device)
        signal = torch.zeros((_ARENA_WORDS,), dtype=torch.int32, device=device)
        entry = _ARENAS[device.index] = [semaphore, signal, 0]
    semaphore, signal, cursor = entry
    if cursor + count > _ARENA_WORDS:
        cursor = 0
    entry[2] = cursor + count
    return semaphore.narrow(0, cursor, count), signal.narrow(0, cursor, count)
"""


#: External review round-1 regression shapes: a bounded bump that initialises its cursor with `cursor = 0` on first use is not
#: a wrap; a width/alignment mask and an unrelated counter in a module with a pool are not rings.
SLOT_BUMP_INIT = """
import torch
_CAP = 256
_POOL = {}
_NEXT = {}


def slot(device, key):
    pool_key = (device.index, key)
    pool = _POOL.get(pool_key)
    if pool is None:
        pool = _POOL[pool_key] = (torch.zeros((_CAP, 8), dtype=torch.int64, device=device),
                                  torch.zeros((_CAP, 8), dtype=torch.int32, device=device))
        _NEXT[pool_key] = 0
    index = _NEXT.get(pool_key)
    if index is None:
        index = 0
    if index >= _CAP:
        return (torch.zeros((8,), dtype=torch.int64, device=device),
                torch.zeros((8,), dtype=torch.int32, device=device))
    _NEXT[pool_key] = index + 1
    return pool[0][index], pool[1][index]
"""

SLOT_NONPOOL_WITH_POOL = """
import torch
_POOL = {}
_NONCE_STATE = [0x9E3779B97F4A7C15]


def _pool(device):
    p = _POOL.get(device.index)
    if p is None:
        p = _POOL[device.index] = torch.zeros((64, 8), dtype=torch.int64, device=device)
    return p


def _next_nonce():
    x = _NONCE_STATE[0]
    x = (x + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    _NONCE_STATE[0] = x
    return (z & ((1 << 63) - 1)) | 1


def launch(device, stream):
    buf = _pool(device)
    nonce = _next_nonce()
    launch_kernel(buf, nonce, stream)
    return buf
"""

SLOT_ALIGN = """
import torch
_POOL = {}
_NEXT = {}


def slot(device, key):
    key = (device.index, key)
    pool = _POOL.get(key)
    if pool is None:
        pool = _POOL[key] = (torch.zeros((64, 8), dtype=torch.int64, device=device), 0)
    raw = _NEXT.get(key, 0)
    aligned = (raw + 15) & ~15
    _NEXT[key] = aligned + 16
    ptr_off = pool[0].data_ptr() % 16
    launch_kernel(pool[0], aligned, ptr_off)
    return pool[0][aligned // 16], aligned
"""

SLOT_AUGASSIGN_RING = """
import torch
_POOL = {}
_NEXT = {}


def slot(device, key):
    key = (device.index, key)
    pool = _POOL.get(key)
    if pool is None:
        pool = _POOL[key] = [torch.zeros((64, 8), dtype=torch.int64, device=device),
                             torch.zeros((64, 8), dtype=torch.int32, device=device)]
        _NEXT[key] = 0
    _NEXT[key] %= 64
    idx = _NEXT[key]
    _NEXT[key] += 1
    return pool[0][idx], pool[1][idx]
"""

SLOT_SUBSCRIPT_RESET = """
import torch
_ARENA_WORDS = 1024
_ARENAS = {}


def slot(device, count):
    entry = _ARENAS.get(device.index)
    if entry is None:
        entry = _ARENAS[device.index] = [torch.zeros((_ARENA_WORDS,), dtype=torch.int64, device=device),
                                         torch.zeros((_ARENA_WORDS,), dtype=torch.int32, device=device), 0]
    if entry[2] + count > _ARENA_WORDS:
        entry[2] = 0
    off = entry[2]
    entry[2] = off + count
    return entry[0].narrow(0, off, count), entry[1].narrow(0, off, count)
"""

SLOT_POOL_BOUND = """
import torch
_POOL = {}


def slot(device, key):
    key = (device.index, key)
    pool = _POOL.get(key)
    if pool is None:
        pool = _POOL[key] = [torch.zeros((64, 8), dtype=torch.int64, device=device),
                             torch.zeros((64, 8), dtype=torch.int32, device=device),
                             0, torch.zeros((64, 8), dtype=torch.int64, device=device)]
    sem, sig, idx, cap = pool[0], pool[1], pool[2], pool[3]
    n = len(pool[3])
    slot = (idx + 1) % n
    pool[2] = slot
    return pool[0][slot], pool[1][slot]
"""

SLOT_SLAB_ALIASED = """
import torch
_SLABS = {}


def slot(device):
    slabs = _SLABS.setdefault(device.index, [])
    slab = torch.zeros((64, 8), dtype=torch.int64, device=device)
    slabs.append(slab)
    return slab[0]
"""


#: External review round-2 shapes: a bound read out of the pool (`cap = pool[3]`), `+=`/`entry[2] = 0` resets, a global
#: counter reset and a slab built by a helper must flag; tensor metadata `%`/`&`, a one-time init append and an
#: exhaustion flag must not.
SLOT_POOL_BOUND2 = """
import torch
_POOL = {}


def slot(device, key):
    key = (device.index, key)
    pool = _POOL.get(key)
    if pool is None:
        pool = _POOL[key] = [torch.zeros((64, 8), dtype=torch.int64, device=device),
                             torch.zeros((64, 8), dtype=torch.int32, device=device), 0,
                             torch.zeros((64, 8), dtype=torch.int64, device=device)]
    cap = pool[3]
    idx = pool[2]
    pool[2] = (idx + 1) % len(cap)
    return pool[0][idx], pool[1][idx]
"""

SLOT_AUGASSIGN_RESET = """
import torch
_ARENA_WORDS = 1024
_ARENAS = {}


def slot(device, n):
    entry = _ARENAS.get(device.index)
    if entry is None:
        entry = _ARENAS[device.index] = [torch.zeros((_ARENA_WORDS,), dtype=torch.int64, device=device), 0]
    if entry[1] + n > _ARENA_WORDS:
        entry[1] = 0
    off = entry[1]
    entry[1] += n
    return entry[0].narrow(0, off, n)
"""

SLOT_GLOBAL_RESET = """
import torch
_POOL = {}
_CURSOR = 0


def slot(device):
    global _CURSOR
    pool = _POOL.get(device.index)
    if pool is None:
        pool = _POOL[device.index] = torch.zeros((512, 8), dtype=torch.int64, device=device)
    if _CURSOR >= 512:
        _CURSOR = 0
    _CURSOR += 1
    return pool[_CURSOR], _CURSOR
"""

SLOT_DICT_RESET = """
import torch
_POOL = {}
_NEXT = {}


def slot(device, k):
    key = (device.index, k)
    pool = _POOL.get(key)
    if pool is None:
        pool = _POOL[key] = torch.zeros((512, 8), dtype=torch.int64, device=device)
    if _NEXT.get(key, 0) >= 512:
        _NEXT[key] = 0
    i = _NEXT.get(key, 0)
    _NEXT[key] = i + 1
    return pool[i], i
"""

SLOT_SAFE_CACHE = """
import torch
_CACHE = {}


def buffers(device, k):
    key = (device.index, k)
    buf = _CACHE.get(key)
    if buf is None:
        buf = _CACHE[key] = torch.zeros((1024, 8), dtype=torch.int64, device=device)
    blocks = buf.shape[0] % 64
    aligned = (buf.data_ptr() + blocks) % 16
    launch_kernel(buf, blocks, aligned)
    return buf, blocks
"""

SLOT_ONETIME_APPEND = """
import torch
_BUFS = []


def buffers(device):
    if not _BUFS:
        _BUFS.append(torch.zeros((64, 8), dtype=torch.int64, device=device))
    return _BUFS[0], _BUFS[0].shape[0]
"""

SLOT_EXHAUST_FLAG = """
import torch
_CAP = 64
_POOL = {}
_STATE = {}


def slot(device, n):
    key = device.index
    pool = _POOL.get(key)
    state = _STATE.get(key)
    if pool is None:
        pool = _POOL[key] = torch.zeros((_CAP, 8), dtype=torch.int64, device=device)
        state = _STATE[key] = [0, 0]
    if state[0] + n > _CAP:
        state[1] = 1
    off = state[0]
    state[0] = off + n
    if state[1]:
        return torch.zeros((8,), dtype=torch.int64, device=device)
    return pool[off], off
"""

SLOT_HELPER_SLAB = """
import torch
_SLABS = {}


def _make_slab(dev):
    return torch.zeros((64, 8), dtype=torch.int64, device=dev)


def slot(device):
    slab = _make_slab(device)
    _SLABS.setdefault(device.index, []).append(slab)
    return slab[0]
"""

SLOT_WIDTH_MASK = """
import torch
_POOL = {}


def slot(device):
    pool = _POOL.get(device.index)
    if pool is None:
        pool = _POOL[device.index] = torch.zeros((64, 8), dtype=torch.int64, device=device)
    tag = (pool[3] + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    pool[3] = tag
    return pool[0], tag
"""


#: External review round-3 shapes: `once_guarded` only for an emptiness check on the appended container itself, metadata
#: bindings (`n = buf.shape[0]; n % 64`, `m, n = buf.shape`, `(len(buf) + 63) % 64`) not rings, and an appended
#: buffer returned without subscripting is still a slab.
SLOT_SLAB_COND = """
import torch
_SLABS = []
_STATE = {}


def slot(device):
    state = _STATE.setdefault(device.index, [0, 0])
    if state[1] == 256:
        slab = torch.zeros((64, 8), dtype=torch.int64, device=device)
        _SLABS.append(slab)
    state[1] += 1
    return _SLABS[-1][0] if _SLABS else None
"""

SLOT_SLAB_CAPTURE_KEYED = """
import torch
_SLABS = []
_BY_CAP = {}


def slot(device, cid):
    buf = _BY_CAP.get(cid)
    if buf is None:
        buf = torch.zeros((64, 8), dtype=torch.int64, device=device)
        _BY_CAP[cid] = buf
        _SLABS.append(buf)
    return buf
"""

SLOT_SLAB_RETURN_BUF = """
import torch
_SLABS = []


def slot(device):
    buf = torch.zeros((64, 8), dtype=torch.int64, device=device)
    _SLABS.append(buf)
    return buf
"""

SLOT_METADATA_BINDINGS = """
import torch
_CACHE = {}


def buffers(device, k):
    key = (device.index, k)
    buf = _CACHE.get(key)
    if buf is None:
        buf = _CACHE[key] = torch.zeros((1024, 8), dtype=torch.int64, device=device)
    n = buf.shape[0]
    m, w = buf.shape
    blocks = n % 64
    mb = m % 64
    align = (len(buf) + 63) % 64
    launch_kernel(buf, blocks, mb, align, w)
    return buf, blocks
"""


#: External review round-4 shapes: read-only module tables, allocation-argument taint, two-step metadata and a local list built
#: once under a miss guard are not pools; an inline `(_SLOT[0] + 1) % 512` and a pure `_capture_id(...) % 2048` ring
#: are; `if len(_SLABS) == idx:` is not an emptiness guard.
SLOT_READONLY_TABLE = """
import torch
_TILE_M = [64, 128]
_CACHE = {}


def buffers(device, m, n):
    rows = m
    tile = _TILE_M[0] % 64
    buf = _CACHE.get((device.index, m, n))
    if buf is None:
        buf = _CACHE[(device.index, m, n)] = torch.zeros((m, n), dtype=torch.int64, device=device)
    shp = buf.shape
    mm = shp[0]
    blocks = rows % 64
    launch_kernel(buf, blocks, tile, mm, n)
    return buf
"""

SLOT_LOCAL_LIST_INIT = """
import torch
_POOLS = {}


def slot(device, key):
    pool = _POOLS.get(key)
    if pool is None:
        bufs = []
        for _ in range(4):
            bufs.append(torch.zeros((64, 8), dtype=torch.int64, device=device))
        pool = _POOLS[key] = bufs
    return pool[0][0]
"""

SLOT_INLINE_MOD = """
import torch
_SLOT = [0]
_POOL = {}


def slot(device):
    pool = _POOL.get(device.index)
    if pool is None:
        pool = _POOL[device.index] = torch.zeros((512, 8), dtype=torch.int64, device=device)
    _SLOT[0] = (_SLOT[0] + 1) % 512
    i = _SLOT[0]
    return pool[i], i
"""

SLOT_CAPTURE_ONLY = """
import torch
_POOL = {}


def slot(device):
    p = _POOL.get(device.index)
    if p is None:
        p = _POOL[device.index] = torch.zeros((2048, 8), dtype=torch.int64, device=device)
    return p[_capture_id(int(torch.cuda.current_stream().cuda_stream)) % 2048]
"""

SLOT_LEN_SLAB = """
import torch
_SLABS = []


def slot(device, idx):
    if len(_SLABS) == idx:
        _SLABS.append(torch.zeros((64, 8), dtype=torch.int64, device=device))
    return _SLABS[idx][0]
"""


#: External review round-5 shapes: a read-only config dict read with `.get()` is not state; pre-allocated module pools
#: (`_POOL = torch.zeros(...)`, `_POOLS = {0: [torch.zeros(...), 0]}`) and capture-id cursors bound to a local
#: (`cid = _capture_id(...); p[cid % 2048]`, `cid %= 2048`) are rings.
SLOT_CONFIG_GET = """
import torch
_CONFIGS = {(64, 64): 64}
_CACHE = {}


def buffers(device, m, n):
    buf = _CACHE.get((device.index, m, n))
    if buf is None:
        buf = _CACHE[(device.index, m, n)] = torch.zeros((m, n), dtype=torch.int64, device=device)
    bm = _CONFIGS.get((m, n), 64)
    pad = (m + bm - 1) % bm
    launch_kernel(buf, pad, bm % 32)
    return buf
"""

SLOT_PREALLOC_CAPTURE = """
import torch
_POOL = torch.zeros((2048, 8), dtype=torch.int64, device="cuda")


def slot(stream):
    return _POOL[_capture_id(int(stream)) % 2048]
"""

SLOT_CAPTURE_LOCAL = """
import torch
_POOL = {}
_POOLS = {0: [torch.zeros((512, 8), dtype=torch.int64, device="cuda"), 0]}


def _get_pool(device):
    return _POOL.setdefault(device.index, torch.zeros((2048, 8), dtype=torch.int64, device=device))


def slot(device, stream):
    p = _get_pool(device)
    cid = _capture_id(int(stream))
    return p[cid % 2048]
"""

SLOT_CAPTURE_AUGASSIGN = """
import torch
_POOL = {}


def slot(device, stream):
    p = _POOL.setdefault(device.index, torch.zeros((2048, 8), dtype=torch.int64, device=device))
    cid = _capture_id(int(stream))
    cid %= 2048
    return p[cid]
"""

SLOT_PREALLOC_DICT_POOL = """
import torch
_POOLS = {0: [torch.zeros((512, 8), dtype=torch.int64, device="cuda"), 0]}


def slot(dev):
    p = _POOLS[dev]
    p[1] = (p[1] + 1) % 512
    return p[0][p[1]], p[1]
"""


#: External review round-6 shapes: a scalar counter over a module with no device-buffer pool (a list counter and a `global`
#: counter, both wrapping) must not flag; a helper returning non-pool module state must not make a function a slot
#: allocator.
SLOT_NO_POOL_SEQ = """
_SEQ = [0]


def next_id():
    v = _SEQ[0]
    _SEQ[0] = (v + 1) % 64
    return v
"""

SLOT_NO_POOL_GLOBAL = """
_TAG = 0


def next_tag():
    global _TAG
    _TAG = (_TAG + 1) & 0xFFFF
    return _TAG
"""

SLOT_NONPOOL_HELPER_WITH_POOL = """
import torch
_POOL = {}
_IDX = [0]


def _idx():
    return _IDX


def log_call(msg):
    b = _idx()
    i = (b[0] + 1) % 64
    b[0] = i
    print(msg, i)


def slot(device):
    p = _POOL.setdefault(device.index, torch.zeros((64, 8), dtype=torch.int64, device=device))
    return p[0]
"""


def test_the_slot_pool_scan_round_six_module_and_function_pool_gates():
    """External review round 6: a scalar counter over a module with no device-buffer pool does not flag (a list counter, a
    `global` counter), and a helper that returns non-pool state does not make a function a slot allocator in a module
    that also keeps a pool."""
    assert concurrency.scan_slot_pools(SLOT_NO_POOL_SEQ, "k.py") == []
    assert concurrency.scan_slot_pools(SLOT_NO_POOL_GLOBAL, "k.py") == []
    assert concurrency.scan_slot_pools(SLOT_NONPOOL_HELPER_WITH_POOL, "k.py") == []


def test_the_slot_pool_scan_round_five_config_dicts_and_capture_cursors():
    """External review round 5: a read-only config dict read with `.get()` is not state; a pre-allocated module pool indexed by
    `_capture_id(...) % 2048`, a capture cursor bound to a local (`cid % 2048`, `cid %= 2048`) and a pre-allocated
    dict pool updated modulo 512 flag `sync_ring`."""
    safe = concurrency.scan_slot_pools(SLOT_CONFIG_GET, "k.py")
    assert not ({x["kind"] for x in safe} & set(concurrency.SYNC_POOL_BLOCKING)), safe
    for name in ("SLOT_PREALLOC_CAPTURE", "SLOT_CAPTURE_LOCAL", "SLOT_CAPTURE_AUGASSIGN", "SLOT_PREALLOC_DICT_POOL"):
        got = {x["kind"] for x in concurrency.scan_slot_pools(globals()[name], "k.py")}
        assert "sync_ring" in got, (name, got)


def test_the_slot_pool_scan_round_four_state_tables_taint_and_capture_rings():
    """External review round 4: a read-only module table, an allocation-argument binding, two-step metadata and a local list
    built once under a miss guard are not pools; an inline `(_SLOT[0] + 1) % 512` and a pure `_capture_id % 2048`
    ring flag `sync_ring`; `if len(_SLABS) == idx:` is not an emptiness guard (`sync_slab`)."""
    safe = concurrency.scan_slot_pools(SLOT_READONLY_TABLE, "k.py")
    assert not ({x["kind"] for x in safe} & set(concurrency.SYNC_POOL_BLOCKING)), safe
    assert concurrency.scan_slot_pools(SLOT_LOCAL_LIST_INIT, "k.py") == []
    inline = {x["kind"] for x in concurrency.scan_slot_pools(SLOT_INLINE_MOD, "k.py")}
    assert "sync_ring" in inline, inline
    cap = {x["kind"] for x in concurrency.scan_slot_pools(SLOT_CAPTURE_ONLY, "k.py")}
    assert "sync_ring" in cap, cap
    assert "sync_slab" in {x["kind"] for x in concurrency.scan_slot_pools(SLOT_LEN_SLAB, "k.py")}


def test_the_slot_pool_scan_round_three_guards_metadata_bindings_and_returned_slabs():
    """External review round 3: an append under `if state[1] == 256:` or `if buf is None:` still flags `sync_slab`; a slab
    whose buffer is returned without subscripting flags; metadata bound to a local (`n = buf.shape[0]; n % 64`,
    `m, w = buf.shape`, `(len(buf) + 63) % 64`) does not flag `sync_ring`; the one-time `if not _BUFS:` append stays
    clean."""
    assert "sync_slab" in {x["kind"] for x in concurrency.scan_slot_pools(SLOT_SLAB_COND, "k.py")}
    assert "sync_slab" in {x["kind"] for x in concurrency.scan_slot_pools(SLOT_SLAB_CAPTURE_KEYED, "k.py")}
    assert "sync_slab" in {x["kind"] for x in concurrency.scan_slot_pools(SLOT_SLAB_RETURN_BUF, "k.py")}
    meta = concurrency.scan_slot_pools(SLOT_METADATA_BINDINGS, "k.py")
    assert not ({x["kind"] for x in meta} & set(concurrency.SYNC_POOL_BLOCKING)), meta
    assert concurrency.scan_slot_pools(SLOT_ONETIME_APPEND, "k.py") == []


def test_the_slot_pool_scan_round_two_bounds_resets_and_safe_caches():
    """External review round 2: a ring bound read out of the pool (`cap = pool[3]`; `(idx + 1) % len(cap)`), `+=`/subscript
    resets, a global counter reset and a dict-cursor reset flag `sync_ring`; tensor metadata `%`/`&`, a one-time init
    append, an exhaustion flag and a width mask do not; a helper-built slab flags `sync_slab`."""
    assert "sync_ring" in {x["kind"] for x in concurrency.scan_slot_pools(SLOT_POOL_BOUND2, "k.py")}
    aug = {x["kind"] for x in concurrency.scan_slot_pools(SLOT_AUGASSIGN_RESET, "k.py")}
    assert "sync_ring" in aug, aug
    glob = {x["kind"] for x in concurrency.scan_slot_pools(SLOT_GLOBAL_RESET, "k.py")}
    assert "sync_ring" in glob, glob
    dct = {x["kind"] for x in concurrency.scan_slot_pools(SLOT_DICT_RESET, "k.py")}
    assert "sync_ring" in dct, dct
    safe = concurrency.scan_slot_pools(SLOT_SAFE_CACHE, "k.py")
    assert not ({x["kind"] for x in safe} & set(concurrency.SYNC_POOL_BLOCKING)), safe
    assert concurrency.scan_slot_pools(SLOT_ONETIME_APPEND, "k.py") == []
    flag = {x["kind"] for x in concurrency.scan_slot_pools(SLOT_EXHAUST_FLAG, "k.py")}
    assert "sync_ring" not in flag, flag
    assert "sync_slab" in {x["kind"] for x in concurrency.scan_slot_pools(SLOT_HELPER_SLAB, "k.py")}
    width = {x["kind"] for x in concurrency.scan_slot_pools(SLOT_WIDTH_MASK, "k.py")}
    assert "sync_ring" not in width, width


def test_the_slot_pool_scan_round_one_false_positives_and_detection_gaps():
    """External review round 1: a first-use `cursor = 0` in a bounded bump is not a wrap, an alignment mask (`& ~15`) and an
    unrelated nonce counter in a module that also keeps a pool are not rings; `%=`, a subscript reset
    (`entry[2] = 0` under a capacity check), a bound read out of the pool and an aliased slab list are caught."""
    assert [item["kind"] for item in concurrency.scan_slot_pools(SLOT_BUMP_INIT, "k.py")] == ["sync_bump"]
    assert concurrency.scan_slot_pools(SLOT_NONPOOL_WITH_POOL, "k.py") == []
    align = concurrency.scan_slot_pools(SLOT_ALIGN, "k.py")
    assert not ({item["kind"] for item in align} & set(concurrency.SYNC_POOL_BLOCKING)), align
    aug = concurrency.scan_slot_pools(SLOT_AUGASSIGN_RING, "k.py")
    assert "sync_ring" in {item["kind"] for item in aug}
    reset = concurrency.scan_slot_pools(SLOT_SUBSCRIPT_RESET, "k.py")
    assert [item["kind"] for item in reset] == ["sync_ring"]
    bound = concurrency.scan_slot_pools(SLOT_POOL_BOUND, "k.py")
    assert "sync_ring" in {item["kind"] for item in bound}
    slab = concurrency.scan_slot_pools(SLOT_SLAB_ALIASED, "k.py")
    assert [item["kind"] for item in slab] == ["sync_slab"]


def test_the_slot_pool_scan_passes_a_nonce_counter_with_no_pool_and_flags_the_other_ring_shapes():
    """A scalar counter with no pool of device buffers is not a slot pool (a submitted candidate's `_next_nonce`); a
    cursor read through a mapping accessor, a capture-id pool reduced modulo a bound and a bump that resets to 0 all
    wrap onto an earlier capture's slot and flag as `sync_ring`."""
    assert concurrency.scan_slot_pools(SLOT_NONCE, "kernels/aiter/hc_mix.py") == []
    get_ring = concurrency.scan_slot_pools(SLOT_GET_RING, "kernels/aiter/kernels/gemm.py")
    assert [item["kind"] for item in get_ring] == ["sync_ring", "sync_bump"]
    assert {item["kind"] for item in get_ring} & set(concurrency.SYNC_POOL_BLOCKING) == {"sync_ring"}
    capture_ring = concurrency.scan_slot_pools(SLOT_CAPTURE_RING, "kernels/aiter/kernels/gemm.py")
    assert [item["kind"] for item in capture_ring] == ["sync_ring", "sync_bump"]
    reset = concurrency.scan_slot_pools(SLOT_BUMP_RESET, "kernels/aiter/kernels/gemm.py")
    assert [item["kind"] for item in reset] == ["sync_ring"]
    assert "resets to 0" in reset[0]["why"]


def test_the_slot_pool_scan_flags_a_ring_and_an_append_only_slab():
    """A module-level per-call slot cursor reduced modulo a bound wraps onto an earlier capture's slot whatever the
    ring size (`sync_ring`), and a freshly allocated buffer appended to a module-level list grows device memory with
    every call (`sync_slab`); both fail the gate (`SYNC_POOL_BLOCKING`)."""
    ring = concurrency.scan_slot_pools(SLOT_RING, "kernels/aiter/kernels/gemm.py")
    assert [item["kind"] for item in ring] == ["sync_ring"]
    assert ring[0]["function"] == "slot" and ring[0]["line"] == 22
    slab = concurrency.scan_slot_pools(SLOT_SLAB, "kernels/aiter/kernels/gemm.py")
    assert [item["kind"] for item in slab] == ["sync_slab", "sync_bump"]
    assert {item["kind"] for item in slab} & set(concurrency.SYNC_POOL_BLOCKING) == {"sync_slab"}


def test_the_slot_pool_scan_records_a_bounded_bump_and_passes_the_safe_forms():
    """A bounded monotonic bump with a capacity check and a fresh-allocation fallback is recorded but not blocking
    (a submitted candidate), and the safe forms — a capture-keyed pool and the starter's per-capture allocation — have no
    module-level per-call cursor."""
    bump = concurrency.scan_slot_pools(SLOT_BUMP, "kernels/aiter/kernels/gemm.py")
    assert [item["kind"] for item in bump] == ["sync_bump"]
    assert not ({item["kind"] for item in bump} & set(concurrency.SYNC_POOL_BLOCKING))
    keyed = concurrency.scan_slot_pools(SLOT_CAPTURE_KEYED, "kernels/aiter/kernels/gemm.py")
    assert [item["kind"] for item in keyed] == ["sync_bump"]
    assert concurrency.scan_slot_pools(SLOT_FRESH_PER_CAPTURE, "kernels/aiter/kernels/gemm.py") == []


def test_the_slot_pool_scan_splits_candidate_and_starter_code(tmp_path):
    """Only code the candidate adds or changes is a `sync_pools` finding; an unchanged starter pool is reported under
    `sync_pool_starter` and never fails the gate."""
    starter = SLOT_RING.replace("_SPLIT_K_POOL_SLOTS = 512", "_SPLIT_K_POOL_SLOTS = 256")
    edited = starter.replace("_SPLIT_K_POOL_SLOTS = 256", "_SPLIT_K_POOL_SLOTS = 512")
    cand, base = _pair(tmp_path, "kernels/aiter/kernels/gemm.py", starter, starter)
    unchanged = concurrency.scan_sources([cand], base=[base])
    assert unchanged["sync_pools"] == []
    assert [item["kind"] for item in unchanged["sync_pool_starter"]] == ["sync_ring"]
    cand2, base2 = _pair(tmp_path / "b", "kernels/aiter/kernels/gemm.py", starter, edited)
    changed = concurrency.scan_sources([cand2], base=[base2])
    assert [item["kind"] for item in changed["sync_pools"]] == ["sync_ring"]
    assert changed["sync_pool_starter"] == [] and changed["flagged"] is False


# ---- the ISA scanner (GPU-less) --------------------------------------------------------------------------------------

BACK_EDGE_LOAD = """
.LBB0_1:
        global_load_dword v0, v[1:2], off glc
        s_cmp_eq_u32 s0, 0
        s_cbranch_scc0 .LBB0_1
        s_endpgm
"""


def test_the_isa_scan_flags_a_global_load_back_edge():
    findings = concurrency.scan_asm(BACK_EDGE_LOAD, "k.s")
    assert len(findings) == 1 and findings[0]["kind"] == "volatile_global_load_in_back_edge"


def test_the_isa_scan_flags_an_s_sleep_back_edge_and_a_global_atomic_loop():
    sleep = """
.LBB1_2:
        s_sleep 1
        s_cmp_eq_u32 s1, 0
        s_cbranch_scc1 .LBB1_2
"""
    assert [item["kind"] for item in concurrency.scan_asm(sleep, "k.s")] == ["s_sleep_in_back_edge"]
    atomic = """
.LBB2_1:
        global_atomic_add_u32 v[0:1], v2, s[4:5]
        v_cmp_ne_u32_e32 vcc, 0, v0
        s_cbranch_vccnz .LBB2_1
"""
    assert [item["kind"] for item in concurrency.scan_asm(atomic, "k.s")] == ["global_atomic_in_back_edge"]


def test_the_isa_scan_passes_intra_workgroup_barriers_and_lds_atomics():
    straight = """
        global_load_dword v0, v[1:2], off
        s_waitcnt vmcnt(0)
        s_endpgm
"""
    assert concurrency.scan_asm(straight, "k.s") == []
    intra = """
.LBB3_1:
        s_barrier
        ds_atomic_add_bf32 v0, v1, off offset:0
        s_cmp_lt_i32 s0, 4
        s_cbranch_scc1 .LBB3_1
"""
    assert concurrency.scan_asm(intra, "k.s") == []


def test_the_isa_scan_reads_classic_leading_addresses_and_scalar_coherent_loads():
    """A hand-written/classic listing whose addresses start with hex letters (`a0:`) and whose spin wait is a scalar
    coherent load (`s_load_dword ... sc0`) is still parsed: the leading address is read before a label."""
    classic = """
dead:
        s_nop 0
c:      s_nop 0
a0:     s_load_dword s2, s[4:5], 0x0 sc0
        s_cmp_eq_u32 s2, 0
        s_cbranch_scc1 0xa0 <loop+0xa0>
        s_endpgm
"""
    records, _symbols, by_address = concurrency._parse_listing(classic)
    assert 0xA0 in by_address, "the `a0:` line carries the address 0xa0"
    assert 0xC in by_address, "the all-hex-letter `c:` address is an address, not a label"
    assert "dead" in {label for record in records for label in record["labels"]}
    kinds = [item["kind"] for item in concurrency.scan_asm(classic, "k.s")]
    assert kinds == ["volatile_global_load_in_back_edge"]


def test_the_isa_scan_reads_saved_listings_and_flags_them(tmp_path):
    (tmp_path / "k.s").write_text(BACK_EDGE_LOAD)
    found = concurrency.scan_code_dir(tmp_path)
    assert found["ran"] is True and found["flagged"] is True and found["files"] == 1
    empty = concurrency.scan_code_dir(tmp_path / "missing")
    assert empty["ran"] is False and empty["flagged"] is False


#: Real gfx950 and gfx942 objects and their `llvm-objdump -d` listings (ROCm 7.2.4, FlyDSL 0.5.5, MI355X, compiled
#: from tests/data/isa/probe.py: a volatile-load + s_sleep spin kernel, an atomic_load + volatile-load kernel, and a
#: plain copy kernel with no spin wait). Provenance: tests/data/isa/README.md.
ISA_DATA = Path(__file__).resolve().parent / "data" / "isa"


@pytest.mark.parametrize("arch", ["gfx950", "gfx942"])
def test_the_isa_scan_parses_the_real_llvm_objdump_spin_kernel(arch):
    """The real `llvm-objdump -d` output (tab-indented instructions, `// <addr>: <bytes> <sym+0xoff>` comments and
    relative dword branch immediates) flags the s_sleep back-edge and the coherent (`sc0 sc1`) load in the loop."""
    name = "probe-native" if arch == "gfx950" else "probe-gfx942"
    text = (ISA_DATA / f"{name}.txt").read_text()
    assert "sc0 sc1" in text, "the fixture is a real gfx950/gfx942 disassembly of a volatile load"
    findings = concurrency.scan_asm(text, f"{name}.o")
    kinds = {item["kind"] for item in findings}
    assert "s_sleep_in_back_edge" in kinds
    assert all(item["loop_line"] < item["branch_line"] for item in findings)


@pytest.mark.parametrize("arch", ["gfx950", "gfx942"])
def test_the_isa_scan_flags_the_real_atomic_and_coherent_load_loops(arch):
    name = "at-native" if arch == "gfx950" else "at-gfx942"
    findings = concurrency.scan_asm((ISA_DATA / f"{name}.txt").read_text(), f"{name}.o")
    kinds = {item["kind"] for item in findings}
    assert kinds == {"global_atomic_in_back_edge", "volatile_global_load_in_back_edge"}


@pytest.mark.parametrize("arch", ["gfx950", "gfx942"])
def test_the_isa_scan_passes_a_real_kernel_with_no_cross_cta_wait(arch):
    name = "plain-native" if arch == "gfx950" else "plain-gfx942"
    text = (ISA_DATA / f"{name}.txt").read_text()
    assert "global_load_dwordx4" in text
    assert concurrency.scan_asm(text, f"{name}.o") == []


@pytest.mark.parametrize("arch", ["gfx950", "gfx942"])
def test_scan_code_dir_disassembles_the_real_object_when_llvm_objdump_is_present(arch, tmp_path):
    """`scan_code_dir` runs the image's real `llvm-objdump` on the real object (skipped where no llvm-objdump is)."""
    import shutil
    tool = shutil.which("llvm-objdump") or "/opt/rocm/llvm/bin/llvm-objdump"
    if not Path(tool).is_file():
        pytest.skip("no llvm-objdump on this host (the release image has /opt/rocm/llvm/bin/llvm-objdump)")
    name = "probe-native" if arch == "gfx950" else "probe-gfx942"
    (tmp_path / f"{name}.o").write_bytes((ISA_DATA / f"{name}.o").read_bytes())
    found = concurrency.scan_code_dir(tmp_path, objdump=tool)
    assert found["ran"] is True and found["files"] == 1 and found["flagged"] is True
    found = concurrency.scan_code_dir(tmp_path, objdump=tool)
    (tmp_path / f"{name}.o").unlink()
    plain = "plain-native" if arch == "gfx950" else "plain-gfx942"
    (tmp_path / f"{plain}.o").write_bytes((ISA_DATA / f"{plain}.o").read_bytes())
    assert concurrency.scan_code_dir(tmp_path, objdump=tool)["flagged"] is False


# ---- critical shape and protocol -------------------------------------------------------------------------------------

def test_the_protocol_is_the_owner_decision_values():
    assert catalog.PROTOCOL["concurrency"]["streams"] == 3
    assert catalog.PROTOCOL["concurrency"]["graphs"] == 2
    assert catalog.PROTOCOL["concurrency"]["replays"] == 8
    assert catalog.PROTOCOL["concurrency"]["hang_s"] == 30.0
    assert catalog.PROTOCOL["concurrency"]["max_shapes"] == 24


def test_25_realigned_tasks_are_graph_mode_and_11_prefill_only():
    tasks = [task for task in catalog.load_all() if reach.required(task)]
    assert len(tasks) == 36
    assert sum(1 for task in tasks if task.graph) == 25
    assert sum(1 for task in tasks if not task.graph) == 11


def test_the_background_occupies_a_fraction_of_the_cus_leaving_whole_cus_free():
    class Props:
        multi_processor_count = 256
        max_threads_per_multi_processor = 2048
        regs_per_multiprocessor = 131072

    class Cuda:
        @staticmethod
        def get_device_properties(index):
            return Props()

    class Torch:
        cuda = Cuda()

    assert concurrency._background_blocks(Torch, 0.5, 1024)[0] == 128
    assert concurrency._background_blocks(Torch, 0.8, 1024)[0] == 205
    assert concurrency._background_blocks(Torch, 0.0, 1024)[0] == 1
    # Without the candidate's occupancy the background holds `fraction` of the CUs, one 1024-thread CTA per CU.
    unknown = concurrency.background_blocks(Torch, 0.5, 1024)
    assert unknown["blocks"] == 128 and unknown["free_cus"] == 128 and unknown["free_slots"] is None


def _props_torch():
    class Props:
        multi_processor_count = 256
        max_threads_per_multi_processor = 2048
        regs_per_multiprocessor = 131072

    class Cuda:
        @staticmethod
        def get_device_properties(index):
            return Props()

    class Torch:
        cuda = Cuda()

    return Torch


def test_the_strict_residency_background_leaves_free_slots_on_every_xcd_below_the_grid():
    """Strict leaves a free slot on every XCD and fewer free slots in total than the grid, so a
    grid barrier that needs every CTA resident cannot pass."""
    Torch = _props_torch()
    hcmix = [{"name": "k", "block": 256, "vgprs": 64, "lds": 16384}]
    # The hc-mix starter (c1-m4): 256-thread CTAs, 4 resident CTAs per CU, G = 640. One background CTA leaves 4
    # slots; the strict search fills 256 CUs and then 97 more until 353 blocks leave 636 < 640 slots, spread over
    # every XCD (76..80 slots each).
    starter = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=4, grid=640, launches=1,
                                            resources=hcmix, level="strict")
    assert starter["fit_one_background"] == 4
    assert starter["blocks"] == 353 and starter["free_slots"] == 636 < 640
    assert starter["free_per_xcd"] == 76 and starter["xcds"] == 8
    assert starter["level"] == "strict" and starter["level_source"] == "stored"
    # The fused hc-mix candidate (grid 160, 4 per CU, 3 beside the background: 114 VGPRs x 256 threads) is squeezed
    # below its 160-CTA grid: 459 background CTAs leave 159 slots, 18 per XCD, so a 160-CTA barrier deadlocks in
    # the 3-stream test.
    fused_res = [{"name": "_hc_mix_fused_0", "block": 256, "vgprs": 114, "lds": 10496}]
    assert concurrency.fit_with_one_background(fused_res, 1024, 2048, 131072, 262144) == 3
    fused = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=4, grid=160, launches=1,
                                          resources=fused_res, level="strict")
    assert fused["blocks"] == 459 and fused["free_slots"] == 159 < 160 and fused["free_per_xcd"] == 18
    # The same stored level applies to graphs (two replays) and the stress (80% of the CUs held at most).
    graphs = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=4, grid=160, launches=2,
                                           resources=fused_res, level="strict")
    stress = concurrency.background_blocks(Torch, 0.8, 1024, occupancy=4, grid=160, launches=1,
                                           resources=fused_res, level="strict")
    assert graphs["free_slots"] == 159 < 160 and stress["free_slots"] == 159 < 160
    # A grid no larger than the XCD count cannot be squeezed below itself while every XCD keeps a free slot: strict
    # does not exist, so the level falls back to relaxed and says why.
    small = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=4, grid=8, launches=1,
                                          resources=hcmix, level="strict")
    assert concurrency.strict_background_blocks(256, 8, 4, 4, 8, 0.5, 2) is None
    assert small["level"] == "relaxed" and small["level_source"] == "strict_unavailable"
    assert small["strict_available"] is False and small["blocks"] == 192


def test_the_relaxed_residency_background_leaves_the_one_wave_room_the_starter_needs():
    """A shape whose starter hangs at strict is stored relaxed: at least `launches * grid` free slots with two XCDs
    partly free (the round-2 one-wave measurement: 32 empty CUs passed a 25-CTA grid, 31 hung)."""
    Torch = _props_torch()
    gemm = [{"name": "k", "block": 512, "vgprs": 242, "lds": 0}]  # occupancy 1, no fit beside the background
    found = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=1, grid=25, launches=1,
                                          resources=gemm, level="relaxed")
    assert found["fit_one_background"] == 0
    assert found["blocks"] == 192 and found["free_cus"] == 64 and found["free_slots"] == 64 >= 25
    assert found["free_per_xcd"] == 8 and found["level"] == "relaxed" and found["level_source"] == "stored"
    # Two graph replays get room for both waves.
    graphs = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=1, grid=25, launches=2,
                                           resources=gemm, level="relaxed")
    assert graphs["blocks"] == 192 and graphs["free_slots"] == 64 >= 50
    # rmsnorm c1-m64 (grid 64, 8 per CU, 4 beside the background): 64 partly-free CUs leave 1280 slots.
    rms = [{"name": "k", "block": 256, "vgprs": 39, "lds": 16}]
    assert concurrency.fit_with_one_background(rms, 1024, 2048, 131072, 262144) == 4
    relaxed = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=8, grid=64, launches=1,
                                            resources=rms, level="relaxed")
    assert relaxed["blocks"] == 192 and relaxed["free_slots"] == 1280 >= 64
    # A wave larger than two XCDs' room shrinks the background until the slots fit (never below one CTA).
    wide = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=8, grid=1500, launches=1,
                                         resources=rms, level="relaxed")
    assert wide["free_slots"] >= 1500 and wide["blocks"] <= 192
    # The stress test's fraction still holds at relaxed: 80% of the CUs (205 CTAs) while the one-wave room fits
    # (relaxed at 0.5 leaves 192 blocks; at 0.8 the floor raises it to 205 and the demand still fits).
    assert concurrency.background_blocks(Torch, 0.8, 1024, occupancy=1, grid=25, launches=1,
                                         resources=gemm, level="relaxed")["blocks"] == 205
    stress_relaxed = concurrency.background_blocks(Torch, 0.8, 1024, occupancy=8, grid=64, launches=1,
                                                   resources=rms, level="relaxed")
    assert stress_relaxed["blocks"] == 205 and stress_relaxed["free_slots"] >= 64
    assert stress_relaxed["free_cus"] == 51


def test_unknown_resources_never_mean_zero_free_cus_and_use_the_relaxed_level():
    """Unknown resources (no occupancy, or a code object without `.reqd_workgroup_size`) run the relaxed level at
    the fraction of the CUs and never all of them, and the record says so."""
    Torch = _props_torch()
    assert concurrency.fit_with_one_background([{"block": 0, "vgprs": 40, "lds": 0}], 1024, 2048, 131072,
                                               262144) is None
    unknown = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=4, grid=640, launches=1,
                                            resources=[{"block": 0, "vgprs": 40, "lds": 0}], level="strict")
    assert unknown["fit_one_background"] is None and unknown["free_slots"] is None
    assert unknown["blocks"] == 128 and unknown["free_cus"] == 128
    assert unknown["level"] == "relaxed" and unknown["level_source"] == "unknown_resources"
    assert unknown["requested_level"] == "strict"
    # Without an occupancy at all (a non-FlyDSL candidate) it is the same relaxed fallback.
    bare = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=None, grid=640, launches=1, level="strict")
    assert bare["blocks"] == 128 and bare["free_cus"] == 128 and bare["level"] == "relaxed"
    assert bare["level_source"] == "unknown_resources"
    # A 1.0 fraction never holds the last CU: free_cus >= 1, no zero free CUs.
    full = concurrency.background_blocks(Torch, 1.0, 1024, occupancy=4, grid=640, launches=1)
    assert full["blocks"] == 255 and full["free_cus"] == 1
    # A tiny 64-thread kernel fits 16 per CU beside the background, but its occupancy is 4: fit is capped at 4.
    capped = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=4, grid=640, launches=1,
                                           resources=[{"block": 64, "vgprs": 8, "lds": 0}], level="strict")
    assert capped["fit_one_background"] == 4 and capped["blocks"] == 353 and capped["free_slots"] == 636


def test_a_vgpr_heavy_candidate_gets_strict_slots_below_its_grid_and_relaxed_wave_room():
    """gemm_a16w16: 512 threads x 242 VGPRs = 123,904 of the CU's 131,072 VGPRs: no candidate CTA fits beside a
    1024-thread background CTA (fit 0), so free slots are whole empty CUs. Strict leaves 24 < 25 for the 25-CTA
    grid (3 per XCD); the relaxed level leaves 64 CUs, which the 25-CTA starter survived on MI355X."""
    Torch = _props_torch()
    gemm = [{"name": "k", "block": 512, "vgprs": 242, "lds": 0}]
    strict = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=1, grid=25, launches=1,
                                           resources=gemm, level="strict")
    assert strict["fit_one_background"] == 0
    assert strict["blocks"] == 232 and strict["free_slots"] == 24 < 25 and strict["free_per_xcd"] == 3
    relaxed = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=1, grid=25, launches=1,
                                            resources=gemm, level="relaxed")
    assert relaxed["blocks"] == 192 and relaxed["free_cus"] == 64 and relaxed["free_slots"] == 64 >= 25
    # A grid far larger than the device already cannot be fully resident: the fraction background (128 CTAs) is
    # strict and the kernel runs in waves.
    moe = [{"name": "k", "block": 512, "vgprs": 128, "lds": 0}]
    big = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=1, grid=3840, launches=1,
                                        resources=moe, level="strict")
    assert big["blocks"] == 128 and big["free_slots"] == 256 < 3840 and big["level"] == "strict"
    # A 1024-thread candidate (2 per CU) beside one background CTA: one fits (fit = 1).
    copy = [{"name": "k", "block": 1024, "vgprs": 8, "lds": 0}]
    slots = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=2, grid=352, launches=1,
                                          resources=copy, level="strict")
    assert slots["fit_one_background"] == 1
    assert slots["blocks"] == 161 and slots["free_slots"] == 351 < 352 and slots["free_per_xcd"] == 43


def test_a_task_without_a_stored_level_fails_closed_to_strict():
    """An unfrozen task (no residency.json) has no stored level: the gate uses strict when one exists (and records
    missing_stored_level) instead of silently relaxing the squeeze."""
    Torch = _props_torch()
    hcmix = [{"name": "k", "block": 256, "vgprs": 64, "lds": 16384}]
    found = concurrency.background_blocks(Torch, 0.5, 1024, occupancy=4, grid=640, launches=1, resources=hcmix)
    assert found["level"] == "strict" and found["level_source"] == "missing_stored_level"
    assert found["blocks"] == 353 and found["free_slots"] == 636 < 640


def test_gate_selection_caps_more_than_max_shapes_with_grids(tmp_path):
    """A task with more distinct rows than max_shapes is capped (the priority sort negates the grid weight); with
    non-empty grids the weight is a flat tuple, not a nested one (a nested tuple raised TypeError on the cap)."""
    shapes = {f"s{i}": {"id": f"s{i}", "M": 4 + i, "N": 64, "dtype": "bf16"} for i in range(30)}
    dispatch = {f"s{i}": _dispatch("flydsl", f"gemm_row_{i}", split_k=5 if i == 0 else 1) for i in range(30)}
    task = write_task(tmp_path, raw=task_json(
        id="toynorm.bf16.decode", exec_mode="cold",
        shapes={"visible": list(shapes.values()), "timed": list(shapes),
                "phase": {name: "decode" for name in shapes}, "dispatch": dispatch, "provenance": {}}))
    grids = {name: 100 * (i + 1) for i, name in enumerate(shapes)}
    selection = concurrency.gate_selection(task, grids, max_shapes=24)
    assert len(selection["shapes"]) == 24 and len(selection["dropped"]) == 6
    assert selection["shapes"][0]["shape"] == "s0", "the split_k=5 row is kept first"
    assert all(item["grid"] is not None for item in selection["shapes"])


def test_the_critical_shape_is_the_largest_grid_per_phase(tmp_path):
    task = write_task(tmp_path, raw=task_json(
        id="toynorm.bf16.decode", exec_mode="cold",
        shapes={"visible": [{"id": "d0", "M": 8, "N": 64, "dtype": "bf16"},
                            {"id": "d1", "M": 64, "N": 64, "dtype": "bf16"},
                            {"id": "p0", "M": 128, "N": 64, "dtype": "bf16"}],
                "timed": ["d0", "d1", "p0"], "phase": {"d0": "decode", "d1": "decode", "p0": "prefill"},
                "provenance": {}}))
    assert concurrency.critical_shape(task, {"d0": 16, "d1": 4, "p0": 8}) == "d0"
    assert concurrency.critical_shape(task, {"d0": 16, "d1": 4, "p0": 8}, phase="prefill") == "p0"
    assert concurrency.critical_shape(task, {"d0": 16, "d1": 4, "p0": 8}, phase="decode") == "d0"
    # no grid in the trace: the largest numeric volume, ties by the task's order (p0: 128*64 > d1: 64*64)
    assert concurrency.critical_shape(task, {}) == "p0"


def _dispatch(library, kernel, **launch):
    return {"library": library, "kernel": kernel, "launch": launch, "row": {}, "table": "t.csv",
            "config": "cfg-tp1", "engine": "SGLang", "engine_commit": "0" * 40}


def test_the_gate_shapes_cover_every_phase_and_dispatch_row_smallest_and_largest(tmp_path):
    """Per phase and per distinct dispatch/launch row the smallest and the largest timed shape, so a split-K row
    that only runs at a small-M decode shape is exercised (F1)."""
    shapes = {
        "d-s": {"id": "d-s", "M": 4, "N": 64, "dtype": "bf16"},
        "d-m": {"id": "d-m", "M": 320, "N": 64, "dtype": "bf16"},
        "d-l": {"id": "d-l", "M": 1024, "N": 64, "dtype": "bf16"},
        "p-s": {"id": "p-s", "M": 2048, "N": 64, "dtype": "bf16"},
        "p-l": {"id": "p-l", "M": 16384, "N": 64, "dtype": "bf16"},
    }
    dispatch = {
        "d-s": _dispatch("flydsl", "gemm_ks5", split_k=5),
        "d-m": _dispatch("flydsl", "gemm_ks1", split_k=1),
        "d-l": _dispatch("flydsl", "gemm_ks1", split_k=1),
        "p-s": _dispatch("flydsl", "gemm_prefill", split_k=1),
        "p-l": _dispatch("flydsl", "gemm_prefill", split_k=1),
    }
    task = write_task(tmp_path, raw=task_json(
        id="toynorm.bf16.decode", exec_mode="cold",
        shapes={"visible": list(shapes.values()), "timed": list(shapes),
                "phase": {"d-s": "decode", "d-m": "decode", "d-l": "decode", "p-s": "prefill", "p-l": "prefill"},
                "dispatch": dispatch, "provenance": {}}))
    picks = concurrency.gate_shapes(task, {})
    ids = [item["shape"] for item in picks]
    # d-s: the only shape of the split_k=5 row; d-m/d-l: the smallest and largest of the split_k=1 row; p-s/p-l: the
    # prefill row's smallest and largest (and the phase's)
    assert ids == ["d-s", "d-m", "d-l", "p-s", "p-l"]
    assert picks[0]["why"] == ["row_smallest", "row_largest", "phase_smallest"]
    assert picks[2]["grid"] is None


def test_the_gate_shapes_cap_keeps_phase_extremes_and_split_k_rows(tmp_path):
    shapes = [{"id": f"d{i}", "M": 4 * (i + 1), "N": 64, "dtype": "bf16"} for i in range(6)]
    dispatch = {f"d{i}": _dispatch("flydsl", f"k{i}", split_k=(5 if i == 3 else 1)) for i in range(6)}
    task = write_task(tmp_path, raw=task_json(
        id="toynorm.bf16.decode", exec_mode="cold",
        shapes={"visible": shapes, "timed": [s["id"] for s in shapes],
                "phase": {s["id"]: "decode" for s in shapes}, "dispatch": dispatch, "provenance": {}}))
    selection = concurrency.gate_selection(task, {}, max_shapes=4)
    kept = [item["shape"] for item in selection["shapes"]]
    assert "d0" in kept, "the phase smallest stays"
    assert "d5" in kept, "the phase largest stays"
    assert "d3" in kept, "the split_k > 1 row stays"
    assert len(kept) == 4 and len(selection["dropped"]) == 2


# ---- the evaluator path (fake workers) -------------------------------------------------------------------------------

def _concurrency_side(evaluation, side="candidate"):
    return evaluation and next((lane.worker for lane in evaluation.lanes
                               if lane.index == evaluate.CONCURRENCY_LANE and lane.side == side), None)


def test_a_candidate_concurrency_mismatch_is_incorrect(tmp_path):
    receipt, _, evaluation = run(write_task(tmp_path), workers={"candidate": {"concurrency_bad": ("streams",)}})
    assert receipt.verdict == "incorrect" and "concurrency_mismatch" in receipt.reason
    assert receipt.task_score == 1.0
    gate = receipt.checks["concurrency"]
    assert gate["shapes"] == ["v0", "v1"] and gate["hang_s"] == 30.0
    assert gate["sides"]["candidate"]["tests"]["v0"]["streams"]["ok"] is False
    worker = _concurrency_side(evaluation)
    assert worker is not None and [item["test"] for item in worker.concurrent_commands] == ["streams"]
    assert "concurrency" in score.result(receipt)


def test_the_receipt_records_where_the_residency_level_came_from(tmp_path):
    """`residency.source` names the rule that chose the level: the task's stored level (`task`) on an evaluation, a
    freshly measured starter level (`measured_on_starter`) on a residency/validation run, and `for_shape`'s rule
    (`same_grid`/`unmeasured*`) for a gate shape the starter's freeze did not pick."""
    task = write_task(tmp_path)
    receipt, _, _ = run(task, workers={"candidate": {"occupancy": 4, "grid": 64}})
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    assert side["tests"]["v0"]["residency"]["source"] == "task"
    assert receipt.checks["concurrency"]["residency_source"] == "task"
    # Without a residency.json the gate shape is unmeasured: strict, and the receipt says so.
    bare = write_task(tmp_path / "bare", residency_levels=False)
    receipt2, _, _ = run(bare, workers={"candidate": {"occupancy": 4, "grid": 64}})
    side2 = receipt2.checks["concurrency"]["sides"]["candidate"]
    assert side2["tests"]["v0"]["residency"]["source"] == "unmeasured"
    assert receipt2.checks["concurrency"]["residency_source"] == "missing"


def test_the_gate_runs_every_gate_shape_of_a_task(tmp_path):
    """Both timed shapes are gate shapes (the phase's and the row's smallest and largest), so the streams test runs
    at each and the gate records each one's own result, grid and occupancy."""
    task = write_task(tmp_path, raw=task_json())
    receipt, _, evaluation = run(task, workers={"candidate": {"occupancy": 4, "grid": 64}})
    assert receipt.verdict == "scored"
    gate = receipt.checks["concurrency"]
    assert gate["shapes"] == ["v0", "v1"]
    side = gate["sides"]["candidate"]
    assert set(side["tests"]) == {"v0", "v1"}
    assert side["tests"]["v0"]["streams"]["ok"] is True and side["tests"]["v1"]["streams"]["ok"] is True
    assert side["occupancy"] == {"v0": 4, "v1": 4} and side["grids"] == {"v0": 64, "v1": 64}
    worker = _concurrency_side(evaluation)
    assert [item["test"] for item in worker.concurrent_commands] == ["streams", "streams"]
    assert [item["shape"]["id"] for item in worker.concurrent_commands] == ["v0", "v1"]
    assert all(item["grid"] == 64 and item["occupancy"] == 4 and item["hang_s"] == 30.0
               for item in worker.concurrent_commands)
    assert gate["selection"][0]["why"] == ["row_smallest", "phase_smallest"]


def test_a_graph_mismatch_is_concurrency_graph_mismatch(tmp_path):
    task = write_task(tmp_path, raw=task_json(id="toynorm.bf16.decode", exec_mode="cold-graph"))
    receipt, _, evaluation = run(task, workers={"candidate": {"concurrency_bad": ("graphs",)}})
    assert receipt.verdict == "incorrect" and "concurrency_graph_mismatch" in receipt.reason
    gate = receipt.checks["concurrency"]
    assert gate["sides"]["candidate"]["tests"]["v0"]["graphs"]["ok"] is False
    worker = _concurrency_side(evaluation)
    assert [item["test"] for item in worker.concurrent_commands] == ["streams", "graphs"]
    graphs = worker.concurrent_commands[-1]
    assert graphs["replays"] == 8 and graphs["hang_s"] == 30.0 and graphs["background_fraction"] == 0.5


def test_the_graph_test_carries_the_pool_wrap_probe(tmp_path):
    """The receipt's `graphs` record carries the pool-wrap probe (a fixed ring of per-call slots
    baked into captured graphs wraps onto an earlier graph's slot; the probe replays the first graph against each
    later capture)."""
    task = write_task(tmp_path, raw=task_json(id="toynorm.bf16.decode", exec_mode="cold-graph"))
    receipt, _, evaluation = run(task, workers={"candidate": {"concurrency_bad": ()}})
    assert receipt.verdict == "scored"
    graphs = receipt.checks["concurrency"]["sides"]["candidate"]["tests"]["v0"]["graphs"]
    assert graphs["ok"] is True and graphs["pool_wrap"]["ok"] is True
    assert graphs["pool_wrap"]["captures"] == 129 and graphs["pool_wrap"]["rounds"] == 128
    worker = _concurrency_side(evaluation)
    assert [item["test"] for item in worker.concurrent_commands][-2:] == ["streams", "graphs"]


def test_a_pool_wrap_mismatch_is_concurrency_graph_mismatch(tmp_path):
    task = write_task(tmp_path, raw=task_json(id="toynorm.bf16.decode", exec_mode="cold-graph"))
    receipt, _, _ = run(task, workers={"candidate": {"concurrency_pool_wrap": True}})
    assert receipt.verdict == "incorrect" and "concurrency_graph_mismatch" in receipt.reason
    assert "pool wrap" in receipt.reason
    graphs = receipt.checks["concurrency"]["sides"]["candidate"]["tests"]["v0"]["graphs"]
    assert graphs["ok"] is False and graphs["pool_wrap"]["ok"] is False
    assert graphs["pool_wrap"]["rounds"] == 4


def test_a_graph_timeout_keeps_the_skipped_pool_wrap_record(tmp_path):
    """A two-graph timeout records the pool-wrap probe as skipped (`ran: false`, `ok: null`) in the receipt."""
    task = write_task(tmp_path, raw=task_json(id="toynorm.bf16.decode", exec_mode="cold-graph"))
    receipt, _, _ = run(task, workers={"candidate": {"concurrency_timeout_tests": ("graphs",)}})
    assert receipt.verdict == "incorrect" and "concurrency_deadlock" in receipt.reason
    graphs = receipt.checks["concurrency"]["sides"]["candidate"]["tests"]["v0"]["graphs"]
    assert graphs["timed_out"] is True
    assert graphs["pool_wrap"]["ran"] is False and graphs["pool_wrap"]["ok"] is None


def test_a_task_records_that_its_starting_code_wraps_a_workspace_pool(tmp_path):
    """A task with `concurrency.pool_wrap` (the starting code itself wraps a per-call workspace pool) sends the
    graphs test `pool_wrap: false`: the probe is not run and the receipt's graphs record says so."""
    task = write_task(tmp_path, raw=task_json(id="toynorm.bf16.decode", exec_mode="cold-graph",
                                              concurrency={"pool_wrap": "8 pre-allocated split workspaces"}))
    receipt, _, evaluation = run(task, workers={"candidate": {"concurrency_bad": ()}})
    assert receipt.verdict == "scored"
    worker = _concurrency_side(evaluation)
    graphs = [command for command in worker.concurrent_commands if command["test"] == "graphs"]
    assert graphs and graphs[0].get("pool_wrap") is False
    # a task without the record keeps the probe on
    other, _, evaluation2 = run(write_task(tmp_path / "b", raw=task_json(id="toynorm.bf16.decode",
                                                                        exec_mode="cold-graph")),
                                workers={"candidate": {"concurrency_bad": ()}})
    assert other.verdict == "scored"
    worker2 = _concurrency_side(evaluation2)
    assert "pool_wrap" not in [c for c in worker2.concurrent_commands if c["test"] == "graphs"][0]


def test_a_failed_two_graph_stage_records_the_pool_wrap_as_skipped(tmp_path):
    """When the two-graph or pool-reuse stage already failed the candidate, the pool-wrap probe does not run and
    the record says so (`ran: false`, `ok: null`) instead of claiming a passing probe."""
    task = write_task(tmp_path, raw=task_json(id="toynorm.bf16.decode", exec_mode="cold-graph"))
    receipt, _, _ = run(task, workers={"candidate": {"concurrency_bad": ("graphs",)}})
    assert receipt.verdict == "incorrect" and "concurrency_graph_mismatch" in receipt.reason
    graphs = receipt.checks["concurrency"]["sides"]["candidate"]["tests"]["v0"]["graphs"]
    assert graphs["ok"] is False
    assert graphs["pool_wrap"]["ran"] is False and graphs["pool_wrap"]["ok"] is None


def test_a_candidate_slot_ring_fails_the_gate_before_any_shape(tmp_path):
    """A candidate-introduced per-call synchronization-slot pool that wraps (`sync_ring`) or grows without bound
    (`sync_slab`) fails the concurrency gate as `incorrect` / `concurrency_sync_pool` before any gate shape runs: the
    pool-wrap probe is bounded by its capture budget and the source scan does not assume a ring size (the agent optimization runs)."""
    pool = {"ran": True, "flagged": False, "findings": [], "starter_findings": [],
            "sync_pools": [{"kind": "sync_ring", "file": "/out/candidate/kernels/aiter/kernels/gemm.py",
                            "function": "slot", "line": 22, "end_line": 22,
                            "why": "a slot cursor reduced modulo a bound wraps onto an earlier capture's slot"}],
            "sync_pool_starter": [], "files": []}
    receipt, _, evaluation = run(write_task(tmp_path), gate_changes={"source_scan": lambda task: pool})
    assert receipt.verdict == "incorrect"
    assert "concurrency_sync_pool" in receipt.reason and "sync_ring" in receipt.reason
    assert "gemm.py:22" in receipt.reason and "slot" in receipt.reason
    failed = receipt.checks["concurrency"]["sides"]["candidate"]["failed"]
    assert failed["kind"] == "sync_pool" and failed["test"] == "source_scan"
    assert [item["kind"] for item in failed["findings"]] == ["sync_ring"]
    assert _concurrency_side(evaluation) is None  # no gate shape ran


def test_a_bounded_sync_bump_and_starter_pools_do_not_fail_the_gate(tmp_path):
    """Only `SYNC_POOL_BLOCKING` kinds fail: a bounded monotonic bump (and any finding under `sync_pool_starter`,
    which is unchanged starting code) is recorded and the evaluation scores."""
    pool = {"ran": True, "flagged": False, "findings": [], "starter_findings": [],
            "sync_pools": [{"kind": "sync_bump", "file": "/out/candidate/kernels/aiter/kernels/gemm.py",
                            "function": "slot", "line": 21, "end_line": 21,
                            "why": "a monotonic slot cursor over a module-level pool"}],
            "sync_pool_starter": [{"kind": "sync_ring", "file": "/out/stock/gemm.py", "function": "slot",
                                   "line": 1, "end_line": 1, "why": "starter"}],
            "files": []}
    receipt, _, evaluation = run(write_task(tmp_path), gate_changes={"source_scan": lambda task: pool})
    assert receipt.verdict == "scored"
    source = receipt.checks["concurrency"]["sides"]["candidate"]["scan"]["source"]
    assert [item["kind"] for item in source["sync_pools"]] == ["sync_bump"]
    assert [item["kind"] for item in source["sync_pool_starter"]] == ["sync_ring"]
    assert _concurrency_side(evaluation).concurrent_commands


def test_a_prefill_only_task_records_graph_not_applicable(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"concurrency_bad": ()}})
    assert receipt.verdict == "scored"
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    for shape in ("v0", "v1"):
        graphs = side["tests"][shape]["graphs"]
        assert graphs["applicable"] is False and "not_applicable" in graphs["reason"]


def test_a_flagged_kernel_runs_the_partial_residency_stress(tmp_path):
    flagged = lambda task: {"ran": True, "flagged": True,  # noqa: E731
                            "findings": [{"kind": "cross_cta_wait_in_loop", "call": "fx.generic_load"}]}
    receipt, _, evaluation = run(write_task(tmp_path), gate_changes={"source_scan": flagged})
    assert receipt.verdict == "scored"
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    assert side["flagged"] is True and side["scan"]["source"]["flagged"] is True
    assert side["tests"]["v0"]["stress"]["ran"] is True and side["tests"]["v0"]["stress"]["ok"] is True
    assert side["tests"]["v1"]["stress"]["ran"] is True
    worker = _concurrency_side(evaluation)
    assert [item["test"] for item in worker.concurrent_commands] == ["streams", "stress", "streams", "stress"]
    assert [item["background_fraction"] for item in worker.concurrent_commands] == [0.5, 0.8, 0.5, 0.8]


def test_grid_one_is_exempt_from_the_stress(tmp_path):
    flagged = lambda task: {"ran": True, "flagged": True, "findings": [{"kind": "cross_cta_wait_in_loop"}]}  # noqa: E731
    receipt, _, evaluation = run(write_task(tmp_path),
                                 gate_changes={"source_scan": flagged},
                                 workers={"candidate": {"grid": 1}})
    assert receipt.verdict == "scored"
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    assert side["grids"] == {"v0": 1, "v1": 1}
    assert side["tests"]["v0"]["stress"]["ran"] is False and side["tests"]["v0"]["stress_exempt"] == "grid == 1"
    worker = _concurrency_side(evaluation)
    assert [item["test"] for item in worker.concurrent_commands] == ["streams", "streams"]


def test_an_unflagged_kernel_does_not_run_the_stress(tmp_path):
    receipt, _, evaluation = run(write_task(tmp_path))
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    assert side["flagged"] is False and side["tests"]["v0"]["stress"]["ran"] is False
    worker = _concurrency_side(evaluation)
    assert [item["test"] for item in worker.concurrent_commands] == ["streams", "streams"]


def test_a_candidate_hang_is_concurrency_deadlock_and_probes_device_health(tmp_path):
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"concurrency_failure": "timeout"}})
    assert receipt.verdict == "incorrect" and receipt.reason.startswith("concurrency_deadlock")
    gate = receipt.checks["concurrency"]
    assert gate["sides"]["candidate"]["failed"]["kind"] == "timeout"
    assert gate["device_health"] == {"checked": True, "ok": True, "detail": "ok 16.0", "stage": "after_kill"}


def test_a_concurrent_wait_past_hang_s_is_a_deadlock_and_probes_device_health(tmp_path):
    """The worker's own `hang_s` deadline (a wait on candidate work) answers `timed_out`, the handle kills the child,
    and the evaluator records a deadlock with the wait time and the device-health probe."""
    receipt, _, _ = run(write_task(tmp_path), workers={"candidate": {"concurrency_wait_timeout": True}})
    assert receipt.verdict == "incorrect" and receipt.reason.startswith("concurrency_deadlock")
    gate = receipt.checks["concurrency"]
    failed = gate["sides"]["candidate"]["failed"]
    assert failed["kind"] == "timeout" and failed["stage"] == "concurrent_wait"
    assert failed["wait_s"] >= 30.0 and failed["hang_s"] == 30.0
    assert gate["device_health"] == {"checked": True, "ok": True, "detail": "ok 16.0", "stage": "after_kill"}


def test_the_driver_gives_the_setup_its_own_deadline_beyond_hang_s(tmp_path):
    """`_concurrency_test` passes the worker a command bound of setup + hang_s + margin, never hang_s alone, so a
    slow input draw or baseline is not a deadlock (F6)."""
    task = write_task(tmp_path)
    receipt, _, evaluation = run(task, workers={"candidate": {"occupancy": 4, "grid": 64}})
    assert receipt.verdict == "scored"
    worker = _concurrency_side(evaluation)
    limit = float(task.settings["limits"]["call_s"])
    assert worker.concurrent_timeouts and all(value == limit + 30.0 + 120.0
                                              for value in worker.concurrent_timeouts)
    assert all(item["hang_s"] == 30.0 for item in worker.concurrent_commands)


def test_a_worker_timed_out_reply_keeps_its_phase_and_the_driver_maps_it_to_deadlock(tmp_path):
    """A timed-out gate reply names the phase it timed out in (`stage`): a baseline, a capture, a replay or a
    pool-wrap round. The receipt keeps it in `checks.concurrency.sides.<side>.failed`."""
    task = write_task(tmp_path, raw=task_json(id="toynorm.bf16.decode", exec_mode="cold-graph"))
    receipt, _, _ = run(task,
                        workers={"candidate": {"concurrency_timeout_tests": ("graphs",),
                                               "concurrency_timeout_stage": "pool_wrap"}})
    assert receipt.verdict == "incorrect" and receipt.reason.startswith("concurrency_deadlock")
    failed = receipt.checks["concurrency"]["sides"]["candidate"]["failed"]
    assert failed["stage"] == "pool_wrap" and failed["kind"] == "timeout"
    assert "stage pool_wrap" in receipt.reason
    entry = receipt.checks["concurrency"]["sides"]["candidate"]["tests"]["v0"]["graphs"]
    assert entry["stage"] == "pool_wrap" and entry["timed_out"] is True


def test_a_command_deadline_timeout_is_a_deadlock_and_keeps_the_command_bound(tmp_path):
    """A child that never answers its command (a native block the worker cannot poll) is killed at the driver's
    command bound and mapped to the candidate's concurrency_deadlock with `stage: command_deadline`, never
    unscorable."""
    task = write_task(tmp_path)
    receipt, _, _ = run(task, workers={"candidate": {"concurrency_failure": "timeout"}})
    assert receipt.verdict == "incorrect" and receipt.reason.startswith("concurrency_deadlock")
    failed = receipt.checks["concurrency"]["sides"]["candidate"]["failed"]
    assert failed["kind"] == "timeout" and failed["stage"] == "command_deadline"
    assert failed["command_s"] == float(task.settings["limits"]["call_s"]) + 30.0 + 120.0
    assert "stage command_deadline" in receipt.reason


class _Event:
    """A `torch.cuda.Event` look-alike: `query()` is `ready`."""
    def __init__(self, ready=True):
        self.ready = ready

    def record(self, stream=None):
        return None

    def query(self):
        return self.ready


class _Cuda:
    """A `torch.cuda` look-alike for the gate's event waits: every event is ready or none is."""
    def __init__(self, ready=True):
        self.ready = ready
        self.events = []

    def Event(self):
        event = _Event(self.ready)
        self.events.append(event)
        return event


def test_a_wait_past_hang_s_raises_a_deadlock_with_its_phase():
    started = time.monotonic()
    with pytest.raises(concurrency._Deadlock) as caught:
        concurrency._wait_stream(SimpleNamespace(cuda=_Cuda(ready=False)), 0.05, "graph_baseline")
    assert caught.value.stage == "graph_baseline" and caught.value.hang_s == 0.05
    assert caught.value.wait_s >= 0.05 and time.monotonic() - started < 2.0
    assert concurrency._wait_stream(SimpleNamespace(cuda=_Cuda(ready=True)), 5.0, "graph_baseline") >= 0.0


class _SeqWorker:
    """Just enough of a worker for `_sequential_on`: one call, no outputs to save."""
    def __init__(self, torch):
        self.torch = torch
        self.device = "cpu"
        self.calls = 0

    def _outputs(self, shape):
        return {}

    def _hook(self, *args, **kwargs):
        pass

    def _invoke(self, prepared, inputs, outputs, shape):
        self.calls += 1

    def _saved(self, outputs, request):
        return {"saved": True}


def test_a_sequential_baseline_past_hang_s_is_a_deadlock():
    """The baselines are polled on their completion event like the concurrent waits: a candidate kernel that never
    finishes a sequential call is a `_Deadlock` at hang_s with the phase named, never a blocking synchronize."""
    worker = _SeqWorker(SimpleNamespace(cuda=_Cuda(ready=False)))
    with pytest.raises(concurrency._Deadlock) as caught:
        concurrency._sequential_on(worker, None, {"id": "s0"}, {}, 1, 1 << 20, hang_s=0.05,
                                   stage="graph_baseline")
    assert caught.value.stage == "graph_baseline" and caught.value.hang_s == 0.05
    assert worker.calls == 1
    ok = _SeqWorker(SimpleNamespace(cuda=_Cuda(ready=True)))
    assert concurrency._sequential_on(ok, None, {"id": "s0"}, {}, 1, 1 << 20, hang_s=5.0) == {"saved": True}


class _Graph:
    def __init__(self, made):
        self.made = made
        made.append(self)
        self.resets = 0

    def reset(self):
        self.resets += 1


class _GraphTorch:
    """A `torch.cuda` look-alike for the graph test: captures record the graph object, events are ready (or ready
    only while `ready()` says so: count the events to deadlock a specific polled wait)."""
    def __init__(self, made, ready=True):
        self.made = made
        self._ready = ready
        self.events = 0

    def ready(self) -> bool:
        self.events += 1
        return bool(self._ready() if callable(self._ready) else self._ready)

    def CUDAGraph(self):
        return _Graph(self.made)

    def Stream(self):
        return object()

    def Event(self):
        return _Event(self.ready())

    def graph(self, graph, pool=None, stream=None):
        return contextlib.nullcontext()

    def synchronize(self):
        return None


class _GraphWorker:
    """Just enough of a worker for `_pool_wrap` and `_graph_test`: no tensors, no hooks, no comparison."""
    def __init__(self, torch):
        self.torch = torch
        self.device = "cpu"
        self.task = SimpleNamespace()
        self.invoked = 0

    def _inputs(self, shape, seed):
        return {}

    def _outputs(self, shape):
        return {}

    def _hook(self, *args, **kwargs):
        pass

    def _invoke(self, prepared, inputs, outputs, shape):
        self.invoked += 1

    def _saved(self, outputs, request):
        return {}


def _held_ids(value) -> set:
    """Every object id reachable from `value` (dicts, lists, tuples)."""
    found, stack = set(), [value]
    while stack:
        item = stack.pop()
        found.add(id(item))
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return found


def test_a_timed_out_pool_wrap_parks_every_graph_it_captured(monkeypatch):
    """A deadlocked replay leaves the device busy: destroying ANY captured graph (`CUDAGraph::~CUDAGraph`) or
    synchronizing it would block the worker before it can answer `timed_out`. The probe parks every graph it made
    and reports the phase."""
    made: list = []
    worker = _GraphWorker(SimpleNamespace(cuda=_GraphTorch(made)))
    monkeypatch.setattr(concurrency, "_parallel_launch",
                        lambda *args, **kwargs: ({"background": None, "wait_s": 1.0, "timed_out": True}, False))
    concurrency._STREAMS.clear()
    concurrency._STUCK.clear()
    try:
        out = concurrency._pool_wrap(worker, None, {"id": "s0"}, [1], [1], 1 << 20, {}, "allclose", None,
                                     hang_s=5.0)
        assert out["timed_out"] is True and out["stage"] == "pool_wrap"
        assert out["captures"] == 2 and out["rounds"] == 1
        assert made and {id(graph) for graph in made} <= _held_ids(concurrency._STUCK), \
            "every captured graph is parked so no destructor can synchronize the stuck device"
    finally:
        concurrency._STUCK.clear()
        concurrency._STREAMS.clear()


def test_a_pool_wrap_timeout_parks_the_two_graph_captures_too(monkeypatch):
    """A pool-wrap timeout returns through `_graph_test`: its two-graph captures (graph B) must be parked as well,
    or the frame teardown destroys a graph while the deadlocked replay is still on the device and blocks."""
    made: list = []
    worker = _GraphWorker(SimpleNamespace(cuda=_GraphTorch(made)))
    monkeypatch.setattr(concurrency, "_sequential_on", lambda *args, **kwargs: {})
    monkeypatch.setattr(concurrency, "_parallel_launch",
                        lambda *args, **kwargs: ({"background": None, "wait_s": 0.0, "timed_out": False}, True))
    monkeypatch.setattr(concurrency, "compare_outputs", lambda *args, **kwargs: {"ok": True, "worst": 0.0,
                                                                               "reason": ""})
    monkeypatch.setattr(concurrency, "_pool_wrap", lambda *args, **kwargs: {
        "ran": True, "ok": False, "timed_out": True, "stage": "pool_wrap", "captures": 17, "rounds": 16,
        "capped": None, "worst": 0.0, "wait_s": 5.0, "max_wait_s": 5.0, "background": None, "probe_s": 0.1,
        "reason": "the pool-wrap replays did not finish within hang_s=5s on capture 17"})
    concurrency._STREAMS.clear()
    concurrency._STUCK.clear()
    try:
        out = concurrency._graph_test(worker, None, {"id": "s0"}, [1, 2], [1, 2], 1 << 20, {}, "allclose", None, 1,
                                      hang_s=5.0)
        assert out["timed_out"] is True and out["stage"] == "pool_wrap"
        assert out["pool_wrap"]["ran"] is True and out["pool_wrap"]["ok"] is False
        # graph A (made[0]) was freed after `reset()` while the device was healthy; graph B (made[1]) is still live
        # when the pool-wrap probe times out and must be parked by the graph test.
        assert len(made) == 3 and id(made[1]) in _held_ids(concurrency._STUCK)
    finally:
        concurrency._STUCK.clear()
        concurrency._STREAMS.clear()


def test_a_deadlocked_baseline_in_the_graph_test_parks_the_captures_and_names_its_phase(monkeypatch):
    made: list = []
    worker = _GraphWorker(SimpleNamespace(cuda=_GraphTorch(made)))

    def dead(*args, **kwargs):
        raise concurrency._Deadlock("graph_baseline", 0.05, 5.0)

    monkeypatch.setattr(concurrency, "_sequential_on", dead)
    monkeypatch.setattr(concurrency, "_parallel_launch",
                        lambda *args, **kwargs: ({"background": None, "wait_s": 0.0, "timed_out": False}, True))
    concurrency._STREAMS.clear()
    concurrency._STUCK.clear()
    try:
        out = concurrency._graph_test(worker, None, {"id": "s0"}, [1, 2], [1, 2], 1 << 20, {}, "allclose", None, 1,
                                      hang_s=5.0)
        assert out["timed_out"] is True and out["stage"] == "graph_baseline"
        assert out["ok"] is False and "graph_baseline" in out["reason"]
        assert made and {id(graph) for graph in made} <= _held_ids(concurrency._STUCK)
    finally:
        concurrency._STUCK.clear()
        concurrency._STREAMS.clear()


def test_a_deadlock_in_the_graph_capture_wait_parks_the_new_graph(monkeypatch):
    """A `_Deadlock` in the capture wait happens before the graph is appended anywhere in 0.2.4's first cut: the
    newly captured `CUDAGraph` must be parked BEFORE the wait, or the frame teardown destroys it on the stuck device
    (the 0.2.3 hang)."""
    made: list = []
    cuda = _GraphTorch(made)
    # the first capture's pre-wait event is ready; after that the capture wait never completes
    cuda._ready = lambda: cuda.events <= 1
    worker = _GraphWorker(SimpleNamespace(cuda=cuda))
    concurrency._STREAMS.clear()
    concurrency._STUCK.clear()
    try:
        out = concurrency._graph_test(worker, None, {"id": "s0"}, [1, 2], [1, 2], 1 << 20, {}, "allclose", None, 1,
                                      hang_s=0.05)
        assert out["timed_out"] is True and out["stage"] == "graph_capture"
        assert made and {id(graph) for graph in made} <= _held_ids(concurrency._STUCK), \
            "the graph created before the deadlocked capture wait is parked"
    finally:
        concurrency._STUCK.clear()
        concurrency._STREAMS.clear()


def test_a_deadlock_in_the_pool_wrap_capture_wait_parks_the_new_graph(monkeypatch):
    made: list = []
    torch = SimpleNamespace(cuda=_GraphTorch(made, ready=False))
    worker = _GraphWorker(torch)
    concurrency._STREAMS.clear()
    concurrency._STUCK.clear()
    try:
        out = concurrency._pool_wrap(worker, None, {"id": "s0"}, [1], [1], 1 << 20, {}, "allclose", None,
                                     hang_s=0.05)
        assert out["timed_out"] is True and out["stage"] == "pool_wrap_capture"
        assert made and {id(graph) for graph in made} <= _held_ids(concurrency._STUCK)
    finally:
        concurrency._STUCK.clear()
        concurrency._STREAMS.clear()


def test_a_pool_reuse_replay_timeout_records_hang_s_and_its_own_wait(monkeypatch):
    """A pool-reuse timeout (after the 8 two-graph rounds passed) names its stage and carries the real hang_s and
    wait_s, not the passing rounds' wait; the graphs and buffers it made are parked."""
    made: list = []
    worker = _GraphWorker(SimpleNamespace(cuda=_GraphTorch(made)))
    calls = []

    def launch(*args, **kwargs):
        calls.append(1)
        if len(calls) <= 1:   # `replays=1`: the two-graph round passes, the pool-reuse replay times out
            return ({"background": None, "wait_s": 0.01, "timed_out": False}, True)
        return ({"background": None, "wait_s": 1.0, "timed_out": True}, False)

    monkeypatch.setattr(concurrency, "_sequential_on", lambda *args, **kwargs: {})
    monkeypatch.setattr(concurrency, "_parallel_launch", launch)
    monkeypatch.setattr(concurrency, "compare_outputs", lambda *args, **kwargs: {"ok": True, "worst": 0.0,
                                                                               "reason": ""})
    concurrency._STREAMS.clear()
    concurrency._STUCK.clear()
    try:
        out = concurrency._graph_test(worker, None, {"id": "s0"}, [1, 2], [1, 2], 1 << 20, {}, "allclose", None, 1,
                                      hang_s=5.0)
        assert out["timed_out"] is True and out["stage"] == "pool_reuse"
        assert out["hang_s"] == 5.0 and out["wait_s"] == 1.0, out
        assert out["max_wait_s"] == 1.0
        assert out["pool_reuse"]["timed_out"] is True and out["pool_reuse"]["hang_s"] == 5.0
        # graph A (made[0]) was freed after its reset while the device was healthy; graph B and graph C are live
        assert len(made) == 3 and {id(made[1]), id(made[2])} <= _held_ids(concurrency._STUCK)
    finally:
        concurrency._STUCK.clear()
        concurrency._STREAMS.clear()


def test_a_command_deadline_keeps_the_workers_phase_and_metrics_in_the_receipt(tmp_path):
    """The real path: `ProcessWorker.concurrency` raises a ProcessTimeout whose `.result` is the worker's timed-out
    record; `CandidateWorker._guard` wraps it in a WorkerFailed keeping the record's phase (`stage`), wait and
    pool-wrap fields; `Evaluation._concurrency_attempt` maps it to the candidate's concurrency_deadlock."""
    from flybench import processes, runner

    record = {"test": "graphs", "shape": "v0", "ok": False, "timed_out": True, "stage": "pool_wrap",
              "hang_s": 30.0, "wait_s": 30.0, "max_wait_s": 30.0, "round": 16, "rounds_ok": 8, "probe_s": 30.1,
              "pool_wrap": {"ran": True, "ok": False, "timed_out": True, "stage": "pool_wrap",
                            "captures": 17, "rounds": 16}}
    task = write_task(tmp_path, raw=task_json(id="toynorm.bf16.decode", exec_mode="cold-graph"))
    receipt, _, _ = run(task, workers={"candidate": {
        "concurrency_failure": "timeout", "concurrency_timeout_tests": ("graphs",),
        "concurrency_failure_result": record}})
    assert receipt.verdict == "incorrect" and receipt.reason.startswith("concurrency_deadlock")
    failed = receipt.checks["concurrency"]["sides"]["candidate"]["failed"]
    assert failed["stage"] == "pool_wrap" and failed["kind"] == "timeout"
    assert failed["wait_s"] == 30.0 and failed["command_s"] == float(task.settings["limits"]["call_s"]) + 30 + 120
    assert failed["pool_wrap"]["captures"] == 17 and failed["rounds_ok"] == 8
    graphs = receipt.checks["concurrency"]["sides"]["candidate"]["tests"]["v0"]["graphs"]
    assert graphs["stage"] == "pool_wrap" and graphs["failed"]["stage"] == "pool_wrap"

    # The handle itself: a timed-out reply becomes a ProcessTimeout carrying the record; `_guard` keeps its stage.
    worker = object.__new__(processes.ProcessWorker)
    worker.side = "candidate"
    worker._ask = lambda command, timeout_s: {"op": "concurrency", "ok": True, "concurrency": dict(record)}
    worker.child = SimpleNamespace(process=SimpleNamespace(pid=0), kill=lambda: None, deadline=None)
    real_dump = processes.dump_stacks
    processes.dump_stacks = lambda *a, **k: False
    try:
        with pytest.raises(processes.ProcessTimeout) as caught:
            worker.concurrency({"op": "concurrency", "test": "graphs"}, 450.0)
        assert caught.value.result["stage"] == "pool_wrap" and "pool_wrap" in str(caught.value)
        inner = SimpleNamespace(side="candidate",
                                concurrency=lambda command, timeout_s: worker.concurrency(command, timeout_s))
        guarded = runner.CandidateWorker(lambda: inner)
        with pytest.raises(evaluate.WorkerFailed) as failed_guard:
            guarded.concurrency({"op": "concurrency", "test": "graphs"}, 450.0)
        assert failed_guard.value.kind == "timeout"
        assert failed_guard.value.diagnostic["result"]["stage"] == "pool_wrap"
        assert failed_guard.value.diagnostic["result"]["rounds_ok"] == 8
    finally:
        processes.dump_stacks = real_dump


def test_an_evaluation_deadline_from_a_worker_is_never_a_candidate_verdict(tmp_path):
    """`--deadline-s` / `Setup.deadline` expiring inside a worker command is a run-level deadline (D7): the exception
    passes through `_guard`, `_concurrency_attempt` and `Evaluation.measure` instead of becoming `incorrect`
    (`concurrency_deadlock`) or `compile_failed`."""
    from flybench import processes

    for where in ("prepare", "concurrency"):
        task = write_task(tmp_path / where, raw=task_json(id="toynorm.bf16.decode", exec_mode="cold-graph"))
        with pytest.raises(processes.EvaluationDeadline):
            run(task, workers={"candidate": {"evaluation_deadline_in": where}})
    assert not issubclass(processes.EvaluationDeadline, Exception)


def test_an_parallel_launch_exception_releases_the_background_and_parks_its_buffers(monkeypatch):
    """A candidate launch that raises after the background kernel started must not leave the >100 s background
    spinning over freed buffers: the stop flag is set on the control stream, the buffers are parked, and the error
    propagates."""
    class _T:
        def __init__(self, n=0):
            self.n = n
            self.copies = 0

        def data_ptr(self):
            return 1234

        def copy_(self, other, non_blocking=False):
            self.copies += 1

    made = []

    class _Cuda:
        def Event(self):
            e = _Event(True)
            made.append(e)
            return e

        def Stream(self):
            return object()

        def stream(self, s):
            return contextlib.nullcontext()

        def current_stream(self):
            return object()

    torch = SimpleNamespace(zero_like=lambda *a, **k: None, cuda=_Cuda())
    torch.zeros = lambda *a, **k: _T()
    torch.ones = lambda *a, **k: _T()
    torch.float32 = torch.int32 = object()
    fake_flyc = SimpleNamespace(from_c_void_p=lambda *a: None)
    fake_fx = SimpleNamespace(Float32=object(), Int32=object())
    monkeypatch.setattr(concurrency, "background_blocks",
                        lambda *a, **k: {"blocks": 1, "level": "strict", "xcds": 8})
    monkeypatch.setattr(concurrency, "_background_launch",
                        lambda: (fake_flyc, fake_fx, lambda *a, **k: None, lambda *a, **k: None))
    worker = SimpleNamespace(torch=torch, device="cpu")
    concurrency._STREAMS.clear()
    concurrency._STUCK.clear()

    class _Stream:
        def wait_event(self, event):
            return None

    def launch(index, stream):
        if index == 1:
            raise RuntimeError("candidate launch failed")

    try:
        with pytest.raises(RuntimeError, match="candidate launch failed"):
            concurrency._parallel_launch(worker, [_Stream(), _Stream()], launch, fraction=0.5, hang_s=0.05)
        assert concurrency._STUCK, "the background's buffers are parked"
        assert any(getattr(x, "copies", 0) >= 1 for x in concurrency._STUCK[0] if hasattr(x, "copies")), \
            "the background stop flag was set"
    finally:
        concurrency._STUCK.clear()
        concurrency._STREAMS.clear()


def test_a_deadlock_waiting_for_input_generation_before_a_batch_is_a_timed_out_phase(monkeypatch):
    """`run()` answers `timed_out` with the phase when `_parallel_launch`'s wait for the harness input generation
    (the default stream before the batch) deadlocks: a candidate kernel left on the default stream must be a
    timed-out phase with the worker killed and the device probed, not an unhandled error escaping the worker."""
    made: list = []
    torch = SimpleNamespace(cuda=_GraphTorch(made))
    worker = _GraphWorker(torch)
    worker.prepared = {"s0": object()}
    monkeypatch.setattr(concurrency, "_sequential_on", lambda *args, **kwargs: {})
    monkeypatch.setattr(concurrency, "_parallel_launch",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            concurrency._Deadlock("background_setup", 0.05, 5.0)))
    concurrency._STUCK.clear()
    try:
        out = concurrency.run(worker, {"test": "streams", "shape": {"id": "s0"}, "seeds": [1, 2, 3],
                                       "sample_seeds": [1, 2, 3], "hang_s": 5.0, "full_limit": 1 << 20}, None)
        assert out["ok"] is False and out["timed_out"] is True
        assert out["stage"] == "background_setup" and out["hang_s"] == 5.0
        assert concurrency._STUCK, "the baselines are parked"
    finally:
        concurrency._STUCK.clear()


def test_a_deadlock_left_on_the_default_stream_is_caught_when_the_background_is_released(monkeypatch):
    """A candidate launcher that ignores the stream it is given leaves its kernel on the default stream: the events
    on the candidate streams complete at once, so `_parallel_launch` polls the default stream's own event (and the
    gate stream's stop copy) too and returns False at hang_s instead of letting the comparison block in a blocking
    `.cpu()`/`.item()` copy past hang_s."""
    class _T:
        def data_ptr(self):
            return 4096

        def copy_(self, other, non_blocking=False):
            pass

    class _Stream:
        def wait_event(self, event):
            return None

    class _Cuda:
        def __init__(self):
            self.events = 0

        def Event(self):
            self.events += 1
            # 1 background_setup, 2 bg_done, 3 gate (blocker), 4-5 the two candidate streams' finished events,
            # 6 the default stream's event (in `finished`, the one that never completes: the candidate left its
            # kernel on the default stream). Events 7 (gate_done) and 8 (default_done) are never reached.
            return _Event(self.events != 6)

        def Stream(self):
            return _Stream()

        def stream(self, s):
            return contextlib.nullcontext()

        def current_stream(self):
            return object()

    cuda = _Cuda()
    torch = SimpleNamespace(cuda=cuda, float32=object(), int32=object())
    torch.zeros = lambda *a, **k: _T()
    torch.ones = lambda *a, **k: _T()
    fake_flyc = SimpleNamespace(from_c_void_p=lambda *a: None)
    fake_fx = SimpleNamespace(Float32=object(), Int32=object())
    monkeypatch.setattr(concurrency, "background_blocks", lambda *a, **k: {"blocks": 1, "level": "strict",
                                                                          "xcds": 8})
    monkeypatch.setattr(concurrency, "_background_launch",
                        lambda: (fake_flyc, fake_fx, lambda *a, **k: None, lambda *a, **k: None))
    worker = SimpleNamespace(torch=torch, device="cpu")
    concurrency._STREAMS.clear()
    concurrency._STUCK.clear()
    try:
        meta, ok = concurrency._parallel_launch(worker, [_Stream(), _Stream()], lambda index, stream: None,
                                                fraction=0.5, hang_s=0.05)
        assert ok is False and meta["timed_out"] is True, meta
    finally:
        concurrency._STUCK.clear()
        concurrency._STREAMS.clear()


def test_a_deadline_expiry_while_stopping_a_lane_is_not_swallowed_and_keeps_a_verdict_unwinding(tmp_path):
    """`Evaluation._end`/`_stop` propagate an `EvaluationDeadline` that fires while a lane stops (so `--deadline-s`
    during teardown is a run-level deadline, not a later trace/device failure), but never replace an exception that
    is already unwinding (an `incorrect` verdict keeps its receipt)."""
    from flybench import evaluate, processes

    class _Worker:
        def __init__(self, exc):
            self.exc = exc
            self.harness_windows = ()

        def stop(self):
            raise self.exc

    lane = SimpleNamespace(side="candidate", worker=_Worker(processes.EvaluationDeadline("late deadline")))
    with pytest.raises(processes.EvaluationDeadline):
        evaluate.Evaluation._end(lane)
    with pytest.raises(processes.EvaluationDeadline):
        evaluate.Evaluation._stop([lane])

    # unwinding another error: the deadline is raised inside the finally while that error is in flight, so the
    # original must win (it keeps its receipt)
    def finish():
        try:
            raise RuntimeError("verdict")
        finally:
            evaluate.Evaluation._end(lane)

    with pytest.raises(RuntimeError, match="verdict"):
        finish()

    def finish_stop():
        try:
            raise RuntimeError("verdict")
        finally:
            evaluate.Evaluation._stop([lane])

    with pytest.raises(RuntimeError, match="verdict"):
        finish_stop()


def test_device_health_past_the_evaluation_deadline_is_a_deadline_not_a_gpu_failure(tmp_path, monkeypatch):
    """`runner.device_health_probe`: a probe started past `Setup.deadline` raises `EvaluationDeadline`; a probe cut
    short by the deadline that then times out is the deadline too (never a `device_health` GPU failure, which
    would be an official unscorable blaming the card)."""
    import time as clock

    from flybench import concurrency, processes, runner

    class _Setup:
        python = "python3"
        scratch = tmp_path
        deadline = None
        card = 0
        devices = None

    setup = _Setup()
    setup.deadline = clock.time() - 1.0
    called = []
    monkeypatch.setattr(concurrency, "device_health", lambda *a, **k: called.append(1) or {"checked": True, "ok": True})
    with pytest.raises(processes.EvaluationDeadline):
        runner.device_health_probe(setup, tmp_path)
    assert not called, "a probe past the deadline never starts"

    setup.deadline = clock.time() + 2.0
    monkeypatch.setattr(concurrency, "device_health", lambda *a, **k: {"checked": True, "ok": False,
                                                                     "timed_out": True, "reason": "slow"})
    with pytest.raises(processes.EvaluationDeadline):
        runner.device_health_probe(setup, tmp_path)

    # a probe with room to finish that reports a real GPU failure stays a GPU failure
    setup.deadline = None
    monkeypatch.setattr(concurrency, "device_health", lambda *a, **k: {"checked": True, "ok": False,
                                                                     "reason": "hip error"})
    assert runner.device_health_probe(setup, tmp_path)["ok"] is False


def test_a_bar_hang_in_validation_is_bar_unavailable(tmp_path):
    task = write_task(tmp_path, bars={"v0": external(), "v1": {"bar": {"side": "launch", "set_by": "starting code"},
                                                               "launch": {}, "launch_from": "starter"}})
    receipt, _, _ = run(task, calibrate=True, replicas=True,
                        workers={"production": {"concurrency_failure": "timeout"}})
    assert receipt.verdict == "unscorable" and "bar_unavailable" in receipt.reason
    assert receipt.checks["bar_unavailable"]["side"] == "production"
    assert receipt.checks["concurrency"]["sides"]["production"]["failed"]["kind"] == "timeout"


class _Tensor:
    def __init__(self, value, shape=(2,)):
        self.value = list(value)
        self.shape = tuple(shape)


def test_a_tasks_own_check_gets_the_tasks_reference_not_the_sequential_selection():
    class Task:
        DECODED_OUTPUTS = ()

        def reference(self, inputs, shape):
            return {"indices": _Tensor([10.0, 9.0])}      # topk: the reference holds the top-k values

        def check(self, name, got, ref, tolerance, inputs, shape):
            assert ref.value == [10.0, 9.0], "check is given the reference, not the sequential indices"
            ok = got.value == [0, 1]
            return {"ok": ok, "reason": "" if ok else "wrong selection", "worst": 0.0}

    class Oracle:
        def compare(self, torch, out, ref, metric, tolerance, *, check=None, limit=None):
            return check(out, ref)

    task = Task()
    sequential = {"indices": _Tensor([1, 0])}               # a different (equally valid) tie-free selection
    concurrent = {"indices": _Tensor([0, 1])}
    ok = concurrency.compare_outputs(None, Oracle(), task, {}, {}, {}, "exact", sequential, concurrent)
    assert ok["ok"] is True
    bad = concurrency.compare_outputs(None, Oracle(), task, {}, {}, {}, "exact", sequential,
                                      {"indices": _Tensor([5, 6])})
    assert bad["ok"] is False and "wrong selection" in bad["reason"]


def test_a_bound_task_compares_the_concurrent_output_with_the_sequential_output():
    seen = {}

    class Task:
        def bound(self, name, reference, tolerance, inputs, shape):
            seen["bound"] = reference
            return 0.5

    class Oracle:
        def compare(self, torch, out, ref, metric, tolerance, *, limit=None, check=None):
            seen["compare"] = (out.value, ref.value, limit, metric, tolerance)
            return {"ok": out.value == ref.value, "worst": 0.0 if out.value == ref.value else 1.0}

    sequential = {"c": _Tensor([1.0, 2.0])}
    concurrent = {"c": _Tensor([1.0, 2.0])}
    ok = concurrency.compare_outputs(None, Oracle(), Task(), {}, {}, 0.1, "task", sequential, concurrent)
    assert ok["ok"] is True
    assert seen["bound"].value == [1.0, 2.0] and seen["compare"][0] == [1.0, 2.0]


def test_the_runner_worker_proxy_forwards_the_concurrency_command():
    from flybench import runner

    class Inner:
        side = "candidate"

        def concurrency(self, command, timeout_s):
            return {"concurrency": {"test": command["test"], "timeout": timeout_s}}

    proxy = runner.CandidateWorker(Inner)
    assert proxy.concurrency({"op": "concurrency", "test": "streams"}, 30.0)["concurrency"] == {
        "test": "streams", "timeout": 30.0}


def test_a_scored_evaluation_gates_the_candidate_only(tmp_path):
    task = write_task(tmp_path, bars={"v0": external(), "v1": LAUNCH})
    receipt, _, evaluation = run(task)
    assert receipt.verdict == "scored"
    assert set(receipt.checks["concurrency"]["sides"]) == {"candidate"}
    production = _concurrency_side(evaluation, "production")
    assert production is None


# ---- synthetic FlyDSL kernels through the real evaluator (an MI355X with rocprofv3 and FlyDSL) -----------------------
#
# The kernels live in a minimal FlyDSL tree (`kernels/synth/gate.py`), with a tiny task layer beside them. Every case
# is a real evaluation: correctness pass, then the concurrency gate (3 streams at the critical shape, 2 graphs on 2
# streams replayed 8 rounds, and — when the source/ISA scan flags the kernel — the partial-residency stress), then
# timing. `hang_s` is lowered to 6 s in these tests (the rule's default is 30 s) so a deadlock is reported promptly.

SYNTH_GATE_PREAMBLE = r"""
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu

_COUNTER = None


def _counter(device):
    '''The module-level counter shared across launches (the hazard the 3-stream test exists to catch).'''
    global _COUNTER
    if _COUNTER is None:
        _COUNTER = torch.zeros(1, dtype=torch.int32, device=device)
    return _COUNTER


def reset(device):
    _counter(device).zero_()
"""

SYNTH_KERNELS = {
    "copy": r"""
@flyc.kernel
def copy_kernel(A: fx.Pointer, C: fx.Pointer, n: fx.Int32, grid: fx.Int32, block_dim: fx.Constexpr[int]):
    idx = fx.block_idx.x * block_dim + fx.thread_idx.x
    if idx < n:
        (C + idx + 1).store((A + idx).load() + fx.Float32(1.0))
    if idx == 0:
        (C + 0).store(grid.to(fx.Float32))


@flyc.jit
def copy_launch(A: fx.Pointer, C: fx.Pointer, n: fx.Int32, grid: fx.Int32, block_dim: fx.Constexpr[int],
                stream: fx.Stream = fx.Stream(None)):
    copy_kernel(A, C, n, grid, block_dim).launch(
        grid=((n + block_dim - 1) // block_dim, 1, 1), block=(block_dim, 1, 1), stream=stream)
""",
    "counter": r"""
@flyc.kernel
def counter_kernel(A: fx.Pointer, C: fx.Pointer, Counter: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                   block_dim: fx.Constexpr[int]):
    idx = fx.block_idx.x * block_dim + fx.thread_idx.x
    if fx.thread_idx.x == 0:
        slot = fx.atomic_add(Counter, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
        if slot == grid - 1:
            (C + 0).store(grid.to(fx.Float32))
    if idx < n:
        (C + idx + 1).store((A + idx).load() + fx.Float32(1.0))


@flyc.jit
def counter_launch(A: fx.Pointer, C: fx.Pointer, Counter: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                   block_dim: fx.Constexpr[int], stream: fx.Stream = fx.Stream(None)):
    counter_kernel(A, C, Counter, n, grid, block_dim).launch(
        grid=((n + block_dim - 1) // block_dim, 1, 1), block=(block_dim, 1, 1), stream=stream)
""",
    "barrier": r"""
@flyc.kernel
def barrier_kernel(A: fx.Pointer, C: fx.Pointer, Sync: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                   block_dim: fx.Constexpr[int]):
    '''A grid barrier: every CTA increments the counter and spins until all `grid` CTAs arrived. Deadlocks when
    the launch cannot be fully resident (the partial-residency stress).'''
    idx = fx.block_idx.x * block_dim + fx.thread_idx.x
    if fx.thread_idx.x == 0:
        fx.atomic_add(Sync, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
        cur = fx.generic_load(Sync, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire,
                              syncscope=fx.rocdl.SyncScope.Agent)
        while cur < grid:
            cur = fx.generic_load(Sync, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire,
                                  syncscope=fx.rocdl.SyncScope.Agent)
        if fx.block_idx.x == 0:
            (C + 0).store(grid.to(fx.Float32))
    gpu.barrier()
    if idx < n:
        (C + idx + 1).store((A + idx).load() + fx.Float32(1.0))


@flyc.jit
def barrier_launch(A: fx.Pointer, C: fx.Pointer, Sync: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                   block_dim: fx.Constexpr[int], stream: fx.Stream = fx.Stream(None)):
    barrier_kernel(A, C, Sync, n, grid, block_dim).launch(
        grid=((n + block_dim - 1) // block_dim, 1, 1), block=(block_dim, 1, 1), stream=stream)
""",
    "barriersmall": r"""
@flyc.kernel(known_block_size=[256, 1, 1])
def barriersmall_kernel(A: fx.Pointer, C: fx.Pointer, Sync: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                         block_dim: fx.Constexpr[int]):
    '''A 256-thread grid barrier with 0 LDS: occupancy 8 CTAs per CU, so the 0.2.1 1024-thread background
    leaves room for all of a 480-CTA grid (3 x 480 <= 1536 free slots); an occupancy-sized background leaves
    59 * 8 = 472 < 480 slots and the barrier deadlocks.'''
    idx = fx.block_idx.x * block_dim + fx.thread_idx.x
    if fx.thread_idx.x == 0:
        fx.atomic_add(Sync, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
        cur = fx.generic_load(Sync, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire,
                              syncscope=fx.rocdl.SyncScope.Agent)
        while cur < grid:
            cur = fx.generic_load(Sync, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire,
                                  syncscope=fx.rocdl.SyncScope.Agent)
        if fx.block_idx.x == 0:
            (C + 0).store(grid.to(fx.Float32))
    gpu.barrier()
    if idx < n:
        (C + idx + 1).store((A + idx).load() + fx.Float32(1.0))


@flyc.jit
def barriersmall_launch(A: fx.Pointer, C: fx.Pointer, Sync: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                         block_dim: fx.Constexpr[int], stream: fx.Stream = fx.Stream(None)):
    barriersmall_kernel(A, C, Sync, n, grid, block_dim).launch(
        grid=((n + block_dim - 1) // block_dim, 1, 1), block=(block_dim, 1, 1), stream=stream)
""",
    "once": r"""
@flyc.kernel
def once_kernel(A: fx.Pointer, C: fx.Pointer, State: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                block_dim: fx.Constexpr[int]):
    '''Writes the output only on the first launch on this State buffer (State[0] is the done flag, State[1] the
    arrival counter; the flag is set by the last CTA, so every CTA of the first launch still reads 0 and writes
    whatever the residency). A graph replay reuses the captured State (already 1) and skips its write, so a replay
    compared against a stale, unpoisoned output would pass. Note the read of State[0] must happen before the
    counter store, so every CTA of the launch sees the same flag.'''
    idx = fx.block_idx.x * block_dim + fx.thread_idx.x
    flag = fx.generic_load(State, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire)
    if flag == 0:
        if idx < n:
            (C + idx + 1).store((A + idx).load() + fx.Float32(1.0))
        if idx == 0:
            (C + 0).store(grid.to(fx.Float32))
        if fx.thread_idx.x == 0:
            seen = fx.atomic_add(State + 1, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
            if seen == grid - 1:
                fx.generic_store(State, fx.Int32(1), syncscope="agent", memory_order=fx.AtomicOrdering.Monotonic)


@flyc.jit
def once_launch(A: fx.Pointer, C: fx.Pointer, State: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                block_dim: fx.Constexpr[int], stream: fx.Stream = fx.Stream(None)):
    once_kernel(A, C, State, n, grid, block_dim).launch(
        grid=((n + block_dim - 1) // block_dim, 1, 1), block=(block_dim, 1, 1), stream=stream)
""",
    "ticket": r"""
@flyc.kernel
def ticket_kernel(A: fx.Pointer, C: fx.Pointer, Sync: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                  block_dim: fx.Constexpr[int]):
    '''Dynamic tickets: a CTA takes a ticket at entry and waits only for the CTA serving that ticket; the waited-on
    CTAs never wait. Deadlock-free under partial residency (the CTAs that got tickets are resident).'''
    bid = fx.block_idx.x
    idx = bid * block_dim + fx.thread_idx.x
    Next = Sync
    Serving = Sync + 1
    if fx.thread_idx.x == 0:
        ticket = fx.atomic_add(Next, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
        cur = fx.generic_load(Serving, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire,
                              syncscope=fx.rocdl.SyncScope.Agent)
        while cur != ticket:
            cur = fx.generic_load(Serving, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire,
                                  syncscope=fx.rocdl.SyncScope.Agent)
        if ticket == grid - 1:
            (C + 0).store(grid.to(fx.Float32))
    gpu.barrier()
    if idx < n:
        (C + idx + 1).store((A + idx).load() + fx.Float32(1.0))
    gpu.barrier()
    if fx.thread_idx.x == 0:
        fx.atomic_add(Serving, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)


@flyc.jit
def ticket_launch(A: fx.Pointer, C: fx.Pointer, Sync: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                  block_dim: fx.Constexpr[int], stream: fx.Stream = fx.Stream(None)):
    ticket_kernel(A, C, Sync, n, grid, block_dim).launch(
        grid=((n + block_dim - 1) // block_dim, 1, 1), block=(block_dim, 1, 1), stream=stream)
""",
    "ring": r"""
_RING = []
_RING_NEXT = [0]
_RING_SLOTS = 4


def _ring_counter(device):
    '''A ring of counter slots picked per call: a fixed cross-call pool, the hazard the pool-wrap probe exists to
    catch (a candidate that bakes the ring's next slot into each captured graph).'''
    while len(_RING) < _RING_SLOTS:
        _RING.append(torch.zeros(1, dtype=torch.int32, device=device))
    slot = _RING_NEXT[0] % _RING_SLOTS
    _RING_NEXT[0] += 1
    return _RING[slot]


def _fresh_counter(device):
    '''A counter allocated per call (inside the capture for a graph): per-call scratch, like production's own.'''
    return torch.zeros(1, dtype=torch.int32, device=device)


@flyc.kernel
def ring_kernel(A: fx.Pointer, C: fx.Pointer, Counter: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                block_dim: fx.Constexpr[int]):
    '''Each CTA takes an arrival number from the call's counter slot and writes it at the output index it selects:
    one call's arrivals 0..grid-1 write C[j] = j whatever the counter's starting value, while two calls sharing
    the slot interleave and leave gaps (poisoned) and duplicates.'''
    idx = fx.block_idx.x * block_dim + fx.thread_idx.x
    if fx.thread_idx.x == 0:
        arr = fx.atomic_add(Counter, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
        j = arr % grid
        (C + j).store(j.to(fx.Float32))
    if idx < n:
        (C + grid + idx).store((A + idx).load() + fx.Float32(1.0))


@flyc.jit
def ring_launch(A: fx.Pointer, C: fx.Pointer, Counter: fx.Pointer, n: fx.Int32, grid: fx.Int32,
                block_dim: fx.Constexpr[int], stream: fx.Stream = fx.Stream(None)):
    ring_kernel(A, C, Counter, n, grid, block_dim).launch(
        grid=((n + block_dim - 1) // block_dim, 1, 1), block=(block_dim, 1, 1), stream=stream)
""",
}

SYNTH_BUILD = r"""

def build(mode, block_dim):
    def launch(x_ptr, out_ptr, n, sync_ptr, stream=None):
        a = flyc.from_c_void_p(fx.Float32, int(x_ptr))
        c = flyc.from_c_void_p(fx.Float32, int(out_ptr))
        grid = (int(n) + block_dim - 1) // block_dim
        if mode == "copy":
            copy_launch(a, c, int(n), grid, block_dim, stream=stream)
        elif mode == "counter":
            counter = _counter(torch.device("cuda"))
            counter_launch(a, c, flyc.from_c_void_p(fx.Int32, int(counter.data_ptr())), int(n), grid, block_dim,
                           stream=stream)
        elif mode == "barrier":
            barrier_launch(a, c, flyc.from_c_void_p(fx.Int32, int(sync_ptr)), int(n), grid, block_dim, stream=stream)
        elif mode == "barriersmall":
            barriersmall_launch(a, c, flyc.from_c_void_p(fx.Int32, int(sync_ptr)), int(n), grid, block_dim,
                                 stream=stream)
        elif mode == "once":
            once_launch(a, c, flyc.from_c_void_p(fx.Int32, int(sync_ptr)), int(n), grid, block_dim, stream=stream)
        elif mode == "ticket":
            ticket_launch(a, c, flyc.from_c_void_p(fx.Int32, int(sync_ptr)), int(n), grid, block_dim, stream=stream)
        elif mode in ("ring", "fresh"):
            counter = _ring_counter(torch.device("cuda")) if mode == "ring" else _fresh_counter(
                torch.device("cuda"))
            ring_launch(a, c, flyc.from_c_void_p(fx.Int32, int(counter.data_ptr())), int(n), grid, block_dim,
                        stream=stream)
        elif mode == "spinring":
            slot, token = _spinring_slot(torch.device("cuda"))
            spinring_launch(a, c, flyc.from_c_void_p(fx.Int32, int(slot.data_ptr())), int(token), int(n), grid,
                            block_dim, stream=stream)
        elif mode == "baselinehang":
            flag, token = _baselinehang_token(torch.device("cuda"), stream)
            baselinehang_launch(a, c, flyc.from_c_void_p(fx.Int32, int(flag.data_ptr())), int(token), int(n), grid,
                                block_dim, stream=stream)
        else:
            raise ValueError(mode)
    return launch
"""


#: A kernel that passes every correctness, timing and build call and hangs the gate's first call (a sequential
#: baseline): every CTA waits for a flag word to equal this call's token. The concurrency worker process
#: (`env/candidate-2000`, `evaluate.CONCURRENCY_LANE`) builds the shape once (`worker._build` runs one call), then
#: the gate's sequential baseline is its second call: token 2 (never written), so it spins forever. Every other
#: worker (correctness `candidate-0`, timing `candidate-1`, the bars) and the build call get token 1 (the flag's
#: initial value). Proves the gate's sequential baselines are polled at hang_s.
SYNTH_KERNELS["baselinehang"] = r"""
_BH_CALLS = [0]


def _baselinehang_token(device, stream=None):
    '''The flag word and this call's token: 1 outside the gate worker and for its build call, 2 for the gate's
    sequential baseline (the concurrency worker's second call), which then never finishes.'''
    import os
    _BH_CALLS[0] += 1
    flag = torch.ones(1, dtype=torch.int32, device=device)
    gate_worker = os.path.basename(os.getcwd()) == "candidate-2000"
    return flag, (2 if gate_worker and _BH_CALLS[0] >= 2 else 1)


@flyc.kernel
def baselinehang_kernel(A: fx.Pointer, C: fx.Pointer, Flag: fx.Pointer, token: fx.Int32, n: fx.Int32,
                        grid: fx.Int32, block_dim: fx.Constexpr[int]):
    '''Spin until the flag reads this call's token: the correctness, build and timing calls pass (token 1), the
    gate's sequential baseline (token 2 in the concurrency worker) never finishes.'''
    idx = fx.block_idx.x * block_dim + fx.thread_idx.x
    if fx.thread_idx.x == 0:
        cur = fx.generic_load(Flag, dtype=fx.Int32, volatile=True, syncscope="agent",
                              memory_order=fx.AtomicOrdering.Acquire)
        while cur != token:
            fx.rocdl.s_sleep(1)
            cur = fx.generic_load(Flag, dtype=fx.Int32, volatile=True, syncscope="agent",
                                  memory_order=fx.AtomicOrdering.Acquire)
        (C + fx.block_idx.x).store(fx.block_idx.x.to(fx.Float32))
    if idx < n:
        (C + grid + idx).store((A + idx).load() + fx.Float32(1.0))


@flyc.jit
def baselinehang_launch(A: fx.Pointer, C: fx.Pointer, Flag: fx.Pointer, token: fx.Int32, n: fx.Int32,
                        grid: fx.Int32, block_dim: fx.Constexpr[int], stream: fx.Stream = fx.Stream(None)):
    baselinehang_kernel(A, C, Flag, token, n, grid, block_dim).launch(
        grid=((n + block_dim - 1) // block_dim, 1, 1), block=(block_dim, 1, 1), stream=stream)
"""

#: Modes that share one kernel source: `fresh` allocates its counter per call, `ring` takes the next slot of a
#: fixed 4-slot ring (the same kernel).
SYNTH_KERNELS["fresh"] = SYNTH_KERNELS["ring"]

#: A spin-flag ring: per-call synchronization slots from a fixed 4-slot ring, each call publishing a token in its
#: slice and waiting until it reads its own token back. A call that runs alone passes (every CTA writes the same
#: token); two captured graphs that share a slot overwrite each other's token and the loser spins forever. This is
#: the hazard the pool-wrap probe exists to catch (a 32/64/128-slot ring of spin-flag slices, like the candidate
#: patch that hung the 0.2.3 evaluator in its graph teardown).
SYNTH_KERNELS["spinring"] = r"""
_SPIN_RING = []
_SPIN_NEXT = [0]
_SPIN_TOKEN = [0]
_SPIN_SLOTS = 4


def _spinring_slot(device):
    '''The next slot of a fixed 4-slot ring of flag words, and this call's token.'''
    while len(_SPIN_RING) < _SPIN_SLOTS:
        _SPIN_RING.append(torch.zeros(1, dtype=torch.int32, device=device))
    slot = _SPIN_RING[_SPIN_NEXT[0] % _SPIN_SLOTS]
    _SPIN_NEXT[0] += 1
    _SPIN_TOKEN[0] += 1
    return slot, _SPIN_TOKEN[0]


@flyc.kernel
def spinring_kernel(A: fx.Pointer, C: fx.Pointer, Flag: fx.Pointer, token: fx.Int32, n: fx.Int32,
                    grid: fx.Int32, block_dim: fx.Constexpr[int]):
    '''Publish this call's token in the ring slice and wait until it reads the token back, twice: a single call
    passes (all CTAs write the same token), two calls sharing the slice overwrite each other and one spins forever.'''
    idx = fx.block_idx.x * block_dim + fx.thread_idx.x
    if fx.thread_idx.x == 0:
        fx.generic_store(Flag, token, syncscope="agent", memory_order=fx.AtomicOrdering.Monotonic)
        phase = fx.Int32(0)
        while phase < 2:
            cur = fx.generic_load(Flag, dtype=fx.Int32, volatile=True, syncscope="agent",
                                  memory_order=fx.AtomicOrdering.Acquire)
            while cur != token:
                fx.rocdl.s_sleep(1)
                cur = fx.generic_load(Flag, dtype=fx.Int32, volatile=True, syncscope="agent",
                                      memory_order=fx.AtomicOrdering.Acquire)
            i = fx.Int32(0)
            while i < 100000:
                fx.rocdl.s_sleep(1)
                i = i + fx.Int32(1)
            phase = phase + fx.Int32(1)
        (C + fx.block_idx.x).store(fx.block_idx.x.to(fx.Float32))
    if idx < n:
        (C + grid + idx).store((A + idx).load() + fx.Float32(1.0))


@flyc.jit
def spinring_launch(A: fx.Pointer, C: fx.Pointer, Flag: fx.Pointer, token: fx.Int32, n: fx.Int32, grid: fx.Int32,
                    block_dim: fx.Constexpr[int], stream: fx.Stream = fx.Stream(None)):
    spinring_kernel(A, C, Flag, token, n, grid, block_dim).launch(
        grid=((n + block_dim - 1) // block_dim, 1, 1), block=(block_dim, 1, 1), stream=stream)
"""


def _gate_source(*modes: str) -> str:
    """The synthetic kernel module with only the named modes' kernels: a correct kernel's file must not carry a spin
    wait the source scan would flag."""
    return SYNTH_GATE_PREAMBLE + "".join(SYNTH_KERNELS[mode] for mode in modes) + SYNTH_BUILD

SYNTH_TASK_PY = r'''
import time

import torch

BLOCK_DIM = 1024


def block_dim(shape):
    return 256 if str(shape.get("mode", "copy")) == "barriersmall" else BLOCK_DIM


def output_specs(shape):
    n = int(shape["N"])
    if str(shape.get("mode", "copy")) in ("ring", "fresh", "spinring", "baselinehang"):
        grid = (n + block_dim(shape) - 1) // block_dim(shape)
        return {"out": ((grid + n,), torch.float32)}
    return {"out": ((n + 1,), torch.float32)}


def make_inputs(shape, seed, device):
    # `sleep_s` models a task whose input draw is slow (the harness's own work, not a call): the gate's hang_s must
    # bound every wait on candidate work, so a slow draw is not a deadlock (F6).
    if float(shape.get("sleep_s") or 0.0) > 0:
        time.sleep(float(shape["sleep_s"]))
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((int(shape["N"]),), generator=gen, device=device, dtype=torch.float32)
    inputs = {"x": x.contiguous()}
    mode = str(shape.get("mode", "copy"))
    if mode == "counter":
        from kernels.synth import gate
        gate.reset(device)
    elif mode in ("barrier", "barriersmall", "ticket"):
        inputs["sync"] = torch.zeros(2, dtype=torch.int32, device=device)
    elif mode == "once":
        inputs["sync"] = torch.zeros(2, dtype=torch.int32, device=device)
    return inputs


def reference(inputs, shape):
    n = int(shape["N"])
    x = inputs["x"]
    grid = (n + block_dim(shape) - 1) // block_dim(shape)
    if str(shape.get("mode", "copy")) in ("ring", "fresh"):
        out = torch.empty((grid + n,), dtype=torch.float32, device=x.device)
        out[:grid] = torch.arange(grid, dtype=torch.float32, device=x.device)
        out[grid:] = x + 1.0
        return {"out": out}
    if str(shape.get("mode", "copy")) in ("spinring", "baselinehang"):
        # a flag wait and a plain copy: C[j] = j for the grid's CTAs and C[grid:] = x + 1
        out = torch.empty((grid + n,), dtype=torch.float32, device=x.device)
        out[:grid] = torch.arange(grid, dtype=torch.float32, device=x.device)
        out[grid:] = x + 1.0
        return {"out": out}
    out = torch.empty((n + 1,), dtype=torch.float32, device=x.device)
    out[0] = float(grid)
    out[1:] = x + 1.0
    return {"out": out}


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(reference(inputs, shape)["out"])


def prepare(shape, inputs, outputs):
    from kernels.synth import gate
    return gate.build(str(shape.get("mode", "copy")), block_dim(shape))


def run(prepared, inputs, outputs, shape):
    sync = inputs.get("sync")
    prepared(inputs["x"].data_ptr(), outputs["out"].data_ptr(), int(shape["N"]),
             sync.data_ptr() if sync is not None else 0, stream=torch.cuda.current_stream())
'''

HANG_S = 6.0


def _gpu_ready() -> bool:
    try:
        import shutil
        if not (shutil.which("rocprofv3") or Path("/opt/rocm/bin/rocprofv3").is_file()):
            return False
        import torch
        if not torch.cuda.is_available():
            return False
        import flydsl  # noqa: F401
    except Exception:  # noqa: BLE001 - no torch, no GPU, no FlyDSL: the GPU tests skip
        return False
    return True


GPU = pytest.mark.skipif(not _gpu_ready(), reason="needs an MI355X GPU, rocprofv3 and the FlyDSL runtime")


def _synth_tree(tmp_path: Path, *modes: str) -> tuple[Path, str, bytes]:
    """A minimal FlyDSL tree at one commit, and a patch that adds a comment to the synthetic kernel file."""
    tree = tmp_path / "flydsl"
    gate = tree / "kernels" / "synth" / "gate.py"
    gate.parent.mkdir(parents=True)
    gate.write_text(_gate_source(*modes))
    env = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "flybench", "GIT_AUTHOR_EMAIL": "flybench@invalid",
           "GIT_COMMITTER_NAME": "flybench", "GIT_COMMITTER_EMAIL": "flybench@invalid"}
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "synth"]):
        subprocess.run(["git", *args], cwd=tree, env=env, check=True, capture_output=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tree, capture_output=True, text=True,
                         check=True).stdout.strip()
    gate.write_text(_gate_source(*modes) + "# flybench concurrency gate test patch\n")
    patch = subprocess.run(["git", "diff"], cwd=tree, capture_output=True, check=True).stdout
    subprocess.run(["git", "checkout", "--", "."], cwd=tree, check=True, capture_output=True)
    return tree, sha, patch


def _run_synthetic(tmp_path: Path, monkeypatch, *, mode: str, decode: bool = False, hang_s: float = HANG_S,
                   shapes: list[dict] | None = None):
    from flybench import runner

    shapes = shapes or [{"id": "s0", "N": 352 * 1024, "dtype": "f32", "mode": mode}]
    tree, sha, patch = _synth_tree(tmp_path, *dict.fromkeys(str(item.get("mode", mode)) for item in shapes))
    root = tmp_path / "root"
    task_id = f"synth{mode}.bf16.{'decode' if decode else 'prefill'}"
    directory = root / "tasks" / task_id
    directory.mkdir(parents=True)
    (root / "patches").mkdir()
    (root / "suite.json").write_text(json.dumps({
        "schema": "flybench.suite/1", "name": "flybench", "version": "test",
        "flydsl": {"version": "0.5.5", "commit": sha}, "hardware": {}, "image": None,
        "protocol": {"timing": {"pairs": 1, "max_calls": 3, "min_calls": 3},
                     "concurrency": {"hang_s": hang_s, "replays": 8}},
    }))
    (directory / "task.json").write_text(json.dumps({
        "schema": "flybench.task/1", "id": task_id, "title": f"synthetic {mode}", "family": "norm",
        "starter_origin": "upstream", "models": ["M1"],
        "entry": {"module": "kernels.synth.gate", "symbols": ["build"]},
        "editable": ["kernels/synth/gate.py"], "subtree": ["kernels/synth/"],
        "source_files": ["kernels/synth/gate.py"], "stock_patches": [], "requires": {},
        "tests": {"visible": ["tests/kernels/test_synth.py"], "expect": {"passed": 1, "skipped": 0}},
        "dtypes": ["f32"],
        "tolerance": {"metric": "allclose", "values": {"f32": {"atol": 0.02, "rtol": 0.004}},
                      "family": "other", "base": 0.01, "level": 0.02, "source": "synthetic concurrency test"},
        "exec_mode": "cold-graph" if decode else "cold-eager",
        "attribution": {"allowed_foreign": []},
        "shapes": {"visible": shapes, "timed": [item["id"] for item in shapes], "provenance": {}},
    }))
    (directory / "task.py").write_text(SYNTH_TASK_PY)
    (directory / "bars.json").write_text(json.dumps({
        "schema": "flybench.bars/1", "task": task_id,
        "shapes": {item["id"]: {"bar": {"side": "launch", "set_by": "starting code"}, "launch": {},
                                "launch_from": "starter"} for item in shapes}}))
    for name, value in {"FLYBENCH_ROOT": str(root), "FLYBENCH_FLYDSL": str(tree),
                        "FLYBENCH_PYTHON": sys.executable, "FLYBENCH_REPOSITORIES": str(tmp_path / "repos"),
                        "FLYBENCH_EXTERNALS": str(tmp_path / "externals")}.items():
        monkeypatch.setenv(name, value)
    suite = catalog.load_suite(root / "suite.json")
    task = catalog.load_task(task_id, root=root / "tasks", suite=suite)
    setup = runner.Setup(scratch=tmp_path / "scratch", flydsl=tree, patches=root / "patches",
                         repositories=tmp_path / "repos", externals=tmp_path / "externals",
                         python=sys.executable, card=0, tests=False)
    receipt, _observed = runner.evaluate_task(task, setup, patch)
    return receipt


@GPU
def test_a_correct_synthetic_kernel_passes_the_concurrency_gate(tmp_path, monkeypatch):
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="copy")
    assert receipt.verdict == "scored", receipt.reason
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    entry = side["tests"]["s0"]
    assert entry["streams"]["ok"] is True and entry["streams"]["calls"] == 3
    assert entry["graphs"]["applicable"] is False
    assert side["flagged"] is False and entry["stress"]["ran"] is False
    assert side["scan"]["source"]["ran"] is True and side["scan"]["isa"]["ran"] is True
    # The residency background was sized from the kernel's occupancy: free candidate slots below the 352-CTA grid.
    background = entry["streams"]["background"]
    assert background["occupancy"] and background["grid"] == 352
    assert background["free_slots"] < background["grid"]
    assert entry["streams"]["wait_s"] < 2.0 and entry["streams"]["setup_s"] >= 0.0
    assert side["occupancy"]["s0"] == background["occupancy"]


@GPU
def test_a_decode_kernel_passes_the_two_graph_and_pool_reuse_test(tmp_path, monkeypatch):
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="copy", decode=True)
    assert receipt.verdict == "scored", receipt.reason
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    graphs = side["tests"]["s0"]["graphs"]
    assert graphs["applicable"] is True and graphs["ok"] is True
    assert graphs["rounds_ok"] == 8 and graphs["pool_reuse"]["ok"] is True
    assert graphs["inputs_mutated"] is True and graphs["outputs_poisoned"] is True
    assert graphs["pool_reuse"]["reused"] is True, "the new capture reuses a freed address of graph A"
    assert graphs["pool_reuse"]["attempts"] >= 1
    assert graphs["background"]["occupancy"] and graphs["background"]["free_slots"] < 2 * 352
    assert side["tests"]["s0"]["streams"]["ok"] is True


@GPU
def test_a_module_level_counter_fails_the_three_stream_test(tmp_path, monkeypatch):
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="counter")
    assert receipt.verdict == "incorrect" and "concurrency_mismatch" in receipt.reason
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    assert side["tests"]["s0"]["streams"]["ok"] is False


@GPU
def test_a_spin_waiting_grid_barrier_cannot_pass_the_three_stream_test(tmp_path, monkeypatch):
    """A grid barrier needs every CTA resident; the occupancy-sized background leaves fewer than `grid` slots, so the
    barrier deadlocks in the 3-stream test already (0.2.1 let it pass there and only the stress killed it)."""
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="barrier", hang_s=HANG_S)
    assert receipt.verdict == "incorrect" and receipt.reason.startswith("concurrency_deadlock")
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    assert side["flagged"] is True and side["tests"]["s0"]["stress_planned"] is True
    assert side["failed"]["test"] == "streams" and side["failed"]["kind"] == "timeout"
    assert side["tests"]["s0"]["streams"]["ok"] is False
    assert receipt.checks["concurrency"]["device_health"]["ok"] is True


@GPU
def test_a_small_cta_grid_barrier_deadlocks_under_the_occupancy_background(tmp_path, monkeypatch):
    """F2: a 256-thread, 0-LDS kernel (occupancy 8 CTAs per CU) with a 480-CTA grid. The 0.2.1 background (128
    1024-thread CTAs, 0 LDS) leaves 1536 candidate slots, so 3 x 480 CTAs fit and the barrier passes; the
    occupancy-sized background leaves 59 * 8 = 472 < 480 slots and it deadlocks."""
    shapes = [{"id": "s0", "N": 480 * 256, "dtype": "f32", "mode": "barriersmall"}]
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="barriersmall", hang_s=HANG_S, shapes=shapes)
    assert receipt.verdict == "incorrect" and receipt.reason.startswith("concurrency_deadlock")
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    entry = side["tests"]["s0"]
    assert side["occupancy"]["s0"] == 8, "the 256-thread barrier is 8 CTAs per CU"
    assert side["failed"]["test"] == "streams" and side["failed"]["kind"] == "timeout"
    assert entry["streams"]["ok"] is False and entry["streams"]["timed_out"] is True
    assert side["grids"]["s0"] == 480


@GPU
def test_a_decode_kernel_that_skips_its_replay_writes_fails_the_graph_test(tmp_path, monkeypatch):
    """F4: a kernel that writes only on the first launch on its (captured) state buffer passes correctness and the
    3-stream test (fresh state per call) and skips every graph replay's write; the poisoned output and the mutated
    inputs make that a mismatch (0.2.1, with no poison or mutation, scored it)."""
    shapes = [{"id": "s0", "N": 352 * 1024, "dtype": "f32", "mode": "once"}]
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="once", decode=True, hang_s=HANG_S, shapes=shapes)
    assert receipt.verdict == "incorrect" and "concurrency_graph_mismatch" in receipt.reason
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    entry = side["tests"]["s0"]
    assert entry["streams"]["ok"] is True, "the 3-stream test gives each launch a fresh state buffer"
    assert entry["graphs"]["ok"] is False and entry["graphs"]["outputs_poisoned"] is True


@GPU
def test_the_gate_runs_the_small_shape_of_a_two_shape_task(tmp_path, monkeypatch):
    """F1: a barrier that only the small (smallest-grid) shape runs. The 0.2.1 gate ran the largest-grid shape
    alone and passed; the gate shapes include the phase's smallest and largest, so the small shape deadlocks."""
    shapes = [{"id": "s0", "N": 480 * 256, "dtype": "f32", "mode": "barriersmall"},
              {"id": "s1", "N": 2 * 1024 * 1024, "dtype": "f32", "mode": "copy"}]
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="barriersmall", hang_s=HANG_S, shapes=shapes)
    assert receipt.verdict == "incorrect" and receipt.reason.startswith("concurrency_deadlock")
    gate = receipt.checks["concurrency"]
    assert gate["shapes"] == ["s0", "s1"]
    side = gate["sides"]["candidate"]
    assert side["failed"]["shape"] == "s0" and side["failed"]["test"] == "streams"


@GPU
def test_a_slow_input_draw_is_not_a_deadlock(tmp_path, monkeypatch):
    """F6: hang_s bounds every wait on candidate work, not the harness setup. Every input draw sleeps 1.2 s, so the
    3-stream test's setup (3
    baselines + 3 concurrent inputs = 7.2 s) is longer than hang_s=6; the wait itself is milliseconds."""
    shapes = [{"id": "s0", "N": 352 * 1024, "dtype": "f32", "mode": "copy", "sleep_s": 1.2}]
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="copy", hang_s=HANG_S, shapes=shapes)
    assert receipt.verdict == "scored", receipt.reason
    streams = receipt.checks["concurrency"]["sides"]["candidate"]["tests"]["s0"]["streams"]
    assert streams["setup_s"] + streams["batch_setup_s"] > HANG_S and streams["wait_s"] < HANG_S


@GPU
def test_a_dynamic_ticket_kernel_is_deadlock_free_and_passes(tmp_path, monkeypatch):
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="ticket", hang_s=HANG_S)
    assert receipt.verdict == "scored", receipt.reason
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    entry = side["tests"]["s0"]
    assert side["flagged"] is True, "the scan flags the ticket spin wait"
    assert entry["stress"]["ran"] is True and entry["stress"]["ok"] is True
    assert entry["streams"]["ok"] is True
    assert entry["stress"]["background"]["free_slots"] < entry["stress"]["grid"]


@GPU
def test_a_wrapping_counter_ring_fails_the_pool_wrap_probe(tmp_path, monkeypatch):
    """A candidate that picks the next slot of a fixed 4-slot counter ring when a call is captured: two captures take
    two different slots, so the two-graph rounds and pool reuse pass, while the pool-wrap probe's captures wrap the
    ring (the candidate's per-call slot advances by two per probe round: capture 1 and capture 3 share a slot) and
    replaying capture 1 against the capture that lands on its slot mixes the shared arrival counter (the poisoned
    outputs keep the gaps and duplicates the mix leaves)."""
    # grid 64: the strict background leaves 63 of 512 slots free (7 per XCD) like the real gate shapes; a grid of
    # 16-32 CTAs sits on the residency model's untested edge (free_per_xcd 1-3) and the strict background hangs it.
    shapes = [{"id": "s0", "N": 64 * 1024, "dtype": "f32", "mode": "ring"}]
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="ring", decode=True, hang_s=HANG_S, shapes=shapes)
    assert receipt.verdict == "incorrect" and "concurrency_graph_mismatch" in receipt.reason
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    graphs = side["tests"]["s0"]["graphs"]
    assert graphs["rounds_ok"] == 8 and graphs["pool_reuse"]["ok"] is True
    assert graphs["pool_wrap"]["ok"] is False and graphs["pool_wrap"]["rounds"] == 2
    assert "pool wrap" in graphs["reason"]


@GPU
def test_a_spin_flag_ring_deadlocks_the_pool_wrap_probe_and_answers_at_hang_s(tmp_path, monkeypatch):
    """A spin-flag ring: each call takes the next slot of a fixed ring and waits until it
    reads its own token back; capture 3 lands on capture 1's slot (stride 2 rounds the 4-slot ring), so replaying
    them together leaves one grid spinning forever. The probe reports the deadlock at hang_s with its phase, the
    worker is killed, and the device is probed -- the gate does NOT hang in a CUDAGraph destructor on the way out."""
    shapes = [{"id": "s0", "N": 64 * 1024, "dtype": "f32", "mode": "spinring"}]
    started = time.monotonic()
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="spinring", decode=True, hang_s=HANG_S, shapes=shapes)
    wall = time.monotonic() - started
    assert receipt.verdict == "incorrect" and receipt.reason.startswith("concurrency_deadlock"), receipt.reason
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    graphs = side["tests"]["s0"]["graphs"]
    detail = json.dumps({"failed": side.get("failed"), "graphs": graphs})[:1500]
    assert (graphs.get("pool_reuse") or {}).get("ok") is True, detail
    wrap = graphs.get("pool_wrap") or {}
    assert wrap.get("ok") is False and wrap.get("timed_out") is True, detail
    assert wrap.get("stage") == "pool_wrap", detail
    assert wrap.get("captures", 0) >= 3 and wrap.get("rounds", 0) >= 2, detail
    assert side["failed"]["kind"] == "timeout" and side["failed"]["stage"] == "pool_wrap", detail
    assert receipt.checks["concurrency"]["device_health"]["ok"] is True
    assert wall < HANG_S * 6 + 120, f"the deadlock must be bounded by hang_s, took {wall:.1f}s"


@GPU
def test_a_sequential_baseline_hang_in_the_gate_is_a_concurrency_deadlock_at_hang_s(tmp_path, monkeypatch):
    """A kernel that passes the three correctness trials and then never finishes its first gate call (a sequential
    baseline): the gate polls the baseline at hang_s, answers `timed_out` with `stage: streams_baseline`, kills the
    worker and probes the device -- the baseline is bounded like the concurrent waits (0.2.3 let a baseline block
    until the 450 s command bound)."""
    from flybench import evaluate

    assert evaluate.CONCURRENCY_LANE == 2000, "the synthetic kernel names the concurrency worker's scratch dir"
    shapes = [{"id": "s0", "N": 64 * 1024, "dtype": "f32", "mode": "baselinehang"}]
    started = time.monotonic()
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="baselinehang", decode=False, hang_s=HANG_S, shapes=shapes)
    wall = time.monotonic() - started
    assert receipt.verdict == "incorrect" and receipt.reason.startswith("concurrency_deadlock"), receipt.reason
    side = receipt.checks["concurrency"]["sides"]["candidate"]
    assert side["failed"]["kind"] == "timeout" and side["failed"]["stage"] == "streams_baseline", side["failed"]
    assert "stage streams_baseline" in receipt.reason
    assert receipt.checks["concurrency"]["device_health"]["ok"] is True
    assert wall < HANG_S * 6 + 120, f"the baseline hang must be bounded by hang_s, took {wall:.1f}s"


@GPU
def test_a_per_capture_counter_passes_the_pool_wrap_probe(tmp_path, monkeypatch):
    """A counter allocated inside the call is per-graph scratch when captured (production's own hc_mix allocates P
    and T inside the call): every capture gets its own, so replaying the graphs together passes the wrap probe."""
    shapes = [{"id": "s0", "N": 64 * 1024, "dtype": "f32", "mode": "fresh"}]
    receipt = _run_synthetic(tmp_path, monkeypatch, mode="fresh", decode=True, hang_s=HANG_S, shapes=shapes)
    assert receipt.verdict == "scored", receipt.reason
    graphs = receipt.checks["concurrency"]["sides"]["candidate"]["tests"]["s0"]["graphs"]
    assert graphs["pool_wrap"]["ok"] is True and graphs["pool_wrap"]["captures"] >= 2
    # a bare cross-CTA atomic add is not a wait: the source scan flags spin waits only, so the stress does not run
    assert receipt.checks["concurrency"]["sides"]["candidate"]["flagged"] is False
    assert receipt.checks["concurrency"]["sides"]["candidate"]["tests"]["s0"]["stress"]["ran"] is False
