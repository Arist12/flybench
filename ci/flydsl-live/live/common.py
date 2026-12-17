"""Shared helpers for the live-kernel CI runner.

Self-contained: no internal hosts, paths or credentials. Runs inside the flybench release image
with the FlyDSL source tree under test on PYTHONPATH.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import threading
import time
from pathlib import Path

import torch

# --------------------------------------------------------------------------- flybench task inventory


def load_task_module(src: str, task_id: str):
    """Load one flybench task layer (tasks/<id>/task.py) by path; it is pure torch + task metadata."""
    path = Path(src) / "tasks" / task_id / "task.py"
    name = "fbtask_" + re.sub(r"\W", "_", task_id)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_task_json(src: str, task_id: str) -> dict:
    return json.loads((Path(src) / "tasks" / task_id / "task.json").read_text())


def shape_by_id(src: str, task_id: str, shape_id: str) -> dict:
    table = load_task_json(src, task_id)
    for shape in table["shapes"]["visible"]:
        if shape["id"] == shape_id:
            return shape
    raise KeyError(f"{task_id}: no shape {shape_id!r} in task inventory")


def tolerance_for(src: str, task_id: str, dtype: str) -> dict:
    table = load_task_json(src, task_id)
    tol = table["tolerance"]
    values = tol.get("values") or {}
    if dtype in values:
        return dict(values[dtype])
    return dict(next(iter(values.values()), {"atol": 0.05, "rtol": 0.05}))


# --------------------------------------------------------------------------- whole-output check


def whole_check(got: torch.Tensor, ref: torch.Tensor, bound: torch.Tensor):
    """Strict whole-output check: every element |got - ref| <= bound; returns (n_bad, worst, max_abs).

    `worst` is max(|got-ref| / bound) (a value > 1 is a failure); non-finite outputs count as failures.
    """
    gotf = got.float()
    reff = ref.float()
    diff = (gotf - reff).abs()
    finite = torch.isfinite(gotf)
    bad = (diff > bound) | ~finite
    n_bad = int(bad.sum().item())
    ratio = torch.where(finite, diff / bound.clamp_min(1e-30), torch.full_like(diff, float("inf")))
    worst = float(ratio.max().item())
    return n_bad, worst, float(diff.max().item())


def rms_scale(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Element's RMS magnitude sqrt(sum_k (a_mk b_nk)^2), flybench's gemm/task bound scale."""
    af = a.float()
    bf = b.float()
    return ((af * af) @ (bf * bf).T).sqrt()


# --------------------------------------------------------------------------- contention generators


def make_lds_hog(device="cuda", iters: int = 2000):
    """LDS-bound Triton kernel on a side stream (one program per CU), launched before every call.

    Amplifies LDS races (FlyDSL#1502, #1513) that are timing dependent, as in the upstream reproducers.
    """
    import triton
    import triton.language as tl

    @triton.jit
    def _lds_hog(x_ptr, out_ptr, iters, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        a = tl.load(x_ptr + offs[:, None] * BLOCK + offs[None, :]).to(tl.float32)
        for _ in range(iters):
            a = tl.trans(a) * 1.0000001 + 1e-30
        tl.store(out_ptr + tl.program_id(0) * BLOCK * BLOCK + offs[:, None] * BLOCK + offs[None, :], a)

    progs = torch.cuda.get_device_properties(0).multi_processor_count
    x = torch.rand(64, 64, device=device, dtype=torch.float16)
    out = torch.empty(progs, 64, 64, device=device)
    stream = torch.cuda.Stream(device)

    def launch():
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _lds_hog[(progs,)](x, out, iters, BLOCK=64, num_warps=8)

    return launch


class HbmTraffic(threading.Thread):
    """HBM copy loops on side streams (FlyDSL#1503 reproducer's contention source)."""

    def __init__(self, gib: float = 2.0, streams: int = 2):
        super().__init__(daemon=True)
        n = int(gib * (1 << 30)) // 4
        self.work = [(torch.cuda.Stream(), torch.zeros(n, device="cuda"), torch.zeros(n, device="cuda"))
                     for _ in range(streams)]
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            for _ in range(8):
                for s, a, b in self.work:
                    with torch.cuda.stream(s):
                        b.copy_(a)
                        a.copy_(b)
            for s, _, _ in self.work:
                s.synchronize()


# --------------------------------------------------------------------------- timing


def measure_gpu_us(call, n: int, flush: torch.Tensor | None = None, flush_out: torch.Tensor | None = None):
    """Per-call GPU span in microseconds using HIP events; optional cache flush (read) before every call."""
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    torch.cuda.synchronize()
    for i in range(n):
        if flush is not None:
            if flush_out is not None:
                torch.sum(flush, dim=0, dtype=torch.float32, out=flush_out)
            else:
                flush.sum()
        starts[i].record()
        call()
        ends[i].record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)]


def measure_host_us(call, n: int):
    """Wall time of the host-side launch (no sync inside), in microseconds."""
    out = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        call()
        t1 = time.perf_counter()
        out.append((t1 - t0) * 1e6)
    torch.cuda.synchronize()
    return out


def median(values):
    vals = sorted(float(v) for v in values if v == v)
    if not vals:
        return None
    m = len(vals) // 2
    return vals[m] if len(vals) % 2 else 0.5 * (vals[m - 1] + vals[m])


# --------------------------------------------------------------------------- ISA dumps


def isa_stats(path: Path) -> dict:
    t = Path(path).read_text(errors="replace")

    def g(pat, cast=int):
        m = re.search(pat, t)
        if not m:
            return None
        try:
            return cast(m.group(1))
        except Exception:
            return m.group(1)

    return {
        "kernel": g(r"\.amdhsa_kernel\s+([\w.$]+)", str) or g(r"^\s*\.globl\s+(\S+)", str),
        "vgpr": g(r"\.vgpr_count:\s+(\d+)") or g(r"\.amdhsa_next_free_vgpr\s+(\d+)"),
        "agpr": g(r"\.agpr_count:\s+(\d+)"),
        "sgpr": g(r"\.sgpr_count:\s+(\d+)") or g(r"\.amdhsa_next_free_sgpr\s+(\d+)"),
        "vgpr_spill": g(r"\.vgpr_spill_count:\s+(\d+)"),
        "sgpr_spill": g(r"\.sgpr_spill_count:\s+(\d+)"),
        "private_bytes": g(r"\.private_segment_fixed_size:\s+(\d+)") or g(r"\.amdhsa_private_segment_fixed_size\s+(\d+)"),
        "lds_bytes": g(r"\.group_segment_fixed_size:\s+(\d+)") or g(r"\.amdhsa_group_segment_fixed_size\s+(\d+)"),
        "scratch_loads": len(re.findall(r"scratch_load_dword", t)),
        "scratch_stores": len(re.findall(r"scratch_store_dword", t)),
        "instrs": len(re.findall(r"(?m)^\s+[a-z][a-z0-9_.]+\s", t)),
        "v_mfma": len(re.findall(r"\bv_mfma", t)),
        "ds_read_b128": len(re.findall(r"\bds_read_b128\b", t)),
        "s_waitcnt": len(re.findall(r"\bs_waitcnt\b", t)),
        "s_waitcnt_lgkmcnt0": len(re.findall(r"s_waitcnt\s+lgkmcnt\(0\)", t)),
        "has_sched_barrier": len(re.findall(r"sched_barrier", t)),
    }


def collect_isa(dump_dir: str | Path) -> list[dict]:
    """Parse every dumped final ISA (.s) under FLYDSL_DUMP_DIR; dedupe identical codegen rows."""
    rows, seen = [], set()
    for f in sorted(Path(dump_dir).rglob("*.s")):
        try:
            row = isa_stats(f)
        except Exception:
            continue
        row["file"] = str(f)
        key = (row.get("kernel"), row.get("vgpr"), row.get("vgpr_spill"), row.get("sgpr_spill"),
               row.get("lds_bytes"), row.get("instrs"), row.get("v_mfma"))
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- warnings / log scan

_WARN_PATTERNS = (
    "Unknown LLVM option",
    "unknown option",
    "invalid llvm option",
    "LLVM ERROR",
)


_BENIGN = ("torch/profiler/profiler.py", "ROCTracer produced duplicate flow", "UserWarning: Warning: Profiler")


def scan_warnings(log_text: str) -> list[str]:
    """Compiler/LLVM warnings only (plus any other warning line that is not a known torch-profiler notice)."""
    out = []
    for line in log_text.splitlines():
        s = line.strip()
        if not s or s in out:
            continue
        if any(b in s for b in _BENIGN):
            continue
        if any(p in s for p in _WARN_PATTERNS) or re.search(r"(?i)\bwarning:", s):
            out.append(s[:400])
    return out[:200]
