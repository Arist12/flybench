"""Visible test of bmm.mxfp8.decode: aiter's FlyDSL MXFP8 batched GEMM as the tree ports it
(kernels/aiter/batched_gemm_a8w8_gfx950.py), built and called as the bench's adapter builds and calls it (the task's
task.py, installed beside this test as `flybench_task_bmm_mxfp8.py`), against the adapter's fp64 reference and
element-wise bound at the task's tolerance (task.json). Cases: one row at 8 groups, the starter's split-K tuned
launch (2 groups, 50 rows), a row count past 16 at 8 groups where the table names no FlyDSL row (the heuristic
launch), a prime row count, the largest decode step at 8 groups, and the 4-group shape under the wide-scale
distribution. The scored evaluation adds the timed and drawn shapes and fresh seeds.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_bmm_mxfp8",
                                               Path(__file__).with_name("flybench_task_bmm_mxfp8.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

#: The task's bound (task.json).
TOLERANCE = {"atol": 4.6e-4, "rtol": 0.0078125}
CASES = [(8, 1, "signed_spread"), (2, 50, "signed_spread"), (8, 18, "signed_spread"), (4, 37, "signed_spread"),
         (8, 1152, "signed_spread"), (4, 180, "uniform_wide")]


@pytest.mark.parametrize(("G", "M", "distribution"), CASES, ids=[f"G{g}-M{m}-{d}" for g, m, d in CASES])
def test_the_batched_gemm_matches_the_reference(G, M, distribution):
    device = torch.device("cuda")
    shape = {"G": G, "M": M, "N": 1024, "K": 4096, "dtype": "bf16"}
    inputs = task.make_inputs(shape, distribution, G * 1000 + M, device)
    (dims, dtype), = task.output_specs(shape).values()
    out = torch.full(dims, float("nan"), dtype=dtype, device=device)
    prepared = task.prepare(shape, inputs, {"out": out})
    task.run(prepared, inputs, {"out": out}, shape)
    torch.cuda.synchronize()
    ref = task.reference(inputs, shape)["out"]
    limit = task.bound("out", ref, TOLERANCE, inputs, shape)
    err = (out.double() - ref).abs()
    assert torch.isfinite(out).all()
    assert bool((err <= limit).all()), f"{int((err > limit).sum())} elements outside the bound"
