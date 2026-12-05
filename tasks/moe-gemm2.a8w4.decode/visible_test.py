"""Visible semantics test for the FlyDSL bench aiter MXFP4 MoE stage-2 task.

Checks only what the interface promises, on a few shapes, against an fp64 reference on the exact codes and
scales. The scored evaluation adds the timed and drawn shapes and fresh seeds. Builds its inputs with the task's
own layout helpers (the adapter, installed beside this test as `flybench_task_moe_gemm2.py`), so it imports nothing
but the tree's entry point (kernels/aiter/kernels/mxmoe_dispatcher.py). The bound is the task's, at its
production-set bf16 tolerance (task.json); it imports nothing from aiter
but the entry point.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_moe_gemm2", Path(__file__).with_name("flybench_task_moe_gemm2.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

#: The production-set tolerance of the bf16 output (task.json).
TOLERANCE = 0.021
SHAPES = [
    {"M": 1, "E": 9, "topk": 3, "K": 512, "N": 256, "dtype": "bf16"},
    {"M": 6, "E": 385, "topk": 7, "K": 5120, "N": 1152, "dtype": "bf16"},
    {"M": 32, "E": 1, "topk": 1, "K": 128, "N": 384, "dtype": "bf16"},
    {"M": 256, "E": 896, "topk": 16, "K": 3584, "N": 384, "dtype": "bf16"},
    {"M": 1200, "E": 33, "topk": 9, "K": 1024, "N": 640, "dtype": "bf16"},
]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"M{s['M']}-E{s['E']}-k{s['topk']}-K{s['K']}-N{s['N']}")
def test_stage2_matches_the_reference(shape):
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, "signed_spread", shape["M"] * 7919 + shape["N"], device)
    tokens, _, _, model, _ = task.dims(shape)
    out = torch.full((tokens + 3, model), float("nan"), dtype=torch.bfloat16, device=device)
    prepared = task.prepare(shape, inputs, {"out": out[:tokens]})
    task.run(prepared, inputs, {"out": out[:tokens]}, shape)
    torch.cuda.synchronize()
    want = task.reference(inputs, shape)["out"]
    limit = task.bound("out", want, TOLERANCE, inputs, shape)
    got = out[:tokens].double()
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= limit).all()
    assert torch.isnan(out[tokens:]).all(), "rows past M were written"
