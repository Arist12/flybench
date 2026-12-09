"""Visible semantics test for the FlyDSL bench aiter MXFP4 MoE stage-1 task.

Checks only what the interface promises, on a few shapes, against an fp32 reference on the exact codes and
scales. The scored evaluation adds the timed and drawn shapes and fresh seeds. Builds its inputs with the task's
own layout helpers (the adapter, installed beside this test as `flybench_task_moe_stage1.py`), so it imports nothing
but the tree's entry point (kernels/aiter/moe_kernels.py). The bound is the task's, at its production-set bf16
tolerance (task.json).
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_moe_stage1", Path(__file__).with_name("flybench_task_moe_stage1.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

#: The production-set tolerance of the bf16 output (task.json).
TOLERANCE = 0.05
SHAPES = [
    {"M": 1, "E": 9, "topk": 3, "K": 512, "N": 256, "act": 1, "dtype": "bf16"},
    {"M": 37, "E": 16, "topk": 4, "K": 1024, "N": 384, "act": 2, "dtype": "bf16"},
    {"M": 300, "E": 33, "topk": 9, "K": 768, "N": 640, "act": 1, "dtype": "bf16"},
]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"M{s['M']}-E{s['E']}-k{s['topk']}-K{s['K']}-N{s['N']}-act{s['act']}")
def test_stage1_matches_the_reference(shape):
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, shape["M"] * 7919 + shape["N"], device)
    tokens, _, topk, _, inter, _ = task.dims(shape)
    out = torch.full((tokens + 3, topk, inter), float("nan"), dtype=torch.bfloat16, device=device)
    entry, kwargs = task.prepare(shape, inputs, {"out": out[:tokens]})
    task.run((entry, kwargs), inputs, {"out": out[:tokens]}, shape)
    torch.cuda.synchronize()
    want = task.reference(inputs, shape)["out"]
    limit = task.bound("out", want, TOLERANCE, inputs, shape)
    got = out[:tokens].double()
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= limit).all()
    assert torch.isnan(out[tokens:]).all(), "rows past M were written"
