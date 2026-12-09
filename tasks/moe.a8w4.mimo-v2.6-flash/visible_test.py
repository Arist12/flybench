"""Visible semantics test for the FlyDSL bench MiMo-V2.6-Flash MXFP8 x MXFP4 MoE task.

Checks only what the interface promises, on a few small shapes, against an fp32 reference on the exact codes and
scales. Builds its inputs with the task's own layout helpers, so it imports nothing from aiter but the entry point.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_mimo_moe_a8w4", Path(__file__).with_name("flybench_task_mimo_moe_a8w4.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

TOLERANCE = 0.1
SHAPES = [
    {"M": 1, "E": 3, "topk": 2, "K": 512, "N": 128},
    {"M": 5, "E": 4, "topk": 3, "K": 512, "N": 256},
    {"M": 24, "E": 8, "topk": 4, "K": 1024, "N": 128},
    {"M": 37, "E": 5, "topk": 2, "K": 1536, "N": 384},
    {"M": 70, "E": 9, "topk": 3, "K": 2048, "N": 512},
]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"M{s['M']}-E{s['E']}-k{s['topk']}-K{s['K']}-N{s['N']}")
def test_moe_a8w4_matches_the_reference(shape):
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, shape["M"] * 7919 + shape["N"], device)
    (dims, dtype), = task.output_specs(shape).values()
    out = torch.full(dims, float("nan"), dtype=dtype, device=device)
    prepared = task.prepare(shape, inputs, {"out": out})
    task.run(prepared, inputs, {"out": out}, shape)
    torch.cuda.synchronize()
    want = task.reference(inputs, shape)["out"]
    limit = task.bound("out", want, TOLERANCE, inputs, shape)
    got = out.double()
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= limit).all()
