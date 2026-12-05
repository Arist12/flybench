"""Visible semantics test for the FlyDSL bench aiter MXFP4 MoE stage-2 (flydsl_moe_stage2, a4w4) task.

Checks only what the interface promises, on a few shapes, against an fp64 reference on the exact codes and scales. The
scored evaluation adds the timed and drawn shapes and fresh seeds. Builds its inputs with the task's own layout
helpers (the adapter, installed beside this test as `flybench_task_moe_stage2_a4w4.py`), so it imports nothing from
aiter but the entry point."""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_moe_stage2_a4w4", Path(__file__).with_name("flybench_task_moe_stage2_a4w4.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

#: The production-set tolerance (task.json).
TOLERANCE = 0.015
SHAPES = [
    {"M": 1, "E": 3, "topk": 2, "ep": 1, "K": 128, "N": 256, "dtype": "bf16"},
    {"M": 24, "E": 65, "topk": 9, "ep": 4, "K": 6144, "N": 2048, "dtype": "bf16"},
    {"M": 37, "E": 17, "topk": 5, "ep": 2, "K": 1408, "N": 512, "dtype": "bf16"},
    {"M": 64, "E": 513, "topk": 11, "ep": 1, "K": 2560, "N": 768, "dtype": "bf16"},
    {"M": 1500, "E": 513, "topk": 11, "ep": 1, "K": 4096, "N": 256, "dtype": "bf16"},
]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"M{s['M']}-E{s['E']}-k{s['topk']}-ep{s['ep']}-K{s['K']}-N{s['N']}")
def test_stage2_matches_the_reference(shape):
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, "signed_spread", shape["M"] * 7919 + shape["N"], device)
    (dims, dtype), = task.output_specs(shape).values()
    out = torch.full((dims[0] + 3, *dims[1:]), float("nan"), dtype=dtype, device=device)
    prepared = task.prepare(shape, inputs, {"out": out[: dims[0]]})
    task.run(prepared, inputs, {"out": out[: dims[0]]}, shape)
    torch.cuda.synchronize()
    want = task.reference(inputs, shape)["out"]
    limit = task.bound("out", want, TOLERANCE, inputs, shape)
    got = out[: dims[0]].double()
    assert torch.equal(torch.isnan(got), torch.isnan(want)), "an output the rank does not own was written, or one it owns was not"
    owned = ~torch.isnan(want)
    assert ((got - want).abs()[owned] <= limit[owned]).all()
    assert torch.isnan(out[dims[0]:]).all(), "rows past M were written"
