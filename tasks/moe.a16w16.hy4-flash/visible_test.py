"""Visible self-test for the Hy4-flash a16w16 MoE task: the starting code on one small shape,
against the task's own fp32 reference and bound. Not a gate; the scored evaluation adds the timed
shapes, fresh seeds and production's side."""

import pytest
import torch

import task

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SHAPE = {"id": "visible-m4", "M": 4, "E": 8, "TOPK": 2, "K": 1536, "N": 192, "N_PAD": 256,
         "block_m": 32, "dtype": "bf16", "act": "silu"}


def test_moe_a16w16_matches_reference():
    inputs = task.make_inputs(SHAPE, 7, "cuda")
    outputs = {name: torch.full(dims, float("nan"), dtype=dtype, device="cuda")
               for name, (dims, dtype) in task.output_specs(SHAPE).items()}
    prepared = task.prepare(SHAPE, inputs, outputs)
    task.run(prepared, inputs, outputs, SHAPE)
    torch.cuda.synchronize()
    ref = task.reference(inputs, SHAPE)["out"]
    limit = task.bound("out", ref, 0.02, inputs, SHAPE)
    err = (outputs["out"].float() - ref.float()).abs()
    assert torch.isfinite(outputs["out"]).all()
    worst = float((err / limit).max())
    assert worst <= 1.0, f"worst error {worst:.3f} of the bound"
