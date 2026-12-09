"""Visible test of rmsnorm-fp8group.bf16.mimo-v2.6-flash: the starting code as the task's adapter
calls it (task.py, installed beside this test as `flybench_task_rmsq.py`), against the task
layer's fp32 reference and D11 bound on one served shape. The evaluation adds the other timed
shapes and fresh seeds."""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_rmsq", Path(__file__).with_name("flybench_task_rmsq.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

SHAPE = {"id": "visible", "N": 4096, "GROUP": 128, "M": 3, "dtype": "bf16"}


def test_the_op_matches_the_reference():
    device = torch.device("cuda")
    inputs = task.make_inputs(SHAPE, 20261208, device)
    reference = task.reference(inputs, SHAPE)
    outputs = {name: torch.empty(dims, dtype=dtype, device=device)
               for name, (dims, dtype) in task.output_specs(SHAPE).items()}
    prepared = task.prepare(SHAPE, inputs, outputs)
    task.run(prepared, inputs, outputs, SHAPE)
    torch.cuda.synchronize()
    for name, want in reference.items():
        got = outputs[name]
        if name in task.DECODED_OUTPUTS:
            got, _ = task.decode(name, got, None, outputs, inputs, SHAPE)
        limit = task.bound(name, want, 0.01, inputs, SHAPE).to(torch.float32)
        diff = (got.to(torch.float32) - want.to(torch.float32)).abs()
        bad = diff > limit
        assert not bool(bad.any()), f"{name}: {int(bad.sum())} element(s) outside the bound"
