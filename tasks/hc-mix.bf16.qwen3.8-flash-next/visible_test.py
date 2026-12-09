"""Visible test of hc-mix.bf16.prefill: the starting code as the task's adapter calls it (task.py, installed beside this test as
`flybench_task_hc.py`), against the adapter's fp64 reference and bound, on Qwen4-35B-A3B and Qwen3.8-Flash-Next
widths and row counts across the kernels' regimes. The scored evaluation adds the timed, held-out and drawn shapes and
fresh seeds."""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_hc", Path(__file__).with_name("flybench_task_hc.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

TOLERANCE = 0.000131
SHAPES = [
    {"M": 1, "HS": 2048, "R": 256, "dtype": "bf16"},
    {"M": 5, "HS": 2560, "R": 320, "dtype": "bf16"},
    {"M": 24, "HS": 2048, "R": 256, "dtype": "bf16"},
    {"M": 7, "HS": 2560, "R": 320, "dtype": "bf16"},
    {"M": 130, "HS": 2560, "R": 320, "dtype": "bf16"},
    {"M": 200, "HS": 2048, "R": 256, "dtype": "bf16"},
]


def _name(shape):
    return "-".join(f"{key}{value}" for key, value in shape.items())


@pytest.mark.parametrize("index", range(len(SHAPES)), ids=[_name(shape) for shape in SHAPES])
def test_the_op_matches_the_reference(index):
    shape = SHAPES[index]
    device = torch.device("cuda")
    distribution = ("structured", "normal", "heavy_tail", "sparse")[index % 4]
    inputs = task.make_inputs(shape, distribution, 2000 + index, device)
    reference = task.reference(inputs, shape)
    outputs = {name: torch.full(dims, float("nan"), dtype=dtype, device=device)
               for name, (dims, dtype) in task.output_specs(shape).items()}
    prepared = task.prepare(shape, inputs, outputs)
    task.run(prepared, inputs, outputs, shape)
    task.post_call(prepared, inputs, outputs, shape)
    torch.cuda.synchronize()
    drawn = task.make_inputs(shape, distribution, 2000 + index, device)
    for name, want in reference.items():
        result = task.check(name, outputs[name].double(), want, TOLERANCE, drawn, shape)
        assert result["ok"], f"{name}: {result['reason']}"
