"""Visible test of gated-rmsnorm.bf16.prefill: the starting code as the task's adapter calls it (task.py, installed beside this test as
`flybench_task_gnorm.py`), against the adapter's fp64 reference and bound, on the served head counts and dims, both
gate layouts and both weight modes. The scored evaluation adds the timed, held-out and drawn shapes and fresh seeds."""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_gnorm", Path(__file__).with_name("flybench_task_gnorm.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

TOLERANCE = 6.84e-06
SHAPES = [
    {"T": 1, "H": 6, "D": 128, "ZS": 768, "W": 1, "E": 6, "dtype": "bf16"},
    {"T": 5, "H": 48, "D": 128, "ZS": 16384, "W": 1, "E": 6, "dtype": "bf16"},
    {"T": 33, "H": 32, "D": 128, "ZS": 4096, "W": 1, "E": 6, "dtype": "bf16"},
    {"T": 7, "H": 16, "D": 128, "ZS": 2048, "W": 1, "E": 5, "dtype": "bf16"},
    {"T": 9, "H": 16, "D": 64, "ZS": 2304, "W": 2, "E": 5, "dtype": "bf16"},
    {"T": 130, "H": 12, "D": 128, "ZS": 1536, "W": 1, "E": 5, "dtype": "bf16"},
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
