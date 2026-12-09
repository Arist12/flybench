"""Visible test of kda.bf16.decode: this benchmark's FlyDSL KDA verify (kernels/aiter/kda_attention.py `kda_verify`),
called as the task's adapter calls it (task.py, installed beside this test as `flybench_task_kda.py`), against the
adapter's fp64 reference and bound: the normalized output, each step's convolution window (bit for bit) and each
step's f32 state. Cases at GLM-5.3-Flash's TP4 heads (16) and a smaller head count, one per input distribution. The
scored evaluation adds the timed, held-out and drawn shapes and fresh seeds.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_kda", Path(__file__).with_name("flybench_task_kda.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

TOLERANCE = 3e-05
SHAPES = [
    {"N": 3, "T": 6, "H": 16, "dtype": "bf16"},
    {"N": 5, "T": 6, "H": 16, "dtype": "bf16"},
    {"N": 20, "T": 6, "H": 16, "dtype": "bf16"},
    {"N": 7, "T": 4, "H": 6, "dtype": "bf16"},
]


def _name(shape):
    return "-".join(f"{key}{value}" for key, value in shape.items())


@pytest.mark.parametrize("index", range(len(SHAPES)), ids=[_name(shape) for shape in SHAPES])
def test_the_verify_matches_the_reference(index):
    shape = SHAPES[index]
    device = torch.device("cuda")
    distribution = ("structured", "normal", "heavy_tail", "sparse")[index % 4]
    inputs = task.make_inputs(shape, distribution, 3000 + index, device)
    reference = task.reference(inputs, shape)  # before the call, from the inputs as drawn
    outputs = {name: torch.full(dims, float("nan"), dtype=dtype, device=device)
               for name, (dims, dtype) in task.output_specs(shape).items()}
    prepared = task.prepare(shape, inputs, outputs)
    task.run(prepared, inputs, outputs, shape)
    task.post_call(prepared, inputs, outputs, shape)
    torch.cuda.synchronize()
    drawn = task.make_inputs(shape, distribution, 3000 + index, device)
    for name, want in reference.items():
        result = task.check(name, outputs[name].double(), want, TOLERANCE, drawn, shape)
        assert result["ok"], f"{name}: {result['reason']}"
