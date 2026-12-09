"""Visible test of topk.f32.hy4-flash: the adapted FlyDSL operator (`kernels/aiter/topk/topk_grouped.py`) called as
the task's adapter calls it (task.py, installed beside this test as `flybench_task_topk.py`), against the task
layer's fp32 reference and check: the K selected experts' biased scores are the row's top-k (an exact set, ties at
one fp32 ulp allowed) and each written weight is the selected score renormalized over the row and scaled.

Cases: the served configuration (512 experts, top-16, one group, renormalized, scale 3.998) at M 1, 6, 12, 24, 64
and 8192, and one call without renormalization at scale 1. The scored evaluation adds the timed shapes and fresh
seeds.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_topk", Path(__file__).with_name("flybench_task_topk.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

SHAPES = [
    {"M": 1, "E": 512, "K": 16, "G": 1, "TG": 1, "renorm": True, "scale": 3.998, "dtype": "f32"},
    {"M": 6, "E": 512, "K": 16, "G": 1, "TG": 1, "renorm": True, "scale": 3.998, "dtype": "f32"},
    {"M": 12, "E": 512, "K": 16, "G": 1, "TG": 1, "renorm": True, "scale": 3.998, "dtype": "f32"},
    {"M": 24, "E": 512, "K": 16, "G": 1, "TG": 1, "renorm": True, "scale": 3.998, "dtype": "f32"},
    {"M": 64, "E": 512, "K": 16, "G": 1, "TG": 1, "renorm": False, "scale": 1.0, "dtype": "f32"},
    {"M": 8192, "E": 512, "K": 16, "G": 1, "TG": 1, "renorm": True, "scale": 3.998, "dtype": "f32"},
]


def _name(shape):
    return "-".join(f"{key}{value}" for key, value in shape.items() if key != "dtype")


@pytest.mark.parametrize("index", range(len(SHAPES)), ids=[_name(shape) for shape in SHAPES])
def test_the_routes_are_exact(index):
    shape = SHAPES[index]
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, 1000 + index, device)
    outputs = {name: torch.full(dims, -7, dtype=dtype, device=device)
               for name, (dims, dtype) in task.output_specs(shape).items()}
    reference = task.reference(inputs, shape)  # before the call, from the inputs as drawn
    prepared = task.prepare(shape, inputs, outputs)
    task.run(prepared, inputs, outputs, shape)
    torch.cuda.synchronize()
    dumped = {name: value.cpu() for name, value in outputs.items()}
    dumped = task.canonical(dumped, shape)
    reference = task.canonical({name: value.cpu() for name, value in reference.items()}, shape)
    for name, want in reference.items():
        value = dumped[name].to(device)
        if name in task.DECODED_OUTPUTS:
            value, at = task.decode(name, value, None, {k: v.to(device) for k, v in dumped.items()}, inputs, shape)
            assert at is None
        result = task.check(name, value.double(), want.to(device).double(), 0.01, inputs, shape)
        assert result["ok"], f"{name}: {result['reason']}"
