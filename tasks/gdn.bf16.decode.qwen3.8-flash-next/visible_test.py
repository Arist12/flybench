"""Visible test of gdn.bf16.decode: aiter's FlyDSL GDN entries as the tree ports them (kernels/aiter/
linear_attention_kernels.py), called as the task's adapter calls them (task.py, installed beside this test as
`flybench_task_gdn.py`), against the adapter's fp64 reference and bound: the attention output, the pool after the call
(written slots within the bound, every other slot bitwise unchanged) and, for SGLang's verify, the per-token state
snapshots. Cases: plain decode (bf16 and f32 states), SGLang's verify and vLLM's spec decode at Qwen3.8-Flash-Next and
Qwen4-35B-A3B heads. The scored evaluation adds the timed, held-out and drawn shapes and fresh seeds.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_gdn", Path(__file__).with_name("flybench_task_gdn.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

TOLERANCE = 5e-05
SHAPES = [
    {"E": 1, "N": 3, "T": 1, "HK": 2, "G": 3, "F": 2, "dtype": "bf16"},
    {"E": 1, "N": 5, "T": 1, "HK": 16, "G": 3, "F": 1, "dtype": "bf16"},
    {"E": 2, "N": 3, "T": 4, "HK": 16, "G": 3, "F": 1, "dtype": "bf16"},
    {"E": 2, "N": 7, "T": 4, "HK": 16, "G": 2, "F": 1, "dtype": "bf16"},
    {"E": 3, "N": 6, "T": 4, "HK": 16, "G": 2, "F": 1, "dtype": "bf16"},
    {"E": 3, "N": 5, "T": 3, "HK": 8, "G": 3, "F": 2, "dtype": "bf16"},
]


def _name(shape):
    return "-".join(f"{key}{value}" for key, value in shape.items())


@pytest.mark.parametrize("index", range(len(SHAPES)), ids=[_name(shape) for shape in SHAPES])
def test_the_step_matches_the_reference(index):
    shape = SHAPES[index]
    device = torch.device("cuda")
    distribution = ("structured", "normal", "heavy_tail", "sparse")[index % 4]
    inputs = task.make_inputs(shape, distribution, 2000 + index, device)
    reference = task.reference(inputs, shape)  # before the call, from the inputs as drawn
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
