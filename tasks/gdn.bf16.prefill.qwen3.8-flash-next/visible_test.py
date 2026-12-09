"""Visible test of gdn.bf16.prefill: aiter's FlyDSL fused GDN chunked prefill as the tree ports it (and the f32-pool
copy), called as the task's adapter calls it (task.py, installed beside this test as `flybench_task_gdn_prefill.py`),
against the adapter's fp64 reference and check: the output and the pool after the call (the sequences' slots within
the bound, every other slot bitwise unchanged). Cases: one long sequence, several packed sequences, fresh and continued
prompts, Qwen3.8-Flash-Next and Qwen4-35B-A3B heads, bf16 and f32 pools, a length that is not a multiple of 64.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_gdn_prefill",
                                               Path(__file__).with_name("flybench_task_gdn_prefill.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

TOLERANCE = 0.16
SHAPES = [
    {"L": 1000, "B": 1, "I": 2, "HK": 16, "G": 3, "F": 1, "dtype": "bf16"},
    {"L": 777, "B": 3, "I": 1, "HK": 16, "G": 2, "F": 1, "dtype": "bf16"},
    {"L": 2048, "B": 2, "I": 2, "HK": 2, "G": 3, "F": 2, "dtype": "bf16"},
    {"L": 65, "B": 1, "I": 1, "HK": 4, "G": 3, "F": 1, "dtype": "bf16"},
    {"L": 1500, "B": 4, "I": 2, "HK": 8, "G": 3, "F": 2, "dtype": "bf16"},
]


def _name(shape):
    return "-".join(f"{key}{value}" for key, value in shape.items())


@pytest.mark.parametrize("index", range(len(SHAPES)), ids=[_name(shape) for shape in SHAPES])
def test_the_chunk_matches_the_reference(index):
    shape = SHAPES[index]
    device = torch.device("cuda")
    distribution = ("structured", "normal", "heavy_tail", "sparse")[index % 4]
    inputs = task.make_inputs(shape, distribution, 3000 + index, device)
    reference = task.reference(inputs, shape)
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
