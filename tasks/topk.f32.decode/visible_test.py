"""Visible test of topk.f32.decode: aiter's FlyDSL per-row top-k as the tree ports it (kernels/aiter/topk and
kernels/aiter/kernels/topk), called as the task's adapter calls it (task.py, installed beside this test as
`flybench_task_topk.py`), against the adapter's exact reference and check: per row the logits at the returned
positions, sorted, equal the window's K largest, positions distinct and in the window, -1 exactly in the empty slots,
and each written value its position's logit. Cases: a Kimi-K3.1-Pro DCP merge with values, DeepSeek-V4.1-Flash verify
rows on the split-row and one-block kernels, rows shorter than K with values, verify rows through the prefill entry,
and K 512. The scored evaluation adds the timed, held-out and drawn shapes and fresh seeds.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_topk", Path(__file__).with_name("flybench_task_topk.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

DISTRIBUTIONS = ("structured", "normal", "sparse")
SHAPES = [
    {'R': 5, 'W': 16384, 'K': 2048, 'E': 2, 'V': 2, 'B': 1, 'L': 16384, 'dtype': 'f32'},
    {'R': 6, 'W': 131072, 'K': 2048, 'E': 2, 'V': 1, 'B': 1, 'L': 17640, 'dtype': 'f32'},
    {'R': 48, 'W': 131072, 'K': 2048, 'E': 2, 'V': 1, 'B': 8, 'L': 17640, 'dtype': 'f32'},
    {'R': 37, 'W': 131072, 'K': 2048, 'E': 2, 'V': 2, 'B': 5, 'L': 1500, 'dtype': 'f32'},
    {'R': 6, 'W': 131072, 'K': 2048, 'E': 1, 'V': 1, 'B': 1, 'L': 22648, 'dtype': 'f32'},
    {'R': 128, 'W': 16384, 'K': 512, 'E': 2, 'V': 1, 'B': 21, 'L': 2205, 'dtype': 'f32'},
]


def _name(shape):
    return "-".join(f"{key}{value}" for key, value in shape.items() if key != "dtype")


@pytest.mark.parametrize("index", range(len(SHAPES)), ids=[_name(shape) for shape in SHAPES])
def test_the_selection_is_exact(index):
    shape = SHAPES[index]
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, DISTRIBUTIONS[index % len(DISTRIBUTIONS)], 1000 + index, device)
    outputs = {name: torch.full(dims, -7, dtype=dtype, device=device)
               for name, (dims, dtype) in task.output_specs(shape).items()}
    reference = task.reference(inputs, shape)  # before the call, from the inputs as drawn
    prepared = task.prepare(shape, inputs, outputs)
    task.run(prepared, inputs, outputs, shape)
    torch.cuda.synchronize()
    dumped = {name: value.cpu() for name, value in outputs.items()}
    for name, want in reference.items():
        got = dumped[name]
        if name in task.DECODED_OUTPUTS:
            got, _ = task.decode(name, got, None, dumped, inputs, shape)
            assert not bool(torch.isnan(got).any()), f"{name}: a written value is not its position's logit"
        result = task.check(name, got.to(device).double(), want.double(), 0.0, inputs, shape)
        assert result["ok"], f"{name}: {result['reason']}"
