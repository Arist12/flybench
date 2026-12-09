"""Visible test of topk.f32.prefill: aiter's FlyDSL per-row top-k as the tree ports it (kernels/aiter/topk and
kernels/aiter/kernels/topk), called as the task's adapter calls it (task.py, installed beside this test as
`flybench_task_topk.py`), against the adapter's exact reference and check: per row the logits at the returned
positions, sorted, equal the window's K largest, positions distinct and in the window, -1 exactly in the empty slots,
and each written value its position's logit. Cases: DeepSeek-V4.1-Flash's k=512 rows through the decode entry, two
packed sequences, padded rows from the middle of a step, GLM-5.3-Flash's k-pool, a long chunk, and an odd width. The
scored evaluation adds the timed, held-out and drawn shapes and fresh seeds.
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
    {'R': 128, 'W': 16384, 'K': 512, 'E': 2, 'P': 1, 'dtype': 'f32'},
    {'R': 7, 'W': 9000, 'K': 2048, 'E': 1, 'P': 1, 'Q': 2, 'dtype': 'f32'},
    {'R': 300, 'W': 4099, 'K': 2048, 'E': 1, 'P': 1, 'PAD': 2, 'T': 900, 'dtype': 'f32'},
    {'R': 1024, 'W': 2048, 'K': 2048, 'E': 1, 'P': 4, 'dtype': 'f32'},
    {'R': 512, 'W': 65536, 'K': 2048, 'E': 1, 'P': 1, 'dtype': 'f32'},
    {'R': 257, 'W': 20011, 'K': 2048, 'E': 1, 'P': 1, 'dtype': 'f32'},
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
