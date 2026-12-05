"""Visible test of indexer.fp8.decode: aiter's FlyDSL paged fp8 MQA logits kernel as the tree ports it
(kernels/aiter/kernels/mqa_logits/fp8_paged_mqa_logits_gfx950.py), built and called as the bench's adapter builds and
calls it (the task's task.py, installed beside this test as `flybench_task_indexer_decode.py`), against the adapter's
fp64 reference and element bound `t F_r G_j` at the task's tolerance, on the columns the caller reads (each row's
[0, ctx)). Cases: one request of GLM-5.3-Flash's k-pool keys, small contexts (rows with 1 to 129 keys), the k-pool's
empty and one-key rows, contexts across page edges (63, 64, 65 keys) beside a long one, one row with one key, and 13
rows of 6 (a short last request) at served contexts. The scored evaluation adds the timed, held-out and drawn shapes,
both distributions and fresh seeds.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location(
    "flybench_task_indexer_decode", Path(__file__).with_name("flybench_task_indexer_decode.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

#: The task's bound (task.json tolerance.values.fp8).
TOLERANCE = 2e-5
SHAPES = [
    {"R": 6, "n": 6, "P": 4, "W": 262272, "pool": 4096, "L": [20000], "dtype": "fp8"},
    {"R": 12, "n": 4, "P": 1, "W": 1048704, "pool": 4096, "L": [6, 70, 129], "dtype": "fp8"},
    {"R": 18, "n": 6, "P": 4, "W": 262272, "pool": 4096, "L": [6, 9, 257], "dtype": "fp8"},
    {"R": 24, "n": 4, "P": 1, "W": 1048704, "pool": 4096, "L": [63, 64, 65, 100003, 4, 5], "dtype": "fp8"},
    {"R": 1, "n": 1, "P": 1, "W": 262272, "pool": 1024, "L": [1], "dtype": "fp8"},
    {"R": 13, "n": 6, "P": 1, "W": 262272, "pool": 4096, "dtype": "fp8"},
]


def _name(shape):
    return f"R{shape['R']}-n{shape['n']}-P{shape['P']}-W{shape['W']}" + ("-L" if "L" in shape else "-served")


@pytest.mark.parametrize("shape", SHAPES, ids=_name)
@pytest.mark.parametrize("distribution", ["heavy_tail"])
def test_paged_logits_match_the_reference(shape, distribution):
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, distribution, shape["R"] * 31 + shape["W"] % 977, device)
    (dims, dtype), = task.output_specs(shape).values()
    outputs = {"logits": torch.full(dims, float("nan"), dtype=dtype, device=device)}
    prepared = task.prepare(shape, inputs, outputs)
    task.run(prepared, inputs, outputs, shape)
    torch.cuda.synchronize()
    got, _ = task.decode("logits", outputs["logits"], None, outputs, inputs, shape)
    want = task.reference(inputs, shape)["logits"]
    limit = task.bound("logits", want, TOLERANCE, inputs, shape)
    got = got.double()
    inside = torch.isfinite(want)
    assert bool(torch.isfinite(got)[inside].all()), "a logit inside a row's context is not finite"
    over = ((got - want).abs() > limit) & inside
    assert not bool(over.any()), f"{int(over.sum())} logits beyond t F G (first at {over.nonzero()[0].tolist()})"
