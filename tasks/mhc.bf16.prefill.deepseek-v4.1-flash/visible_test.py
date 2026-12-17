"""Visible test of mhc.bf16.prefill: aiter's FlyDSL Mega-mHC seam as the tree ports it
(kernels/aiter/mega_mhc_kernels.py), built and called as the bench's adapter builds and calls it (the task's task.py,
installed beside this test as `flybench_task_mhc.py`), against the adapter's fp32 reference and element bound at the
task's calibrated tolerance (task.json): every element of every output. Cases: a single token, a prime token count,
the stack's first seam (no post), a row count off every tile, a mid-size prefill chunk and a larger one. The scored
evaluation adds the timed, held-out and drawn shapes and fresh seeds.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_mhc", Path(__file__).with_name("flybench_task_mhc.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

#: The task's tolerance (task.json: allclose, atol = rtol = 2e-2).
TOLERANCE = 0.02
CASES = [
    {"M": 1, "H": 5120, "P": 1, "Q": 1, "dtype": "bf16"},
    {"M": 37, "H": 5120, "P": 1, "Q": 1, "dtype": "bf16"},
    {"M": 64, "H": 5120, "P": 2, "Q": 1, "dtype": "bf16"},
    {"M": 135, "H": 5120, "P": 1, "Q": 1, "dtype": "bf16"},
    {"M": 257, "H": 5120, "P": 2, "Q": 1, "dtype": "bf16"},
    {"M": 1024, "H": 5120, "P": 1, "Q": 1, "dtype": "bf16"},
]


def _name(shape):
    return f"M{shape['M']}-P{shape['P']}-Q{shape['Q']}"


@pytest.mark.parametrize("shape", CASES, ids=[_name(shape) for shape in CASES])
def test_the_seam_matches_the_reference(shape):
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, 1000 + shape["M"], device)
    outputs = {name: torch.empty(dims, dtype=dtype, device=device)
               for name, (dims, dtype) in task.output_specs(shape).items()}
    prepared = task.prepare(shape, inputs, outputs)
    task.run(prepared, inputs, outputs, shape)
    torch.cuda.synchronize()
    reference = task.reference(inputs, shape)
    for name, want in reference.items():
        got = outputs[name].double()
        want = want.double()
        assert torch.isfinite(got).all(), f"{name}: non-finite values"
        over = (got - want).abs() > TOLERANCE + TOLERANCE * want.abs()
        assert not bool(over.any()), (f"{name}: {int(over.sum())} of {over.numel()} elements outside the bound, "
                                      f"worst {float(((got - want).abs() / (TOLERANCE + TOLERANCE * want.abs())).max()):.3f}")
