"""Visible test of mhc.bf16.prefill: aiter's FlyDSL Mega-mHC seam as the tree ports it
(kernels/aiter/mega_mhc_kernels.py), built and called as the bench's adapter builds and calls it (the task's task.py,
installed beside this test as `flybench_task_mhc.py`), against the adapter's fp64 reference and element bound at the
task's calibrated tolerance (task.json): every element of every output, the MXFP8 layer input decoded from its codes
and exponent bytes. Cases: a single token, a prime token count with the MXFP8 output, the stack's first seam (no
post), a row count off every tile, a no-post MXFP8 seam and a mid-size prefill chunk; the checkpoint-like and the
wide-magnitude distributions. The scored evaluation adds the timed, held-out and drawn shapes and fresh seeds.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location("flybench_task_mhc", Path(__file__).with_name("flybench_task_mhc.py"))
task = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(task)

#: The calibrated tolerance (task.json).
TOLERANCE = {"t": 1e-6, "t_gates": 0.012, "q": 1.5}
CASES = [
    ({"M": 1, "H": 5120, "P": 1, "Q": 1, "dtype": "bf16"}, "structured"),
    ({"M": 37, "H": 5120, "P": 1, "Q": 2, "dtype": "bf16"}, "structured"),
    ({"M": 64, "H": 5120, "P": 2, "Q": 1, "dtype": "bf16"}, "normal"),
    ({"M": 135, "H": 5120, "P": 1, "Q": 1, "dtype": "bf16"}, "heavy_tail"),
    ({"M": 257, "H": 5120, "P": 2, "Q": 2, "dtype": "bf16"}, "heavy_tail"),
    ({"M": 1024, "H": 5120, "P": 1, "Q": 2, "dtype": "bf16"}, "structured"),
]


def _name(case):
    shape, distribution = case
    return f"M{shape['M']}-P{shape['P']}-Q{shape['Q']}-{distribution}"


@pytest.mark.parametrize("case", CASES, ids=[_name(case) for case in CASES])
def test_the_seam_matches_the_reference(case):
    shape, distribution = case
    device = torch.device("cuda")
    inputs = task.make_inputs(shape, distribution, 1000 + shape["M"], device)
    outputs = {name: torch.empty(dims, dtype=dtype, device=device)
               for name, (dims, dtype) in task.output_specs(shape).items()}
    prepared = task.prepare(shape, inputs, outputs)
    task.run(prepared, inputs, outputs, shape)
    torch.cuda.synchronize()
    reference = task.reference(inputs, shape)
    for name, want in reference.items():
        got = outputs[name]
        if name in task.DECODED_OUTPUTS:
            got, _ = task.decode(name, got.cpu(), None, {k: v.cpu() for k, v in outputs.items()}, inputs, shape)
        got = got.to(device=want.device, dtype=torch.float64).reshape(want.shape)
        assert torch.isfinite(got).all(), f"{name}: non-finite values"
        limit = task.bound(name, want, TOLERANCE, inputs, shape)
        over = (got - want).abs() > limit
        assert not bool(over.any()), (f"{name}: {int(over.sum())} of {over.numel()} elements outside the bound, "
                                      f"worst {float(((got - want).abs() / limit.clamp_min(1e-300)).max()):.3f}")
