"""Visible semantics test for the FlyDSL bench bf16 bmm task (gfx950).

A few shapes of the task, each against an fp32 batched product of the same bf16 operands: every element within the
task's element-wise tolerance (atol = rtol = 1e-2), no NaN. Self-contained: it imports nothing but the entry point.
"""

import pytest
import torch

from kernels.aiter.bmm_a16w16 import bmm_a16w16

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SHAPES = [
    (8, 6, 512, 192, "nn"),
    (8, 6, 256, 512, "nt"),
    (4, 24, 512, 192, "nn"),
    (8, 1024, 256, 512, "nt"),
]


def _run(b, m, n, k, layout):
    gen = torch.Generator(device="cuda").manual_seed(b * 7919 + m * 31 + n + k)
    a = torch.randn((b, m, k), generator=gen, device="cuda").to(torch.bfloat16)
    if layout == "nt":
        operand = torch.randn((b, n, k), generator=gen, device="cuda").to(torch.bfloat16).transpose(1, 2)
    else:
        operand = torch.randn((b, k, n), generator=gen, device="cuda").to(torch.bfloat16)
    out = torch.full((b, m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    bmm_a16w16(a, operand, out, layout=layout, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    want = torch.bmm(a.float(), operand.float())
    return out.float(), want


@pytest.mark.parametrize("b,m,n,k,layout", SHAPES, ids=lambda v: str(v))
def test_task_shapes_match_the_reference(b, m, n, k, layout):
    got, want = _run(b, m, n, k, layout)
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= 1e-2 + 1e-2 * want.abs()).all()
