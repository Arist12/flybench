"""Visible semantics test for the FlyDSL bench aiter fp8 128-block-scale GEMM task.

Checks only what the interface promises, on a few shapes of both weight layouts, against an fp32 reference on the
exact fp8 codes and fp32 scales: every element within one bf16 ulp of the reference plus 1e-3 of its RMS scale, no
NaN, and no row past M written. The scored evaluation adds the timed and drawn shapes, fresh seeds and the
production-set bound. Self-contained: it imports nothing from aiter but the entry point.
"""

import pytest
import torch

from kernels.aiter.gemm_a8w8_blockscale import run_gemm_a8w8_blockscale

FP8 = torch.float8_e4m3fn
KERNELS = {False: "flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps0", True: "flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps1"}
SHAPES = [
    (1, 256, 256, False),
    (7, 1024, 1536, True),
    (300, 2624, 6144, True),
    (517, 12288, 2048, False),
    (1034, 9216, 2048, False),
    (2049, 2048, 2304, True),
    (4098, 2048, 512, False),
    (4545, 5120, 4096, True),
]


def _spread(rows, cols, row_block, generator):
    values = torch.randn((rows, cols), generator=generator, device="cuda")
    values *= torch.exp2(torch.rand((rows, 1), generator=generator, device="cuda") * 6 - 3)
    blocks = torch.exp2(torch.rand((-(-rows // row_block), cols // 128), generator=generator, device="cuda") * 4 - 2)
    return values * blocks.repeat_interleave(row_block, dim=0)[:rows].repeat_interleave(128, dim=1)


def _quantize(x, row_block):
    rows, cols = x.shape
    padded = -(-rows // row_block) * row_block
    full = torch.zeros((padded, cols), device=x.device)
    full[:rows] = x
    blocks = full.view(padded // row_block, row_block, cols // 128, 128)
    scale = blocks.abs().amax(dim=(1, 3)) / 448.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    codes = (blocks / scale[:, None, :, None]).clamp(-448, 448).to(FP8).view(padded, cols)[:rows]
    return codes.contiguous(), scale.contiguous()


def _shuffle(w):
    n, k = w.shape
    return w.view(n // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).contiguous().view(n, k)


@pytest.mark.parametrize("m,n,k,preshuffled", SHAPES, ids=lambda v: str(v))
def test_blockscale_gemm_matches_the_reference(m, n, k, preshuffled):
    generator = torch.Generator(device="cuda").manual_seed(m * 7919 + n * 31 + k)
    x, xs = _quantize(_spread(m, k, 1, generator), 1)
    w, ws = _quantize(_spread(n, k, 128, generator), 128)
    xs_t = xs.t().contiguous()
    out = torch.full((m + 5, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    run_gemm_a8w8_blockscale(x, _shuffle(w) if preshuffled else w, xs_t.t(), ws, out[:m], KERNELS[preshuffled],
                             preshuffled)
    torch.cuda.synchronize()
    a = x.double() * xs.double().repeat_interleave(128, dim=1)
    b = w.double() * ws.double().repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)
    want = a @ b.T
    scale = ((a * a) @ (b * b).T).sqrt()
    got = out[:m].double()
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= 2.0 ** -7 * want.abs() + 1e-3 * scale + 1e-30).all()
    assert torch.isnan(out[m:]).all(), "rows past M were written"
