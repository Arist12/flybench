"""Visible semantics test for the FlyDSL bench preshuffled-B 8-bit GEMM task (gfx950).

Checks only what the interface promises, on a few shapes of both input dtypes (the bench's tiles, and production's
launch on one), against an fp64 reference on the exact quantised operands: every element within one bf16 ulp of the
reference plus 1e-3 of its RMS scale, no NaN, and no row past M written. The scored evaluation adds the timed and
drawn shapes, fresh seeds and the production-set bound. Self-contained: it imports nothing but the entry point.
"""

import pytest
import torch

from kernels.aiter.kernels.preshuffle_gemm import compile_preshuffle_gemm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

QUANT = {"fp8": torch.float8_e4m3fn, "int8": torch.int8}
PRODUCTION = {"tile_m": 128, "tile_n": 256, "tile_k": 128, "use_async_copy": True, "waves_per_eu": 2,
              "xcd_swizzle": 0, "lds_stage": 2, "enable_scheduler": True}
#: (M, N, K, dtype, launch); None is the bench's tiles for the shape.
SHAPES = [
    (1, 2560, 6144, "fp8", None),
    (7, 512, 256, "int8", None),
    (33, 1024, 2048, "fp8", None),
    (300, 2560, 6144, "fp8", None),
    (517, 64, 128, "fp8", None),
    (1000, 4096, 512, "int8", None),
    (4097, 2560, 6144, "fp8", None),
    (2049, 2560, 6144, "fp8", PRODUCTION),
]


def tiles(m, n, k):
    """The bench's tiles by M bucket, else tiles that divide N and K."""
    if m <= 32:
        return (16, 128, 256) if n % 128 == 0 and k % 256 == 0 else (32, 64, 128)
    return (64, 256, 128) if n % 256 == 0 else (64, 64, 128)


def _quantise(x, dtype):
    peak = torch.finfo(dtype).max if dtype.is_floating_point else torch.iinfo(dtype).max
    scale = x.abs().amax(dim=-1, keepdim=True) / peak
    scale[scale == 0] = 1.0
    return (x / scale).to(dtype), scale.view(-1).contiguous()


def _shuffle(b):
    n, k = b.shape
    return b.view(n // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).contiguous().view(n, k)


def _bytes(t):
    return t.view(torch.int8) if t.dtype == torch.float8_e4m3fn else t


@pytest.mark.parametrize("m,n,k,dtype,launch", SHAPES, ids=lambda v: str(v))
def test_preshuffle_gemm_matches_the_reference(m, n, k, dtype, launch):
    generator = torch.Generator(device="cuda").manual_seed(m * 7919 + n * 31 + k)
    a, sa = _quantise(torch.randn((m, k), generator=generator, device="cuda"), QUANT[dtype])
    b, sb = _quantise(torch.randn((n, k), generator=generator, device="cuda"), QUANT[dtype])
    if launch is None:
        tile_m, tile_n, tile_k = tiles(m, n, k)
        launch = {"tile_m": tile_m, "tile_n": tile_n, "tile_k": tile_k}
    run = compile_preshuffle_gemm(N=n, K=k, in_dtype=dtype, out_dtype="bf16", **launch)
    out = torch.full((m + 5, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    bias = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    semaphore = torch.empty(0, dtype=torch.int32, device="cuda")
    c = out[:m].view(-1)
    run(c, c, semaphore, _bytes(a).view(-1), _bytes(_shuffle(b.contiguous())).view(-1), sa, sb, bias, m, n,
        torch.cuda.current_stream())
    torch.cuda.synchronize()
    x = a.to(torch.float32).double() * sa.double()[:, None]
    w = b.to(torch.float32).double() * sb.double()[:, None]
    want = x @ w.T
    scale = ((x * x) @ (w * w).T).sqrt()
    got = out[:m].double()
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= 2.0 ** -7 * want.abs() + 1e-3 * scale + 1e-30).all()
    assert torch.isnan(out[m:]).all(), "rows past M were written"
