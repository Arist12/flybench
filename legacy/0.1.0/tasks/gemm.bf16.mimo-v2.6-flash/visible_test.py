"""Visible semantics test for the FlyDSL bench A16W16 GEMM task (gfx950).

Two parts. The bench's own calls (layout "nt", the stock launch policy) on a few shapes of each dtype, against an
fp32 reference on the exact operands: every element within one ulp of the output dtype plus 1e-3 of its RMS scale, no
NaN, and no row past M written. Then launches the interface names beyond the bench's calls (split-K, slice-K, the
other layouts, a bias, a K that is a multiple of 64 but not of 128, a small N), held to the tolerance of FlyDSL's own
accuracy test (atol 0.2 sqrt(K / 8192) x split-K x k-waves, 1.5x with a bias, rtol 0.2; 0.05 for fp16). The scored
evaluation adds the timed and drawn shapes, fresh seeds and the production-set bound. Self-contained: it imports
nothing but the entry point.
"""

import pytest
import torch

from kernels.aiter.kernels.gemm_a16w16_gfx950 import gemm_a16w16

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SMALL_M = {"block_m": 64, "block_n": 64, "block_k": 64, "stages": 5, "m_waves": 2, "n_waves": 2, "group_m": 0,
           "use_half_tile_interleaved": False}
DTYPES = {"bf16": (torch.bfloat16, torch.bfloat16), "fp16": (torch.float16, torch.float16),
          "bf16-f32out": (torch.bfloat16, torch.float32)}
#: One ulp of the output dtype (twice its rounding).
RTOL = {torch.bfloat16: 2.0 ** -7, torch.float16: 2.0 ** -10, torch.float32: 2.0 ** -7}


def policy(m, dtype):
    """The bench's launch: the small-M policy for M <= 64 and for fp32 output, else the kernel's default."""
    return dict(SMALL_M) if m <= 64 or dtype == "bf16-f32out" else {}


#: (M, N, K, dtype) the bench calls with its policy.
BENCH = [
    (1, 1024, 2048, "bf16"),
    (7, 6288, 7168, "bf16"),
    (100, 6288, 7168, "bf16"),
    (517, 4032, 4096, "bf16"),
    (3, 64, 256, "fp16"),
    (1000, 4032, 4096, "fp16"),
    (16, 6016, 7168, "bf16-f32out"),
    (70, 6016, 7168, "bf16-f32out"),
]

#: (M, N, K, dtype, layout, bias, launch) the interface names beyond the bench's calls.
NAMED = [
    (32, 6288, 7168, "bf16", "nt", False,
     {"block_m": 32, "block_n": 64, "block_k": 128, "stages": 5, "split_k": 2, "m_waves": 1, "n_waves": 4,
      "k_waves": 1, "group_m": 0, "use_half_tile_interleaved": False}),
    (16, 3584, 7168, "bf16-f32out", "nt", False,
     {"block_m": 16, "block_n": 64, "block_k": 64, "stages": 8, "split_k": 4, "m_waves": 1, "n_waves": 2,
      "k_waves": 1, "group_m": 0, "use_half_tile_interleaved": False}),
    (8, 20480, 7168, "bf16", "nt", False,
     {"block_m": 16, "block_n": 96, "block_k": 128, "stages": 3, "split_k": 1, "m_waves": 1, "n_waves": 2,
      "k_waves": 2, "group_m": 0, "use_half_tile_interleaved": False}),
    (64, 256, 512, "bf16", "nn", False, SMALL_M),
    (64, 256, 512, "bf16", "tn", False, SMALL_M),
    (64, 256, 512, "fp16", "tt", False, SMALL_M),
    (64, 256, 512, "bf16", "nt", True, SMALL_M),
    (40, 128, 192, "bf16", "nt", False,
     {"block_m": 64, "block_n": 64, "block_k": 64, "stages": 2, "m_waves": 2, "n_waves": 2, "group_m": 0,
      "use_half_tile_interleaved": False}),
    (5, 72, 256, "bf16", "nt", False, SMALL_M),
]


def _matrix(rows, cols, dtype, transposed, generator):
    """A logical [rows, cols] matrix, column-major when `transposed`, uniform in [-1, 1)."""
    if transposed:
        base = torch.rand((cols, rows), generator=generator, device="cuda") * 2 - 1
        return base.to(dtype).t()
    return (torch.rand((rows, cols), generator=generator, device="cuda") * 2 - 1).to(dtype)


def _run(m, n, k, dtype, layout, bias, launch):
    in_dtype, out_dtype = DTYPES[dtype]
    generator = torch.Generator(device="cuda").manual_seed(m * 7919 + n * 31 + k)
    a = _matrix(m, k, in_dtype, layout[0] == "t", generator)
    b = _matrix(k, n, in_dtype, layout[1] == "t", generator)
    vector = (torch.rand((n,), generator=generator, device="cuda") * 10 + 10).to(in_dtype) if bias else None
    out = torch.full((m + 3, n), float("nan"), dtype=out_dtype, device="cuda")
    gemm_a16w16(a, b, out[:m], bias=vector, user_kwargs=launch, stream=torch.cuda.current_stream(), layout=layout)
    torch.cuda.synchronize()
    want = a.double() @ b.double()
    if vector is not None:
        want = want + vector.double()
    scale = ((a.double() * a.double()) @ (b.double() * b.double())).sqrt()
    assert torch.isnan(out[m:]).all(), "rows past M were written"
    return out[:m].double(), want, scale, out_dtype


@pytest.mark.parametrize("m,n,k,dtype", BENCH, ids=lambda v: str(v))
def test_bench_calls_match_the_reference(m, n, k, dtype):
    got, want, scale, out_dtype = _run(m, n, k, dtype, "nt", False, policy(m, dtype))
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= RTOL[out_dtype] * want.abs() + 1e-3 * scale + 1e-30).all()


@pytest.mark.parametrize("m,n,k,dtype,layout,bias,launch", NAMED, ids=lambda v: str(v))
def test_named_launches_are_honoured(m, n, k, dtype, layout, bias, launch):
    got, want, _, _ = _run(m, n, k, dtype, layout, bias, launch)
    k_scale = (k / 8192) ** 0.5 * launch.get("split_k", 1) * launch.get("k_waves", 1)
    t = 0.05 if dtype == "fp16" else 0.2
    atol = t * k_scale * (1.5 if bias else 1.0)
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= atol + t * want.abs()).all()
