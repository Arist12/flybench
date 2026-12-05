"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): preshuffled-B GEMM on 8-bit operands, `C = (A * sa) @
(B * sb)^T` in bf16.

The stock is aiter's own copy of FlyDSL's preshuffle GEMM, `aiter/ops/flydsl/kernels/preshuffle_gemm.py::
compile_preshuffle_gemm` at aiter 7a8a0a37 (FlyDSL's tree holds it under `kernels/aiter/kernels/`, stock patch
aiter-flydsl-7a8a0a37: aiter's files, imports rewritten), the kernel aiter's per-token fp8 GEMM dispatch runs for a
tuned row whose `libtype` is `flydsl` (`flydsl_preshuffle_gemm_a8`; the row's name, e.g.
`flydsl_bpreshuflle_128x256x128_F8_F8_B16_1x2x0x2_default`, is its tiles, then use_async_copy x waves_per_eu x
xcd_swizzle x lds_stage, then the scheduler). The task calls the launcher as that dispatch does without split-K: the
output buffer is also the kernel's partial-sum buffer and the split-K semaphore is an empty int32 tensor.

A is fp8 e4m3fn or int8 `[M, K]` with a per-row fp32 scale `sa[M]`; B is the
same dtype `[N, K]` with a per-row (per output column) scale `sb[N]`, stored in
the 16x16 preshuffled layout. Inputs follow
tests/kernels/test_preshuffle_gemm.py::test_mfma_a8_flyc_preshuffle (values
drawn with `torch.randn` in fp32, `pertoken_quant`, `shuffle_weight(layout=(16,
16))`); the reference is its `run_torch` in fp64 on the exact quantised
operands.

Trusted task layer: shapes and inputs, the fp64 reference, the PyTorch-eager
baseline, the adapter that calls the FlyDSL entry point of the tree under test
and the element-wise bound. Loaded by path by the worker and the oracle.
"""

import torch

QUANT = {"fp8": torch.float8_e4m3fn, "int8": torch.int8}
OUT = torch.bfloat16
N_ALIGN, K_ALIGN = 64, 128
_LAUNCHERS = {}


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def problem(shape):
    """(M, N, K); drawn N and K are rounded up to the kernel's granularity."""
    return int(shape["M"]), _up(shape["N"], N_ALIGN), _up(shape["K"], K_ALIGN)


def tiles(M, N, K):
    """FlyDSL's benchmark tiles by M bucket, else tiles that divide N and K."""
    if M <= 32:
        return (16, 128, 256) if N % 128 == 0 and K % 256 == 0 else (32, 64, 128)
    return (64, 256, 128) if N % 256 == 0 else (64, 64, 128)


def _draw(size, distribution, generator, device):
    if distribution == "normal":
        return torch.randn(size, generator=generator, device=device, dtype=torch.float32)
    raise ValueError(f"unknown distribution {distribution!r}")


def _quantise(x, dtype):
    """tests/utils.py::pertoken_quant: one fp32 scale per row, amax mapped to the dtype's max."""
    peak = torch.finfo(dtype).max if dtype.is_floating_point else torch.iinfo(dtype).max
    scale = x.abs().amax(dim=-1, keepdim=True) / peak
    scale[scale == 0] = 1.0
    return (x / scale).to(dtype), scale.view(-1).contiguous()


def shuffle(b):
    """tests/utils.py::shuffle_weight(layout=(16, 16)): 16 rows x 16 bytes per tile, tiles in (N/16, K) order."""
    n, k = b.shape
    pack = 16 // b.element_size()
    return b.view(n // 16, 16, k // 32, 32 // pack, pack).permute(0, 2, 3, 1, 4).contiguous().view(n, k)


def unshuffle(b, n, k):
    pack = 16 // b.element_size()
    return b.view(n // 16, k // 32, 32 // pack, 16, pack).permute(0, 3, 1, 2, 4).contiguous().view(n, k)


def output_specs(shape):
    M, N, _ = problem(shape)
    return {"c": ((M, N), OUT)}


def make_inputs(shape, distribution, seed, device):
    M, N, K = problem(shape)
    generator = torch.Generator(device=device).manual_seed(seed)
    dtype = QUANT[shape["dtype"]]
    a, sa = _quantise(_draw((M, K), distribution, generator, device), dtype)
    b, sb = _quantise(_draw((N, K), distribution, generator, device), dtype)
    return {"a": a.contiguous(), "b": shuffle(b.contiguous()), "sa": sa, "sb": sb}


def _operands(inputs, shape):
    M, N, K = problem(shape)
    a = inputs["a"].to(torch.float32).to(torch.float64) * inputs["sa"].to(torch.float64)[:, None]
    b = unshuffle(inputs["b"], N, K).to(torch.float32).to(torch.float64) * inputs["sb"].to(torch.float64)[:, None]
    return a, b, K


def reference(inputs, shape):
    a, b, _ = _operands(inputs, shape)
    return {"c": a @ b.T}


def scale(name, ref, inputs, shape):
    """Each element's own RMS scale, sqrt(sum_k (a_mk b_nk)^2): the size of C_mn for zero-mean operands, and what
    an fp32 accumulation's error grows with."""
    a, b, _ = _operands(inputs, shape)
    return ((a * a) @ (b * b).T).sqrt()


def bound(name, ref, tolerance, inputs, shape):
    """rtol * |C| + atol * scale + the output dtype's smallest subnormal: rtol is one bf16 ulp (twice the
    output's rounding), atol the production-set fraction of each element's RMS scale (task.json `tolerance`)."""
    out = torch.finfo(output_specs(shape)[name][1])
    return tolerance["rtol"] * ref.abs() + tolerance["atol"] * scale(name, ref, inputs, shape) + out.tiny * out.eps


def torch_eager(inputs, outputs, shape):
    M, N, K = problem(shape)
    a = inputs["a"].to(torch.float32) * inputs["sa"][:, None]
    b = unshuffle(inputs["b"], N, K).to(torch.float32) * inputs["sb"][:, None]
    outputs["c"].copy_(a @ b.T)


def _bytes(tensor):
    return tensor.view(torch.int8) if tensor.dtype == torch.float8_e4m3fn else tensor


def prepare(shape, inputs, outputs, launch=None):
    """The launcher for the stock tiles (`tiles`), or for a production baseline's `launch`: compile_preshuffle_gemm's
    tile and scheduling keywords."""
    from kernels.aiter.kernels.preshuffle_gemm import compile_preshuffle_gemm

    M, N, K = problem(shape)
    if launch is None:
        tile_m, tile_n, tile_k = tiles(M, N, K)
        knobs = {"tile_m": tile_m, "tile_n": tile_n, "tile_k": tile_k}
    else:
        knobs = dict(launch)
    key = (N, K, shape["dtype"], tuple(sorted(knobs.items())))
    if key not in _LAUNCHERS:
        _LAUNCHERS[key] = compile_preshuffle_gemm(N=N, K=K, in_dtype=shape["dtype"], out_dtype="bf16", **knobs)
    device = outputs["c"].device
    return _LAUNCHERS[key], torch.empty(0, dtype=OUT, device=device), torch.empty(0, dtype=torch.int32, device=device)


def run(prepared, inputs, outputs, shape):
    launch, bias, semaphore = prepared
    M, N, _ = problem(shape)
    launch(
        outputs["c"].view(-1),
        outputs["c"].view(-1),
        semaphore,
        _bytes(inputs["a"]).view(-1),
        _bytes(inputs["b"]).view(-1),
        inputs["sa"],
        inputs["sb"],
        bias,
        M,
        N,
        torch.cuda.current_stream(),
    )


# ---- external: production's kernel where its image runs another library's -------------------------------------


def external_aiter_bpreshuffle_ptpc(shape, inputs, outputs):
    """What Qwen3.8-Flash-Next's InferenceX image runs for a per-token fp8 linear whose (N, K) aiter has no FlyDSL row
    for: SGLang's Quark W8A8 FP8 linear calls aiter's `gemm_a8w8_bpreshuffle(XQ, WQ, x_scale, w_scale,
    dtype)` on the (16, 16)-preshuffled weight (sglang e9c18259 `apply_fp8_linear`), whose dispatch looks (cu_num, M,
    N, K) up in aiter's merged tuned table and runs that row's CK, CK-tile or FlyDSL kernel, else the CK module, whose
    own lookup falls back to its heuristic default. The activation's per-token scales [M, 1] and the weight's
    per-channel scales [N, 1] are the task's `sa` and `sb` (views, no copy); the weight is the task's preshuffled
    `b` (the same `shuffle_weight(layout=(16, 16))` bytes); the output is the tensor the call returns. The aiter is the
    external environment's (production's code at the image's pin, its modules built), first on the worker's path."""
    if shape["dtype"] != "fp8":
        raise ValueError("production's per-token GEMM here takes fp8 operands")
    import aiter

    M, N, _ = problem(shape)

    def call(inputs, outputs):
        outputs["c"] = aiter.gemm_a8w8_bpreshuffle(inputs["a"], inputs["b"], inputs["sa"].view(M, 1),
                                                   inputs["sb"].view(N, 1), dtype=OUT)

    return call
