"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): A16W16 GEMM on gfx950, `C = A @ B` in the input dtype ("nt"
layout).

The stock is aiter's own copy of FlyDSL's gfx950 bf16/fp16 GEMM, `aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py::
gemm_a16w16` at aiter 7a8a0a37 (FlyDSL's tree holds it under `kernels/aiter/kernels/`, stock patch
aiter-flydsl-7a8a0a37: aiter's files, imports rewritten), the kernel aiter's tuned bf16 GEMM dispatch (`flydsl_hgemm`)
runs. It keeps the C tile in the output dtype, so an fp32 C is never rounded to 16 bits; its default launch (256x256
tiles) does not fit the LDS with an fp32 C tile, so fp32-output shapes run the small-M launch (`policy`).

A is bf16 or fp16 `[M, K]` row-major; B is logically `[K, N]` and column-major
(stored as a row-major `[N, K]` matrix, passed as its transpose); C is `[M, N]`
in the input dtype, or fp32 for dtype `bf16-f32out` (Kimi's fused
router gate, which production runs with fp32 output). Inputs follow tests/kernels/test_gemm_a16w16_gfx950.py::
create_inputs (`uniform_(-1, 1)` in the input dtype); the reference is its
`ref_func` in fp64 on the exact operands (FlyDSL's is `torch.mm` in the input
dtype). FlyDSL's check_acc tolerance for split_k = k_waves = 1 and no bias
(atol = t * sqrt(K / 8192), rtol = t, t = 0.2 for bf16 and 0.05 for fp16)
allows a 20% error on every element; every element is held to `bound`
instead, which is set from production's kernels.

This task layer holds N at 8, the kernel's own granularity (FlyDSL's tests run N a multiple of 8), not 32:
production's N 6288 (Kimi's linear attention fused_qkvg_proj at TP8) runs at 6288, as production computes it, where
an earlier alignment of 32 padded it to 6304. K stays at 128.

Trusted task layer: shapes and inputs, the fp64 reference, the PyTorch-eager
baseline, the adapter that calls the FlyDSL entry point of the tree under test,
and the element-wise bound. Loaded by path by the worker and the oracle.
"""

import torch

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "bf16-f32out": torch.bfloat16}
#: The output's dtype where it is not the operands' (`bf16-f32out`: bf16 operands, fp32 C, as Kimi's fused router gate
#: calls aiter's gemm_a16w16 with out_dtype float32).
OUT_DTYPES = {"bf16-f32out": torch.float32}
#: N at the kernel's granularity, 8 (an earlier alignment of 32 padded production's N 6288 to 6304).
N_ALIGN, K_ALIGN = 8, 128
SMALL_M = {"block_m": 64, "block_n": 64, "block_k": 64, "stages": 5, "m_waves": 2, "n_waves": 2, "group_m": 0,
           "use_half_tile_interleaved": False}


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def problem(shape):
    """(M, N, K); drawn N and K are rounded up to the kernel's granularity (N 8, K 128): every production shape
    of the task runs at its own N and K."""
    return int(shape["M"]), _up(shape["N"], N_ALIGN), _up(shape["K"], K_ALIGN)


def policy(M, dtype=None):
    """FlyDSL's small-M test policy (test_gemm_a16w16_acc_small_m) for M <= 64 and for every fp32-output shape (the
    kernel's own default, 256x256 tiles, does not fit the LDS with an fp32 C tile), else the kernel's own default."""
    return dict(SMALL_M) if M <= 64 or dtype in OUT_DTYPES else {}


def _draw(size, distribution, generator, device):
    if distribution == "uniform":
        return torch.rand(size, generator=generator, device=device, dtype=torch.float32) * 2.0 - 1.0
    raise ValueError(f"unknown distribution {distribution!r}")


def output_specs(shape):
    M, N, _ = problem(shape)
    return {"c": ((M, N), OUT_DTYPES.get(shape["dtype"], DTYPES[shape["dtype"]]))}


def make_inputs(shape, distribution, seed, device):
    M, N, K = problem(shape)
    generator = torch.Generator(device=device).manual_seed(seed)
    dtype = DTYPES[shape["dtype"]]
    a = _draw((M, K), distribution, generator, device).to(dtype)
    b = _draw((N, K), distribution, generator, device).to(dtype)
    return {"a": a.contiguous(), "b": b.contiguous()}


def reference(inputs, shape):
    return {"c": inputs["a"].to(torch.float64) @ inputs["b"].to(torch.float64).T}


def scale(name, ref, inputs, shape):
    """Each element's own RMS scale, sqrt(sum_k (a_mk b_nk)^2): the size of C_mn for zero-mean operands, and what
    an fp32 accumulation's error grows with."""
    a, b = inputs["a"].to(torch.float64), inputs["b"].to(torch.float64)
    return ((a * a) @ (b * b).T).sqrt()


def bound(name, ref, tolerance, inputs, shape):
    """rtol * |out| + atol * scale + the output dtype's smallest subnormal: rtol is one ulp of the output
    dtype (twice its rounding), atol the production-set fraction of each element's RMS scale (task.json
    `tolerance`)."""
    out = torch.finfo(output_specs(shape)[name][1])
    return tolerance["rtol"] * ref.abs() + tolerance["atol"] * scale(name, ref, inputs, shape) + out.tiny * out.eps


def torch_eager(inputs, outputs, shape):
    if outputs["c"].dtype != inputs["a"].dtype:  # an fp32 C from bf16 operands: the product in fp32
        torch.mm(inputs["a"].float(), inputs["b"].float().t(), out=outputs["c"])
        return
    torch.mm(inputs["a"], inputs["b"].t(), out=outputs["c"])


def prepare(shape, inputs, outputs, launch=None):
    """`gemm_a16w16` with the stock launch (`policy`), or with a production baseline's `launch`: its user_kwargs."""
    from kernels.aiter.kernels.gemm_a16w16_gfx950 import gemm_a16w16

    return gemm_a16w16, dict(launch) if launch is not None else policy(problem(shape)[0], shape["dtype"])


def run(prepared, inputs, outputs, shape):
    gemm, user_kwargs = prepared
    gemm(inputs["a"], inputs["b"].t(), outputs["c"], user_kwargs=user_kwargs, stream=torch.cuda.current_stream(),
         layout="nt")


def external_aiter_gemm_a16w16(shape, inputs, outputs, launch):
    """What production runs for Kimi-K3's and Kimi-K3.1-Pro's fused router gate under SGLang (`a16w16_into`, the
    merged MoE front's fp32-output GEMM): aiter's own copy of this kernel, `gemm_a16w16`
    (aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py as the external environment carries it, at the configuration's
    pin, on production's FlyDSL release), with production's launch (`launch`: the user_kwargs of aiter's bf16 tuned row
    at the nearest M, a dict or its JSON) into the fp32 output."""
    import json

    from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 import gemm_a16w16 as aiter_gemm

    user_kwargs = json.loads(launch) if isinstance(launch, str) else dict(launch)

    def call(inputs, outputs):
        aiter_gemm(inputs["a"], inputs["b"].t(), outputs["c"], user_kwargs=user_kwargs,
                   stream=torch.cuda.current_stream(), layout="nt")

    return call


def external_torch_matmul(shape, inputs, outputs):
    """SGLang's LM head (`LogitsProcessor._get_logits`): `torch.matmul(hidden_states, lm_head.weight.T)`, a
    hipBLASLt GEMM; the logits are the tensor it returns, as in the engine."""

    def call(inputs, outputs):
        outputs["c"] = torch.matmul(inputs["a"], inputs["b"].T)

    return call


def external_torch_linear(shape, inputs, outputs):
    """aiter tuned_gemm where its tables have no row for the shape (`torch_gemm`): `F.linear(inp, weights)`, a
    hipBLASLt GEMM."""

    def call(inputs, outputs):
        outputs["c"] = torch.nn.functional.linear(inputs["a"], inputs["b"])

    return call
