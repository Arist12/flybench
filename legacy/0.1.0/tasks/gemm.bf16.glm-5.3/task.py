"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): A16W16 GEMM on gfx950, `C = A @ B` in the input dtype ("nt"
layout).

The stock is aiter's own copy of FlyDSL's gfx950 bf16/fp16 GEMM, `aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py::
gemm_a16w16` at aiter 7a8a0a37 (FlyDSL's tree holds it under `kernels/aiter/kernels/`, stock patch
aiter-flydsl-7a8a0a37: aiter's files, imports rewritten), the kernel aiter's tuned bf16 GEMM dispatch (`flydsl_hgemm`)
runs. It keeps the C tile in the output dtype, so an fp32 C is never rounded to 16 bits. The bench's starting
launch is production's aiter tuned row where the table dispatches this kernel (`default_launch`), so copying
that row is no gain; elsewhere it is the kernel's own default, except fp32-output shapes, which run the small-M
launch (the 256x256 tiles do not fit the LDS with an fp32 C tile).

A is bf16 or fp16 `[M, K]` row-major; B is logically `[K, N]` and column-major
(stored as a row-major `[N, K]` matrix, passed as its transpose); C is `[M, N]`
in the input dtype, or fp32 for dtype `bf16-f32out` (Kimi's fused
router gate, which production runs with fp32 output). Inputs follow tests/kernels/test_gemm_a16w16_gfx950.py::
create_inputs (`uniform_(-1, 1)` in the input dtype); the reference is its
`ref_func` in fp32 on the exact operands (FlyDSL's is `torch.mm` in the input
dtype). FlyDSL's check_acc tolerance for split_k = k_waves = 1 and no bias
(atol = t * sqrt(K / 8192), rtol = t, t = 0.2 for bf16 and 0.05 for fp16)
allows a 20% error on every element; every element is held to `bound`
instead, which is set from production's kernels.

This task layer holds N at 8, the kernel's own granularity (FlyDSL's tests run N a multiple of 8), not 32:
production's N 6288 (Kimi's linear attention fused_qkvg_proj at TP8) runs at 6288, as production computes it, where
an earlier alignment of 32 padded it to 6304. K stays at 128.

Trusted task layer: shapes and inputs, the reference, the PyTorch-eager
baseline, the adapter that calls the FlyDSL entry point of the tree under test,
and the element-wise bound. Loaded by path by the worker and the oracle.
"""

import torch


#: The operand dtype is bf16/fp16; the reference keeps it and lets the matmul accumulate in fp32
#: (Reference precision).
REF = torch.float32

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "bf16-f32out": torch.bfloat16}
#: The output's dtype where it is not the operands' (`bf16-f32out`: bf16 operands, fp32 C, as Kimi's fused router gate
#: calls aiter's gemm_a16w16 with out_dtype float32).
OUT_DTYPES = {"bf16-f32out": torch.float32}
#: N at the kernel's granularity, 8 (an earlier alignment of 32 padded production's N 6288 to 6304).
N_ALIGN, K_ALIGN = 8, 128
SMALL_M = {"block_m": 64, "block_n": 64, "block_k": 64, "stages": 5, "m_waves": 2, "n_waves": 2, "group_m": 0,
           "use_half_tile_interleaved": False}

#: Production's aiter bf16 tuned row at every shape where the table dispatches this kernel
#: (aiter 285579b6211b0da30f35b91a890c29c823597cd1, model_configs/glm5_bf16_tuned_gemm.csv at the
#: lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261025 pin): the launch each shape's bar runs. The bench starts the
#: task from it, so copying production's row is no gain; the bar is production's kernel at the same launch
#: (D4, F68).
PRODUCTION_LAUNCH = {
    (24, 32, 6144): {
        "block_m": 16, "block_n": 16, "block_k": 128, "stages": 7, "split_k": 8, "m_waves": 1, "n_waves": 1,
        "k_waves": 1, "group_m": 0, "use_half_tile_interleaved": False,
    },
    (72, 32, 6144): {
        "block_m": 16, "block_n": 32, "block_k": 128, "stages": 6, "split_k": 8, "m_waves": 1, "n_waves": 2,
        "k_waves": 1, "group_m": 0, "use_half_tile_interleaved": False,
    },
    (120, 32, 6144): {
        "block_m": 16, "block_n": 32, "block_k": 128, "stages": 6, "split_k": 8, "m_waves": 1, "n_waves": 2,
        "k_waves": 1, "group_m": 0, "use_half_tile_interleaved": False,
    },
    (24, 256, 6144): {
        "block_m": 32, "block_n": 32, "block_k": 64, "stages": 8, "split_k": 8, "m_waves": 2, "n_waves": 1,
        "k_waves": 1, "group_m": 0, "use_half_tile_interleaved": False,
    },
    (72, 256, 6144): {
        "block_m": 32, "block_n": 32, "block_k": 64, "stages": 7, "split_k": 6, "m_waves": 2, "n_waves": 2,
        "k_waves": 1, "group_m": 0, "use_half_tile_interleaved": False,
    },
    (120, 256, 6144): {
        "block_m": 32, "block_n": 32, "block_k": 64, "stages": 7, "split_k": 6, "m_waves": 2, "n_waves": 2,
        "k_waves": 1, "group_m": 0, "use_half_tile_interleaved": False,
    },
}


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


def default_launch(M, N=None, K=None, dtype=None):
    """The bench's launch for the starting code: production's tuned row where aiter's table dispatches
    this kernel (the shape's bar), else FlyDSL's small-M test policy or the kernel's own default."""
    if N is not None and K is not None:
        row = PRODUCTION_LAUNCH.get((int(M), int(N), int(K)))
        if row is not None:
            return dict(row)
    return policy(M, dtype)


def output_specs(shape):
    M, N, _ = problem(shape)
    return {"c": ((M, N), OUT_DTYPES.get(shape["dtype"], DTYPES[shape["dtype"]]))}


def make_inputs(shape, seed, device):
    """One GPU MODE-style draw: standard-normal A `[M, K]` and B `[N, K]` in the operand dtype (D11, F2)."""
    M, N, K = problem(shape)
    generator = torch.Generator(device=device).manual_seed(seed)
    dtype = DTYPES[shape["dtype"]]
    a = torch.randn((M, K), generator=generator, device=device, dtype=torch.float32).to(dtype)
    b = torch.randn((N, K), generator=generator, device=device, dtype=torch.float32).to(dtype)
    return {"a": a.contiguous(), "b": b.contiguous()}


def reference(inputs, shape):
    """The operands stay in their own dtype (bf16/fp16 are exact); the matmul accumulates in fp32 and the oracle
    casts to the output dtype (Reference precision)."""
    return {"c": inputs["a"] @ inputs["b"].T}


def scale(name, ref, inputs, shape):
    """Each element's own RMS scale, sqrt(sum_k (a_mk b_nk)^2): the size of C_mn for zero-mean operands, and what
    an fp32 accumulation's error grows with. The operands are bf16/fp16, the matmul accumulates in fp32."""
    a, b = inputs["a"], inputs["b"]
    return ((a * a) @ (b * b).T).float().sqrt()


def bound(name, ref, tolerance, inputs, shape):
    """The task-layer form at the family value (F9): rtol * |ref| + atol * S, S the element's RMS magnitude
    sqrt(sum_k (a_mk b_nk)^2). No other constant: task.json carries the family's rtol = atol = 1e-2."""
    return float(tolerance["rtol"]) * ref.float().abs() + float(tolerance["atol"]) * scale(name, ref, inputs, shape)


def torch_eager(inputs, outputs, shape):
    if outputs["c"].dtype != inputs["a"].dtype:  # an fp32 C from bf16 operands: the product in fp32
        torch.mm(inputs["a"].float(), inputs["b"].float().t(), out=outputs["c"])
        return
    torch.mm(inputs["a"], inputs["b"].t(), out=outputs["c"])


def prepare(shape, inputs, outputs, launch=None):
    """`gemm_a16w16` with the bench's launch (`default_launch`: production's tuned row where aiter dispatches
    this kernel, else the stock policy), or with a production baseline's `launch`: its user_kwargs."""
    from kernels.aiter.kernels.gemm_a16w16_gfx950 import gemm_a16w16

    return gemm_a16w16, dict(launch) if launch is not None else default_launch(
        *problem(shape), dtype=shape["dtype"])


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


def external_aiter_triton_gemm_a16w16(shape, inputs, outputs):
    """What vLLM runs for Kimi-K3's shared-expert down_proj at 16-32 rows (rocm_unquantized_gemm -> aiter
    tuned_gemm): aiter's tuned bf16 row there is `libtype triton, kernelName auto` (configs/model_configs/
    kimik3_bf16_tuned_gemm.csv rows M 16 and 32, N 7168, K 768, at cfd29639 as at 285579b6), so `triton_gemm` calls
    aiter's Triton `gemm_a16w16(inp, weights, bias=None, dtype=otype, y=out)` with its own config for (M, N, K)
    (aiter/tuned_gemm.py:775-794 at cfd29639); the logits are the tensor it returns. The aiter and Triton are the
    external environment's."""
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16 as triton_gemm_a16w16

    def call(inputs, outputs):
        outputs["c"] = triton_gemm_a16w16(inputs["a"], inputs["b"], bias=None, dtype=inputs["a"].dtype)

    return call


def external_aiter_flydsl_hgemm(shape, inputs, outputs, kernel):
    """What vLLM runs where aiter's tuned bf16 row names a FlyDSL kernel this task's starter cannot express (the
    band-stream `pbs` policy, aiter/ops/flydsl/gemm_a16w16_band.py at cfd29639): aiter tuned_gemm's `flydsl_gemm`
    parses the row's kernelName (`kernel`, from bars.json) with `get_flydsl_hgemm_kernel_params` and calls
    `flydsl_hgemm(inp, weights, out=..., **params)` (aiter/tuned_gemm.py:665-720 at cfd29639), the aiter and FlyDSL
    being the external environment's; the lookup is done once outside the timed call."""
    from aiter.ops.flydsl import gemm_kernels

    params = gemm_kernels.get_flydsl_hgemm_kernel_params(kernel)
    if params is None:
        raise ValueError(f"aiter's catalog does not parse {kernel}")
    policy = params["policy"] if params["policy"] in (gemm_kernels.SKINNY_POLICY, "bs") else (
        "ht" if params["use_half_tile_interleaved"] else "ft")
    kwargs = {key: params[key] for key in ("block_m", "block_n", "block_k", "split_k", "m_waves", "n_waves",
                                           "k_waves", "stages", "group_m", "k_stagger", "b_non_temporal")}

    def call(inputs, outputs):
        gemm_kernels.flydsl_hgemm(inputs["a"], inputs["b"], out=outputs["c"], bias=None, policy=policy,
                                  out_dtype=outputs["c"].dtype, **kwargs)

    return call
