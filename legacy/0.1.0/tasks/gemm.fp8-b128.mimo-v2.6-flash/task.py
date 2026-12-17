"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): fp8 GEMM with 128x128 weight blocks and 1x128 activation groups.

`out[m, n] = sum_kb xs[m, kb] * ws[n // 128, kb] * sum_{k in block kb} x[m, k] * w[n, k]`, in bf16.

The stock is aiter's `aiter/ops/flydsl/gemm_a8w8_blockscale.py::run_gemm_a8w8_blockscale` (kernel
`kernels/gemm_a8w8_blockscale_8wave.py`, 256x256x128 tiles, 8 waves), the FlyDSL path of aiter's
`gemm_a8w8_blockscale` (plain weights) and `gemm_a8w8_blockscale_bpreshuffle` (weights preshuffled (16, 16)): a
gfx950 tuned row whose `libtype` is `flydsl` names it, `flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps0` or `_ps1`,
and aiter runs it with that name. vLLM's Qwen3.6-35B-A3B FP8 prefill runs it today (amd-aiter 0.1.28.post1, plain
weights); SGLang's preshuffled path reaches it with aiter 581579ab (its gfx950 pin since 2026-11-17). The stock is
aiter main 7a8a0a37's files: the kernel and its tile table (`kernels/gemm_a8w8_blockscale_8wave.py`,
`gemm_tune/flydsl_gemm_a8w8_blockscale_common.py`) are byte for byte those of 98237ce4, 0.1.28.post1 and 581579ab;
7a8a0a37's wrapper only builds the launcher through aiter's AOT launcher cache (off in this tree, where every launch
takes the JIT path) and launches on the input device's current stream. FlyDSL's tree holds them under
`kernels/aiter/` (stock patch aiter-flydsl-7a8a0a37: aiter 7a8a0a37's files, imports rewritten).

Shape keys: `M` tokens, `N` output features, `K` the reduction (production's: a multiple of 128; the stock's limit is
256, so `problem` holds a K of 128 or 384 rounded up to 256, the activations and weights zero past it, and every side,
the production kernels timed as the bar included, runs those same padded operands), `layout` the
weights' layout (1 plain, 2 preshuffled (16, 16); production's `ps0` and `ps1`), `dtype` (the output, bf16 as served). Inputs are made
as production makes them: activations quantized to fp8 e4m3fn in 1x128 groups along K with one fp32 scale each
(amax / 448), weights in 128x128 blocks with one fp32 scale each. The activation scales are passed in the kernel's
own layout, [K/128, M] with M contiguous (an (M, K/128) view with strides (1, M)), as SGLang's quantizer writes them
(`transpose_scale=True`): the wrapper then copies nothing. vLLM passes them row-major, and the wrapper transposes them
with a torch copy before the kernel; that copy is not this kernel's work and is not timed.

The reference dequantizes exactly those codes and scales and computes in fp32.

vLLM's row-major activation scales on the plain weights (layout 1) are still handed over in the kernel's [K/128, M]
layout: the stock's wrapper would transpose a row-major tensor with a torch copy, which the evaluator's attribution
rejects inside a timed call, so the task keeps the layout the stock reads in its FlyDSL kernel.

Trusted task layer: shapes and inputs, the fp32 reference, the PyTorch-eager baseline, the adapter that calls the
entry point of the tree under test and the element-wise bound. Loaded by path by the worker and the oracle.
"""

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float32

FP8 = torch.float8_e4m3fn
OUT = {"bf16": torch.bfloat16}
BLOCK = 128
#: The kernel's own limits (gemm_tune/flydsl_gemm_a8w8_blockscale_common.py::kernel_fits_shape): K a multiple of
#: 256, N of 16 when preshuffled (8 plain); shapes are rounded up to them.
K_ALIGN, N_ALIGN = 256, 16
#: The tuned-row kernel name production's dispatch passes for each layout (1 plain, 2 preshuffled).
KERNELS = {1: "flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps0", 2: "flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps1"}


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def problem(shape):
    """(M, N, K, preshuffled) as the kernel runs them."""
    return int(shape["M"]), max(N_ALIGN, _up(shape["N"], N_ALIGN)), max(K_ALIGN, _up(shape["K"], K_ALIGN)), \
        int(shape.get("layout", 1)) == 2


def output_specs(shape):
    M, N, _, _ = problem(shape)
    return {"out": ((M, N), OUT[shape["dtype"]])}


# ---- inputs -----------------------------------------------------------------------------------------------------


def _values(rows, cols, generator, device):
    """Standard-normal values (D11, F2)."""
    return torch.randn((rows, cols), generator=generator, device=device, dtype=torch.float32)


def quantize_groups(x):
    """1x128 groups along K: fp8 e4m3fn codes and one fp32 scale amax / 448 per group ([M, K/128]; 1 for a zero
    group), as aiter's per-1x128 quantizer."""
    rows, cols = x.shape
    groups = x.view(rows, cols // BLOCK, BLOCK)
    scale = groups.abs().amax(dim=-1) / 448.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    codes = (groups / scale[..., None]).clamp(-448.0, 448.0).to(FP8)
    return codes.view(rows, cols).contiguous(), scale.contiguous()


def quantize_blocks(w):
    """128x128 blocks: fp8 e4m3fn codes and one fp32 scale amax / 448 per block ([ceil(N/128), K/128])."""
    rows, cols = w.shape
    padded = _up(rows, BLOCK)
    full = torch.zeros((padded, cols), dtype=w.dtype, device=w.device)
    full[:rows] = w
    blocks = full.view(padded // BLOCK, BLOCK, cols // BLOCK, BLOCK)
    scale = blocks.abs().amax(dim=(1, 3)) / 448.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    codes = (blocks / scale[:, None, :, None]).clamp(-448.0, 448.0).to(FP8).view(padded, cols)[:rows]
    return codes.contiguous(), scale.contiguous()


def shuffle(w):
    """aiter shuffle_weight(w, layout=(16, 16)) on fp8 [N, K]: 16 rows x 16 bytes per tile, tiles in (N/16, K) order."""
    n, k = w.shape
    return w.view(n // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).contiguous().view(n, k)


def unshuffle(w):
    n, k = w.shape
    return w.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).contiguous().view(n, k)


def make_inputs(shape, seed, device):
    M, N, K, preshuffled = problem(shape)
    generator = torch.Generator(device=device).manual_seed(seed)
    x, xs = quantize_groups(_values(M, K, generator, device))
    w, ws = quantize_blocks(_values(N, K, generator, device))
    return {
        "x": x,
        # [K/128, M], M contiguous: the layout the kernel reads, passed as its (M, K/128) transpose.
        "xs_t": xs.t().contiguous(),
        "w": shuffle(w) if preshuffled else w,
        "ws": ws,
    }


# ---- reference ---------------------------------------------------------------------------------------------------


def _operands(inputs, shape, dtype):
    """Dequantized A [M, K] and W [N, K] in `dtype` from the exact codes and scales."""
    M, N, K, preshuffled = problem(shape)
    w = unshuffle(inputs["w"]) if preshuffled else inputs["w"]
    xs = inputs["xs_t"].t().to(dtype).repeat_interleave(BLOCK, dim=1)
    ws = inputs["ws"].to(dtype).repeat_interleave(BLOCK, dim=0)[:N].repeat_interleave(BLOCK, dim=1)
    return inputs["x"].to(torch.float32).to(dtype) * xs, w.to(torch.float32).to(dtype) * ws


#: The last reference's error scales, held with its inputs: the oracle asks for `bound` right after `reference`.
_SCALE = {}


def _held(cache, tensor):
    """The value cached for `tensor`, held with the tensor itself: an address-keyed cache could hand a later input,
    allocated at a freed one's address, that input's value."""
    entry = cache.get("last")
    return entry[1] if entry is not None and entry[0] is tensor else None


def reference(inputs, shape):
    a, w = _operands(inputs, shape, REF)
    _SCALE.clear()
    _SCALE["last"] = (inputs["x"], ((a * a) @ (w * w).T).sqrt())
    return {"out": a @ w.T}


def scale(name, ref, inputs, shape):
    """Each element's own RMS scale, sqrt(sum_k (a_mk w_nk)^2): the size of out_mn for zero-mean operands, and what
    an fp32 accumulation's error grows with."""
    found = _held(_SCALE, inputs["x"])
    if found is not None:
        return found
    a, w = _operands(inputs, shape, REF)
    return ((a * a) @ (w * w).T).sqrt()


def bound(name, ref, tolerance, inputs, shape):
    """The task-layer form at the family value (F9): rtol * |ref| + atol * S, S the element's RMS magnitude
    sqrt(sum_k (a_mk w_nk)^2). No other constant: task.json carries the family's rtol = atol = 1e-2."""
    return tolerance["rtol"] * ref.abs() + tolerance["atol"] * scale(name, ref, inputs, shape)


def torch_eager(inputs, outputs, shape):
    a, w = _operands(inputs, shape, torch.float32)
    outputs["out"].copy_(a @ w.T)


# ---- adapter -----------------------------------------------------------------------------------------------------


def prepare(shape, inputs, outputs, launch=None):
    """The entry point and production's launch: the tuned-row kernel name of the shape's layout, the only launch
    aiter's dispatch passes (the tile is fixed). A production baseline's `launch` names a point
    of the kernel's own space instead, `compile_gemm_fp8_8wave`'s `pid_swizzle` and `permlane_epilogue`, which the
    stock tree compiles and runs as the wrapper does."""
    M, N, K, preshuffled = problem(shape)
    if launch is None:
        from kernels.aiter.gemm_a8w8_blockscale import run_gemm_a8w8_blockscale

        return run_gemm_a8w8_blockscale, KERNELS[2 if preshuffled else 1], preshuffled
    from kernels.aiter.kernels.gemm_a8w8_blockscale_8wave import compile_gemm_fp8_8wave

    key = (N, K, preshuffled, tuple(sorted(launch.items())))
    if key not in _LAUNCHERS:
        compiled = compile_gemm_fp8_8wave(256, 256, 128, N, K, preshuffle_b=preshuffled, **dict(launch))
        compiled.compile_hints["opt_level"] = 2
        _LAUNCHERS[key] = compiled
    return _LAUNCHERS[key], None, preshuffled


#: Compiled launchers of production baselines' launches, by (N, K, preshuffled, launch).
_LAUNCHERS = {}


def run(prepared, inputs, outputs, shape):
    entry, kernel_name, preshuffle_b = prepared
    if kernel_name is not None:
        entry(inputs["x"], inputs["w"], inputs["xs_t"].t(), inputs["ws"], outputs["out"], kernel_name, preshuffle_b)
        return
    import flydsl.expr as fx
    from kernels.aiter.kernels.tensor_shim import _run_compiled

    _run_compiled(entry, inputs["x"].view(torch.int8), inputs["w"].view(torch.int8), outputs["out"],
                  inputs["xs_t"].view(-1), inputs["ws"].view(-1), problem(shape)[0],
                  fx.Stream(torch.cuda.current_stream()))


# ---- external: production's kernel where its image predates this one -------------------------------------------


def external_aiter_bpreshuffle(shape, inputs, outputs):
    """What a configuration whose image carries an older aiter runs for this shape: that aiter's
    `gemm_a8w8_blockscale_bpreshuffle`, whose dispatch looks (cu_num, M, N, K) up in its merged tuned table (exact M,
    then getPaddedM's levels) and runs that row's CK, CK-tile or asm kernel, as SGLang calls it: fp8 activations with
    their [K/128, M] scales (`transpose_scale=True`), the (16, 16)-preshuffled weight and its 128x128 block scales, bf16
    out into the caller's buffer. The aiter is the external environment's (production's code at the image's pin, its
    modules built), first on the external worker's path; the stock's operands are the same tensors."""
    if not problem(shape)[3]:
        raise ValueError("gemm_a8w8_blockscale_bpreshuffle takes the preshuffled weight (layout 2)")
    import aiter

    def call(inputs, outputs):
        aiter.gemm_a8w8_blockscale_bpreshuffle(inputs["x"], inputs["w"], inputs["xs_t"].t(), inputs["ws"],
                                               dtype=OUT[shape["dtype"]], out=outputs["out"])

    return call


def external_aiter_blockscale(shape, inputs, outputs):
    """What vLLM's block-scaled FP8 linear runs on the plain weight (`AiterFp8BlockScaledMMKernel` ->
    `rocm_aiter_ops.gemm_a8w8_blockscale`, vLLM 8586ccbcf): aiter's `gemm_a8w8_blockscale`, whose dispatch at the
    image's pin looks (cu_num, M, N, K) up in its merged tuned table and runs the row's CK, CK-tile or Triton kernel,
    else its untuned default (gfx950: CK below 384 rows, Triton from there, aiter cfd29639). vLLM's QuantFP8 writes the
    activation scales row-major [M, K/128]: `stage` lays the task's [K/128, M] scales out so, outside the call window;
    the output is the tensor the call returns. The aiter is the external environment's, first on the worker's path."""
    if problem(shape)[3]:
        raise ValueError("gemm_a8w8_blockscale takes the plain weight (layout 1)")
    import aiter

    def stage(inputs):
        return {**inputs, "xs": inputs["xs_t"].t().contiguous()}

    def call(inputs, outputs):
        outputs["out"] = aiter.gemm_a8w8_blockscale(inputs["x"], inputs["w"], inputs["xs"], inputs["ws"],
                                                    dtype=OUT[shape["dtype"]])

    return stage, call


def external_vllm_triton_blockscale(shape, inputs, outputs):
    """What vLLM's block-scaled FP8 linear runs where aiter ships a gfx950 Triton config for the (N, K)
    (`rocm_aiter_ops.is_triton_gemm_w8a8_tuned` -> `triton_gemm_a8w8_blockscale`, vLLM 8586ccbcf): aiter's Triton
    `gemm_a8w8_blockscale` (`aiter.ops.triton.gemm_a8w8_blockscale`, its tuned config for the shape) on the plain
    weight, the activation scales row-major [M, K/128] as vLLM's QuantFP8 writes them (`stage`, outside the window)."""
    if problem(shape)[3]:
        raise ValueError("vLLM's Triton blockscale GEMM takes the plain weight (layout 1)")
    from aiter.ops.triton.gemm_a8w8_blockscale import gemm_a8w8_blockscale as triton_gemm

    def stage(inputs):
        return {**inputs, "xs": inputs["xs_t"].t().contiguous()}

    def call(inputs, outputs):
        outputs["out"] = triton_gemm(inputs["x"], inputs["w"], inputs["xs"], inputs["ws"], dtype=OUT[shape["dtype"]])

    return stage, call


# merged from the other phase's task layer (D14: one task holds both)

def external_aiter_bpreshuffle_asm(shape, inputs, outputs, kernel_name, split_k):
    """What aiter 285579b6's `gemm_a8w8_blockscale_bpreshuffle` runs where its merged tuned table names an asm row
    (`libtype` asm; GLM-5.3's o_proj at M 288 and 384, `a8w8_blockscale_bpreshuffle_tuned_gemm_glm5.2.csv`):
    `gemm_a8w8_blockscale_bpreshuffle_asm(XQ, WQ, Y, x_scale, w_scale, splitK=<row's splitK>, kernelName=<row's
    kernelName>)` (285579b6 aiter/ops/gemm_op_a8w8.py:1353-1357) on SGLang's operands, bf16 out into the caller's
    buffer; the row (`kernel_name`, `split_k`, from bars.json) is looked up once outside the timed call. The external
    environment is vllm-0dba2518-cfd29639-gemm, the one that builds aiter's asm launcher module (no 285579b6
    environment does): its code objects and kernel table (hsa/gfx950/fp8gemm_blockscale/) are 285579b6's byte for
    byte, and its launcher (csrc/py_itfs_cu/asm_a8w8_blockscale_bpreshuffle.cu) differs from 285579b6's only in input
    checks and in the output stride of a non-contiguous or split-K output, which a contiguous one-split call does not
    reach: the same kernel at the same grid and arguments."""
    if not problem(shape)[3]:
        raise ValueError("gemm_a8w8_blockscale_bpreshuffle takes the preshuffled weight (layout 2)")
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle_asm

    def call(inputs, outputs):
        gemm_a8w8_blockscale_bpreshuffle_asm(inputs["x"], inputs["w"], outputs["out"], inputs["xs_t"].t(),
                                             inputs["ws"], splitK=int(split_k), kernelName=kernel_name)

    return call
