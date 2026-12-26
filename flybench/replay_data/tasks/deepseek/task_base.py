"""FlyDSL bench task: MXFP8 GEMM (8-wave kernel), `C = dequant(A) @ dequant(B)^T` in bf16.

A `[M, K]` and B `[N, K]` are fp8 e4m3fn, row-major (`b_preshuffled=False`),
with one e8m0 scale per 32 values along K, both scales preshuffled with
`shuffle_scale_w4(scale, 1)` (`scale_preshuffled=True`). Inputs follow
tests/kernels/test_mxfp8_gemm_8wave.py::_run_mxfp8_gemm (values drawn with
`torch.randn` in fp32, `per_1x32_f8_quant`, the scale shuffle); the reference
is its `_ref_mxfp8` in fp32 on the exact codes and scales. A shape of dtype
`fp8-w32x32` holds B as production's MXFP8 checkpoints do (DeepSeek-V4.1's
dense layers): one e8m0 scale per 32x32 block of B, so B's per-row scales are
equal within each 32-row block; the kernel still takes them per row.

The task's dtypes (`OWN`) run at the shape's own M, N and K, as production
computes them: A has M rows, B and C N rows and columns, the kernel is passed M
and N, and the rows of the last 256x256 tile past them are neither read nor
written (the stock masks them by its buffers' bounds; its preshuffled scale
readers need the stock patch mxfp8-gemm-8wave-partial-scale-group). A K that
is not a multiple of 256 (production's 576 and 1152) is held as the stock's
K, rounded up to 256, with A and B zero past the shape's own K (the shape K in
whole 32-value scale blocks), so the product is the shape's. The preshuffled scales keep their format's 32-row groups:
`[ceil32(rows), K / 32]`, A's rows past M e8m0 1.0, B's those of its last
32x32 blocks. Its dtype `bf16-w32x32` is the problem vLLM's
`rocm_mxfp8_block32_gemm_quant` solves at M <= 8, where it quantizes the
activation inside the GEMM: the input is the bf16 activation X `[M, K]` with B
as for `fp8-w32x32` (its scales row-major, `[N, K / 32]`), and A is X quantized
by vLLM's rule (`_vllm_quant_e4m3`: per 32 values, scale byte
ceil(log2(amax / 448)) + 127, codes rounded to e4m3). The stock is FlyDSL's
1x32 MXFP8 quantizer, whose arithmetic is that rule, then the GEMM on its
row-major scales (`compile_mxfp8_gemm_8w_bf16`, stock patch
mxfp8-gemm-8wave-bf16-activation); a candidate may fuse the two. The external
kernels take production's operands at the shape's own M, N and K, cut from the
task's outside the call window.

Trusted task layer: shapes and inputs, the reference, the PyTorch-eager
baseline, the adapter that calls the FlyDSL entry point of the tree under test
and the element-wise bound. Loaded by path by the worker and the oracle.
"""

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float32

OUT = torch.bfloat16
#: Rows of B one e8m0 scale covers (with 32 values along K), per dtype.
WEIGHT_BLOCK_ROWS = {"fp8": 1, "fp8-w32x32": 32, "bf16-w32x32": 32}
#: The dtypes whose shapes run at their own M, N and K (production's shapes for this task): the `fp8` dtype keeps M
#: and N rounded up to the 256x256 block and K to 256, the padding generated like the rest.
OWN = ("fp8-w32x32", "bf16-w32x32")
#: The dtype whose input is the bf16 activation, quantized by vLLM's rule as part of the problem.
BF16_IN = "bf16-w32x32"
#: e8m0 1.0: the scale of the rows a 32-row scale group holds past M.
_E8M0_ONE = 127
_LAUNCHERS = {}


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def _draw(size, generator, device):
    return torch.randn(size, generator=generator, device=device, dtype=torch.float32)


def _f32_to_e8m0(x):
    """gemm_common_utils.f32_to_e8m0: the biased exponent, rounded up from half a mantissa ulp."""
    bits = x.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    nan = exponent == 0xFF
    up = ((bits & 0x400000) > 0) & (((bits & 0x200000) > 0) | ((bits & 0x1FFFFF) > 0) | (exponent > 0))
    exponent = exponent + up.to(torch.int32)
    exponent[nan] = 0xFF
    return exponent.to(torch.uint8)


def e8m0_to_f32(scale):
    """gemm_common_utils.e8m0_to_f32."""
    code = scale.view(torch.uint8)
    bits = code.to(torch.int32) << 23
    bits[code == 0] = 0x00400000
    bits[code == 0xFF] = 0x7F800001
    return bits.view(torch.float32)


_FP4_TIES = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
_FP4_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _f32_to_fp4(y):
    """e2m1 codes of fp32 values, round to nearest even and saturate at 6 (gemm_common_utils.f32_to_mxfp4)."""
    mag = y.abs()
    ties = _FP4_TIES.to(y.device)
    code = torch.bucketize(mag, ties)
    code = code + ((mag == ties[1]) | (mag == ties[3]) | (mag == ties[5])).to(code.dtype)
    return (code | (torch.signbit(y).to(code.dtype) << 3)).to(torch.uint8)


def fp4_to_f32(packed):
    """gemm_common_utils.mxfp4_to_f32: two codes per byte, low nibble first."""
    codes = packed.view(torch.uint8).repeat_interleave(2, dim=-1)
    codes[..., ::2] &= 0xF
    codes[..., 1::2] >>= 4
    return torch.tensor(_FP4_VALUES, dtype=torch.float32, device=packed.device)[codes.long()]


def quantise_fp4(x):
    """gemm_common_utils.per_1x32_f4_quant: e8m0 scale per 32 values from amax / 4, codes packed two per byte."""
    rows, cols = x.shape
    blocks = x.reshape(-1, 32)
    scale = _f32_to_e8m0(blocks.abs().amax(dim=1) / 4.0)
    codes = _f32_to_fp4(blocks / e8m0_to_f32(scale)[:, None]).reshape(rows, cols)
    return (codes[:, 1::2] << 4 | codes[:, ::2]).contiguous(), scale.reshape(rows, cols // 32)


def quantise_fp8(x, block_rows=1):
    """gemm_common_utils.per_1x32_f8_quant: e8m0 scale per 32 values from amax / 448, fp8 e4m3fn codes. With
    `block_rows` 32, one scale per 32x32 block (amax over the block), returned per row: [rows, cols // 32]."""
    rows, cols = x.shape
    amax = x.reshape(rows // block_rows, block_rows, cols // 32, 32).abs().amax(dim=(1, 3))
    scale = _f32_to_e8m0(amax.clamp_min(1e-30) / 448.0).repeat_interleave(block_rows, dim=0)
    blocks = x.reshape(-1, 32)
    codes = (blocks / e8m0_to_f32(scale.reshape(-1)).clamp_min(1e-30)[:, None]).clamp(-448.0, 448.0)
    return codes.to(torch.float8_e4m3fn).reshape(rows, cols).contiguous(), scale.reshape(rows, cols // 32)


def shuffle_weight_w4(b):
    """gemm_common_utils.shuffle_weight_w4(b, 16, False, False) on the byte matrix [N, K_bytes]."""
    n, k = b.shape
    return b.view(n // 16, 16, k // 64, 4, 16).permute(0, 2, 3, 1, 4).contiguous().view(n, k)


def unshuffle_weight_w4(b):
    n, k = b.shape
    return b.view(n // 16, k // 64, 4, 16, 16).permute(0, 3, 1, 2, 4).contiguous().view(n, k)


def shuffle_scale_w4(scale):
    """gemm_common_utils.shuffle_scale_w4(scale, 1, False) on [rows, K // 32] (rows a multiple of 32, K of 256)."""
    rows, cols = scale.shape
    return scale.view(rows // 32, 2, 16, cols // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).contiguous().view(rows, cols)


def unshuffle_scale_w4(scale):
    rows, cols = scale.shape
    return scale.view(rows // 32, cols // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).contiguous().view(rows, cols)


def own(shape):
    """Whether the shape runs at its own M, N and K (`OWN`)."""
    return shape.get("dtype", "fp8") in OWN


def problem(shape):
    """(M, N, K) the kernel is run at; shape sizes are rounded up to the kernel's 256x256 block and 256-wide K step,
    except M and N of the `OWN` dtypes, which are the shape's own (its K, when not a multiple of 256, is held zero
    past the shape's own: `own_k`)."""
    K = max(512, _up(shape["K"], 256))
    if own(shape):
        return int(shape["M"]), int(shape["N"]), K
    return _up(shape["M"], 256), _up(shape["N"], 256), K


def own_k(shape):
    """The K the shape's product sums over: its own for the `OWN` dtypes, in the format's whole 32-value scale blocks (A
    and B are zero past it), else the kernel's."""
    return _up(shape["K"], 32) if own(shape) else problem(shape)[2]


def _scale_rows(scale, fill=_E8M0_ONE):
    """[rows, K / 32] e8m0 scales held in whole 32-row groups, as shuffle_scale_w4 lays them out: the rows past the
    last are e8m0 1.0."""
    rows = scale.shape[0]
    if rows % 32 == 0:
        return scale
    held = torch.full((_up(rows, 32), scale.shape[1]), fill, dtype=scale.dtype, device=scale.device)
    held[:rows] = scale
    return held


def _pad_k(values, K, fill=0):
    """`values` [rows, cols] held as [rows, K]: the columns past the shape's own K are `fill` (zero for fp8 codes and
    activations, e8m0 1.0 for scales)."""
    rows, cols = values.shape
    if cols == K:
        return values.contiguous()
    held = torch.full((rows, K), fill, dtype=values.dtype, device=values.device)
    held[:, :cols] = values
    return held


def _pad_codes(codes, K):
    """fp8 e4m3 codes [rows, cols] held as [rows, K], zero past cols."""
    return _pad_k(codes.view(torch.uint8), K).view(torch.float8_e4m3fn)


def _weight(shape, generator, device):
    """B [N, K] in fp8 and its per-row e8m0 scales [ceil32(N), K / 32] (the 32x32 blocks of the last group whole), at
    the shape's own N and K, held at the kernel's K."""
    _, N, K = problem(shape)
    dtype = shape.get("dtype", "fp8")
    b, sb = quantise_fp8(_draw((_up(N, 32), own_k(shape)), generator, device), WEIGHT_BLOCK_ROWS[dtype])
    return _pad_codes(b, K)[:N], _pad_k(sb, K // 32, _E8M0_ONE)


def make_inputs(shape, seed, device):
    M, N, K = problem(shape)
    dtype = shape.get("dtype", "fp8")
    generator = torch.Generator(device=device).manual_seed(seed)
    if not own(shape):
        a, sa = quantise_fp8(_draw((M, K), generator, device))
        b, sb = quantise_fp8(_draw((N, K), generator, device), WEIGHT_BLOCK_ROWS[dtype])
        return {"a": a, "b": b, "sa": shuffle_scale_w4(sa), "sb": shuffle_scale_w4(sb)}
    if dtype == BF16_IN:
        x = _pad_k(_draw((M, own_k(shape)), generator, device).to(torch.bfloat16), K)
        b, sb = _weight(shape, generator, device)
        return {"x": x, "b": b, "sb": sb[:N].contiguous()}
    a, sa = quantise_fp8(_draw((M, own_k(shape)), generator, device))
    b, sb = _weight(shape, generator, device)
    return {"a": _pad_codes(a, K), "b": b, "sa": shuffle_scale_w4(_scale_rows(_pad_k(sa, K // 32, _E8M0_ONE))),
            "sb": shuffle_scale_w4(sb)}


def _activation(inputs, shape):
    """A's fp8 codes and its [M, K / 32] e8m0 scales: the task's, or vLLM's quantization of the bf16 activation."""
    if shape.get("dtype") == BF16_IN:
        return _vllm_quant_e4m3(inputs["x"])
    return inputs["a"], unshuffle_scale_w4(inputs["sa"])[:problem(shape)[0]]


def _weight_scales(inputs, shape):
    """B's per-row e8m0 scales [N, K / 32] (the kernel's K) as the task holds them, unshuffled."""
    N = problem(shape)[1]
    return inputs["sb"] if shape.get("dtype") == BF16_IN else unshuffle_scale_w4(inputs["sb"])[:N]


def _operands(inputs, shape, dtype=None):
    dtype = REF if dtype is None else dtype
    codes, scales = _activation(inputs, shape)
    sa = e8m0_to_f32(scales).repeat_interleave(32, dim=1)
    sb = e8m0_to_f32(_weight_scales(inputs, shape)).repeat_interleave(32, dim=1)
    a = codes.to(torch.float32).to(dtype) * sa.to(dtype)
    b = inputs["b"].to(torch.float32).to(dtype) * sb.to(dtype)
    return a, b, problem(shape)[2]


def reference(inputs, shape):
    """The fp8 codes with their power-of-two e8m0 scales are exact in bf16; the matmul accumulates in fp32
    (Reference precision)."""
    a, b, _ = _operands(inputs, shape, torch.bfloat16)
    return {"c": a @ b.T}


def scale(name, ref, inputs, shape):
    """Each element's own RMS scale, sqrt(sum_k (a_mk b_nk)^2): the size of C_mn for zero-mean operands, and what
    an fp32 accumulation's error grows with. The exact bf16 operands and a bf16 matmul with fp32 accumulation."""
    a, b, _ = _operands(inputs, shape, torch.bfloat16)
    return ((a * a) @ (b * b).T).float().sqrt()


def bound(name, ref, tolerance, inputs, shape):
    """The task-layer form at the family value (F9): rtol * |ref| + atol * S, S the element's RMS magnitude
    sqrt(sum_k (a_mk b_nk)^2). No other constant: task.json carries the family's rtol = atol = 1e-2."""
    return float(tolerance["rtol"]) * ref.float().abs() + float(tolerance["atol"]) * scale(name, ref, inputs, shape)


def torch_eager(inputs, outputs, shape):
    a, b, _ = _operands(inputs, shape, torch.float32)
    outputs["c"].copy_(a @ b.T)


def output_specs(shape):
    M, N, _ = problem(shape)
    return {"c": ((M, N), OUT)}


def prepare(shape, inputs, outputs):
    K = problem(shape)[2]
    if shape.get("dtype") == BF16_IN:
        from kernels.gemm.mxfp8_gemm_8wave import compile_mxfp8_gemm_8w_bf16

        if (BF16_IN, K) not in _LAUNCHERS:
            _LAUNCHERS[(BF16_IN, K)] = compile_mxfp8_gemm_8w_bf16(K=K)
        return _LAUNCHERS[(BF16_IN, K)]
    from kernels.gemm.mxfp8_gemm_8wave import compile_mxfp8_gemm_8w

    if K not in _LAUNCHERS:
        _LAUNCHERS[K] = compile_mxfp8_gemm_8w(K=K, b_preshuffled=False, scale_preshuffled=True)
    return _LAUNCHERS[K]


def run(launch, inputs, outputs, shape):
    M, N, _ = problem(shape)
    stream = torch.cuda.current_stream()
    if shape.get("dtype") == BF16_IN:
        launch(inputs["x"].view(-1), inputs["b"].view(torch.int8).view(-1), outputs["c"].view(-1),
               inputs["sb"].view(-1), M, N, stream)
        return
    launch(inputs["a"].view(torch.int8).view(-1), inputs["b"].view(torch.int8).view(-1), outputs["c"].view(-1),
           inputs["sa"].view(-1), inputs["sb"].view(-1), M, N, stream)


_EXTERNAL = {}


def _production_operands(inputs, shape):
    """Production's operands at the shape's own M, N and K, cut from the task's (outside the call window): the fp8
    activation [M, K] and its row-major e8m0 scales [M, K / 32] (or, for bf16-w32x32, the bf16 activation and None),
    the plain fp8 weight [N, K] and its compact e8m0 block scales [N / 32, K / 32]."""
    rows, n, _ = problem(shape)
    k = own_k(shape)
    w = inputs["b"][:, :k].contiguous()
    ws = _weight_scales(inputs, shape)[::32, :k // 32].contiguous()
    if shape.get("dtype") == BF16_IN:
        return inputs["x"][:, :k].contiguous(), None, w, ws
    xs = unshuffle_scale_w4(inputs["sa"])[:rows, :k // 32].contiguous()
    return inputs["a"][:, :k].contiguous(), xs, w, ws


def _aiter_group32():
    """aiter's `gemm_a8w8_blockscale_group32` from the checkout the baseline names (`repository`, first on the
    external worker's path). Stand-ins replace the `aiter`, `aiter.ops` and `aiter.jit` package inits, which load
    aiter's compiled modules, and `aiter.jit.utils.chip_info`, whose `get_gfx_runtime` (the one name the entry reads
    there) asks the device; its Triton package needs none of them."""
    if "group32" not in _EXTERNAL:
        import importlib.machinery
        import sys
        import types

        found = importlib.machinery.PathFinder.find_spec("aiter")
        if found is None or not found.submodule_search_locations:
            raise RuntimeError("no aiter checkout on the external worker's path")
        roots = list(found.submodule_search_locations)
        for name, paths in (("aiter", roots), ("aiter.ops", [f"{root}/ops" for root in roots]),
                            ("aiter.jit", [f"{root}/jit" for root in roots]),
                            ("aiter.jit.utils", [f"{root}/jit/utils" for root in roots])):
            package = types.ModuleType(name)
            package.__path__ = paths
            sys.modules.setdefault(name, package)
        chip = types.ModuleType("aiter.jit.utils.chip_info")
        chip.get_gfx_runtime = lambda: torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(
            ":")[0]
        sys.modules.setdefault("aiter.jit.utils.chip_info", chip)
        from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale_group32 import gemm_a8w8_blockscale_group32

        _EXTERNAL["group32"] = gemm_a8w8_blockscale_group32
    return _EXTERNAL["group32"]


def external_aiter_mxfp8_group32(shape, inputs, outputs):
    """What SGLang runs for DeepSeek-V4.1's dense MXFP8 layers on gfx950 (`mxfp8_aiter_gfx95.
    aiter_mxfp8_blockscaled_linear` -> aiter `gemm_a8w8_blockscale` -> `gemm_a8w8_blockscale_group32` ->
    `gemm_afp8wfp8`, Triton `_gemm_afp8wfp8_packed_kernel` or `_gemm_afp8wfp8_kernel`), with the arguments the engine
    passes: fp8 activations and their [M, K / 32] e8m0 scales, the plain [N, K] fp8 weight and its compact
    [N / 32, K / 32] e8m0 block scales, bf16 output, at the shape's own M, N and K: the timed call writes the output
    the same entry allocated outside the window (poisoned there, so a call that writes nothing fails)."""
    if shape.get("dtype") != "fp8-w32x32":
        raise ValueError("aiter's group-32 route is production's for 32x32 weight-scale blocks (dtype fp8-w32x32)")
    gemm = _aiter_group32()

    def stage(inputs):
        x, xs, w, ws = _production_operands(inputs, shape)
        y = gemm(x, w, xs, ws, dtype=OUT)
        y.fill_(float("nan"))
        return {"x": x, "xs": xs, "w": w, "ws": ws, "y": y}

    def call(staged, outputs):
        gemm(staged["x"], staged["w"], staged["xs"], staged["ws"], dtype=OUT, y=staged["y"])
        outputs["c"] = staged["y"]

    return stage, call


def _vllm_logger(name):
    """vLLM's `init_logger` stood in: a logging.Logger with vLLM's `warning_once` (the fused path logs its first hit)."""
    import functools
    import logging

    logger = logging.getLogger(name)
    if not hasattr(logger, "warning_once"):
        logger.warning_once = functools.lru_cache(maxsize=None)(logger.warning)
    return logger


#: vLLM's imports in its rocm_block32_gemm.py, stood in for where vLLM is not installed: the module's logger, the
#: activation quantizer of its two-launch path (not reached: above M 8 the task's activations are quantized, at M
#: <= 8 the fused path quantizes in the kernel; the callable checks the fused output against the two-launch GEMM on
#: `_vllm_quant_e4m3`'s codes, the replica of that quantizer), Triton through vLLM's re-export, and the custom-op
#: registration (the callable calls the module's functions, not the op).
_VLLM_STAND_INS = {
    "vllm": {}, "vllm.logger": {"init_logger": _vllm_logger},
    "vllm.model_executor": {}, "vllm.model_executor.layers": {}, "vllm.model_executor.layers.quantization": {},
    "vllm.model_executor.layers.quantization.utils": {},
    "vllm.model_executor.layers.quantization.utils.mxfp8_utils": {"mxfp8_e4m3_quantize": None},
    "vllm.triton_utils": None, "vllm.utils": {},
    "vllm.utils.torch_utils": {"direct_register_custom_op": lambda **kwargs: None},
}


def _vllm_block32():
    """vLLM's `rocm_block32_gemm` module: vLLM's own where it is installed (its image), else the external
    environment's copy of that file (`vllm_rocm_block32_gemm`, the bytes of vLLM 4fab5a07's), with stand-ins for the
    vLLM modules it imports (`_VLLM_STAND_INS`)."""
    if "block32" not in _EXTERNAL:
        try:
            from vllm.model_executor.kernels.linear.mxfp8 import rocm_block32_gemm as module
        except ImportError:
            import importlib
            import sys
            import types

            import triton
            import triton.language as tl

            for name, attributes in _VLLM_STAND_INS.items():
                stand_in = types.ModuleType(name)
                stand_in.__dict__.update({"tl": tl, "triton": triton} if attributes is None else attributes)
                sys.modules.setdefault(name, stand_in)
            module = importlib.import_module("vllm_rocm_block32_gemm")
        _EXTERNAL["block32"] = module
    return _EXTERNAL["block32"]


def _vllm_quant_e4m3(x, fp8_max=448.0):
    """vLLM's MXFP8 activation quantization (`_mxfp8_quant_triton_kernel`, which `_block32_packed_quant_kernel` runs
    in registers): per 32 values, scale byte ceil(log2(amax / 448)) + 127 clamped to [0, 254], values times
    2^(127 - byte) cast to e4m3 (round to nearest). Returns (codes, scale bytes [rows, K / 32])."""
    rows, cols = x.shape
    blocks = x.float().reshape(rows, cols // 32, 32)
    amax = blocks.abs().amax(dim=2).clamp_min(torch.finfo(torch.float32).tiny)
    byte = (torch.ceil(torch.log2(amax / fp8_max)) + 127.0).clamp(0.0, 254.0)
    codes = (blocks * torch.exp2(127.0 - byte)[:, :, None]).reshape(rows, cols).to(torch.float8_e4m3fn)
    return codes, byte.to(torch.uint8)


def external_vllm_mxfp8_block32(shape, inputs, outputs):
    """What vLLM runs for DeepSeek-V4.1's dense MXFP8 linears on gfx950 (`rocm_mxfp8_block32_gemm_quant`), on its
    operands: the weight in fp8 with its [N / 32, K / 32] e8m0 block scales, bf16 out, at the shape's own M, N and K
    as the engine calls it (the timed call writes an output the callable allocated and poisoned outside the window).
    The op's own dispatch decides the kernel:

    - above M 8 (or where `_config` is not a packed tier), `mxfp8_e4m3_quantize` then `_launch` with `_config(M, N, K)`:
      Triton `_block32_tiled_kernel`, or `_block32_packed_kernel` at small M, split K summed in the launch or by
      `_block32_splitk_reduce_kernel`. The quantization is its own launch, so the callable times the GEMM on the
      task's quantized activations (dtype fp8-w32x32: fp8 with [M, K / 32] e8m0 scales), which are that launch's
      output;
    - at M <= 8 on a packed tier, one launch: `_block32_packed_quant_kernel`, which quantizes the bf16 activation inside
      the GEMM's K loop, with `_fused_quant_config(M, N, K)` (the packed tier's K structure, its own tile, warps,
      stages and waves). That is the task's dtype bf16-w32x32, whose input is the bf16 activation, the callable's
      too. Outside the window it checks that vLLM's own op on that activation runs this launch and that the output is
      bit-equal to the tier's two-launch GEMM on `_vllm_quant_e4m3`'s codes and scales, the quantization the
      task's reference applies."""
    dtype = shape.get("dtype")
    if dtype not in OWN:
        raise ValueError("vLLM's block-32 GEMM is production's for 32x32 weight-scale blocks (dtypes fp8-w32x32 and "
                         "bf16-w32x32)")
    module, (rows, n, _), k = _vllm_block32(), problem(shape), own_k(shape)

    def stage(inputs):
        x, xs, w, ws = _production_operands(inputs, shape)
        if dtype == BF16_IN:
            config = module._config(rows, n, k)
            if not (config.packed and rows <= module._TINY_M_FUSED_QUANT_MAX_M):
                raise ValueError("vLLM quantizes the bf16 activation inside the GEMM only at M <= 8 on a packed tier")
            fused = module._fused_quant_config(rows, n, k)
            y = torch.empty((rows, n), dtype=OUT, device=x.device)
            module._launch(x, None, w, ws, y, fused, quant_in_kernel=True)
            own = module._rocm_mxfp8_block32_gemm_quant_impl(x, w, ws, OUT)
            if (rows, n, k) not in module._FUSED_QUANT_HIT_SHAPES or not torch.equal(own, y):
                raise ValueError("vLLM's rocm_mxfp8_block32_gemm_quant does not run this fused launch here")
            codes, scales = _vllm_quant_e4m3(x)
            two_launch = torch.empty((rows, n), dtype=OUT, device=x.device)
            module._launch(codes, scales, w, ws, two_launch, config)  # the tier's GEMM on the reference's quantization
            if not torch.equal(two_launch, y):
                raise ValueError("the fused launch is not bit-equal to the two-launch GEMM on _vllm_quant_e4m3's codes")
            y.fill_(float("nan"))
            return {"x": x, "xs": None, "w": w, "ws": ws, "y": y, "config": fused, "fused": True}
        config = module._config(rows, n, k)
        if config.packed and rows <= module._TINY_M_FUSED_QUANT_MAX_M:
            raise ValueError("at M <= 8 vLLM quantizes the bf16 activation inside the GEMM: that problem is the "
                             "task's dtype bf16-w32x32")
        y = torch.empty((rows, n), dtype=OUT, device=x.device)
        module._launch(x, xs, w, ws, y, config)
        y.fill_(float("nan"))
        return {"x": x, "xs": xs, "w": w, "ws": ws, "y": y, "config": config, "fused": False}

    def call(staged, outputs):
        module._launch(staged["x"], staged["xs"], staged["w"], staged["ws"], staged["y"], staged["config"],
                       quant_in_kernel=staged["fused"])
        outputs["c"] = staged["y"]

    return stage, call


def _sglang_flydsl():
    """SGLang's own FlyDSL MXFP8 GEMM module (sglang 2815eed4 `kernels/ops/gemm/mxfp8_flydsl_gfx95.py`): SGLang's own
    where it is installed (its image), else the external environment's vendored copy (`sglang_mxfp8_flydsl_gfx95`, the
    same bytes) on that environment's FlyDSL and Triton; it imports nothing else of SGLang."""
    if "sglang_flydsl" not in _EXTERNAL:
        try:
            from sglang.kernels.ops.gemm import mxfp8_flydsl_gfx95 as module
        except ImportError:
            import importlib

            module = importlib.import_module("sglang_mxfp8_flydsl_gfx95")
        _EXTERNAL["sglang_flydsl"] = module
    return _EXTERNAL["sglang_flydsl"]


def external_sglang_mxfp8_flydsl(shape, inputs, outputs):
    """What SGLang runs for DeepSeek-V4.1's dense MXFP8 linears from 2,048 rows on gfx950 when its server sets
    SGLANG_OPT_HIP_FLYDSL_MXFP8 (the capture's does): `fp8_hip._apply_flydsl_mxfp8`, per call
    `mxfp8_scale_layout` (a Triton kernel) on the fp8 activation's [M, K / 32] e8m0 scales, then `mxfp8_gemm`, SGLang's
    own FlyDSL MXFP8 GEMM (128- or 256-row tiles), on the activation and the plain fp8 [N, K] weight, whose per-row
    scales the server laid out once at load (`_prepare_flydsl_mxfp8`: the 32x32 block scales repeated per row), bf16
    out, at the shape's own M, N and K."""
    if shape.get("dtype") != "fp8-w32x32":
        raise ValueError("SGLang's FlyDSL MXFP8 route is production's for 32x32 weight-scale blocks (dtype fp8-w32x32)")
    module = _sglang_flydsl()

    def stage(inputs):
        x, xs, w, ws = _production_operands(inputs, shape)
        layout = module.mxfp8_scale_layout(ws.repeat_interleave(32, dim=0)[:w.shape[0]].contiguous())
        y = module.mxfp8_gemm(x, module.mxfp8_scale_layout(xs), w, layout)
        y.fill_(float("nan"))
        return {"x": x, "xs": xs, "w": w, "layout": layout, "y": y}

    def call(staged, outputs):
        module.mxfp8_gemm(staged["x"], module.mxfp8_scale_layout(staged["xs"]), staged["w"], staged["layout"],
                          out=staged["y"])
        outputs["c"] = staged["y"]

    return stage, call


def _shuffle_16x16(w):
    """aiter shuffle_weight(w, layout=(16, 16)) on fp8 [N, K]: 16 rows x 16 bytes per tile, tiles in (N/16, K) order."""
    n, k = w.shape
    return w.view(n // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).contiguous().view(n, k)


def external_atom_mxfp8_bpreshuffle(shape, inputs, outputs):
    """What ATOM runs for DeepSeek-V4.1's dense MXFP8 linears on gfx950 (`atom/model_ops/blockscale.py`
    `native_quant_linear` -> aiter `gemm_a8w8_blockscale(..., isBpreshuffled=True)`, the weight (16, 16)-preshuffled at
    load since `ATOM_GROUP32_WEIGHT_PRESHUFFLE` defaults on): aiter's group32 E8M0 route,
    `gemm_a8w8_blockscale_bpreshuffle` -> `_gemm_mxscale_bpreshuffle`, whose tuned mxscale row names aiter's FlyDSL
    MXFP8 GEMM, on fp8 activations with [M, K / 32] e8m0 scales (row-major), the preshuffled fp8 weight and its
    [N / 32, K / 32] e8m0 block scales, bf16 out, at the shape's own M, N and K. aiter, FlyDSL and Triton are the
    external environment's (ATOM's image's)."""
    if shape.get("dtype") != "fp8-w32x32":
        raise ValueError("ATOM's group-32 route is production's for 32x32 weight-scale blocks (dtype fp8-w32x32)")
    import aiter

    def stage(inputs):
        x, xs, w, ws = _production_operands(inputs, shape)
        return {"x": x, "xs": xs, "w": _shuffle_16x16(w), "ws": ws}

    def call(staged, outputs):
        y = aiter.gemm_a8w8_blockscale(staged["x"], staged["w"], staged["xs"], staged["ws"], dtype=OUT,
                                       isBpreshuffled=True)
        if y.shape != outputs["c"].shape:
            raise ValueError("ATOM's route returned another shape than the task's output")
        outputs["c"] = y

    return stage, call
