"""FlyBench 0.3.0 task layer: MXFP8 GEMM with 1x32 e8m0 scales, `C = dequant(A) @ dequant(B)^T` in bf16
(MiniMax-M3.1-Flash, ATOM TP4 EP1).

The traced deployment's call: ATOM's `native_quant_linear` -> aiter `gemm_a8w8_blockscale(..., isBpreshuffled=True)`
-> `run_gemm_a8w8_mxfp8_gfx950(XQ, WQ, x_scale, w_scale, Out, kernel_name, "1x32")`. At M 8, N 2560, K 6144 the
image's tuned table gives `flydsl_mxpsh_16x16x512_F8_F8_B16_w2_x0_sk1_pf_nt` (the traced symbol carries the compiled
suffixes `_multirow_slrr_pf4_nt`).

Operands as production holds them: A `[M, K]` fp8 e4m3fn with one e8m0 scale per 32 values along K (`[M, K/32]`,
row-major); B `[N, K]` fp8 e4m3fn preshuffled by aiter's `shuffle_weight(layout=(16, 16))` with its e8m0 scales
`[N, K/32]` (1x32, row-major, unshuffled); C `[M, N]` bf16. The generator draws fp32 values with `torch.randn` and
quantizes each 32-value block by its absolute maximum (scale = 2^ceil(log2(amax / 448)), codes rounded to e4m3). The
reference dequantizes (codes times their power-of-two scales, exact in fp32) and multiplies in fp32; the bound is the
task-layer form rtol * |ref| + atol * S, S the element's RMS magnitude sqrt(sum_k (a_mk b_nk)^2), at the dense-GEMM
family value rtol = atol = 0.01.
"""
import torch

OUT = torch.bfloat16
FP8_MAX = 448.0
DEPLOYED_ENTRY = "aiter.ops.flydsl.mxscale_preshuffle_kernels"
CAND_PACKAGE = "rc_aiter_flydsl"
CAND_ENTRY = "rc_aiter_flydsl.mxscale_preshuffle_kernels"
ENTRY_FN = "run_gemm_a8w8_mxfp8_gfx950"
W_SCALE_BLOCK = "1x32"
#: The sparse layout probe's expectation at out[M - 1, 31:33] (zero elsewhere).
SPARSE_EXPECT = [2.0, -16.0]


def quantise_1x32(x):
    """fp8 e4m3fn codes and e8m0 bytes [rows, cols / 32]: per 32-value block, scale = 2^ceil(log2(amax / 448))."""
    rows, cols = x.shape
    blocks = x.view(rows, cols // 32, 32)
    amax = blocks.abs().amax(dim=2).clamp_min(2.0 ** -126)
    e = torch.ceil(torch.log2(amax / FP8_MAX)).clamp(-127, 127)
    codes = (blocks / torch.exp2(e).unsqueeze(2)).clamp(-FP8_MAX, FP8_MAX).view(rows, cols).to(torch.float8_e4m3fn)
    return codes, (e + 127).to(torch.uint8)


def dequant(codes, scales):
    return codes.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)


def make_inputs(shape, seed, device):
    M, N, K = int(shape["M"]), int(shape["N"]), int(shape["K"])
    generator = torch.Generator(device=device).manual_seed(seed)
    a, sa = quantise_1x32(torch.randn((M, K), generator=generator, device=device, dtype=torch.float32))
    b, sb = quantise_1x32(torch.randn((N, K), generator=generator, device=device, dtype=torch.float32))
    return {"a": a, "sa": sa, "b": b, "sb": sb}


def reference(inputs, shape):
    return {"c": dequant(inputs["a"], inputs["sa"]) @ dequant(inputs["b"], inputs["sb"]).T}


def scale(name, ref, inputs, shape):
    a, b = dequant(inputs["a"], inputs["sa"]), dequant(inputs["b"], inputs["sb"])
    return ((a * a) @ (b * b).T).sqrt()


def bound(name, ref, tolerance, inputs, shape):
    return float(tolerance["rtol"]) * ref.float().abs() + float(tolerance["atol"]) * scale(name, ref, inputs, shape)


def shuffle_16x16(w):
    """aiter shuffle_weight(w, layout=(16, 16)) on fp8 [N, K]: 16 rows x 16 bytes per tile, tiles in (N/16, K) order."""
    n, k = w.shape
    return w.view(n // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).contiguous().view(n, k)


def _e8m0(t):
    from aiter.utility import dtypes
    return t.view(getattr(dtypes, "fp8_e8m0", torch.uint8))


def production_operands(inputs, shape):
    return {"x": inputs["a"].contiguous(), "w": shuffle_16x16(inputs["b"]), "xs": inputs["sa"].contiguous(),
            "ws": inputs["sb"].contiguous()}


def call(entry, op, out, kernel):
    """The production call: run_gemm_a8w8_mxfp8_gfx950(XQ, WQ, x_scale, w_scale, Out, kernel_name, "1x32")."""
    getattr(entry, ENTRY_FN)(op["x"], op["w"], _e8m0(op["xs"]), _e8m0(op["ws"]), out, kernel, W_SCALE_BLOCK)


def tuned_kernel(M, N, K):
    """The kernel name the image's tuned table gives this call."""
    from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config
    row = get_mxscale_bpreshuffle_config(M, N, K, W_SCALE_BLOCK)
    return None if row is None else str(row["kernelName"])


def sparse_operands(M, N, K, device):
    """Untimed layout probe: A[M-1, K-1] = 1 with that block's scale 2; B[31, K-1] = 1 and B[32, K-1] = -2 with
    B row 32's last block scale 4; every other value 0 and every other scale 1. Expected out[M-1, 31:33] = (2, -16),
    zero elsewhere."""
    a = torch.zeros(M, K, device=device)
    w = torch.zeros(N, K, device=device)
    a[M - 1, K - 1] = 1.0
    w[31, K - 1], w[32, K - 1] = 1.0, -2.0
    xs = torch.full((M, K // 32), 127, dtype=torch.uint8, device=device)
    ws = torch.full((N, K // 32), 127, dtype=torch.uint8, device=device)
    xs[M - 1, -1], ws[32, -1] = 128, 129
    return {"x": a.to(torch.float8_e4m3fn), "w": shuffle_16x16(w.to(torch.float8_e4m3fn)), "xs": xs, "ws": ws}
