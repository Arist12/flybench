"""FlyBench 0.3.0 task layer: FP8 per-token x per-channel GEMM, `C = (A * sa) @ (B * sb)^T` in bf16.

Qwen3.8-Flash-Next, SGLang TP1 EP1 FP4 (the traced deployment): SGLang's `apply_fp8_ptpc_linear` calls aiter's
`gemm_a8w8_bpreshuffle(XQ, WQ, x_scale, w_scale)`; its tuned row at M 16384 and 14912, N 640, K 2560 is
`flydsl_bpreshuffle_8w_256x256x128_F8_F8_B16_1x4`, run by `run_gemm_a8w8_bpreshuffle_8wave`.

Operands as production holds them: A `[M, K]` fp8 e4m3fn row-major with one fp32 scale per row `[M, 1]` (SGLang's
dynamic per-token quantization); B `[N, K]` fp8 e4m3fn with one fp32 scale per row `[N, 1]` (the per-channel
checkpoint), B preshuffled by aiter's `shuffle_weight(layout=(16, 16))`; C `[M, N]` bf16. The task generator draws
fp32 values with `torch.randn` and quantizes each row of A and of B by its absolute maximum (scale = amax / 448,
codes = value / scale rounded to e4m3). The reference multiplies the dequantized operands in fp32; the bound is the
task-layer form rtol * |ref| + atol * S, S the element's RMS magnitude sqrt(sum_k (a_mk b_nk)^2), at the dense-GEMM
family value rtol = atol = 0.01.

This module also names the task's entry (deployed and candidate) and the call, so side.py, check.py and
trace_path.py stay generic.
"""
import torch

OUT = torch.bfloat16
FP8_MAX = 448.0
#: The deployed entry (the image's aiter) and the candidate's (the starter package under /cand).
DEPLOYED_ENTRY = "aiter.ops.flydsl.gemm_a8w8_bpreshuffle_8wave"
CAND_PACKAGE = "rc_aiter_flydsl"
CAND_ENTRY = "rc_aiter_flydsl.gemm_a8w8_bpreshuffle_8wave"
ENTRY_FN = "run_gemm_a8w8_bpreshuffle_8wave"
#: The sparse layout probe's expectation at out[M - 1, 31:33] (zero elsewhere).
SPARSE_EXPECT = [2.0, -16.0]


def _draw(size, generator, device):
    return torch.randn(size, generator=generator, device=device, dtype=torch.float32)


def quantise_rows(x):
    """Per-row fp8 e4m3fn codes and fp32 scales [rows, 1]: scale = amax / 448, codes = x / scale rounded."""
    amax = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = (amax / FP8_MAX).to(torch.float32)
    codes = (x / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return codes, scale


def make_inputs(shape, seed, device):
    M, N, K = int(shape["M"]), int(shape["N"]), int(shape["K"])
    generator = torch.Generator(device=device).manual_seed(seed)
    a, sa = quantise_rows(_draw((M, K), generator, device))
    b, sb = quantise_rows(_draw((N, K), generator, device))
    return {"a": a, "sa": sa, "b": b, "sb": sb}


def _operands(inputs):
    a = inputs["a"].to(torch.float32) * inputs["sa"]
    b = inputs["b"].to(torch.float32) * inputs["sb"]
    return a, b


def reference(inputs, shape):
    """The dequantized operands multiplied in fp32."""
    a, b = _operands(inputs)
    return {"c": a @ b.T}


def scale(name, ref, inputs, shape):
    """Each element's RMS magnitude sqrt(sum_k (a_mk b_nk)^2), in fp32."""
    a, b = _operands(inputs)
    return ((a * a) @ (b * b).T).sqrt()


def bound(name, ref, tolerance, inputs, shape):
    """rtol * |ref| + atol * S (the dense-GEMM family form); task.json carries rtol = atol = 0.01."""
    return float(tolerance["rtol"]) * ref.float().abs() + float(tolerance["atol"]) * scale(name, ref, inputs, shape)


def shuffle_16x16(w):
    """aiter shuffle_weight(w, layout=(16, 16)) on fp8 [N, K]: 16 rows x 16 bytes per tile, tiles in (N/16, K) order."""
    n, k = w.shape
    return w.view(n // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).contiguous().view(n, k)


def production_operands(inputs, shape):
    """The entry's operands: x [M, K] e4m3, w [N, K] e4m3 preshuffled 16x16, xs [M, 1] fp32, ws [N, 1] fp32."""
    return {"x": inputs["a"].contiguous(), "w": shuffle_16x16(inputs["b"]), "xs": inputs["sa"].contiguous(),
            "ws": inputs["sb"].contiguous()}


def call(entry, op, out, kernel):
    """The production call: run_gemm_a8w8_bpreshuffle_8wave(XQ, WQ, x_scale, w_scale, Out, kernel_name)."""
    getattr(entry, ENTRY_FN)(op["x"], op["w"], op["xs"], op["ws"], out, kernel)


def sparse_operands(M, N, K, device):
    """Untimed layout probe: A[M-1, K-1] = 1 with x_scale[M-1] = 2; B[31, K-1] = 1 and B[32, K-1] = -2 with
    w_scale[32] = 4; every other value 0 and every other scale 1. Expected out[M-1, 31:33] = (2, -16), zero elsewhere.
    """
    a = torch.zeros(M, K, device=device)
    w = torch.zeros(N, K, device=device)
    a[M - 1, K - 1] = 1.0
    w[31, K - 1], w[32, K - 1] = 1.0, -2.0
    xs = torch.ones(M, 1, device=device)
    ws = torch.ones(N, 1, device=device)
    xs[M - 1, 0], ws[32, 0] = 2.0, 4.0
    return {"x": a.to(torch.float8_e4m3fn), "w": shuffle_16x16(w.to(torch.float8_e4m3fn)), "xs": xs, "ws": ws}
