"""FlyBench 0.3.0 task layer: BF16 GEMM, `C = A @ B^T` in bf16 (Kimi-K3.1-Pro, SGLang TP8 DCP1).

The traced deployment's call: SGLang's `k3_bf16_gemm_hip` -> `a16w16_tgemm` -> aiter `tgemm.mm` -> `gemm_a16w16`
-> `flydsl_hgemm(A, B, ...)` with the tuned row's parameters. At N 6288, K 7168 the image's tuned table gives
`flydsl_hgemm_abf16_wbf16_bf16_t16x32x128x5_ks1_w1x2x1_bias0_ktail0_gm0_pft_gfx950` at M 1 and M 8 (the compiled
symbol is `hgemm_bf16_t16x32x128x5_ks1_w1x2x1_gm0_bias0_lnt_pft`).

Operands as production holds them: A `[M, K]` bf16 row-major (the activation), B `[N, K]` bf16 row-major (the weight),
C `[M, N]` bf16, no bias. The generator draws both with `torch.randn` (fp32, rounded to bf16). The reference
multiplies them in fp32; the bound is the task-layer form rtol * |ref| + atol * S, S the element's RMS magnitude
sqrt(sum_k (a_mk b_nk)^2), at the dense-GEMM family value rtol = atol = 0.01.

This module also names the task's entry and call and the tuned-table lookup, so side.py, check.py and the trace
stay generic.
"""
import torch

OUT = torch.bfloat16
DEPLOYED_ENTRY = "aiter.ops.flydsl.gemm_kernels"
CAND_PACKAGE = "rc_aiter_flydsl"
CAND_ENTRY = "rc_aiter_flydsl.gemm_kernels"
ENTRY_FN = "flydsl_hgemm"
#: The sparse layout probe's expectation at out[M - 1, 31:33] (zero elsewhere).
SPARSE_EXPECT = [2.0, -16.0]


def make_inputs(shape, seed, device):
    M, N, K = int(shape["M"]), int(shape["N"]), int(shape["K"])
    generator = torch.Generator(device=device).manual_seed(seed)
    a = torch.randn((M, K), generator=generator, device=device, dtype=torch.float32).to(torch.bfloat16)
    b = torch.randn((N, K), generator=generator, device=device, dtype=torch.float32).to(torch.bfloat16)
    return {"a": a, "b": b}


def reference(inputs, shape):
    """The bf16 operands multiplied in fp32."""
    return {"c": inputs["a"].float() @ inputs["b"].float().T}


def scale(name, ref, inputs, shape):
    """Each element's RMS magnitude sqrt(sum_k (a_mk b_nk)^2), in fp32."""
    a, b = inputs["a"].float(), inputs["b"].float()
    return ((a * a) @ (b * b).T).sqrt()


def bound(name, ref, tolerance, inputs, shape):
    """rtol * |ref| + atol * S (the dense-GEMM family form); task.json carries rtol = atol = 0.01."""
    return float(tolerance["rtol"]) * ref.float().abs() + float(tolerance["atol"]) * scale(name, ref, inputs, shape)


def production_operands(inputs, shape):
    return {"a": inputs["a"].contiguous(), "b": inputs["b"].contiguous()}


def call(entry, op, out, kernel):
    """What aiter's tuned_gemm.flydsl_gemm does with the tuned row: the kernel name's parameters into flydsl_hgemm,
    writing into `out`."""
    p = entry.get_flydsl_hgemm_kernel_params(kernel)
    policy = p["policy"] if p["policy"] in (entry.SKINNY_POLICY, "bs") else (
        "ht" if p["use_half_tile_interleaved"] else "ft")
    getattr(entry, ENTRY_FN)(
        op["a"], op["b"], out=out, bias=None, block_m=p["block_m"], block_n=p["block_n"], block_k=p["block_k"],
        split_k=p["split_k"], m_waves=p["m_waves"], n_waves=p["n_waves"], k_waves=p["k_waves"], stages=p["stages"],
        group_m=p["group_m"], k_stagger=p["k_stagger"], b_non_temporal=p["b_non_temporal"], policy=policy,
        out_dtype=None if policy == entry.SKINNY_POLICY else OUT)


def tuned_kernel(M, N, K):
    """The kernel name the image's tuned table gives this call."""
    from aiter.tuned_gemm import get_GEMM_A16W16_config
    row = get_GEMM_A16W16_config(M, N, K, False, str(torch.bfloat16), str(torch.bfloat16))
    return None if row is None else str(row.get("kernelName"))


def sparse_operands(M, N, K, device):
    """Untimed layout probe: A[M-1, K-1] = 2; B[31, K-1] = 1 and B[32, K-1] = -8; every other value 0. Expected
    out[M-1, 31:33] = (2, -16), zero elsewhere."""
    a = torch.zeros(M, K, device=device)
    b = torch.zeros(N, K, device=device)
    a[M - 1, K - 1] = 2.0
    b[31, K - 1], b[32, K - 1] = 1.0, -8.0
    return {"a": a.to(torch.bfloat16), "b": b.to(torch.bfloat16)}
