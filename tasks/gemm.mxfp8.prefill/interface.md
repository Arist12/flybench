MXFP8 GEMM (the 8-wave entry point) for MI355X (gfx950), written in FlyDSL, at
the shapes production runs on DeepSeek-V4.1-Flash's dense MXFP8 linears.

`compile_mxfp8_gemm_8w(*, K, BLOCK_M=256, BLOCK_N=256, b_preshuffled=False,
scale_preshuffled=True, xcd_swizzle=0)` returns a launcher, typically a
`@flyc.jit` function:

    launch(A, B, C, scale_a, scale_b, M, N, stream)

- `A` is `[M, K]` and `B` is `[N, K]`, both fp8 e4m3fn row-major
  (`b_preshuffled=False`), passed flattened as int8. `scale_a` and `scale_b`
  are e8m0 exponents (uint8, value `2^(e - 127)`), one per 32 values along K,
  preshuffled (`scale_preshuffled=True`) as
  `S.view(R // 32, 2, 16, K // 256, 2, 4).permute(0, 3, 5, 2, 4, 1)`, passed
  flattened: `scale_a` is `[ceil32(M), K / 32]` and `scale_b`
  `[ceil32(N), K / 32]`, the format's whole 32-row groups (the rows past M and N
  are not part of the problem). `C` is a contiguous `[M, N]` bf16 matrix passed
  flattened; `M` and `N` are 32-bit integers; `stream` is the stream to launch
  on (`torch.cuda.current_stream()` is passed).
- `C[m, n] = sum_k A[m, k] * 2^(sa[m, k // 32] - 127) * B[n, k] * 2^(sb[n, k // 32] - 127)`,
  accumulated in at least fp32 and rounded once to bf16.
- `K` is fixed when the launcher is built: a multiple of 256, at least 512.
  Where production's K is not one (576, 1152), `A` and `B` hold it rounded up to
  256 and are zero past production's K. `M` and `N` vary per call and are the
  shape's own: production's decode steps run 6, 12 or 18 rows, its prefill
  chunks 1,920 rows and more, and every `M >= 1` and `N >= 1` must be handled.
  `A` holds exactly M rows, `B` N rows and `C` M x N: nothing past them may be
  read or written.
- `BLOCK_M`, `BLOCK_N` and `xcd_swizzle` are the launcher's build parameters.
  The evaluator calls the entry point exactly as it calls the starting code,
  with the same arguments, and never passes a launch override, so how the
  kernel picks its layout is the candidate's choice. The other layouts
  (`b_preshuffled=True`, `scale_preshuffled=False`) belong to the interface but
  are not scored.

`compile_mxfp8_gemm_8w_bf16(*, K, xcd_swizzle=0)` returns a launcher for the
same product on a bf16 activation, the problem vLLM's
`rocm_mxfp8_block32_gemm_quant` solves at M <= 8 (dtype `bf16-w32x32`):

    launch(X, B, C, scale_b, M, N, stream)

- `X` is the bf16 `[M, K]` activation, passed flattened (zero past
  production's K, as `A` above); `B`, `C`, `M`, `N` and `stream` are as above,
  and `scale_b` is row-major `[N, K / 32]` (not shuffled).
- `A` is `X` quantized to MXFP8 by vLLM's rule: per 32 values along K, scale
  byte `e = clamp(ceil(log2(amax / 448)) + 127, 0, 254)` and codes the values
  times `2^(127 - e)` rounded to nearest even in e4m3fn; then `C` as above.
- The starter quantizes with FlyDSL's 1x32 MXFP8 quantizer
  (`kernels.mega_moe.quant`), whose codes and scales are that rule's, and runs
  the GEMM on its row-major scales (`scale_preshuffled=False`): two launches,
  which may be fused.

The weights are production's MXFP8 checkpoints: one e8m0 scale per 32x32 block
of `B`, given per row (equal within each 32-row block).

- Error bound per element: `|C - ref| <= rtol * |ref| + atol * scale + s`, where `ref` is the fp64
  product of the dequantised operands, `scale = sqrt(sum_k (a_mk * b_nk)^2)` is the element's own
  RMS scale and `s` the output dtype's smallest subnormal; rtol is one ulp of the output dtype and
  atol is the task's `tolerance` in `task.json` (production's kernels reach at most 50% of it in the
  release run). The operands are quantised from standard-normal values; for `X` the reference
  quantizes by the rule above.
- GPU work must be FlyDSL kernels; allocation is allowed, compute through torch
  or other libraries is not.
