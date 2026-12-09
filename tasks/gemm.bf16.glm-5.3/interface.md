A16W16 GEMM for MI355X (gfx950), written in FlyDSL inside aiter.

`kernels.aiter.kernels.gemm_a16w16_gfx950.gemm_a16w16(a, b, out=None, bias=None,
user_kwargs={}, stream=None, layout="nt", out_dtype=None)` computes
`out[M, N] = a[M, K] @ b[K, N]` and returns `out`.

- `a` and `b` are bf16 or fp16 tensors of the same dtype. Each layout character
  sets only the corresponding tensor's strides: `n` is row-major, `t` is
  column-major; logical shapes never change. The bench calls `layout="nt"`: `a`
  is a contiguous row-major `[M, K]` tensor and `b` is a `[K, N]` tensor that is
  column-major (the transpose of a contiguous `[N, K]` tensor).
- `out` is a contiguous `[M, N]` tensor allocated by the caller, of the input
  dtype, or fp32 for the `bf16-f32out` shapes (bf16 operands into an fp32 C, as
  Kimi's fused router gate calls this kernel with an fp32 output); `bias` is
  `None`; `stream` is the stream to launch on (`torch.cuda.current_stream()` is
  passed).
- `out[m, n] = sum_k a[m, k] * b[k, n]`, accumulated in at least fp32 and rounded
  once to the output dtype.
- Every `M >= 1`, every `N` that is a multiple of 8 and every `K` that is a
  multiple of 128 must be handled (production's N 6288, Kimi's linear-attention
  fused_qkvg_proj at TP8, is timed at 6288), including sizes that are not multiples of
  any tile; nothing outside the `M x N` elements of `out` may be written. These
  are the bench's calls: every timed and drawn shape.
- `user_kwargs` names a launch (block sizes, stages, waves, split-K, k-waves,
  half-tile interleave). The bench passes the small-M launch (`block_m` 64,
  `block_n` 64, `block_k` 64, 5 stages, 2 x 2 waves, no half-tile interleave)
  for `M <= 64` and for every fp32 `out`, and `{}` otherwise. The task's visible
  test, which every evaluation runs first and which must pass, names launches
  of its own on sizes beyond the bench's: `K` a multiple of 64 but not of 128
  (192) with `block_k=64`, `N` 72, split-K up to 4 and k-waves 2, the four
  layouts, `bias` and an fp32 `out`. A call that names a launch must compute
  `out` within that test's tolerance for those sizes: honour the launch, or
  send the call to a path that handles them (the starter's path does). A path of
  your own may ignore a launch only on sizes it handles. Other layouts and
  `bias` belong to the interface but are not scored.
- Error bound per element: `|out - ref| <= rtol * |ref| + atol * scale + s`, where `ref` is the fp64
  product of the exact inputs, `scale = sqrt(sum_k (a_mk * b_nk)^2)` is the element's own RMS scale and
  `s` the output dtype's smallest subnormal; rtol is one ulp of the output dtype and atol is the task's
  `tolerance` in `task.json` (production's kernels reach at most 50% of it in the release run). The
  inputs are drawn uniform in [-1, 1). Split-K and slice-K configurations that add bf16 or fp16 partial
  sums (`split_k` x `k_waves` > 1, as some production tunings for these shapes use) are outside this
  contract: their extra roundings exceed the bound by 460-1100x.
- GPU work must be FlyDSL kernels; allocation is allowed, compute through torch
  or other libraries is not.
