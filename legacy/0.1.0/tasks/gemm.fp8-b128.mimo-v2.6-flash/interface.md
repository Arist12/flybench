fp8 GEMM with 128x128 weight blocks and 1x128 activation groups for MI355X (gfx950), written in FlyDSL inside aiter.

`kernels.aiter.gemm_a8w8_blockscale.run_gemm_a8w8_blockscale(XQ, WQ, x_scale, w_scale, Out, kernel_name,
preshuffle_b=False)` writes `Out` and returns it.

- `XQ` is `[M, K]` fp8 e4m3fn, contiguous: the activations quantized in 1x128 groups along K. `x_scale` holds one
  fp32 scale per group in the kernel's layout: a `[K/128, M]` buffer with M contiguous, passed as its `(M, K/128)`
  transpose (strides `(1, M)`), as SGLang's quantizer writes it (`transpose_scale=True`). `x_scale[m, kb]` scales
  `XQ[m, 128 kb : 128 (kb + 1)]`.
- `WQ` is `[N, K]` fp8 e4m3fn: plain (row-major) when `preshuffle_b` is False, else preshuffled as aiter's
  `shuffle_weight(w, layout=(16, 16))` (16 rows x 16 bytes per tile, tiles in `(N/16, K)` order). `w_scale` is
  `[ceil(N/128), K/128]` fp32, contiguous: `w_scale[nb, kb]` scales the block `WQ[128 nb :, 128 kb :]`.
- `out[m, n] = sum_kb x_scale[m, kb] * w_scale[n // 128, kb] * sum_{k in block kb} XQ[m, k] * WQ[n, k]`, into a
  contiguous bf16 `Out` of `[M, N]`; nothing outside those M rows is written.
- `kernel_name` is the tuned-row name production's dispatch passes, `flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps0`
  (plain) or `_ps1` (preshuffled), and the adapter passes the one of the shape's layout; the name and the layout are
  fixed by the call, how the kernel runs them is free.
- Shapes: `M` 1 to 32768, `N` a multiple of 16, `K` a multiple of 256 (the starter's limits), the shape's `layout`
  1 (plain) or 2 (preshuffled). Production sends both decode steps (1 to 32 rows, under SGLang and vLLM) and
  prefill chunks (48 rows and more) here; every M must be right. Production's own K is a multiple of
  128: a K of 128 or 384 is held rounded up to 256, `XQ` and `WQ` zero past it, and the production kernels timed as
  the bar run those same padded operands.
- vLLM pads the plain fp8 weight's rows (`VLLM_ROCM_FP8_PADDING`: a K 2048 weight is a view with row stride 2304);
  here `WQ` is contiguous for every side, production's kernels timed as the bar included.
- Error bound per element: `|out - ref| <= rtol |ref| + atol * scale`, `ref` the fp32 result on the exact codes
  and scales, `scale = sqrt(sum_k (a_mk w_nk)^2)` (the dequantized operands), rtol and atol the task's family
  `tolerance` in `task.json`.
- GPU work must be FlyDSL kernels; allocation and fills are allowed, compute or copies through torch, HIP, Triton or
  CK kernels are not.
