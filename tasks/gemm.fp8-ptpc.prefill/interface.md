Preshuffled-B GEMM on 8-bit operands for MI355X (gfx950), written in FlyDSL inside aiter.

`kernels.aiter.kernels.preshuffle_gemm.compile_preshuffle_gemm(*, N, K, tile_m, tile_n, tile_k,
in_dtype="fp8", out_dtype="bf16", epilogue="none", ...)` returns a launcher, typically a
`@flyc.jit` function:

    launch(C, out, semaphore, A, B, scale_a, scale_b, bias, M, N, stream)

- `in_dtype` is `"fp8"` (float8_e4m3fn) or `"int8"`. `A` is a contiguous row-major
  `[M, K]` matrix and `B` an `[N, K]` matrix of that dtype, both passed flattened
  as int8 (fp8 bytes viewed as int8). `scale_a` is fp32 `[M]`, one scale per row
  of `A`; `scale_b` is fp32 `[N]`, one scale per row of `B`. `out` is a contiguous
  `[M, N]` bf16 matrix passed flattened, and `C` is the same tensor (a launcher
  built with `split_k` above 1 would take an fp32 partial-sum workspace there; the
  bench builds without split-K); `semaphore` is an empty int32 tensor; `bias`
  is an empty bf16 tensor (unused with `epilogue="none"`); `M` and `N` are 32-bit
  integers; `stream` is the stream to launch on (`torch.cuda.current_stream()` is
  passed).
- `B` is stored preshuffled in 16x16-byte tiles: the logical `[N, K]` matrix is
  `B_logical.view(N // 16, 16, K // 32, 2, 16).permute(0, 2, 3, 1, 4)` flattened,
  i.e. for each block of 16 rows, the 16-byte chunks along K in order, each chunk
  holding those 16 rows' 16 bytes row after row.
- `out[m, n] = sum_k A[m, k] * B[n, k] * scale_a[m] * scale_b[n]`, accumulated in
  at least fp32 and rounded once to bf16.
- `N` and `K` are fixed when the launcher is built; `M` varies per call. `N` is a
  multiple of 64 and `K` a multiple of 128. Every `M` from 1 to 65536 must be
  handled, including M that is not a multiple of any tile size; rows of `out` at
  or past `M` must not be written.
- `tile_m`, `tile_n` and `tile_k` are the launcher's build parameters and
  divide the problem (`tile_n` divides N, `tile_k` divides K). The evaluator
  calls the entry point exactly as it calls the starting code, with the same
  arguments, and never passes a launch override, so how the kernel picks its
  launch is the candidate's choice; the launcher may choose other tiles.
- Error bound per element: `|out - ref| <= rtol * |ref| + atol * scale + s`, where `ref` is the fp64
  product of the dequantised operands, `scale = sqrt(sum_k (a_mk * b_nk)^2)` is the element's own RMS
  scale and `s` the output dtype's smallest subnormal; rtol is one ulp of the output dtype and atol is the
  task's `tolerance` in `task.json` (production's kernels reach at most 50% of it in the release run). The
  operands are quantised from standard-normal values.
- The bench scores `in_dtype` fp8 and int8 with `epilogue="none"` and
  `out_dtype="bf16"`.
- GPU work must be FlyDSL kernels; allocation is allowed, compute through torch
  or other libraries is not.
