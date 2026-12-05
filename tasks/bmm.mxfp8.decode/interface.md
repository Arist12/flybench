MXFP8 grouped batched GEMM (DeepSeek-V4.1-Flash's `wo_a` output projection) for MI355X (gfx950), decode rows, written
in FlyDSL inside aiter's tree (`kernels/aiter/`).

`kernels.aiter.batched_gemm_a8w8_gfx950.run_bmm_a8w8_mxfp8_gfx950(XQ, WQ, x_scale, w_scale, Out, kernel_name)` writes
`Out` and returns it.

- `XQ` `[M, G, K]` fp8 e4m3fn, contiguous (token-major). `x_scale` `[M, G, K/32]` uint8 e8m0, row-major:
  `x_scale[m, g, j]` scales `XQ[m, g, 32j : 32j+32]` by `2^(byte - 127)`.
- `WQ` `[G, N, K]` fp8 e4m3fn, each group preshuffled as aiter's `shuffle_weight(w, layout=(16, 16))` (16 rows x 16
  bytes per tile, tiles in `(N/16, K)` order). `w_scale` `[G, N/32, K/32]` uint8 e8m0, one scale per 32x32 block.
- `Out[m, g, n] = sum_k dq(XQ)[m, g, k] * dq(WQ)[g, n, k]`, bf16, contiguous `[M, G, N]`; every element is written.
- `kernel_name`: the adapter passes the kernelName of aiter's tuned table for the shape
  (`kernels/aiter/_deps/configs/model_configs/dsv4_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv`: exact
  M, then aiter's two padded-M levels; None where the row is not FlyDSL's, and the runner's heuristic picks). The
  table and the runner are yours to change; how a shape is launched is free.
- Shapes: `G` 2, 4 or 8 head groups a rank holds (TP 4, 2, 1), `N` 1024, `K` 4096, `M` 5 to 1152 (target-verify
  steps 6 rows a request, draft steps 5). Drawn correctness shapes take any `G` in 2..8 and `M` in 1..1152.
- Timed region: one call, captured in a HIP graph and replayed once after a 512 MiB cache flush, the same for the
  bar and the candidate. Scratch allocated inside the call comes from the graph's pool (extra memory is capped); a
  zeroing fill a split-K launch records in the graph is part of the call.
- Bound per element: `|out - ref| <= rtol |ref| + atol * scale + the bf16 smallest subnormal`, `ref` the fp64
  result on the exact codes and scales, `scale = sqrt(sum_k (a_mgk w_gnk)^2)` of the dequantized operands, `rtol` one
  bf16 ulp (2^-7), `atol` 4.6e-4 (task.json): one bound for every side. Checked on whole outputs, distributions
  `signed_spread` and `uniform_wide` (e8m0 exponents spread 2^-12..2^12, one block in eight all zero), same-seed
  repeats.
- GPU work inside the call must be FlyDSL kernels.
