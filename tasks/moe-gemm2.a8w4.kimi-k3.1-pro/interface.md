MXFP4 MoE stage 2 (down GEMM with the weighted top-k sum) for MI355X (gfx950), written in FlyDSL inside aiter.

`kernels.aiter.kernels.mxmoe_dispatcher.mxfp4_moe_gemm2(*, inter_sorted_quant, inter_sorted_shuffled_scale,
w2_u8, w2_scale_u8, sorted_expert_ids, cumsum_tensor, sorted_token_ids, sorted_weights, out, M_logical,
max_sorted, NE, D_HIDDEN, D_INTER, topk, BM, BN, BK, use_nt, a_dtype="fp8", b_dtype="fp4", epilog="atomic", SBM,
persist=False, out_dtype="bf16")` accumulates into `out`.

- `inter_sorted_quant` is `[max_sorted, N]` bytes of MX fp8 (e4m3fn) codes, one row per sorted route row: row
  `r` holds the intermediate of the route `sorted_token_ids[r]` names (rows past the valid ones are zero).
  `inter_sorted_shuffled_scale` holds their e8m0 scales (one per 32 values along N) in the routed-row tile
  layout: the scale of row `r`, group `c` is byte `(r // 32 * C) * 32 + (c // 8) * 256 + (c % 4) * 64 +
  (r % 16) * 4 + (c % 8) // 4 * 2 + (r % 32) // 16`, `C` = N / 32 rounded up to 8, rows rounded up to 256. At
  `SBM` 16 they come in the native BM16 layout aiter's MXMOE gemm1 writes there: the scale of row `r`, group `c`
  in bytes `b` and `b + 1`, `b = ((r // 16) * D + (c // 8) * 64 + (c % 4) * 16 + r % 16) * 4 + (c % 8) // 4 * 2`,
  `D` = 64 dwords per 8 groups of N / 32 rounded up to 8.
- `w2_u8` is `[E, K, N / 2]` bytes of MX fp4 (e2m1, low nibble first), preshuffled as aiter's
  `shuffle_weight_a16w4(w2, 16, gate_up=False)` (`[E, K/16, 16, N/128, 4, 16]` permuted to
  `[E, K/16, N/128, 4, 16, 16]`); `w2_scale_u8` is `[E * K, N / 32]` e8m0 (the N/32 axis padded to a multiple of
  8 with 127), shuffled as `shuffle_scale_a16w4(scale, E, gate_up=False)`.
- Routes come sorted as aiter's `moe_sorting` writes them, in blocks of `SBM` rows (`slot << 24 | token`,
  padding `topk << 24 | M`; one expert per block, -1 past the used ones; `cumsum_tensor = [rows in used blocks,
  M]`), with `sorted_weights[r]` the route's weight. `SBM` fixes this layout. The other launch arguments are
  production's choice at the shape: the evaluator calls the entry point exactly as it calls the starting code, with the
  same arguments, and never passes a launch override, so how the kernel picks its launch is the candidate's choice.
- `out[t, :] += sum_s w[t, s] * dequant(a2[t, s]) @ dequant(W2[e])^T` over the routes of token `t`, into a
  bf16 `[M, K]` output the adapter zeroes first; the order of the additions is free.
- With E odd the last expert is a shared expert every token routes to in its last slot, with weight 1.
- Error bound per element: `|out - ref| <= t (|ref| + S)`, `ref` the fp32 result on the exact codes and scales, `S = sqrt(sum_s w_s^2 sum_k (a_sk W_k)^2)` over the element's routes, `t = 1e-1` (`task.json`; the D11 ladder moved from the family's 5e-2). No other constant.
- GPU work must be FlyDSL kernels; allocation and fills are allowed, compute through torch, HIP, Triton or CK
  kernels is not.
