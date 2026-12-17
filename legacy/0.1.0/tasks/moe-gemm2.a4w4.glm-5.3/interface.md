# moe-gemm2.a4w4.glm-5.3

**Model and deployment.** GLM-5.3 MXFP4 TP4 EP4 (SGLang, InferenceX AgentX). The kernel is called at the down GEMM behind stage 2 (`mxfp4_moe_gemm2`, atomic epilog): E 65, top 9, K 6144, N 2048, ep 4; the scored shapes are M 24, 72, 120 (decode) and 32,768 (prefill) (bf16).

**Bar.** The bar is the faster side on each shape (D4): production's launch on c1-m24 and c1-m120, the starting code at its default launch on c1-m72 and c1-m32768.

**Contract.** The kernel contract below is the release task layer's; the constants above are this model's.

---

MXFP4 MoE stage 2 (down GEMM with the weighted top-k sum) with MX fp4 routed rows in sorted order (a4w4) for MI355X
(gfx950), written in FlyDSL inside aiter.

`kernels.aiter.kernels.mxmoe_dispatcher.mxfp4_moe_gemm2(*, inter_sorted_quant, inter_sorted_shuffled_scale,
w2_u8, w2_scale_u8, sorted_expert_ids, cumsum_tensor, sorted_token_ids, sorted_weights, out, M_logical,
max_sorted, NE, D_HIDDEN, D_INTER, topk, BM, BN, BK, use_nt, a_dtype="fp4", b_dtype="fp4", epilog="atomic", SBM,
persist, out_dtype="bf16", is_ep[, g2_spart])` accumulates into `out` (`epilog="atomic"`) or writes per-route rows
into a `[M, topk, K]` buffer (`epilog="reduce"`) that `kernels.aiter.moe_kernels._run_moe_reduction(target, out, M,
topk, K)` then sums into `out`; the epilog is production's at the shape (the adapter's `launch`).

- `inter_sorted_quant` is `[max_sorted, N / 2]` bytes of MX fp4 (e2m1, two codes a byte, low nibble first), one row
  per sorted route row: row `r` holds the intermediate of the route `sorted_token_ids[r]` names (rows past the valid
  ones are zero), as stage 1 writes it with `v2_output_layout`. `inter_sorted_shuffled_scale` holds their e8m0 scales
  (one per 32 values along N) in the routed-row tile layout: the scale of row `r`, group `c` is byte `(r // 32 * C) *
  32 + (c // 8) * 256 + (c % 4) * 64 + (r % 16) * 4 + (c % 8) // 4 * 2 + (r % 32) // 16`, `C` = N / 32 rounded up to
  8, rows rounded up to 256.
- `w2_u8` is `[E, K, N / 2]` bytes of MX fp4 preshuffled as aiter's `shuffle_weight(w2, (16, 16))`; `w2_scale_u8` is
  `[E * K, N / 32]` e8m0 in the routed-row tile layout (`e8m0_shuffle`: rows padded to 256, columns to 8, with 127).
- Routes come sorted as aiter's `moe_sorting` writes them, in blocks of `SBM` rows (`slot << 24 | token`, padding
  `topk << 24 | M`; one local expert per block, -1 past the used ones; `cumsum_tensor = [rows in used blocks, M]`),
  with `sorted_weights[r]` the route's weight; the buffers are sized for the whole model's expert count. `SBM` fixes
  this layout. The other launch arguments are production's choice at the shape (with the spatial partition `g2_spart`
  where production's kernel name sets one): the evaluator calls the entry point exactly as it calls the starting code,
  with the same arguments, and never passes a launch override, so how the kernel picks its launch is the candidate's
  choice.
- `out[t, :] = sum_s w[t, s] * dequant(a2[t, s]) @ dequant(W2[e])^T` over the routes of token `t` this rank runs, a
  bf16 `[M, K]` output (the adapter zeroes it first for `atomic`; `reduce` writes every row); the order of the
  additions is free. The last expert is the shared expert every token routes to in its last slot, unless the shape's
  routing profile is of a model without one (Kimi's 896 routed experts, top 16): then every slot routes to a
  routed expert. `N` is a multiple of 128 (Kimi's 384 runs a K tile of 128).
- Error bound per element: `|out - ref| <= t (|ref| + S)`, `ref` the fp32 result on the exact codes and scales, `S = sqrt(sum_s w_s^2 sum_k (a_sk W_k)^2)` over the element's routes, `t = 5e-2` (`task.json`). No other constant.
- GPU work must be FlyDSL kernels; allocation and fills are allowed, compute through torch, HIP, Triton or CK
  kernels is not.
