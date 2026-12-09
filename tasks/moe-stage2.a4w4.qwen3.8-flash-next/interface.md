# moe-stage2.a4w4.qwen3.8-flash-next

**Model and deployment.** Qwen3.8-Flash-Next MXFP4, TP1 EP1 under SGLang (InferenceX AgentX recipe
`qwen3.8next-fp4-mi355x-sglang-agentic`, run 47581187386). The kernel is called at every MoE layer's stage 2 (atomic
epilogue): E 513 (512 routed experts plus the fused shared expert), top 11 (10 routed slots plus the shared slot),
K 2560, N 768 (the model's 640-wide intermediate carried with a 128-column pad, `inter_dim_pad=128`), ep 1, bf16
output. The scored shapes are M 4, 48 and 320 (decode) and 16,384 (prefill).

**Bar.** Production runs `flydsl_moe_stage2` at aiter's untuned default launch for this layer (aiter 285579b6, SGLang's
image: no tuned Silu fp4 row of E 513, K 2560, N 768, top 11); that launch is in the task layer. D4 keeps the faster
side on each shape after the release calibration.

**Contract.** The kernel contract below is the release task layer's; the constants above are this model's.

---

MXFP4 MoE stage 2 (down GEMM with the weighted top-k sum) with MX fp4 routed rows in token order (a4w4) for MI355X
(gfx950), written in FlyDSL inside aiter.

`kernels.aiter.moe_kernels.flydsl_moe_stage2(inter_states, w2, sorted_token_ids, sorted_expert_ids, num_valid_ids, out,
topk, *, tile_m, tile_n, tile_k, a_dtype="fp4", b_dtype="fp4", out_dtype="bf16", mode="atomic", w2_scale, a2_scale,
sorted_weights, sort_block_m=0, persist=None, waves_per_eu=None, use_async_copy=False, cu_num_mul=1, b_nt,
xcd_swizzle=0)` accumulates into `out`.

- `inter_states` is `[M, topk, N / 2]` bytes of MX fp4 (e2m1, two codes a byte, low nibble first), the intermediate of
  route `(t, s)` at `[t, s]`; rows of routes this rank does not run hold codes it never reads. `a2_scale` holds their
  e8m0 scales (one per 32 values along N), one row per sorted route row, in the routed-row tile layout: the scale of
  sorted row `r`, group `c` is byte `(r // 32 * C) * 32 + (c // 8) * 256 + (c % 4) * 64 + (r % 16) * 4 + (c % 8) // 4
  * 2 + (r % 32) // 16`, `C` = N / 32 rounded up to 8, rows rounded up to 256 (as the stage-1 epilogue writes it).
- `w2` is `[E, K, N / 2]` bytes of MX fp4 preshuffled as aiter's `shuffle_weight(w2, (16, 16))`; `w2_scale` is
  `[E * K, N / 32]` e8m0 in the routed-row tile layout (`e8m0_shuffle`: rows padded to 256, columns to 8, with 127).
- Routes come sorted as aiter's `moe_sorting` writes them, in blocks of `tile_m` rows (`slot << 24 | token`, padding
  `topk << 24 | M`; one local expert per block, -1 past the used ones; `num_valid_ids = [rows in used blocks, M]`),
  with `sorted_weights[r]` the route's weight; the buffers are sized for the whole model's expert count. `tile_m`
  fixes this layout. The other launch arguments are production's choice at the shape: the evaluator calls the entry
  point exactly as it calls the starting code, with the same arguments, and never passes a launch override, so how the
  kernel picks its launch is the candidate's choice.
- `out[t, :] += sum_s w[t, s] * dequant(a2[t, s]) @ dequant(W2[e])^T` over the routes of token `t` this rank runs,
  into a bf16 `[M, K]` output the adapter zeroes first; the order of the additions is free. Every slot routes a routed
  expert except the last, which is the fused shared expert every token takes with weight 1 (`shared` 1).
- Error bound per element: `|out - ref| <= t (|ref| + S)`, `ref` the fp32 result on the exact codes and scales,
  `S = sqrt(sum_s w_s^2 sum_k (a_sk W_k)^2)` over the element's routes, `t = 5e-2` (`task.json`). No other constant.
- GPU work must be FlyDSL kernels; allocation and fills are allowed, compute through torch, HIP, Triton or CK
  kernels is not.
