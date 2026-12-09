# moe-stage1.a4w4.qwen3.8-flash-next

**Model and deployment.** Qwen3.8-Flash-Next MXFP4, TP1 EP1 under SGLang (InferenceX AgentX recipe
`qwen3.8next-fp4-mi355x-sglang-agentic`, run 47581187386). The kernel is called at every MoE layer's stage 1: E 513
(512 routed experts plus the fused shared expert), top 11 (10 routed slots plus the shared slot), K 2560, N 768 (the
model's 640-wide intermediate carried with a 128-column pad, `inter_dim_pad=128`), ep 1, SiLU, bf16 epilogue in token
order. The scored shapes are M 4, 48 and 320 (decode) and 16,384 (prefill).

**Bar.** Production runs `flydsl_moe_stage1` at aiter's untuned default launch for this layer (aiter 285579b6, SGLang's
image: no tuned Silu fp4 row of E 513, K 2560, N 768, top 11); that launch is in the task layer. D4 keeps the faster
side on each shape after the release calibration.

**Contract.** The kernel contract below is the release task layer's; the constants above are this model's.

---

MXFP4 MoE stage 1 (gate + up GEMM with SiLU) with MX fp4 tokens (a4w4) for MI355X (gfx950), written in FlyDSL inside
aiter.

`kernels.aiter.moe_kernels.flydsl_moe_stage1(a, w1, sorted_token_ids, sorted_expert_ids, num_valid_ids, out, topk, *,
tile_m, tile_n, tile_k, a_dtype="fp4", b_dtype="fp4", out_dtype="bf16", act="silu", w1_scale, a1_scale,
gate_mode="separated", use_async_copy, k_batch=1, k_wave, waves_per_eu, b_nt, xcd_swizzle, v2_output_layout)` writes
`out` and returns it.

- `a` is `[M, K / 2]` bytes of MX fp4 (e2m1, two codes a byte, low nibble first), token-major. `a1_scale` holds its
  e8m0 scales (one per 32 values along K, value `2^(e - 127)`), one row per sorted route row, in the routed-row tile
  layout: the scale of sorted row `r` and group `c` is byte `(r // 32 * C) * 32 + (c // 8) * 256 + (c % 4) * 64 +
  (r % 16) * 4 + (c % 8) // 4 * 2 + (r % 32) // 16` of the buffer, `C` = K / 32 rounded up to 8, rows rounded up to
  32 (aiter's `mx_scale_shuffle_idx`, as `fused_dynamic_mxfp4_quant_moe_sort` writes it); row `r` carries the scales
  of the token it routes.
- `w1` is `[E, 2N, K / 2]` bytes of MX fp4: rows `0..N-1` of an expert are its gate projection, rows `N..2N-1` its up
  projection (`gate_mode="separated"`), preshuffled as aiter's `shuffle_weight(w1, (16, 16))` (`[E, 2N/16, 16, K/64,
  2, 16]` permuted to `[E, 2N/16, K/64, 2, 16, 16]`), the layout SGLang's Quark MoE loader gives it on gfx950.
  `w1_scale` is `[E * 2N, K / 32]` e8m0 in the same routed-row tile layout (aiter's `e8m0_shuffle`: rows padded to
  256 and columns to 8 with 127).
- Routes come sorted as aiter's `moe_sorting` writes them, in blocks of `tile_m` rows: `sorted_token_ids[r] = slot <<
  24 | token` for the rows of each local expert in token order, each expert's rows padded to whole blocks with `topk <<
  24 | M`; `sorted_expert_ids[b]` is block `b`'s local expert (-1 past the used blocks); `num_valid_ids = [rows in
  used blocks, M]` (int32). The buffers are sized for the whole model's expert count. The block size `tile_m` fixes
  this layout. The other launch arguments are production's choice at the shape: the evaluator calls the entry point
  exactly as it calls the starting code, with the same arguments, and never passes a launch override, so how the
  kernel picks its launch is the candidate's choice. `use_async_copy` is production's `True`.
- `out[t, s, :] = silu(g) * u` for every route `(t, s)` this rank runs, where `[g | u] = dequant(a[t]) @
  dequant(W1[e])^T`, `e` the route's local expert, accumulated in at least fp32. Every slot routes a routed expert
  except the last, which is the fused shared expert every token takes with weight 1 (`shared` 1). The epilogue is
  production's `bf16`: `[M, topk, N]` in token order.
- Error bound per element: `|out - ref| <= t (|ref| + S)`, `ref` the fp32 result on the exact codes and scales, `S`
  the element's error scale (the RMS sizes of its gate and up products through the activation's slopes), `t = 5e-2`
  (`task.json`). No other constant.
- GPU work must be FlyDSL kernels; allocation and fills are allowed, compute through torch, HIP, Triton or CK
  kernels is not.
