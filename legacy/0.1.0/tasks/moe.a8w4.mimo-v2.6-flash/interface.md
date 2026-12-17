MXFP8 x MXFP4 MoE layer (stage 1 with SiLU, stage 2 with the routed weights) for MI355X (gfx950), written in FlyDSL
inside aiter.

`kernels.aiter.mimo_moe_a8w4_layer.compile_moe_a8w4(model_dim, inter_dim, experts, topk, block_m,
tile_n=128, tile_k=256, waves_per_eu=None, b_nt=2, xcd_swizzle=0, tile_n2=128, tile_k2=256, b_nt2=2,
xcd_swizzle2=0)` returns `launch(out, a, a1_scale, w1, w1_scale, w2, w2_scale, sorted_token_ids, sorted_weights,
sorted_expert_ids, num_valid_ids, tokens, stream=None)`, which overwrites `out`:
`out[t, :] = sum_s w[t, s] * (silu(g) * u) @ W2[e]^T` with `[g | u] = a[t] @ W1[e]^T` and `e` the expert of route
`(t, s)`; the intermediate is MXFP8, as production quantizes it between the stages. The two stages are aiter's
`moe_kernels.flydsl_moe_stage1` (with `out_dtype="fp8"`, the quantization fused into its epilogue) and
`flydsl_moe_stage2`.

- `a` is `[M, K]` bytes of MX fp8 (e4m3fn codes), token-major. `a1_scale` holds their e8m0 scales (one per 32 values
  along K, value `2^(e - 127)`), one row per sorted route row, in the routed-row tile layout: the scale of sorted
  row `r` and group `c` is byte `(r // 32 * C) * 32 + (c // 8) * 256 + (c % 4) * 64 + (r % 16) * 4 + (c % 8) // 4 * 2
  + (r % 32) // 16`, `C` = K / 32 rounded up to 8, rows rounded up to 32.
- `w1` is `[E, 2N, K / 2]` bytes of MX fp4 (e2m1, two codes per byte, low nibble first): rows `0..N-1` of an expert
  are its gate projection, rows `N..2N-1` its up projection, preshuffled as aiter's
  `shuffle_weight_a16w4(w1, 16, gate_up=True)`; `w1_scale` is `[E * 2N, K / 32]` e8m0 (the K/32 axis padded to 8
  with 127) in `shuffle_scale_a16w4`'s layout. `w2` is `[E, K, N / 2]`, preshuffled as
  `shuffle_weight_a16w4(w2, 16, gate_up=False)`, and `w2_scale` its e8m0 scales in the same layout.
- Routes are sorted as aiter's `moe_sorting` writes them, in blocks of `block_m` rows: `sorted_token_ids[r] =
  slot << 24 | token` for the rows of each local expert in token order, each expert's rows padded to whole blocks
  with `topk << 24 | M`; `sorted_expert_ids[b]` is block `b`'s expert (-1 past the used ones); `num_valid_ids =
  [rows in used blocks, M]` (int32). `sorted_weights[r]` is the route's weight (zero on padding).
- `out` is bf16 `[M, K]`, every token's row written whole: zero where a token has no route on this rank.
- The other launch arguments are production's choice at the shape: the evaluator calls the entry point exactly as it
  calls the starting code and never passes a launch override, so how the kernel picks its launch is the candidate's
  choice.
- Error bound per element: `|out - ref| <= t (|ref| + S)`, `ref` the fp32 result on the exact codes and scales, `S`
  the element's error scale (the RMS sizes of its gate and up dot products carried through SiLU's slopes to the down
  GEMM's terms), `t = 1e-1` (`task.json`). No other constant.
- GPU work must be FlyDSL kernels; allocation and fills are allowed, compute through torch, HIP, Triton or CK
  kernels is not.
