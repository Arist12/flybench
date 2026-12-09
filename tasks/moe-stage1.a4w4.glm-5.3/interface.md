# moe-stage1.a4w4.glm-5.3

**Model and deployment.** GLM-5.3 MXFP4 TP4 EP4 (SGLang, InferenceX AgentX). The kernel is called at every MoE
layer's stage 1: 65 local experts of 257, top 9, K 6144, N 2048, ep 4; the scored shapes are M 24, 72 and 120
(decode), at each of production's three epilogue dtypes (fp4-sorted / fp4 / bf16). Production's launch table row
(6144, 2048, 65, 9, 4) is the bar side where it is faster than this task's starting code (D4).

---

MXFP4 MoE stage 1 (gate + up GEMM with SiLU, Kimi's SiTUv2 or MiniMax's SwiGLU-OAI) with MX fp4 tokens (a4w4) for
MI355X (gfx950), written in FlyDSL inside aiter.

`kernels.aiter.moe_kernels.flydsl_moe_stage1(a, w1, sorted_token_ids, sorted_expert_ids, num_valid_ids, out,
topk, *, tile_m, tile_n, tile_k, a_dtype="fp4", b_dtype="fp4", out_dtype="bf16", act, swiglu_limit=None,
[situ_beta=4.0, situ_linear_beta=25.0,] w1_scale, a1_scale, gate_mode="separated", use_async_copy, k_batch=1, k_wave,
waves_per_eu, b_nt, xcd_swizzle, v2_output_layout)` writes `out` and returns it, or with an MX epilogue `(out,
out_scale)`.

- `a` is `[M, K / 2]` bytes of MX fp4 (e2m1, two codes a byte, low nibble first), token-major. `a1_scale` holds its
  e8m0 scales (one per 32 values along K, value `2^(e - 127)`), one row per sorted route row, in the routed-row tile
  layout: the scale of sorted row `r` and group `c` is byte `(r // 32 * C) * 32 + (c // 8) * 256 + (c % 4) * 64 +
  (r % 16) * 4 + (c % 8) // 4 * 2 + (r % 32) // 16` of the buffer, `C` = K / 32 rounded up to 8, rows rounded up to
  32 (aiter's `mx_scale_shuffle_idx`, as `fused_dynamic_mxfp4_quant_moe_sort` writes it); row `r` carries the scales
  of the token it routes.
- `w1` is `[E, 2N, K / 2]` bytes of MX fp4: rows `0..N-1` of an expert are its gate projection, rows `N..2N-1` its
  up projection (`gate_mode="separated"`), preshuffled as aiter's `shuffle_weight(w1, (16, 16))` (`[E, 2N/16, 16,
  K/64, 2, 16]` permuted to `[E, 2N/16, K/64, 2, 16, 16]`), the layout SGLang's Quark MoE loader gives it on gfx950.
  `w1_scale` is `[E * 2N, K / 32]` e8m0 in the same routed-row tile layout (aiter's `e8m0_shuffle`: rows padded to 256
  and columns to 8 with 127).
- Routes come sorted as aiter's `moe_sorting` writes them, in blocks of `tile_m` rows: `sorted_token_ids[r] =
  slot << 24 | token` for the rows of each local expert in token order, each expert's rows padded to whole blocks with
  `topk << 24 | M`; `sorted_expert_ids[b]` is block `b`'s local expert (-1 past the used blocks); `num_valid_ids =
  [rows in used blocks, M]` (int32). The buffers are sized for the whole model's expert count. The block size
  `tile_m` fixes this layout. The other launch arguments are production's choice at the shape: the evaluator calls
  the entry point exactly as it calls the starting code, with the same arguments, and never passes a launch override,
  so how the kernel picks its launch is the candidate's choice. `use_async_copy` is production's `True`.
- `out[t, s, :] = act(g, u)` for every route `(t, s)` this rank runs, where `[g | u] = dequant(a[t]) @
  dequant(W1[e])^T`, `e` the route's local expert, accumulated in at least fp32. `act` is `silu(g) * u`
  (`act="silu"`; a shape without `act`, or `act` 1), Kimi's SiTUv2 `4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)`
  (`act="situv2"`, betas 4 and 25; `act` 2) or MiniMax's SwiGLU-OAI `g' sigmoid(1.702 g') (u' + 1)`, `g' = min(g, 7)`,
  `u' = clamp(u, -7, 7)` (`act="swiglu"`, `swiglu_limit=7`; `act` 3). The last expert is the shared expert, which
  every token routes to in its last slot, unless the shape's routing profile is of a model without one (Kimi's
  896 routed experts, top 16) or the shape has `shared` 0: then every slot routes to a routed expert. A shape with
  `expand` > 1 (vLLM's Muse expert-parallel call: each route its own row) routes each row's last slot to a sentinel
  expert no rank owns, which the sorted buffers leave out. `table` names the deployment whose launch table the
  arguments come from. The epilogue is production's at the shape (the shape's `dtype`):
  `bf16` writes bf16 token-major `[M, topk, N]`; `fp4` (`out_dtype="fp4"`) writes MX fp4 codes token-major `[M,
  topk, N / 2]` (two a byte, low nibble first) and returns their e8m0 scales, one per 32 values, by sorted row in
  the routed-row tile layout above (`[rows rounded up to 256, N / 32 rounded up to 8]`, a buffer the entry
  allocates); `fp4-sorted` (`v2_output_layout=True`) writes the codes by sorted row `[rows, N / 2]` instead. The
  oracle decodes codes and scales into values; padding rows are not read.
- On an EP rank (`ep` > 1) only the routes landing on this rank's experts are in the sorted buffers; the rows of the
  other routes are left as they are (production never reads them; the scored output holds NaN there before the call
  and must hold it after).
- Error bound per element: `|out - ref| <= t (|ref| + S) + one output-quantization step`, `ref` the fp32 result on the exact codes and scales, `S` the element's error scale (the RMS sizes of its gate and up products through the activation's slopes), `t = 0.1` (`task.json`); the one-step term is the shape epilogue's own rounding (bf16: 0; MX fp4: the quantizer's code and e8m0 scale of each 32-value group). No other constant.
- GPU work must be FlyDSL kernels; allocation and fills are allowed, compute through torch, HIP, Triton or CK
  kernels is not.
