MXFP4 MoE stage 1 (gate + up GEMM with the gated activation) for MI355X (gfx950), written in FlyDSL inside aiter.

`kernels.aiter.moe_kernels.flydsl_moe_stage1(a, w1, sorted_token_ids, sorted_expert_ids, num_valid_ids, out,
topk, *, tile_m, tile_n, tile_k, a_dtype="fp8", b_dtype="fp4", out_dtype="bf16", act, swiglu_limit, situ_beta,
situ_linear_beta, w1_scale, a1_scale, gate_mode="interleave", use_async_copy=True, k_batch=1, k_wave,
waves_per_eu, b_nt, xcd_swizzle, v2_output_layout)` writes `out` and returns it, or with an MX epilogue `(out,
out_scale)`.

The shape keys are the served dimensions; the kernel runs `N` rounded up to a multiple of 128 and `K` to a
multiple of 512 (`task.py` `dims`), and `dispatch.json` matches the shape keys as served, not the rounded ones.

- `a` is `[M, K]` fp8 e4m3fn (MX fp8 codes), token-major. `a1_scale` holds its e8m0 scales (one per 32 values
  along K, value `2^(e - 127)`), one row per sorted route row, in the routed-row tile layout: the scale of sorted
  row `r` and group `c` is byte `(r // 32 * C) * 32 + (c // 8) * 256 + (c % 4) * 64 + (r % 16) * 4 + (c % 8) // 4 * 2
  + (r % 32) // 16` of the buffer, `C` = K / 32 rounded up to 8, rows rounded up to 32 (aiter's
  `mx_scale_shuffle_idx`, as `mxfp4_moe_sort_fwd` writes it); row `r` carries the scales of the token it routes.
- `w1` is `[E, 2N, K / 2]` bytes of MX fp4 (e2m1, two codes per byte, low nibble first): rows `0..N-1` of an
  expert are its gate projection, rows `N..2N-1` its up projection, preshuffled as aiter's
  `shuffle_weight_a16w4(w1, 16, gate_up=True)` (`[E, 2, N/16, 16, K/128, 4, 16]` permuted to
  `[E, N/16, 2, K/128, 4, 16, 16]`). `w1_scale` is `[E * 2N, K / 32]` e8m0 (the K/32 axis padded to a multiple
  of 8 with 127), shuffled as `shuffle_scale_a16w4(scale, E, gate_up=True)`.
- Routes come sorted as aiter's `moe_sorting` writes them, in blocks of `tile_m` rows: `sorted_token_ids[r] =
  slot << 24 | token` for the rows of each expert in token order, each expert's rows padded to whole blocks with
  `topk << 24 | M`; `sorted_expert_ids[b]` is block `b`'s expert (-1 past the used blocks); `num_valid_ids =
  [rows in used blocks, M]` (int32). The block size `tile_m` fixes this layout. The other launch arguments are
  production's choice at the shape: the evaluator calls the entry point exactly as it calls the starting code, with the
  same arguments, and never passes a launch override, so how the kernel picks its launch is the candidate's choice.
- `out[t, s, :] = act(g, u)` for every token `t` and slot `s`, where `[g | u] = dequant(a[t]) @ dequant(W1[e])^T`,
  `e` the expert of route `(t, s)`, accumulated in at least fp32. The epilogue is production's at the shape (the
  shape's `dtype`): `bf16` writes bf16 token-major `[M, topk, N]`; `fp8` (`out_dtype="fp8"`) writes MX fp8 codes
  (e4m3fn) token-major `[M, topk, N]` and returns their e8m0 scales, one per 32 values, by sorted row in the
  routed-row tile layout above (`[rows rounded up to 256, N / 32 rounded up to 8]`, a buffer the entry allocates);
  `fp8-sorted` (`v2_output_layout=True`) writes the codes by sorted row `[rows, N]` instead. The oracle decodes codes
  and scales into values; padding rows are not read.
  `act = "silu"` with `swiglu_limit = 10` is `silu(min(g, 10)) * clamp(u, -10, 10)` (DeepSeek-V4);
  `act = "situv2"` with betas 4 / 25 is `4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)` (Kimi).
- With E odd the last expert is a shared expert every token routes to in its last slot.
- Error bound per element: `|out - ref| <= t (|ref| + S) + one output-quantization step`, `ref` the fp32 result on the exact codes and scales, `S` the element's error scale (the RMS sizes of its gate and up products through the activation's slopes), `t = 5e-2` (`task.json`); the one-step term is the shape epilogue's own rounding (bf16: 0; MX fp8: the quantizer's code and e8m0 scale of each 32-value group). No other constant.
- GPU work must be FlyDSL kernels; allocation and fills are allowed, compute through torch, HIP, Triton or CK
  kernels is not.

Input-contract slices (RULES 1.2), by the shape's `dtype`; a claim can name one as a predicate, e.g. `{"dtype": {"in": ["fp8-sorted"]}}`:
- bf16-in (`bf16`): bf16 tokens; the kernel quantizes them; held back (RULES 1.3: fewer than 4 deduplicated shapes):
  its served shapes are checked for correctness only, not scored.
- codes-token (`fp8`): quantized codes and scales in, routed rows in token order; held back (RULES 1.3: fewer than 4
  deduplicated shapes): its served shapes are checked for correctness only, not scored.
- codes-sorted (`fp8-sorted`): quantized codes and scales in, routed rows sorted by expert; timed and held out.
