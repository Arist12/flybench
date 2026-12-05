MXFP4 MoE gate/up GEMM of aiter's MXMOE pipeline (a4w4) for MI355X (gfx950), written in FlyDSL inside aiter, in the
two variants production runs; the shape's `dtype` names the tokens' format and so the variant:

- `dtype` `bf16`, the BM16 inline variant: bf16 tokens quantized to MX fp4 inside the kernel, routes in blocks of 16
  rows, output scales in the native BM16 layout (GLM-5.3 MXFP4 TP8's decode; Kimi's steps up to 64 tokens and at 512);
- `dtype` `fp4`, the fp4-token variant: MX fp4 tokens quantized before the kernel and their scales sorted by route,
  routes in blocks of 64 or 128 rows, output scales in the routed-row tile layout (Kimi's prefill from 2,048 tokens).

`kernels.aiter.mxfp4_gemm1_kernels.flydsl_mxfp4_gemm1(*, a_quant, a_scale_sorted_shuffled, w1_u8, w1_scale_u8,
sorted_expert_ids, cumsum_tensor, m_indices, inter_sorted_quant, inter_sorted_shuffled_scale, hidden_states, n_tokens,
BM, use_nt, inline_quant, prefetch_hidden, NE, D_HIDDEN, D_INTER, topk, BN, BK=256, interleave=False, xcd_swizzle,
native_scale_layout, a_dtype="fp4", out_dtype="fp4", act, situ_beta, situ_linear_beta, swiglu_limit=inf, bias=None,
num_waves=4, k_wave=1)` writes `inter_sorted_quant` and `inter_sorted_shuffled_scale`. The adapter calls it with
`BM=16, inline_quant=True, native_scale_layout=True` for `bf16` tokens and with `BM=64` or `128` (the routing block),
`inline_quant=False, native_scale_layout=False, prefetch_hidden=False` for `fp4` tokens.

Tokens (`M` of them, `K` model dim):

- `bf16`: `hidden_states` is `[M, K]` bf16, token-major. The kernel quantizes it to MX fp4 itself: per 32 values along
  K, the e8m0 scale is the values' largest magnitude (taken on the bf16 bits) times 1/6 in fp32, rounded up to a power
  of two unless its mantissa is exactly 1 (at most 2^127); each value is divided by it and rounded to the nearest e2m1
  code, ties to even. `a_quant` (`[M, K / 2]` bytes) and `a_scale_sorted_shuffled` (empty) are buffers this variant
  never reads.
- `fp4`: `a_quant` is `[M, K / 2]` bytes of MX fp4 codes token-major (two a byte, low nibble first), quantized under
  the same rule; the kernel reads row `m_indices[r]` of it for sorted row `r`. `a_scale_sorted_shuffled` holds the
  tokens' e8m0 scales by sorted row: row `r`'s scale of group `c` (`c < K / 32`) is that row's token's, at byte
  `4 * ((r // 32) * D_A + (c // 8) * 64 + (c % 4) * 16 + r % 16) + 2 * ((c // 4) % 2) + (r % 32) // 16`, `D_A` = 64
  times K / 32 rounded up to 8 then divided by 8 (the routed-row tile layout of `[rows, K / 32]` scales; flat bytes,
  rows rounded up to 32). A padding row's scales are unspecified (the task gives it token 0's) and its output is not
  read; blocks past the used ones hold zeros. `hidden_states` is passed `a_quant` (production's call hands the packed
  tokens there; they are not read as bf16). In production aiter's fused MoE writes both in one HIP kernel before the
  GEMM (`fused_dynamic_mxfp4_quant_moe_sort`, the prequantized path aiter forces for MXMOE blocks other than 16).

Experts and routes:

- `w1_u8` is `[E, 2N, K / 2]` bytes of MX fp4 (e2m1, two codes a byte, low nibble first): rows `0..N-1` of an expert
  are its gate projection, rows `N..2N-1` its up projection, preshuffled as aiter's `shuffle_weight(w1, (16, 16))`
  (`[E, 2N/16, 16, K/64, 2, 16]` permuted to `[E, 2N/16, K/64, 2, 16, 16]`). `w1_scale_u8` is `[E * 2N, K / 32]`
  e8m0 in aiter's `e8m0_shuffle` layout (rows padded to 256 and columns to 8 with 127, 32-row x 8-column tiles).
- Routes come sorted as aiter's `moe_sorting` writes them in blocks of `BM` rows (16 for `bf16` tokens; for `fp4`
  tokens production's tuned row's block, 64 or 128, which the adapter's `launch` names as `block_m`):
  `sorted_token_ids[r] = slot << 24 | token` for the rows of each expert in token order, each expert's rows padded to
  whole blocks with `topk << 24 | M`; `m_indices[r]` is that row's token (`sorted_token_ids & 0xFFFFFF`);
  `sorted_expert_ids[b]` is block `b`'s expert (-1 past the used blocks); `cumsum_tensor = [rows in used blocks, M]`
  (int32). The buffers are sized `M * topk + E * BM - topk` rows rounded up to `BM`. With E odd the last expert is a
  fused shared expert in every token's last slot (Kimi's 896 experts, top 16, are all routed).

Output, for every used sorted row `r` of route `(t, s)`: `out[r, :] = act(g, u)`, `[g | u] = q(x[t]) @
dequant(W1[e])^T` accumulated in at least fp32, `e` the route's expert, `q(x[t])` the token's MX fp4 values (the
kernel's quantization of the bf16 token, or the given codes and scales); `act` is `silu(g) * u` (`act="silu"`) or
Kimi's SiTUv2 `4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)` (`act="situv2"`, betas 4 and 25). The output is MX fp4:
`inter_sorted_quant` `[rows, N / 2]` holds the e2m1 codes by sorted row (two a byte, low nibble first),
`inter_sorted_shuffled_scale` the e8m0 scales, one per 32 values, under the tokens' rule (largest magnitude times 1/6
in fp32, rounded up to a power of two), in the layout aiter's GEMM2 reads behind the variant (`D` = 64 times N / 32
rounded up to 8 then divided by 8):

- `bf16` tokens: the native BM16 layout, read at a 16-row block: row `r`, group `c` at dword `(r // 16) * D + (c // 8)
  * 64 + (c % 4) * 16 + r % 16`, bytes `2 * ((c // 4) % 2)` and the next (each scale written twice; both copies must
  be equal);
- `fp4` tokens: the routed-row tile layout (32-row chunks), as for the tokens' scales: row `r`, group `c` at byte
  `4 * ((r // 32) * D + (c // 8) * 64 + (c % 4) * 16 + r % 16) + 2 * ((c // 4) % 2) + (r % 32) // 16`, each scale
  written once.

The scale buffer is `[R, N / 32]` bytes, `R` covering rows x max(64, N / 16) bytes (and for `bf16` tokens one chunk of
`D` dwords per 16 rows) rounded up to 32 rows, as aiter allocates it. Padding rows are not read.

- `BN` (128 or 256, the N tile over gate and up), `xcd_swizzle`, and `prefetch_hidden` (`bf16` tokens) or `use_nt`
  (`fp4` tokens) are the launch production uses at the shape. The evaluator calls the entry point exactly as it calls
  the starting code, with the same arguments, and never passes a launch override; how the kernel picks its launch is
  the candidate's choice. `BM` is fixed by the variant and the routing block the inputs are sorted in.
- Error bound per element: `|out - ref| <= t (|ref| + 2^-5.3 scale) + 2^-24 RMS(ref) + q (|ref| / 4 + g / 8)`, `ref`
  the fp64 result on the exact quantized tokens and expert codes, `scale` the element's error scale (the RMS sizes
  `sqrt(sum_k (a_k w_k)^2)` of its gate and up dot products carried through the activation's slopes), `g` the
  element's 32-value group's largest `|ref|`, `t` and `q` as `task.json` states per token format (production's
  kernels reach at most 29% of it in the release run).
- GPU work must be FlyDSL kernels; allocation and fills are allowed, compute through torch, HIP, Triton or CK
  kernels is not.
