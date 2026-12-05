The fp8 MoE layer with 32x32-block weight scales for MI355X (gfx950), written in FlyDSL: bf16 tokens in, bf16 out,
stage 1 (gate + up with SiLU) and stage 2 (down projection with the routed weights) over sorted routes, as vLLM serves
an fp8 checkpoint whose 128x128 blocks its TP shard splits (Qwen3.8-Flash-Next FP8 at TP4: scales refined to 32x32
blocks, weights row-major, vLLM's Triton fused_moe).

`kernels.moe.moe_2stage_a16wmix.fp8_b32.compile_moe_fp8_b32(*, model_dim, inter_dim, experts, topk, block_m)` returns
`launch(out, x, w1, w1_scale, w2, w2_scale, sorted_token_ids, sorted_weights, sorted_expert_ids, num_valid_ids, tokens,
stream=None)`, which overwrites `out`.

- `x` is `[tokens, model_dim]` bf16. `out` is `[tokens, model_dim]` bf16: every row is written, zero where no route
  of this rank lands on the token.
- `w1` is `[experts, 2 * inter_dim, model_dim]` fp8 (E4M3, OCP), row-major: rows `0..inter_dim-1` of an expert are its
  gate projection, the rest its up projection; `w2` is `[experts, model_dim, inter_dim]` fp8, row-major. `w1_scale` is
  `[experts, 2 * inter_dim / 32, model_dim / 32]` and `w2_scale` `[experts, model_dim / 32, inter_dim / 32]` f32: one
  scale per 32x32 block, value = scale x code. `inter_dim` is a multiple of 32 (160 for Qwen3.8-Flash-Next's TP4 rank),
  `model_dim` of 512.
- Routes come sorted as aiter's `moe_sorting` writes them, in blocks of `block_m` rows (16 up to 64 tokens, 64 above):
  `sorted_token_ids[r] = slot << 24 | token` for the rows of each local expert in token order, each expert's rows
  padded to whole blocks with `topk << 24 | tokens`; `sorted_weights[r]` the route's weight (0 on padding);
  `sorted_expert_ids[b]` block `b`'s local expert (-1 past the used blocks); `num_valid_ids = [rows in used blocks,
  tokens]` (int32). The buffers are sized for the whole model's expert count.
- `out[t] = sum_s w[t, s] * (silu(g) * u) @ W2[e]^T` with `[g | u] = x[t] @ W1[e]^T` over the routes `(t, s)` this
  rank runs, `e` the route's local expert, the weights dequantized from their codes and block scales. How the tokens,
  the weights and the intermediate are represented inside (production quantizes the tokens and the intermediate to fp8
  per 1x32 group; the starter rounds each dequantized weight and the intermediate to bf16) is the implementation's
  choice, within the error bound.
- With a fused shared expert (the shape's `shared` 1; the default 0 is vLLM's, which runs the shared expert apart) the
  last expert is the shared one, every token routes to it in its last slot with weight 1. On an EP rank (`ep` > 1)
  only the routes landing on this rank's experts are in the sorted buffers.
- Error bound per element: `|out - ref| <= rtol |ref| + atol S + 2^-133`, `ref` the fp64 layer on the exact bf16
  tokens and dequantized experts, `S` the element's error scale (the root sum of squares of its products: stage 1's
  through SiLU's slopes, then over stage 2's routes with their weights), `rtol` and `atol` as `task.json` states
  (production's kernels reach at most 44% of it in the release run).
- GPU work must be FlyDSL kernels; allocation and fills are allowed, compute through torch, HIP, Triton or CK kernels
  is not.
