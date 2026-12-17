The bf16 x MXFP4 MoE layer (a16w4) for MI355X (gfx950), written in FlyDSL: bf16 tokens in, bf16 out, stage 1 (gate +
up with SiLU) and stage 2 (down projection with the routed weights) over sorted routes, as aiter's asm one-stage kernel
runs Qwen3.8-2.4T-A95B's MXFP4 MoE under SGLang at 1-16 tokens (it quantizes the bf16 tokens and the intermediate to
MX fp4 inside the kernel).

`kernels.moe.moe_2stage_a16wmix.a16w4_layer.compile_moe_a16w4(*, model_dim, inter_dim, experts, topk, block_m,
act="silu", swiglu_limit=None, <stage launch keywords>)` returns `launch(out, x, w1, w1_scale, w2, w2_scale,
sorted_token_ids, sorted_weights, sorted_expert_ids, num_valid_ids, tokens, stream=None)`, which overwrites `out`. The
adapter passes `act="swiglu", swiglu_limit=7` for `act` 3 shapes and, for a shape naming a deployment (`table`), that
deployment's tuned launch for the two stages; how the kernel picks its launch is the candidate's choice.

- `x` is `[tokens, model_dim]` bf16. `out` is `[tokens, model_dim]` bf16: every row is written, zero where no route
  of this rank lands on the token.
- A shape with `per_slot` 1 (Muse Spark Open's SGLang MoE) asks for each route's row instead: the adapter passes
  `per_slot=True` and `out` is `[tokens, topk, model_dim]` bf16, `out[t, s] = act(g, u) @ W2[e]^T` unweighted
  (`sorted_weights` not applied), the per-expert norm and weighted sum being another op; rows of routes another rank
  runs (`ep` > 1) are left unwritten (the reference is NaN there and the evaluator fills `out` with NaN first).
- `w1` holds every expert's MX fp4 weight `[2 * inter_dim, model_dim]` (rows `0..inter_dim-1` gate, the rest up), two
  e2m1 codes a byte with value `2i` in the low nibble of byte `i`, `[experts, 2 * inter_dim, model_dim / 2]` bytes
  preshuffled as aiter's `shuffle_weight(w, (16, 16))` (viewed as `[E, rows / 16, 16, cols / 32, 2, 16]` bytes and
  permuted `(0, 1, 3, 4, 2, 5)`); `w2` likewise `[experts, model_dim, inter_dim / 2]` bytes. `w1_scale` and
  `w2_scale` hold one e8m0 byte (`2^(byte - 127)`) per 32 values of a row, `[experts * rows, cols / 32]`, rows padded
  to 256 and columns to 8 (with 127) and tiled as aiter's `e8m0_shuffle` (viewed as `[rows / 32, 2, 16, cols / 8, 2,
  4]` and permuted `(0, 3, 5, 2, 4, 1)`): the layout SGLang's Quark MXFP4 loader gives aiter on gfx950.
- Routes come sorted as aiter's `moe_sorting` writes them, in blocks of `block_m` rows (16 up to 64 tokens, 32 above):
  `sorted_token_ids[r] = slot << 24 | token` for the rows of each local expert in token order, each expert's rows
  padded to whole blocks with `topk << 24 | tokens`; `sorted_weights[r]` the route's weight (0 on padding);
  `sorted_expert_ids[b]` block `b`'s local expert (-1 past the used blocks); `num_valid_ids = [rows in used blocks,
  tokens]` (int32). The buffers are sized for the whole model's expert count.
- `out[t] = sum_s w[t, s] * act(g, u) @ W2[e]^T` with `[g | u] = x[t] @ W1[e]^T` over the routes `(t, s)` this
  rank runs, `e` the route's local expert, the weights dequantized from their codes and scales; `act` is `silu(g) * u`,
  or for `act` 3 (MiniMax-M3.1-Flash) SwiGLU-OAI `g' sigmoid(1.702 g') (u' + 1)`, `g' = min(g, 7)`, `u' = clamp(u, -7,
  7)`. How the tokens and the
  intermediate are represented inside is the implementation's choice, within the error bound.
- With a fused shared expert (the shape's `shared` 1, the default) the last expert is the shared one, every token
  routes to it in its last slot with weight 1. On an EP rank (`ep` > 1) only the routes landing on this rank's experts
  are in the sorted buffers.
- Error bound per element: `|out - ref| <= t (|ref| + S)`, `ref` the fp32 layer on the exact bf16 tokens and dequantized experts, `S` the element's error scale (the root sum of squares of its products through stage 1's SiLU and stage 2's routes with their weights), `t = 5e-2` (`task.json`). No other constant.
- GPU work must be FlyDSL kernels; allocation and fills are allowed, compute through torch, HIP, Triton or CK kernels
  is not.
