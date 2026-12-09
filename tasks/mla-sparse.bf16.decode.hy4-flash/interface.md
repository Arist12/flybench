Sparse (DSA top-k or sliding-window) MLA decode, bf16 query over a bf16 latent cache, per-head attention sink, bf16
output, for MI355X (gfx950).

`mla_sparse_bf16_decode(output, q, kv, indices, softmax_scale, sink, stream=None)`
(`kernels/attention/mla_sparse_bf16_decode.py`) writes `output`:

- `q`: `[M, H, 576]` bf16, contiguous (512 latent dims, then 64 rope dims). H is the heads a rank holds: 4 in the
  DSA layers, 8 in the sliding-window layers.
- `kv`: `[S, 576]` bf16 (`[S, 1, 576]` and `[S, 1, 1, 576]` views accepted), contiguous rows. A key is the row; its
  value is the row's first 512 dims. S is the context length / backing pool.
- `indices`: `[M, K]` int32, row t's cache rows, valid entries first, then -1. K is 2,048 for the DSA layers and
  512 (the window) for the SWA layers.
- `sink`: `[H]` f32, a per-head virtual key: `exp(sink[h])` joins the softmax denominator with value 0.
- `output`: `[M, H, 512]` bf16, `softmax([scale * q[t, h] . k_i, sink[h]])[:K] @ k_i[:, :512]` over row t's valid
  indices. The bench passes `softmax_scale = 0.0625` (256 ** -0.5), as vLLM does.
- Nothing in the call may read a device value on the host (it is replayed in a HIP graph); allocation is allowed, GPU
  work must be FlyDSL kernels.
- Timed shapes: two call sites x the three decode token counts (6, 12, 24) x the AgentX corpus p50/p90 context
  lengths (2,944 / 4,864, the AgentX p50/p90 under the recipe's 8,192-token cap).
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 2e-2` (bf16-KV attention/MLA, GPU
  MODE mla-decode; the value is `task.json`'s tolerance).
