Sparse MLA over a sliding window plus top-k compressed keys (DeepSeek-V4.1), bf16 query, 584-byte fp8 records, attention
sink, inverse-rope epilogue, bf16 or MXFP8 output, for MI355X (gfx950).

`mla_sparse_swa(out, q, main_kv, main_indices, extra_kv, extra_indices, sink, softmax_scale, cos_sin, positions,
out_scale=None, stream=None)` (`kernels/attention/mla_sparse_swa.py`):

- `q`: `[N, H, 512]` bf16, contiguous. H is 32 (TP2) or 16 (TP4).
- `main_kv` / `extra_kv`: the window cache and the compressed cache, uint8 `[pages, rows, 584]` views (`stride(0)` = a
  page's bytes, `ceil(rows * 584 / 576) * 576`; rows a power of two: 256 / 256 or 128 for SGLang, 32 / 64 or 128 for
  vLLM). A page holds its `rows` 576-byte data rows (448 e4m3fn NoPE values, then 64 bf16 rope values) and then their
  8-byte trailers (7 E8M0 bytes `b`, one per 64 NoPE dims, value `2^(b - 127)`; a pad byte). Token slot `s` is row
  `s % rows` of page `s // rows`. Records no index names hold arbitrary bytes that must not affect the result.
- `main_indices` `[N, W]`, `extra_indices` `[N, E]` int32: each row's slots (W 128 window tokens, E 512 compressed
  entries), -1 = unused; `extra_kv` and `extra_indices` are None on window-only layers.
- `sink` `[H]` f32: per head one more key with logit `sink[h]` and value 0.
- `cos_sin` `[2^20, 64]` f32 (the 32 rope pairs' cos, then their sin) and `positions` `[N]` int64.
- Key j's value is the key itself (512 dims): `o[t, h] = sum_j p_j k_j`, `p = softmax([scale q[t, h] . k_j]_j ++
  [sink[h]])` over row t's listed keys of both caches. Then the last 64 dims get the inverse GPT-J rotation of pairs
  `(448 + 2i, 449 + 2i)`: `(e, o) -> (e cos_i + o sin_i, o cos_i - e sin_i)` at `positions[t]`.
- `out`: `[N, H, 512]` bf16; or, with `out_scale` (shapes with `F` 2, vLLM's), MXFP8: `out` `[N, H * 512]` fp8 e4m3fn
  and `out_scale` `[N, H * 16]` uint8, one E8M0 exponent per 32 values, the values `code * 2^(b - 127)`.
- The bench passes `softmax_scale = 512 ** -0.5`. Decode calls are replayed in a HIP graph: no host reads of device
  values; allocation is allowed, GPU work must be FlyDSL kernels.
- Shapes: production's steps outside the monokernels (more than 48 rows, mixed batches, draft decode, extend
  chunks), pools scaled to at most 2.5 GB in production's page layout.
- The bar per shape is production's kernel (`C` 1: SGLang `pa_decode_sparse` + `gfx_sparse_split_reduce`; 2: vLLM
  `sparse_mla_fwd`), index pointers and SGLang's interleaved rope table built outside the timed call, or, where
  faster, this task's starting kernel.
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 1e-1` (fp8/fp4-KV attention/MLA, GPU MODE mixed-mla; the value is `task.json`'s tolerance).
