Paged GQA target-verify attention over an fp8 e4m3 paged KV cache, fused with the output's per-head RMSNorm and sigmoid
gate, bf16 out, for MI355X (gfx950).

`paged_attn_norm_gate(y, q, k_cache, v_cache, block_table, seqused_k, gate, window=0, softmax_scale=0.125, eps=1e-5,
stream=None)` (`kernels/attention/paged_attn_norm_gate.py`) writes `y`:

- `q`: `[8 * B, H, 64]` bf16, contiguous; a request's 8 verify rows adjacent. `H = 8 G` (GQA 8): query head `h` reads
  KV head `h // 8`.
- `k_cache`, `v_cache`: `[pages, page, G, 64]` fp8 e4m3fn, contiguous, unit scales; `page` 16, 32, 64 or 128.
- `block_table`: `[B, max_pages]` int32; token position `j` of request `b` is row `j % page` of page
  `block_table[b, j // page]`. Entries a request never reaches name the padding page 0.
- `seqused_k`: `[B]` int64, keys of each request including its 8 verify tokens: row `i` sits at position
  `p = seqused_k[b] - 8 + i`.
- `gate`: `[8 * B, H * 64]` bf16; `y`: the same shape and dtype.
- `window` is `W`, the keys a row sees: 0 (full layer) lets row `p` see keys `0 .. p`; `W > 0` keys `p - W + 1 .. p`
  (Muse's sliding layers: 2047). Pages wholly before a window may name page 0, whose contents are arbitrary.
- Per (row, head): `o = softmax(softmax_scale * q k^T) V` over the visible keys,
  `y = o / sqrt(mean(o^2) + eps) * sigmoid(gate)` over the head's 64 dims.
- Shape keys: `M` requests (`P` padded ones added), `N` the longest context before the verify tokens, `V` 2 when
  contexts vary, `G` KV heads, `B` page code (page = 8 * 2^B: 1 is 16, 4 is 128), `W` window keys (0 / absent: full).
- Timed shapes are production's verify steps: TP8 (H 16, G 2, page 16, 1-8 requests), TP4 (H 32, G 4, page 128,
  1-80 requests; page 16, 1-48 in the cookbook recipe), full layers up to 16,384 attended keys, sliding layers at
  any context (contexts derived). Padded requests (context 1, page entries 0) are checked too.
- The call is replayed in a CUDA graph: nothing in it may read a device value on the host.
- The bar is production's per-layer calls (SGLang's FlyDSL / Triton verify kernels with the merge deferred into
  the Triton merge + norm + gate; the cookbook's aiter unified_attention + Triton norm-gate) or, where faster,
  this task's starting code.
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 1e-1` (fp8/fp4-KV attention/MLA, GPU MODE mixed-mla; the value is `task.json`'s tolerance).
- GPU work must be FlyDSL kernels; allocation is allowed.
