Causal GQA prefill (extend) of a bf16 query over an fp8 e4m3 paged KV cache, bf16 out, for MI355X (gfx950).

`gqa_bf16_fp8_prefill(out, q, k_cache, v_cache, cu_seqlens_q, seq_lens, block_table, max_seqlen_q, window=0,
softmax_scale=0.125)` (`kernels/attention/gqa_bf16_fp8_prefill.py`) writes `out`:

- `q`: `[T, H, 64]` bf16, contiguous, the step's new tokens, a request's tokens adjacent; `max_seqlen_q` (host int)
  the most new tokens of any request. `H = 8 G`: query head `h` reads KV head `h // 8`.
- `k_cache`, `v_cache`: `[pages, page, G, 64]` fp8 e4m3fn, contiguous, unit scales; `page` 16, 32, 64 or 128.
- `cu_seqlens_q`: `[B + 1]` int32 token offsets. `seq_lens`: `[B]` int64, keys of each request, its new tokens
  included (they are its last positions). `block_table`: `[B, max_pages]` int32; position `j` of request `b` is row
  `j % page` of page `block_table[b, j // page]`; entries a request never reaches name page 0 (finite values).
- `window` is `W`, the keys a token sees: 0 (full) lets the token at position `p` see keys `0 .. p`; `W > 0` keys
  `p - W + 1 .. p` (Muse's sliding layers: 2047).
- `out = softmax(softmax_scale * q k^T) V` per (token, head) over the visible keys: `[T, H, 64]` bf16.
- Shape keys: `R` requests, `N` new tokens a request, `O` cached tokens before them, `V` 2 when prefixes vary,
  `G` KV heads, `B` page code (page = 8 * 2^B: 1 is 16, 4 is 128), `W` window keys (0 / absent: full).
- Timed shapes are production's extend steps: InferenceX's below 256 tokens (TP8: H 16, G 2, page 16; TP4: H 32,
  G 4, page 128) and the cookbook's at any size (TP4, page 16), prefixes derived from GLM-5.3's request lengths.
- The bar is production's per-layer call (aiter's Triton unified_attention with a bf16 query) or, where faster,
  this task's starting code.
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 1e-1` (fp8/fp4-KV attention/MLA, GPU MODE mixed-mla; the value is `task.json`'s tolerance).
- GPU work must be FlyDSL kernels; allocation is allowed.
