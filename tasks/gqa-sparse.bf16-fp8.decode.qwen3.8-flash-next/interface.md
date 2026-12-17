Sparse GQA decode (Qwen sparse attention, QSA) over a token-granular fp8 (e4m3, unit-scale) K/V pool, bf16 q and output, for MI355X (gfx950), written in FlyDSL inside aiter.

`kernels.aiter.qsa_sparse_decode.compile_qsa_sparse_decode(num_splits)` returns the launcher
`launch(q, k_cache, v_cache, req_to_token, row_req_pool_indices, indices, seq_lens, softmax_scale, out=out)`
(aiter's `flydsl_qsa_sparse_decode` at `num_splits`), which writes `out`. The bench passes `num_splits =
recommended_num_splits(M, G, 2051)` and `softmax_scale = 1/16`; a candidate may ignore both.

- `q`: `[M, H, 256]` bf16, contiguous: M query rows, H query heads over G KV heads (16/2 for Qwen4, 24/2 for
  Qwen3.8 at TP1, 6/1, 12/1 and 3/1 for its TP4, TP2 and TP8 ranks; group 3 to 12).
- `k_cache`, `v_cache`: `[S, G, 256]` float8 e4m3fn (unit scale: the stored codes are the values), one row per token slot; S is the deployment's pool (up to 5.9 M slots
  here). Slots no row names hold arbitrary finite values that must not affect the result.
- `req_to_token`: `[B, Lmax]` int32: request b's position p lives in slot `req_to_token[b, p]` (pages of P slots
  scattered over the pool). `row_req_pool_indices`: `[M]` int32, row r's request.
- `indices`: `[M, 2051]` int32 logical positions of row r's request, aiter's `qsa_expand_block_indices` layout: the
  indexer's top-512 blocks of 4 positions (every whole block while a row sees at most 512), then the open block's
  causal tail, -1 after. `seq_lens`: `[M]` int32; an entry is attended iff `0 <= pos < seq_lens[r]`.
- `out`: `[M, H, 256]` bf16, `out[r, h] = softmax(scale * q[r, h] . K[i]) . V[i]` over row r's attended positions,
  K and V of KV head h // (H / G); the fp8 codes convert to bf16 exactly.
- Timed region: that one call, captured in a HIP graph and replayed once after a 768 MiB read flush. Nothing in the
  call may read a device value on the host. Allocation is allowed; GPU work must be FlyDSL kernels.
- Timed shapes are the InferenceX Qwen3.8 HiCache points' decode steps (`--kv-cache-dtype fp8_e4m3`; fp8 entry
  c24 / c48, graph batch to 48 / 96; fp4 entry c24 / c48 / c80, graph batch to 48 / 128): verify rows M = 4 x
  requests, and draft decode rows.
- Deployments: InferenceX `qwen3.8next-fp8-mi355x-sglang-agentic-mtp` (`C` 3, image 08e2fbd5) and
  `qwen3.8next-fp4-mi355x-sglang-agentic-mtp` (`C` 6, image fc800d43) at their HiCache points (Qwen3.8-Flash-Next,
  TP1, 24 query heads): the only served QSA fp8-KV deployments. Contexts: InferenceX's AgentX corpus prompt
  lengths, capped at 262,144 tokens.
- The bar per shape is production's kernel (`C` 3, the fp8 entry: aiter's FlyDSL decode reading the fp8 pool,
  image 08e2fbd5; `C` 6, the fp4 entry, image fc800d43: SGLang's Triton gather of each row's K/V to bf16, then
  its packed decode `_sparse_gqa_chunk_prefill`) or, where faster, the starting kernel.
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 1e-1` (fp8/fp4-KV attention/MLA, GPU MODE mixed-mla; the value is `task.json`'s tolerance).
