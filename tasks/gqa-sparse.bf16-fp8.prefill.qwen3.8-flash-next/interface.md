Sparse GQA prefill (Qwen sparse attention, QSA) over a token-granular fp8 (e4m3, unit-scale) K/V pool, bf16 q and output, for MI355X (gfx950), written in FlyDSL inside aiter.

The entry is the decode task's: every prefill row attends its own selection, so the decode contract holds as
it is (aiter's FlyDSL QSA prefill runs on gfx942 only).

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
- Calls run eagerly after a 768 MiB read flush. Allocation is allowed; GPU work must be FlyDSL kernels; a host read
  of device data inside the call is allowed but counts in its time.
- Timed shapes are the InferenceX Qwen3.8 HiCache points' prefill chunks (16,384 tokens, fresh and after AgentX-
  length prefixes, several short prompts, and a partial chunk).
- Deployments: InferenceX `qwen3.8next-fp8-mi355x-sglang-agentic-mtp` (`C` 3, image 08e2fbd5) and
  `qwen3.8next-fp4-mi355x-sglang-agentic-mtp` (`C` 6, image fc800d43) at their HiCache points (Qwen3.8-Flash-Next,
  TP1, 24 query heads): the only served QSA fp8-KV deployments. Contexts: InferenceX's AgentX corpus prompt
  lengths, capped at 262,144 tokens.
- The bar per shape is production's kernel (SGLang's Triton prefill, `C` 3 at 08e2fbd5 and `C` 6 at fc800d43: a
  fresh prompt's own bf16 K/V, else the fp8 pool packed to bf16 and `_sparse_gqa_chunk_prefill`) or, where faster,
  the starting kernel.
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 1e-1` (fp8/fp4-KV attention/MLA, GPU MODE mixed-mla; the value is `task.json`'s tolerance).
