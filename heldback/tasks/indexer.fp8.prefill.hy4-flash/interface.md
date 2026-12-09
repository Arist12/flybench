The Hy4-flash compressed indexer's scorer, in prefill: fp8 MQA logits over the pooled index keys, on MI355X (gfx950).

Hy4-flash (tencent/Hy4-flash, vLLM TP8 + DFly 5, the recipe's nightly image `1dd7481d`, `--max-model-len 8192`) runs a
DSA indexer on its 12 sparse-attention layers. `FlashCompressedIndexer` pools every 4 tokens into one index key,
quantizes the pooled keys and the queries to fp8 e4m3fn under a power-of-two (e8m0) scale, folds the query scale and
the `1/sqrt(16*128)` factor into the fp32 head weights, and scores a step's rows against the request's pooled keys
with vLLM's `rocm_fp8_paged_mqa_logits` (block-flat `cache_layout="NORMAL"`, 64-key pages, which on gfx950 takes the
Triton `_fp8_paged_mqa_logits_decode_kernel`). This task is that scorer. The group top-k (511 of the 2048 group
logits) and the 2048-token index expansion are the caller's next stage and not part of the task.

The candidate is aiter's `flydsl_fp8_mqa_logits` (aiter main 7a8a0a37, the release's pin, under `kernels/aiter/`),
whose interface is the task's:

- `q`: `[rows, 16, 128]` fp8 e4m3fn, contiguous: row r's 16 pooled-query heads (the module's `quant_q`, RoPE applied;
  its per-(row, head) scale is folded into `weights`).
- `kv`: `[keys, 128]` fp8 e4m3fn, contiguous: the request's pooled index keys, the matrix production stores in its
  pages.
- `kv_scales`: `[keys]` fp32: one power-of-two scale per key.
- `weights`: `[rows, 16]` fp32: `head_weight_projection * (16**-0.5 * 128**-0.5) * q_scale`, exactly as the module
  folds it.
- `ks`, `ke`: `[rows]` int32: each row's window `[ks[r], ke[r])` of keys (0 and `max(1, position // 4)` here).
- The entry allocates and returns `logits`: `[rows, keys]` fp32, `keys` = 2048 here (the deployment's 8192-token
  maximum context / compress ratio 4): for `j` in the row's window,
  `logits[r, j] = sum_h weights[r, h] * relu((q[r, h] * q_scale[r, h]) . k_j) * k_scale[j]`, accumulated in at least
  fp32; -inf outside the window (`clean_logits=True`). The task reads the logits as the caller does, -inf outside.

Timed shapes (one request, T = 8192 tokens, the call holds the request's last M prefill rows; row i's window is
`[0, max(1, position // 4))`): M = 6, 12, 24 and 8192. All four run eagerly (prefill). Timed region: that one call,
run eagerly after a 768 MiB read flush, for the starter, the candidate and production's kernel alike. GPU work must be
FlyDSL kernels; allocation is allowed.

Production's side stages the engine's block-flat pages from `kv` / `kv_scales` (outside the timed call, as the
module's `write_pool` lays them: a page's 64 x 128 fp8 values, then its 64 fp32 scales, in a
`[pages, 64, 1, 132]` uint8 cache with a per-row page table) and calls vLLM 0.34.1rc1.dev100's own
`rocm_fp8_paged_mqa_logits` from the environment `vllm-1dd7481d-mqa` (the image's
`vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`, byte for byte, with the engine's imports stubbed and the release's
cp312 Triton 3.8.0), with the logits workspace preallocated outside the timed call as vLLM's workspace manager keeps
it.

Error bound per element inside the windows: `|out - ref| <= t * F_r * G_j`, with `F_r = sum_h |weights[r, h]| *
|q[r, h]|` and `G_j = k_scale[j] * |k_j|` (Euclidean norms; Cauchy-Schwarz bounds every head's term), `t` in
`task.json`; -inf outside. The reference is PyTorch in fp32 on the dequantized fp8 operands (D11).
