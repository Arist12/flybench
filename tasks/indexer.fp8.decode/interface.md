The sparse-attention indexer's fp8 MQA logits over the paged index-key cache, in decode, for MI355X (gfx950),
written in FlyDSL inside aiter.

`kernels.aiter.kernels.mqa_logits.fp8_paged_mqa_logits_gfx950.flydsl_fp8_paged_mqa_logits(q_fp8, kv_cache, weights,
out_logits, context_lens, kv_indices, max_model_len, *, Preshuffle=True, KVBlockSize=64, SplitKV=...)` writes the
logits into `out_logits`. The bench calls it as aiter's dispatcher launches a FlyDSL row, on the call SGLang's indexer
makes (one query row per call row), with `SplitKV = max(1, min(W / 64, ceil(CUs x 3 / R)))`:

- `q_fp8`: `[R, 1, 32, 128]` fp8 e4m3fn, contiguous; row r is one query token (32 heads of 128).
- `kv_cache`: `[pool, 64, 1, 132]` uint8, the index-key cache. A page holds 64 keys: first 64 x 128 fp8 bytes,
  16x16-preshuffled (aiter's `shuffle_weight(page, layout=(16, 16))`), then the 64 keys' fp32 scales.
- `weights`: `[R, 32]` fp32 head weights (signed). `context_lens`: `[R]` int32, row r's key count `ctx[r]`.
- `kv_indices`: `[R, W / 64]` int32, row r's page table (the rows of one request share it): key j of row r is slot
  `j % 64` of page `kv_indices[r, j // 64]`. The pages are scattered over the cache.
- `max_model_len` = W, the logits' row width (1048704, or 262272 for GLM-5.3-Flash's k-pool keys); `out_logits` is
  `[R, W]` fp32, allocated by the caller.
- Result, for j < ctx[r]: `out[r, j] = sum_h weights[r, h] * relu(scale_j * (q[r, h] . k_j))`, accumulated in at
  least fp32. The caller reads only `[0, ctx[r])` of a row: the kernel need not write the rest of the row, and must
  not write outside `out_logits`.
- Contexts: R rows in requests of n rows (the last may hold fewer); row j of a request of L tokens and m rows has
  `(L - m + 1 + j) // P` keys (P 4 for the k-pool, else 1), so ctx may be 0, and at most W. R is 1 to 192, n 1 to 8.
  `task.py` says how a shape's token counts are set; a drawn W is rounded up to whole 64-key pages.
- Error bound per element inside the windows: `t F_r G_j`, `F_r = sum_h |weights[r, h]| |q[r, h]|`,
  `G_j = scale_j |k_j|` (Euclidean norms), `t` in `task.json`. Same-seed repeats must each pass.
- Timed region: that one call, captured in a HIP graph and replayed once after a 512 MiB read flush, for the starter,
  the candidate and production's kernel alike (aiter's Gluon `deepgemm_fp8_paged_mqa_logits`, called as SGLang
  calls it), on the same inputs and a caller-allocated `out_logits`. No host read of device tensors inside the call.
- A candidate may change anything below the entry, the launch policy included. GPU work must be FlyDSL kernels;
  allocation is allowed, compute through torch, HIP, Triton or CK is not. aiter's own test:
  `op_tests/test_flydsl_fp8_paged_mqa_logits.py`.
