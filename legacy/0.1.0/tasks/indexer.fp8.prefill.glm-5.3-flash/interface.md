The sparse-attention indexer's fp8 MQA logits for MI355X (gfx950), written in FlyDSL inside aiter.

`kernels.aiter.fp8_mqa_logits_kernels.flydsl_fp8_mqa_logits(Q, KV, kv_scales, weights, cu_starts, cu_ends,
clean_logits=True, stream=None, variant=None)` returns the logits; the bench calls it as production does, with the
shape's `clean_logits` (`C` 1: True; `C` 2: False), and keeps the tensor it returns:

- `Q`: `[M, H, D]` fp8 e4m3fn, the M query rows (H heads of D; the served indexers have H = 32, D = 128).
- `KV`: `[N, D]` fp8 e4m3fn, the keys; `kv_scales`: `[N]` fp32, one dequantization scale per key.
- `weights`: `[M, H]` fp32, each row's head weights (signed).
- `cu_starts`, `cu_ends`: `[M]` int32, row i's window `[cu_starts[i], cu_ends[i])` of key indices.
- Returns `logits`, `[M, N]` fp32 (row stride free, the starter pads rows to 256 columns):
  `logits[i, j] = sum_h weights[i, h] * relu(kv_scales[j] * (Q[i, h] . KV[j]))` for j in row i's window, accumulated
  in at least fp32. With `clean_logits=True` every j outside the window is `-inf`; with `clean_logits=False` the
  caller masks those positions itself (SGLang's DSA indexer: its top-k transform reads only the windows), so the
  kernel need not write them and the check reads only the windows.
- Windows as served: each row sees the keys up to its own token. A call may hold the last rows of a prefill step or
  rows from its middle (an engine splits a step's rows over several calls, or over the attention-TP ranks), and
  GLM-5.3-Flash's k-pool scores a row against its context's pooled keys (every 4 tokens one key, the window ending at
  (token + 1) // 4); two sequences may be packed in one call, the second's windows starting past the first's keys.
- Error bound per element inside the windows: `t F_i G_j`, `F_i = sum_h |weights[i, h]| |Q[i, h]|`, `G_j =
  kv_scales[j] |KV[j]|` (Euclidean norms; their product bounds every head's term), `t` in `task.json`
  (production's kernels reach at most 48% of it in the release run). With `clean_logits=True` the `-inf`
  positions must be exactly `-inf`.
- aiter's own test is aiter's `op_tests/test_flydsl_fp8_mqa_logits.py` (against an fp32 reference, relative difference
  below 1e-3, and the -inf mask exact).
- GPU work must be FlyDSL kernels; allocation is allowed, compute through torch, HIP, Triton or CK kernels is not.
