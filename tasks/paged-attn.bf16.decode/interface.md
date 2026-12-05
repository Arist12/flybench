Paged-attention decode over a token-granular (page size 1) ragged cache, bf16 query, cache and output, for MI355X
(gfx950).

`pa_decode_ragged(output, query, key_cache, value_cache, kv_indptr, kv_indices, softmax_scale=None, stream=None, *,
num_partitions=None, pmax=None, psum=None, pout=None)` (`kernels/attention/pa_decode_ragged.py`) writes `output`:

- `query`: `[B * Q, H, D]` bf16, Q query rows per sequence, a sequence's rows adjacent; `output`: the same shape and
  dtype. D (the value head size too) is 128 or 256; H is a multiple of the KV heads G.
- `key_cache`, `value_cache`: `[slots, G, D]` bf16, contiguous, one row per token slot (SGLang's `[slots, 1, G, D]`
  view of the same memory is accepted). `kv_indptr`: `[B + 1]` int32; sequence b's keys are the slots
  `kv_indices[kv_indptr[b] : kv_indptr[b + 1]]` (int32), in token order, anywhere in the pool. Slots no sequence
  lists hold arbitrary values that must not affect the result.
- Per sequence of n = `kv_indptr[b + 1] - kv_indptr[b]` keys, query row i (0..Q-1) and head h attending KV head
  `h // (H / G)`: `output = softmax(q k^T D^-1/2 over keys 0 .. n - Q + i) V`.
- Timed shapes are production's decode, one query row a sequence (Q = 1); Q of 2-4 appear in correctness shapes
  only. Their contexts are the p10 / p50 / p90 of GLM-5.3's served prompts (29,800 / 106,960 / 206,600 tokens),
  borrowed: Qwen3.8-2.4T-A95B has no capture; a varied batch (`V` 2) draws each request's context from that
  distribution, the longest at `N`.
- A launch holds the CUDA-graph batch: the requests in flight (shape key `M`), then `P` padded sequences of Q keys
  each, all at the pool's padding slot 0, as SGLang pads a decode step up to its graph batch. Their outputs are
  checked like the others'.
- The bench passes `softmax_scale = D^-1/2` and leaves `num_partitions`, `pmax`, `psum` and `pout` unset: the
  split count and the partition buffers are the entry's own choice. Nothing in the call may read a device value on
  the host (production replays it in a CUDA graph). The bar is production's HIP `paged_attention_ragged` with
  SGLang's bucketed `max_num_partitions` (16, 128 or 1024 by the batch's longest sequence) or, where it is faster,
  this task's starting kernel at its own split count.
- Error bound per element: `t (|ref| + rms / 2)`, `rms` the RMS of the V cache of the element's KV head, `t` in
  `task.json` (production's kernels reach at most 37% of it in the release run).
- GPU work must be FlyDSL kernels; allocation is allowed.
