The compressed-indexer logits of Hy4-flash (vLLM TP8 + DFly 5 on MI355X): for every query token, a weighted,
ReLU'd, 16-head dot product against the pooled index keys of its context, read from vLLM's paged fp8 index-key
cache. This is the scorer whose logits the indexer's top-k (511 of 2,048 groups) then reads.

`kernels.aiter.kernels.mqa_logits.fp8_paged_mqa_logits_gfx950.flydsl_fp8_paged_mqa_logits(Q, KV, weights, out,
context_lens, page_table, width, Preshuffle=True, KVBlockSize=64, SplitKV=...)` writes `out`:

- `Q`: `[R, 1, 32, 128]` fp8 e4m3fn, contiguous. Hy4 has 16 query heads; the task layer zero-pads them to the
  kernel's 32 (the zeros contribute nothing), so a candidate may change the padding or the kernel.
- `KV`: `[pages, 64, 1, 132]` uint8, contiguous: each page is 64 keys x (128 fp8 e4m3fn bytes), then the page's 64
  fp32 scales; `Preshuffle=True` means the value region is aiter's 16-key x 32-byte shuffle. Each key's score is
  multiplied by its own scale.
- `weights`: `[R, 32]` fp32, each row's head weights (16 real, 16 zero), already including Hy4's
  `num_heads**-0.5 * head_dim**-0.5` and the query quantization scale.
- `context_lens`: `[R, 1]` int32, each row's visible key count (the engine clamps it to at least 1).
- `page_table`: `[R, width / 64]` int32, each row's logical page -> physical page (entries past the row's pages are 0).
- `width`: 2048 pooled keys (8,192 tokens / compress ratio 4), rounded up to 64-key pages.
- `out`: `[R, width]` fp32, caller-allocated. For `j < visible[r]`,
  `out[r, j] = sum_h weights[r, h] * relu(q[r, h] . k_j)`; positions at and past `visible[r]` are not read by the
  caller (its top-k reads only `[0, visible[r])`), so the kernel need not write them. The check masks them to `-inf`.
- Timed region: one call, captured in a HIP graph and replayed once after a 768 MiB read flush. Input generation,
  the 16->32 head padding and the cache preshuffle happen in `prepare`, outside the timed call. GPU work inside the
  call must be FlyDSL kernels; allocation is allowed.
- Error bound per element inside the visible window: `t F_r G_j`, `F_r = sum_h |weights[r, h]| |q[r, h]|`,
  `G_j = scale_j |k_j|` (Euclidean norms; their product bounds every head's term), `t` in `task.json` (family
  `other`, 1e-2).
- Production is vLLM 0.34.1rc1.dev100+gc2cc003c5's Triton `_fp8_paged_mqa_logits_decode_kernel`, dispatched by
  `FlashCompressedIndexer` through `rocm_fp8_paged_mqa_logits(..., cache_layout="NORMAL")` (the NORMAL 64-key cache
  path bypasses the aiter dispatcher on gfx950). The task layer carries that kernel at the pin; its workspace is the
  task's output buffer.
