Sparse MLA prefill over a bf16 latent cache, for MI355X (gfx950).

`mla_sparse_bf16_prefill(output, q, kv, indptr, indices, sink, softmax_scale, stream=None)`
(`kernels/attention/mla_sparse_bf16_prefill.py`) writes `output`:

- `q`: `[M, H, 576]` bf16, contiguous: the chunk's M rows (consecutive positions of one request), 512 latent dims
  then 64 rope dims; H is 4 on the deployment's 12 DSA layers (32 heads over TP8) and 8 on its 30 sliding-window
  layers (64 heads over TP8).
- `kv`: `[S, 576]` bf16 cache rows (`[S, 1, 576]`, `[S, 1, 1, 576]` views accepted); a key is the 576-dim row, its
  value the first 512 dims. S is the rank's pool; records no index names may hold anything.
- `indptr`, `indices`: `[M + 1]` int32 and a flat int32 list: row t attends `indices[indptr[t] : indptr[t + 1]]`, a
  CSR stream of global slot ids (no -1 sentinels). A row's list is causal and distinct.
- `sink`: `[H]` f32: one virtual key per head with logit `sink[h]` and value 0.
- `output`: `[M, H, 512]` bf16, `softmax([scale q[t,h].k_i] ++ [sink[h]]) . k_i[:512]` over row t's entries.
- The bench passes `softmax_scale = 1/16`. GPU work must be FlyDSL kernels; allocation is allowed. Calls run eagerly
  after a 768 MiB cache flush.
- Timed shapes: the deployment's chunked-prefill size, 8,192 rows, on the DSA configuration (index width 2,048, 4
  heads) and the sliding-window configuration (index width 512, 8 heads), with no cached prefix (the full 8,192-row chunk) and with a 4,864-token
  prefix and a 3,328-row chunk (prefix + chunk at the recipe's 8,192-token cap).
- The bar per shape is production's kernel (vLLM `_forward_mla_aiter` -> aiter 0.1.29.post1 Gluon
  `sparse_mla_fwd`, bf16 cache, sink) or, where faster, this task's starting kernel.
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 2e-2` (bf16-KV attention/MLA, GPU
  MODE mla-decode; the value is `task.json`'s tolerance).
