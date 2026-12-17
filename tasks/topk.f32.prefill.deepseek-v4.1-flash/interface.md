The sparse-attention (DSA) indexer's per-row top-k over fp32 logits for prefill (extend) rows, on MI355X (gfx950), in
FlyDSL: aiter's FlyDSL top-k under `kernels/aiter/` (`topk/`, `kernels/topk/`) and aiter's decode gate
(`kernels/aiter/_deps/ops/topk_decode_gate.py`).

Per call: `logits` `[R, W]` fp32 (row pitch `stride(0)` >= W, inner stride 1) and each row's window `[ks[r], ke[r])`
(`ks`, `ke` int32 `[R]`). Keep, per row, the positions of its K largest logits inside the window.

- Output `indices` `[R, K]` int32, contiguous: the selected logits columns, each in `[ks, ke)`, in any order; a row
  whose window holds n < K entries returns those n and -1 in the other K - n slots. Ties at the K-th value may go
  either way.
- Entry `E` 1 (aiter `top_k_per_row_prefill`): the adapter calls `topk_per_row.flydsl_radix_topk_one_block(logits,
  ks, ke, indices, None, R, stride0, 1, K, False, is_decode=False)`. Entry `E` 2 (DeepSeek-V4.1-Flash's vLLM indexer
  hands its prefill rows to aiter `top_k_per_row_decode`, windows from column 0, lengths `ke`): the gate
  `topk_decode_gate.decode_backend_for_shape(logits, ke, R, K, False, None, None)`; a `single` / `adaptive` answer that
  `topk_per_row.is_flydsl_top_k_per_row_decode_supported(...)` accepts runs `_decode_with_backend(...)`, otherwise `flydsl_radix_topk_one_block(logits, None,
  ke, indices, None, R, stride0, 1, K, False, is_decode=True, next_n=1)`. A candidate may change anything below these
  calls.
- Shapes: a prefill chunk's R rows over one sequence of W keys, row i's window causal to its own token (GLM-5.3-Flash's
  k-pool, `P` 4: one key per 4 tokens, window end (token + 1) // 4); K 2048 (512 for DeepSeek-V4.1-Flash). Shapes add two packed sequences (`Q` 2, entry 1
  only), rows from the middle of a step (`T` > R), padded rows (`PAD` 2: pitch W rounded up to 256); they read `K` as
  512 below 1024 else 2048 
- Columns outside every window hold +3e38: a kernel that reads them selects them and fails.
- Input values: one standard-normal draw per call (`task.py`'s `make_inputs`, RULES D11); the windows and the
  +3e38 positions are the shape's. Production feeds this kernel the indexer's structured scores
  (`sum_h w_h relu(q_h . k)`; vLLM's DeepSeek-V4.1 indexer also writes -inf to about 7 of every 8 logits of
  a 128k candidate row), not standard normal.
- Correctness, whole outputs, exact: per row the logits at the returned columns, sorted, equal the window's K largest
  (fp32, no tolerance); columns distinct and in the window; exactly K - min(K, n) slots hold -1.
- Timed region: the one call above on logits written just before it (as the indexer's logits kernel writes them in
  serving), after a 768 MiB read flush. GPU work must be FlyDSL kernels; allocation is allowed, compute through torch, HIP,
  Triton or CK is not. The bar runs the same call on the same inputs.
