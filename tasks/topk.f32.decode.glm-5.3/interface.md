The sparse-attention (DSA) indexer's per-row top-k over fp32 logits for decode and verify rows, on MI355X (gfx950),
in FlyDSL: aiter's FlyDSL top-k under `kernels/aiter/` (`topk/`, `kernels/topk/`) and aiter's decode gate
(`kernels/aiter/_deps/ops/topk_decode_gate.py`).

Per call: `logits` `[R, W]` fp32 (row pitch `stride(0)` = W, inner stride 1) and each row's window `[ks[r], ke[r])`
(`ks`, `ke` int32 `[R]`; every window starts at column 0 here). Keep, per row, the positions of its K largest logits
inside the window.

- Output `indices` `[R, K]` int32, contiguous: the selected logits columns, each in `[ks, ke)`, in any order; a row
  whose window holds n < K entries returns those n and -1 in the other K - n slots. Ties at the K-th value may go
  either way. With `V` 2 also `values` `[R, K]` fp32: the logit at each selected column, -inf at each -1.
- Entry `E` 2 (aiter `top_k_per_row_decode`, next_n 1, lengths `ke`): the adapter asks
  `topk_decode_gate.decode_backend_for_shape(logits, ke, R, K, False, values, None)`; a `single` / `adaptive` answer
  that `topk_per_row.is_flydsl_top_k_per_row_decode_supported(...)` accepts runs `_decode_with_backend(logits, 1, ke,
  indices, R, stride0, 1, K, False, values, backend, None, validated=True)`, otherwise
  `flydsl_radix_topk_one_block(logits, None, ke, indices, values, R, stride0, 1, K, False, is_decode=True,
  next_n=1)`. Entry `E` 1 (aiter `top_k_per_row_prefill`, which Kimi-K3.1-Pro's vLLM indexer uses for some verify
  rows): `flydsl_radix_topk_one_block(logits, ks, ke, indices, None, R, stride0, 1, K, False, is_decode=False)`.
  A candidate may change anything below these calls, the gate's bands included.
- Shapes: K 2048 (512 for DeepSeek-V4.1-Flash's k=512 layers); W is the graph's logits buffer width (16384 to
  1048704), which picks the kernel; `B` requests of R / B rows (the draft tokens of one request), live lengths from
  the captured deployments' served contexts (request b's `L - (b L) // (2 B)`, a request's rows one shorter each).
  Drawn shapes clamp `B <= R`, `L <= W`, read `K` as 512 below 1024 else 2048, write `values` only with `E` 2, and
  cap R so a call holds at most 2 GiB of logits (`task.py`).
- Columns outside every window hold +3e38: a kernel that reads them selects them and fails.
- Input values: one standard-normal draw per call (`task.py`'s `make_inputs`, RULES D11); the windows and the
  +3e38 positions are the shape's. Production feeds this kernel the indexer's structured scores
  (`sum_h w_h relu(q_h . k)`), not standard normal.
- Correctness, whole outputs, exact: per row the logits at the returned columns, sorted, equal the window's K largest
  (fp32, no tolerance); columns distinct and in the window; exactly K - min(K, n) slots hold -1; each value equals its
  column's logit. Same-seed repeats may order or break ties differently and must each pass.
- Timed region: the one call above on logits written just before it (as the indexer's logits kernel writes them in
  serving), after a 768 MiB read flush. GPU work must be FlyDSL kernels; allocation is allowed, compute through torch, HIP,
  Triton or CK is not. The bar runs the same call on the same inputs.
