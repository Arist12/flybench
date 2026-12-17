GLM-5.3-Flash's k-pool top-k: the DSA indexer's per-row selection over pooled index keys, expanded to token ids, for
MI355X (gfx950).

`kpool_topk(out, score, lengths, seq_lens, row_starts=None, kpool=4, topk=2048, stream=None)`
(`kernels/attention/kpool_topk.py`; the tree's FlyDSL top-k under `kernels/aiter/topk` may be changed too):

- `score` `[R, W]` fp32 (row pitch `stride(0)`, unit inner stride): one score per pooled key (4 tokens each). Row r's
  window is columns `row_starts[r] .. row_starts[r] + lengths[r]` (`0 .. lengths[r]` without `row_starts`); columns
  outside every window hold +3e38: a kernel that reads them selects them and fails.
- Input values: one standard-normal draw per row (`task.py`'s `make_inputs`, RULES D11); production feeds this
  kernel the indexer's structured scores (`sum_h w_h relu(q_h . k)`), not standard normal.
- `lengths` `[R]` int32: the row's closed pools (`seq_lens // 4`); `seq_lens` `[R]` int32: its tokens.
- `out` `[R, 2051]` int32, contiguous: per row the token ids `4 g + s` (s = 0..3) of its selected pools g (window
  positions, relative to its start): the 512 best-scoring ones, or every pool while the window holds at most 512;
  then the open pool's tail tokens `4 lengths .. seq_lens - 1` (`seq_lens % 4` of them); -1 in every other slot.
  Any order; ties at the 512th score may go either way.
- Decode calls (`S` 1): verify rows, row_starts absent, W the graph's 262,272-column score buffer. Prefill calls
  (`S` 2): one chunk of R rows at token positions O .. O + R - 1, row_starts 0, W = the chunk's pools.
- Correctness, whole outputs, exact: per row the returned ids are distinct, the tail is complete, every other id
  belongs to a pool whose 4 tokens are all returned, the count is min(lengths, 512) pools, and those pools' scores,
  sorted, equal the window's 512 best exactly. Same-seed repeats may order or break ties differently and must each
  pass.
- Timed region: the one call on scores written just before it (as the indexer's logits kernel writes them), no cache
  flush. GPU work must be FlyDSL kernels; allocation is allowed.
- The bar per shape is production's SGLang JIT HIP `fast_kpool_topk_transform_fused` (image 1438dd8b, sglang
  baa9befa) or, where faster, this task's starting code.
