One DeepSeek-V4.1-Flash TP rank's decode layer as vLLM runs it on MI355X (gfx950): vLLM's in-tree FlyDSL mono
decode layer (`vllm/models/deepseek_v41/amd/mono/`, vLLM 4fab5a07, the build InferenceX's DeepSeek-V4.1-Flash MI355X
vLLM recipes run with `--monokernel` on every decode step of up to 48 rows), in FlyDSL's tree as
`kernels/monokernel/dsv41/` (with the aiter helpers it imports under `kernels/aiter/`).

`DSV41MonoLayer(tp, rank, group, device, experts=, topk=, ug_groups=, swa_width=)` (`runner.py`; the target's layers
384 / 6 / 2 / 128, the DSpark draft's 128 / 3 / 1 / 192), then
`op.forward(w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache, swa_indices, swa_lens,
token_to_req, topk_indices=, comp_cache=, comp_block_table=, outs=, fold=, select=)` makes the layer's two persistent
launches, K1 (`dsv41_mono_k1`) and K2 (`dsv41_mono_k2`), and writes `outs` = (out, residual, post_mix, res_mix,
pre_mix):

- Inputs at the attention seam: `x` `[S, 5120]` bf16, the previous layer's MoE output (reduced); `residual`
  `[S, 4, 5120]` bf16, the four mHC streams; `post_mix` `[S, 4, 1]`, `res_mix` `[S, 4, 4]` and `pre_mix` `[S, 4]` fp32,
  the previous seam's mixes. `fold` False: the residual arrives settled (layers 0, 1 and 14) and `x` is not read.
- The attention: vLLM's KV records (`fp8_ds_mla`: 448 e4m3 dims with a UE8M0 per 64, 64 bf16 RoPE dims, 584 bytes)
  in paged caches `[blocks, block, 584]` bytes (the sliding window's 32-row blocks; a ratio-1 / ratio-2 layer's
  compressed cache of 128 / 64 rows a block, read through `comp_block_table` `[requests, 8192]` int32); `swa_indices`
  `[S, 1, width]` and `swa_lens` `[S]` int32: each row's window slots; `topk_indices` `[S, 512]` int32: each row's
  top-512 compressed rows (-1 past the valid ones; the first `min((pos + 1) // ratio, 512)` are read); `positions`
  and `slot_mapping` `[S]` int64: each row's position and the slot K1 writes its KV record at.
- Outputs: `out` `[S, 5120]` bf16 (the MoE output, summed over the TP ranks), `residual` `[S, 4, 5120]` bf16 (after
  the FFN seam), and that seam's `post_mix`, `res_mix`, `pre_mix`. An index source (`select` given: vLLM's indexer
  runs between the launches; here its top-512 is an input and `select` does nothing) also hands out K1's normed input
  (`op.normed`, `[S, 5120]` bf16) and qr (`op.qr`, `[S, 1280]` bf16), which the bench reads as outputs.
- Weights in vLLM's loaded layout (`AttnWeights`, `MonoLayerWeights`): MXFP8 e4m3 with 32 x 32 E8M0 blocks for the
  attention and the shared expert, the routed experts' MXFP4 in aiter's (16, 16) shuffle with their E8M0 in
  aiter's `shuffle_scale` order (gate and up interleaved a 16-row tile; a rank's intermediate past its real width
  zero), the bf16 router and its fp32 correction bias.
- The other TP ranks: the bench runs one rank (`rank` drawn per input set) and plays the others' halves of the two
  in-kernel all-reduces. Before each call it writes each other rank's attention partial (the bf16 wo_b output it
  would push) and MoE partial into this rank's peer buffer, with K2's tag `2 e + 2` for the launch pair's epoch `e`,
  as their pushes would land: the buffer holds two parity halves (`e & 1`) of `layer.peer_half_bytes(tp)` bytes, each
  the ATTN region then the FFN region (`ffn_offset`), each `[source rank][token][2560]` pairs of 8 bytes (a word of two
  bf16, the tag). This rank's own pushes go to every rank's buffer: its own (uncached, as aiter's `UncachedIpcHeap`
  allocates it) and stand-ins for the others'; the first other rank's stand-in is the call's `pushes` output (device
  memory the bench allocates, not uncached as production's peer buffers are), whose one tagged slot (this rank's
  attention and MoE partials, every pair carrying the call's one tag) is checked like the other outputs; the other
  stand-ins are uncached. The bench sets `op.peer` (`local`, `addresses`), `op.rank`, `op.normed`, `op.qr` and the epoch
  word `op.epoch[0]` (a fill, from a count of the calls) before each call. A patch must keep this protocol and these
  attributes, the TP2 / TP4 / TP8 shards, the FFN launch, the DSpark draft's runner and the gfx942 path working:
  multi-GPU runs check them with vLLM's numerics test (`tests/models/test_dsv41_mono_numerics.py`) on two to eight
  GPUs.
- Error bound: every element of each output within `t` x a per-output share (`task.py` `T_OUT`, `T_PUSH`) x the RMS
  of its reference row (a token's values of that output), against an fp64 reference at the vLLM path's rounding
  points (`task.py`; `t` in `task.json`; production's kernels reach at most 38% of it in the release run). Inputs
  plant each row's routing far from a tie: a timed shape's rows take the experts of the served verify step its
  `routing` names (DeepSeek-V4.1-Flash's profiles fitted to vLLM's captures, `served-routing.json`), other shapes'
  rows uniformly drawn experts.
- GPU work must be FlyDSL kernels; allocation is allowed.
