One GLM-5.3 TP8 or TP4 rank's decode layer as production runs it: sgl-amd-mono's GLM-5.3 layer launch (one persistent
FlyDSL kernel a layer), run at world size 1, for MI355X (gfx950).

The starter is production's own code at sgl-amd-mono main: sgl-amd-mono b444319c's `glm53/gfx950/` (the launch:
`kernel.py`, its layouts `layout.py`, `tiles.py`, `config.py`, weight packing `packing.py`) and the device runtime it
imports (`common/`), in FlyDSL's tree under `kernels/monokernel/kimi_k3_sgl/` (sgl-amd-mono's package root in this
tree; starter patch sgl-amd-mono-glm53-b444319c, on aiter-flydsl-7a8a0a37 for the aiter FlyDSL helpers it imports under
`kernels/aiter/`).
The bench builds and calls it as production's runner does (`sgl_amd_mono/glm53/gfx950/runner.py` `Glm53Runtime`;
`task.py` `_ProductionLaunch`, which `prepare` / `run` use on the tree's modules):

- Build, once per (rows, layer kind, shard): `kernel.build_glm5_monokernel(rows, heads, 1, 2048, launches_per_step=1,
  with_indexer=K == 1, index_max_seq=1048576 if K == 1 else 0, attention_weight="fp8_block128",
  kv_cache_layout="atom", kv_cache_dtype="fp8", inter=inter, output_heads=heads, uv_scale_rows=128,
  index_paged=K == 1, index_block_size=64, index_block_bytes=8448, index_shuffled=K == 1, fp8_shuffled=True,
  stop=True)`, with `layout.layout(...)`'s scratch and symmetric (peer) buffers, uncached (production's
  `common.peer.PeerBuffer` at world size 1; the bench allocates them in its task layer, `task.py` `_PeerBuffer`: the
  worker refuses the code under test ctypes, so the tree's `common/peer.py` is not called);
  `heads` 8 and `inter` 256 for a TP8 rank (shape key `T` 8), 16 and 512 for TP4 (`T` 4).
- Call: `tensor_shim._run_compiled(launch, h, out, positions, positions, slot_mapping, sparse_kv_indptr, kv, kv,
  index_cache (index layer) | topk (shared layer), cos, sin, <the layer's weights in production's layouts>, scratch,
  peer.local, peer.addresses, index_weight_table, epoch, block_tables, requests, topk, 0, 0, block_tables.stride(0),
  stream)`: the bench fills the epoch word with a fresh step count before every call (a fill), as the runner does.

Production's caches, every shape (`C` 1): S / 4 requests of 4 MTP verify rows (S 4: one request, 8: two; S below 4
runs the 4-row launch), each at its own context in 64-token pages: N tokens, a second request N2 where the shape gives
it (two requests at different contexts, as a served step has), N otherwise:

- `h`, `out`: `[S, 6144]` bf16, the layer's input and output rows.
- `kv`: `[slots, 576]` E4M3 without scales, SGLang's MLA cache (the normalized latent, then the RoPE part).
- `index_cache` (index layers): uint8 `[pages, 64, 132]`, SGLang's DSA index cache (a page's 64 keys as E4M3 in
  16-token x 16-byte tiles, Hadamard-rotated after RoPE, then their 64 f32 power-of-two scales). An index layer
  scores every earlier token with its fused indexer (32 heads of 128) and keeps the top 2,048.
- `block_tables` int32 `[requests, 16384]`, each request's pages (scattered over the pool, page 0 unused), both caches
  sharing it; `positions`, `slot_mapping` int64 `[S]`; `sparse_kv_indptr` int32 `[S + 1]` (row s attends
  `min(position + 1, 2048)` keys); `topk` int32 `[S * 2048 + 1]` (shared layers): each row's top-k as pool slots at its
  `sparse_kv_indptr` offset, from an earlier index layer; `cos`, `sin` bf16 RoPE tables.
- The call writes its S new MLA rows (and an index layer its S new index keys and scales) in these formats: the step's
  later layers and steps read them.

The layer (GLM-5.3, the shard's heads and expert intermediate): `x = RMSNorm(h)`; the fp8 (128x128 block scales) MLA
projections `qkv_a`, `q_b`, `uk`, `uv`, `o`; the cache writes; sparse MLA (softmax scale 1/16) over the row's selected
tokens; `a = h + o_proj(...)` rounded to bf16; `x2 = RMSNorm(a)`; router `sigmoid(bf16(x2) W_r^T)`, the 8 experts of
highest score plus correction bias, weights their scores renormalized to 2.5; the shared expert and the 8 routed ones,
each `W_dn(SiLU(gate) * up)` with `[gate; up] = W_ug q8(x2)` (`q8` fp8 per 1x128 block); `out = a + sum`. The reference
(`task.py`) models the kernel's rounding points and accumulates in fp64.

- At world size 1 the launch skips its two tensor-parallel reductions (no peers; production does too), so the timed
  call holds no all-reduce: a patch must keep the TP4 / TP8 multi-GPU path working; multi-GPU runs check it on 4 and
  8 GPUs.
- The baseline at each shape is production's launch itself, sgl-amd-mono e52803f9 on production's FlyDSL 0.4.0
  (`external_sgl_amd_mono_glm53`, environment sgl-amd-mono-e52803f9), on the same inputs; on t8 and t9 it is the
  upstream dispatch instead (sgl-amd-mono main b444319c, which routes those 8-row TP4 steps to the width-8 launch:
  this tree's code at its own launch). The starter is the same launch at sgl-amd-mono main on this tree's FlyDSL
  (same build call, layouts and launch arguments).
- Error bound (`task.py` `check`): every element of `out` within `t` x the RMS of its reference row (`t` in
  `task.json`) and every row's relative L2 error within `REL_L2_CAP` (in `task.py`; production's kernels reach at most
  39% of it in the release run); an off-by-one KV position fails the second.
- GPU work must be FlyDSL kernels; allocation is allowed.

FlyDSL's own GLM-5 MonoKernel (`kernels/monokernel/glm/`, split bf16 caches, shape key `C` 0), the design sgl-amd-mono
forked, stays in the tree; no timed shape runs it.
