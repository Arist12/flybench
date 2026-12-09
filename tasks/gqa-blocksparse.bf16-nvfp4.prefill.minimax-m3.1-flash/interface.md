Block-sparse GQA prefill (MiniMax-M3.1-Flash MSA attention), bf16 query over an NVFP4 paged K/V cache, bf16 output, for
MI355X (gfx950).

`compile_sparse_pa_nvfp4_prefill(sm_scale)` (`kernels/aiter/kernels/sparse_pa_nvfp4_entry.py`) returns `launch(out, q,
kv_cache, topk_idx, block_table, row_req_id, row_kv_lens, k_scale, v_scale)`, which runs `sparse_pa_nvfp4_prefill`
(`sparse_pa_nvfp4_prefill.py`, with `sparse_pa_nvfp4_common.py`) and writes `out`:

- `q`: `[M, 16, 128]` bf16, a prefill chunk's rows (16 query heads share the one KV head of a TP4 rank). Row i is
  position `row_kv_lens[i] - 1` of request `row_req_id[i]`; the chunk's own K / V are in the cache already.
- `kv_cache`: `[pages, 18432]` uint8 (vLLM's `[pages, 2, 128, 72]` view), 128 tokens a page, K side then V side, each
  8192 B of e2m1 values + 1024 B of e4m3 scales (one per 16 dims) in aiter's NVFP4 page layout (`sparse_pa_nvfp4_common.py`);
  `k_scale` / `v_scale` `[1]` fp32 global scales. Pages no row lists may hold anything (pool: 131,072 pages).
- `topk_idx`: `[1, M, 16]` int32 logical blocks (block 0 and the row's own block always among them; a row with 16
  blocks or fewer behind it lists them all), any order, -1 = none. `block_table`: `[requests, max_blocks]` int32.
- `out`: `[M, 16, 128]` bf16, `softmax(sm_scale * q . K) . V` over the listed blocks' tokens at positions <= the row's.
- The bench passes `sm_scale = 128 ** -0.5`. No host reads of device values; allocation is allowed; GPU work must be
  FlyDSL kernels.
- Timed shapes: chunks of 256-32,768 rows after 0, 16,384 or about 107,000 cached tokens, as ATOM (`C` 1: this kernel
  at aiter a485545d3 / FlyDSL 0.5.0), vLLM recipes (2: in-tree FlyDSL, fp16), SGLang (3: Gluon `gluon_sparse_prefill`)
  and vLLM InferenceX (4: amd_kernels FlyDSL, fp16) serve them. The bar per shape is production's kernel or, where
  faster, this task's starting kernel.
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 1e-1` (fp8/fp4-KV attention/MLA, GPU MODE mixed-mla; the value is `task.json`'s tolerance).
