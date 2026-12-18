Block-sparse GQA decode (MiniMax-M3.1-Flash MSA attention), bf16 query over an NVFP4 paged K/V cache, bf16 output, for
MI355X (gfx950).

`compile_sparse_pa_nvfp4_decode(query_len, sm_scale)` (`kernels/aiter/kernels/sparse_pa_nvfp4_entry.py`) returns
`launch(out, q, kv_cache, topk_idx, block_table, seq_lens, k_scale, v_scale)`, which runs `sparse_pa_nvfp4_decode`
(`sparse_pa_nvfp4_decode.py`, with `sparse_pa_nvfp4_common.py` / `_select.py`) and writes `out`:

- `q`: `[M, 16, 128]` bf16 (16 query heads share the one KV head of a TP4 rank). Row i is position
  `seq_lens[r] - R + i % R` of request `r = i // R`, `R = query_len` (8 for DSpark 7 verify, 4 for DSpark 3).
- `kv_cache`: `[pages, 18432]` uint8 (vLLM's `[pages, 2, 128, 72]` view of the same bytes), 128 tokens a page, K side
  then V side, each 8192 B of e2m1 values + 1024 B of e4m3 scales (one per 16 dims) in aiter's NVFP4 page layout (see
  `sparse_pa_nvfp4_common.py`'s docstring); `k_scale` / `v_scale` `[1]` fp32 global scales: K = e2m1 x e4m3 x k_scale. Pages no row lists
  may hold anything; the pool is the rank's (131,072 pages, 2.4 GB).
- `topk_idx`: `[1, M, 16]` int32 logical blocks of the row's request (block 0 and the row's own block always among
  them), any order, -1 = none. `block_table`: `[requests, max_blocks]` int32, logical block -> page.
- `out`: `[M, 16, 128]` bf16, `softmax(sm_scale * q . K) . V` over the listed blocks' tokens at positions <= the row's.
- The bench passes `sm_scale = 128 ** -0.5`. The call is replayed in a HIP graph: no host reads of device values;
  allocation is allowed (the task layer primes a pool of split workspaces in `prepare`, outside capture, and the
  launcher passes each call its own `workspace=`; two launches that overlap on different streams must never share
  one); GPU work must be FlyDSL kernels.
- Timed shapes: ATOM verify (8 rows a request, 8-96 requests), SGLang (8 rows, 8-64 requests), vLLM InferenceX (8
  rows, 4-32 requests). The bar per shape is production's kernel (`C` 1 ATOM: this kernel at aiter a485545d3 / FlyDSL
  0.5.0; 3 SGLang Gluon; 4 amd_kernels FlyDSL) or, where faster, this task's starting kernel. vLLM recipes' decode, which takes
  K / V at e4m3, has its own cell (`gqa-blocksparse.bf16-nvfp4-e4m3.decode`).
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 1e-1` (fp8/fp4-KV attention/MLA, GPU MODE mixed-mla; the value is `task.json`'s tolerance).
