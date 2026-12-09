The QSA indexer's weight-free bf16 MQA logits over the paged compressed-key cache (Qwen sparse attention), in decode (target verify, draft extend and draft decode rows), every row seeing at most 16,384 compressed keys (contexts up to 65,536 tokens),
for MI355X (gfx950), written in FlyDSL inside aiter.

`kernels.aiter.kernels.mqa_logits.qsa_flydsl_layout.compile_qsa_paged_mqa_logits(compress_ratio, divisor)` returns the
launcher `launch(q, compressed_k_cache, page_table, token_to_request, query_positions, context_lens, logits,
visible_groups, row_starts)` (aiter's `qsa_paged_mqa_logits_flydsl` at ratio 4 and divisor sqrt(128), as aiter's
dispatcher `aiter.ops.qsa.qsa_paged_mqa_logits` calls it), which writes `logits` and `visible_groups`:

- `q`: `[R, 4, 128]` bf16, contiguous: row r's 4 index heads.
- `compressed_k_cache`: `[pool, 16, 1, 128]` bf16: pages of 16 compressed keys (one key per 4 tokens, one page per
  64 tokens), a request's pages in runs of `KB` consecutive pages (vLLM's blocks: 17 for Qwen4's 1,088 tokens, 13
  and 25 for Qwen3.8's 832 and 1,600; SGLang: 1) scattered
  over the pool (vLLM's KV capacity, 166,772 pages, or the Qwen3.8 deployment's 45,769). Keys no row reads are finite and
  must not affect the result.
- `page_table`: `[B, ceil(W / 16)]` int32, request b's pages (compressed key j of request b is slot j % 16 of page
  `page_table[b, j // 16]`); entries past a request's pages are 0. `token_to_request`, `query_positions`: `[R]` int32;
  `context_lens`: `[B]` int32 token counts.
- `logits`: `[R, W]` fp32, caller-allocated. Row r sees `vis[r] = min((pos[r] + 1) // 4, L // 4)` keys; for
  `j < vis[r]`: `logits[r, j] = sum_h relu(q[r, h] . k_j) / sqrt(128)`, accumulated in at least fp32. The caller
  (top-512) reads only `[0, vis[r])`: the rest of the row need not be written, and nothing outside `logits` may be.
- `visible_groups`: `[R]` int32, caller-allocated: `vis` exactly (the boundary aiter's top-k reads; checked).
  `row_starts`: None (the entry may allocate its own).
- Timed region: that one call, captured in a HIP graph and replayed once after a 768 MiB read flush, for the starter, the candidate and production's kernel alike. No host read of
  device tensors inside the call. A candidate may change anything below the entry, the launch policy included. GPU
  work must be FlyDSL kernels; allocation is allowed.
- Timed shapes are production's decode calls: R rows = requests x n (4 for a verify step, 1 for a draft decode
  step) at the deployments' graph sizes, W = 65,536 for SGLang (its graph width at context 262,144) and
  ceil(longest L / 4) for vLLM; contexts up to 65,536 tokens.
- Deployments (`C`): 1 SGLang's Qwen4-35B-A3B cookbook deployment as the published image serves it
  (`lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4`, 13d190d0), with SGLang main 95fd438's dispatch as the production
  alternative where it is faster; 2 vLLM's Qwen4-35B-A3B recipe (`vllm/vllm-openai-rocm:qwen4`, f0b1907a); 3 InferenceX
  `qwen3.8next-fp8-mi355x-sglang-agentic-mtp` (Qwen3.8-Flash-Next, TP1, image 08e2fbd5, 24 query heads); 4 vLLM's
  Qwen3.8-Flash-Next recipe on MI355X, FP8 at TP4 (6 query / 1 KV heads a rank, 832-token blocks) and MXFP4 at TP2
  (12 / 1, 1,600-token blocks), as the Qwen3.8 vLLM TP4 image builds it (vLLM 3d7020db2, image 47f19fe9); 5 the SGLang cookbook's Qwen3.8-Flash-Next on MI355X (TP8: 3 / 1 heads a rank,
  32-token pages, no speculative decoding; image f2e3928c).
- Contexts: Qwen4 shapes borrow GLM-5.3's served context distribution (Qwen4 has no context trace); Qwen3.8 shapes take
  the AgentX corpus prompt lengths, capped at the deployment's 262,144-token context.
- Import stubs: deployment 4's bars run vLLM's `vllm/models/qwen4_exp/amd/ops/qsa.py` (byte-for-byte at 3d7020db2) with
  stubs in place of the engine it imports (the engine's import stubs): empty `vllm` package markers
  and `vllm._custom_ops`; `vllm.platforms.current_platform` (is_rocm, fp8_dtype) and `vllm.platforms.rocm.get_cdna_version`
  with vLLM's bodies (they pick the kernels' tile profiles); `vllm.triton_utils` (HAS_TRITON, triton, tl). No kernel
  code is stubbed.
- The bar per shape is production's scorer for its deployment (`C` 1: SGLang 13d190d0's TileLang decode scorer (queries zero-padded to 8 heads, a per-row page table), or main 95fd438's where faster; 2: vLLM's aiter Triton MFMA scorer (stacked-heads kernel up to 256 rows, row kernel above); 3: SGLang 08e2fbd5's TileLang decode scorer (16 padded heads); 4: vLLM 3d7020db2's Triton `_qsa_mqa_paged_kernel` (`_qsa_mqa_paged_rows_kernel` for a single-row decode of <= 128 rows); 5: the cookbook's TileLang decode scorer over 8-key pages (each task page read as two); staging made outside the timed call) or, where faster, the starting kernel.
- Error bound per element inside the windows: `t F_r G_j`, `F_r = sum_h |q[r, h]| / sqrt(128)`, `G_j = |k_j|`
  (Euclidean norms), `t` in `task.json`; `visible_groups` exact.
