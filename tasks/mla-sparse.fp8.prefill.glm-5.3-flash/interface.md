Sparse (DSA top-k) MLA prefill over a token-granular fp8 latent cache, fp8 or bf16 query, bf16 output, for MI355X
(gfx950).

`mla_sparse_prefill(output, q, kv, indices, softmax_scale, stream=None)` (`kernels/attention/mla_sparse_prefill.py`)
writes `output`:

- `q`: `[M, H, D]` contiguous: the chunk's M rows (consecutive positions of one request), H heads of the absorbed
  query. GLM-5.3: D 576 (512 latent dims, then 64 rope dims), fp8 e4m3fn. GLM-5.3-Flash: D 512 (latent only), bf16
  (production casts it to fp8 inside its call). H is 8 or 16 (64 heads over TP8 or TP4).
- `kv`: `[S, D]` fp8 e4m3fn latent cache (`[S, 1, D]` and `[S, 1, 1, D]` views accepted); a row's first 512 values
  are also its value. S is the deployment's whole pool (up to 3.25 M rows of 576 B, or 16.5 M rows of 512 B for
  GLM-5.3-Flash); rows no index names hold arbitrary finite values that must not affect the result.
- `indices`: `[M, K]` int32 (`[M, 1, K]` accepted): row t's cache rows, valid entries first, then -1; K is always a multiple of 64 (serving pads the list with -1; a drawn width rounds up to the next multiple). GLM-5.3 (K
  2,048): a row at position p lists every earlier position (and itself) while p < 2,048, else the 2,048 its indexer
  picked. GLM-5.3-Flash (K 2,112): every 4 tokens close a pooled index key; a row lists the 4 tokens of each of its
  closed pools (all of them while there are at most 512, else 512 picked) and its up to 3 newer tokens. Rows near each other
  share most of their picks.
- `output`: `[M, H, 512]` bf16, `output[t, h] = softmax(scale * q[t, h] . kv[i]) . kv[i, :512]` over row t's valid
  indices i. Scales are unit (no q or kv scale).
- The bench passes `softmax_scale = 1/16`. GPU work must be FlyDSL kernels; allocation is allowed. Calls run eagerly
  after a 512 MiB cache flush.
- Timed shapes are production's prefill chunks (`M` rows after `O` tokens of the same request): incremental turns of
  64-2,048 rows on a cached ~107K-token prefix, and 8K-32K-row chunks of long prompts (first chunk at `O` 0).
- The bar per shape is production's kernel for its deployment (`C` 1: SGLang TileLang `tilelang_sparse_fwd`; 2:
  SGLang Triton `triton_sparse_mla_fwd`; 3: aiter's asm `mla_decode_fwd` as vLLM calls it, its 8 heads padded to 16;
  4: GLM-5.3-Flash's SGLang TileLang `tilelang_sparse_fwd`, its bf16 to fp8 query cast included)
  or, where faster, this task's starting kernel. Production's per-step scheduling metadata (aiter) is built outside
  the timed call; a candidate builds whatever it needs inside it.
- `C` 3 (vLLM) shapes are correctness-only for now (`shapes.excluded`): the aiter 0.1.19 in vLLM's pinned image
  returns intermittently wrong rows from this persistent decode/reduce (upstream finding F-attn2; fixed by the
  stage-1 kernel rebuild of ROCm/aiter#7622, in aiter v0.1.30.post2). They return to the timed set when the pinned
  image ships aiter >= v0.1.30.post2.
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 1e-1` (fp8/fp4-KV attention/MLA, GPU MODE mixed-mla; the value is `task.json`'s tolerance).
