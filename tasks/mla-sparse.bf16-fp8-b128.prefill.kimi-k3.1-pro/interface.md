Sparse (DSA top-k) MLA prefill, bf16 query over an fp8_ds_mla latent cache, bf16 output, for MI355X (gfx950).

`mla_sparse_b128_prefill(output, q, kv, indices, softmax_scale, stream=None)`
(`kernels/attention/mla_sparse_b128_prefill.py`; the kernel in `mla_sparse_b128_prefill_gfx950.py`) writes `output`:

- `q`: `[M, H, 576]` bf16, contiguous: the chunk's M rows (consecutive positions of one request), 512 latent dims
  then 64 rope dims; H is 12 (Kimi-K3.1-Pro's 96 heads over TP8).
- `kv`: `[S, 656]` uint8 fp8_ds_mla records (`[S, 1, 656]`, `[S, 1, 1, 656]` and fp8 views accepted): 512 e4m3
  latent values | 4 fp32 power-of-two scales, one per 128 latent dims | 64 bf16 rope values; a key is latent x scale
  then rope, its value the scaled latent. S is the deployment's pool; records no index names may hold anything.
- `indices`: `[M, 2048]` int32, valid entries first, then -1. A row at position p lists every earlier position (and
  itself) while p < 2048, else the 2,048 its indexer picked; neighbouring rows share most of their picks.
- `output`: `[M, H, 512]` bf16, `softmax(scale * q[t, h] . k_i) . v_i` over row t's valid indices.
- The bench passes `softmax_scale = 1/sqrt(192)`. GPU work must be FlyDSL kernels; allocation is allowed. Calls run
  eagerly after a 512 MiB cache flush.
- Timed shapes: SGLang chunks (up to 16,384 rows; its HIP kernel up to 4,096, Triton above) and vLLM prefill rows
  (up to 16,384), incremental turns on a cached ~107K-token prefix and long-prompt chunks. The bar per shape is
  production's kernel (`C` 1: SGLang HIP `sparse_mla_prefill_gfx950`; 2: SGLang Triton `triton_sparse_mla_fwd`; 3:
  vLLM's FlyDSL kernel, this task's starting source, at FlyDSL 0.4.0) or, where faster, this task's starting kernel.
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 1e-1` (fp8/fp4-KV attention/MLA, GPU MODE mixed-mla; the value is `task.json`'s tolerance).
