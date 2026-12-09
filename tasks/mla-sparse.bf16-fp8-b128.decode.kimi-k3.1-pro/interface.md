Sparse (DSA top-k) MLA decode, bf16 query over an fp8_ds_mla latent cache, bf16 output (and the row LSE where
production merges ranks), for MI355X (gfx950).

`mla_sparse_b128_decode(output, q, kv, indices, softmax_scale, lse=None, stream=None)`
(`kernels/attention/mla_sparse_b128_decode.py`; the kernel in `mla_sparse_b128_decode_gfx950.py`) writes `output`:

- `q`: `[M, H, 576]` bf16, contiguous (512 latent dims, then 64 rope dims). H is 12 (Kimi-K3.1-Pro's 96 heads over
  TP8) or 96 (one rank of vLLM's decode context parallelism, which holds every head and 1/8 of the keys).
- `kv`: `[S, 656]` uint8 fp8_ds_mla records (`[S, 1, 656]`, `[S, 1, 1, 656]` and fp8 views accepted): 512 e4m3
  latent values | 4 fp32 power-of-two scales, one per 128 latent dims | 64 bf16 rope values. A key is latent x scale
  then rope; its value is the scaled latent. S is the deployment's whole pool (1.6 M records for SGLang TP8, 57 M,
  37 GB, for a vLLM DCP rank); records no index names may hold anything (record 0 holds zeros).
- `indices`: `[M, 2048]` int32: row t's records, valid entries first, then -1. A whole-context rank lists the 2,048
  its indexer picked; a DCP rank lists only the ones it owns (about 256).
- `output`: `[M, H, 512]` bf16, `softmax(scale * q[t, h] . k_i) . v_i` over row t's valid indices i; `lse`, when
  given: `[M, H]` f32, the natural-log log-sum-exp of the scaled logits (only DCP shapes pass it).
- The bench passes `softmax_scale = 1/sqrt(192)`. Nothing in the call may read a device value on the host (it is
  replayed in a HIP graph); allocation is allowed, GPU work must be FlyDSL kernels.
- Timed shapes: SGLang's verify steps (6 rows a request, 1-4 requests) and vLLM DCP's (5 rows a request, 1-8
  requests). The bar per shape is production's kernel (`C` 1: SGLang's Triton `triton_sparse_mla_fwd`; 2: aiter's
  Gluon `sparse_mla_fwd` with `return_lse`) or, where faster, this task's starting kernel. Production's CSR lists
  (vLLM) are built outside the timed call.
- Error bound: every output element within `atol + rtol |ref|` at `atol = rtol = 1e-1` (fp8/fp4-KV attention/MLA, GPU MODE mixed-mla; the value is `task.json`'s tolerance).
