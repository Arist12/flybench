The gated delta rule (Gated DeltaNet linear attention) over a prefill chunk, bf16 operands, each sequence's state read
from and written back to a slot pool, on MI355X (gfx950), in FlyDSL: aiter's single-kernel GDN chunked prefill under
`kernels/aiter/` (`gdn_fused_prefill.py` over `kernels/gdr_prefill/gdn_fused_prefill.py`; for an f32 pool, this
benchmark's copy of it with f32 pool loads and stores, `gdn_fused_prefill_f32pool.py`).

Per call: L tokens of B packed sequences (`cu` int32 `[B + 1]`). `qkv` `[L, 2 HK 128 + HV 128]` bf16 (q | k | v per
token; q, k, v are passed as strided views `[1, L, H, 128]`), `g` `[1, L, HV]` f32 (natural-log decay), `beta`
`[1, L, HV]` f32 (post-sigmoid), the pool `[slots, HV, 128 (V), 128 (K)]` bf16 (or f32, shape attribute `F` 2), K
contiguous, `idx` int32 `[B]` each sequence's slot (distinct, never 0). HV = G HK; value head h uses k head h // G.

Per sequence, from the state S in its slot, per token in order, per value head: q and k l2-normalized
(`x / sqrt(sum x^2 + 1e-6)`), q times 128^-1/2; `S <- exp(g) S`, `S <- S + beta (v - S k) k^T`, `o = S q` (bf16).
The sequence's final state is written back to its slot; every other slot keeps its bytes.

The adapter calls `gdn_fused_prefill_fwd(q, k, v, g, beta, ssm_states=pool, cache_indices=idx, cu_seqlens=cu)` (the
f32-pool module for `F` 2), which returns `o` `[1, L, HV, 128]`. Outputs checked whole: `o` and the pool after the
call. Bound per element against the fp32 reference: `|out - ref| <= atol + rtol |ref|` with atol = rtol = 1e-2
(`task.json` tolerance, the family value; D11).

Timed region: the one call, eager, after a 768 MiB read flush (D6; it reads and writes the state pool). GPU work must
be FlyDSL kernels; allocation is allowed, compute through torch, HIP, Triton or CK is not. The bar runs the same call
on the same inputs.
