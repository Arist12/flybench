The gated delta rule (Gated DeltaNet linear attention) step of a decode or speculative-verify batch, bf16 operands,
state in a slot pool, on MI355X (gfx950), in FlyDSL: aiter's FlyDSL GDN kernels under `kernels/aiter/`
(`linear_attention_kernels.py` over `kernels/gdr_decode.py`).

Per call: N sequences of T tokens. `qkv` `[N T, 2 HK 128 + HV 128]` bf16 (q | k | v per token; q, k, v are passed as
strided views `[N, T, H, 128]`), `a`, `b` `[N T, HV]` bf16, `A_log` `[HV]` f32, `dt_bias` `[HV]` bf16, and the pool
`[slots, HV, 128 (V), 128 (K)]` of the state dtype (bf16, or f32 for dtype `bf16-f32state`), K contiguous. HV = G HK;
value head h uses k head h // G.

Per sequence, from its starting state S, for t = 0..T-1, per value head:
`g = -exp(A_log) softplus(a + dt_bias)` (softplus(x) = x above 20), `beta = sigmoid(b)`, q and k l2-normalized
(`x / sqrt(sum x^2 + 1e-6)`), q times 128^-1/2; `S <- exp(g) S`, `S <- S + beta (v - S k) k^T`, `o_t = S q` (bf16).
The state stays f32 inside the call and is rounded where stored.

Entry `E` (production's contract; the adapter in `task.py` calls the aiter entry named):
- 1, plain decode (T 1), `flydsl_gdr_decode(q, k, v, a, b, dt_bias, A_log, idx, pool, out, True, False)`: start from
  `pool[idx[n]]`, write the final state back there.
- 2, SGLang target verify, `flydsl_gdr_mtp_sglang(..., pool, out, idx, intermediate_states_buffer=snap,
  intermediate_state_indices=pos, disable_state_update=True, use_qk_l2norm=True)`: start from `pool[idx[n]]`, leave
  the pool unchanged, write the state after token t to `snap[pos[n], t]` (`snap` `[N, T, HV, 128, 128]`).
- 3, vLLM spec decode, `flydsl_gdr_mtp(..., pool, out, idx, acc, use_qk_l2norm=True)`: `idx` `[N, T]`; start from
  `pool[idx[n, acc[n] - 1]]`, write the state after token t to `pool[idx[n, t]]`.

Live slots are distinct and never 0; other slots must keep their bytes. Outputs checked whole: `out` `[N, T, HV, 128]`
bf16, the pool after the call, and `snap` (`E` 2). Bound per element against the fp32 reference:
`|out - ref| <= atol + rtol |ref|` with atol = rtol = 1e-2 (`task.json` tolerance, the family value; D11).

Timed region: the one call, captured in a HIP graph and replayed once after a 768 MiB read flush (D6; decode, reads
the state pool). GPU work must be FlyDSL kernels; allocation is allowed, compute through torch, HIP, Triton or CK is
not. The bar runs the same call on the same inputs.
