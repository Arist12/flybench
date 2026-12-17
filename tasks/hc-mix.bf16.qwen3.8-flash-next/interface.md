The Qwen gated-residual hyper-connections (Qwen3.8-Flash-Next, Qwen4-35B-A3B), bf16, decode, on MI355X
(gfx950), in FlyDSL. The hidden state is four residual streams `[M, K]` (stream s at columns `s HS .. (s+1) HS`,
K = 4 HS; HS 2048 / R 256 for Qwen4, 2560 / 320 for Qwen3.8). Per row, with `w` `[K]` the norm weight:
combine `r2[s] = r[s] + y * 2 sigmoid(inj[s] / 4)`; norm `xn[s] = r2[s] / sqrt(mean(r2[s]^2) + 1e-6) * (1 + w[s])`
(of r2 rounded to bf16); mix `x = mean_s sigmoid(silu(xn W_down^T / 4) W_up^T)[s] * xn[s]`; inject logits
`xn W_inject^T` `[4]`.

This op: `(xn) -> x`, the mix on normalized streams `xn` `[M, K]`. Weights `w_down` `[R, K]`, `w_up` `[K, R]`, and
both in aiter hc_mix's packed MFMA layout (`w_down_p`, `w_up_p`, `task.py` `pack_hc`). Starting code: aiter's
`hc_mix(xn, w_down_p, w_up_p)` (`kernels/aiter/hc_mix.py`, rows past 128 run as 128-row tiles).

Outputs are bf16 and checked whole against the fp32 reference, every element finite:
`|got - ref| <= atol + rtol |ref|` with atol = rtol = 1e-2 (`task.json` tolerance, the family value; D11). Timed
region: one call, captured in a HIP graph and replayed once after a 768 MiB read flush (D6). GPU work must be FlyDSL
kernels; allocation is allowed, compute through torch, HIP, Triton or CK is not. The bar runs the same call on the
same inputs.
