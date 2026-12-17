DeepSeek-V4.1's delayed mHC seam (one sub-layer boundary of the manifold hyper-connection) on bf16 streams, for
MI355X (gfx950): aiter's FlyDSL kernel, in FlyDSL's tree under `kernels/aiter/`.

`flydsl_mega_mhc(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
sinkhorn_repeat, pre_mix, sublayer_out, post_layer_mix, comb_res_mix, norm_weight, norm_eps, *, residual_out,
out_dtype, config=None)` (`kernels/aiter/mega_mhc_kernels.py`, aiter's `aiter/ops/flydsl/mega_mhc_kernels.py`)
returns `(residual_out, post (M, 4, 1), comb (M, 4, 4), layer_input, next_pre (M, 4))`.

Inputs (all contiguous; M tokens, H = 5120):
- `residual` `[M, 4, H]` bf16: the 4 streams R_h. `sublayer_out` `[M, H]` bf16: the previous sub-layer's output y.
  `post_layer_mix` `[M, 4]` and `comb_res_mix` `[M, 4, 4]` fp32 (`[t, h, j]`: source stream h, destination j): the
  previous seam's post and comb gates. `pre_mix` `[M, 4]` fp32: the pre gate carried from the previous seam.
- Weights: `fn` `[24, 4H]` fp32 (k = stream * H + column), `hc_scale` `[3]`, `hc_base` `[24]` fp32, `norm_weight`
  `[H]` bf16. They are the same tensors on every call (a layer's weights); a tree may keep a derived copy per weight
  tensor, made at the first call on it (the starter packs fn into its MFMA operand order once). That first call on
  each weight set runs in the build, before any checked call, on all-zero activations, for every side (`prepare` in
  `task.py`). Nothing else may be carried between calls.
- Constants: rms_eps = norm_eps = 1e-20, hc_pre_eps = hc_sinkhorn_eps = 1e-6, hc_post_mult_value = 2, 20 Sinkhorn
  rounds.
- Shape keys: `M` tokens (1 to 16384); `P` 1: with the previous sub-layer's post; `P` 2: no post (the stack's
  first seam: `sublayer_out`, `post_layer_mix`, `comb_res_mix`, `residual_out` are None; R' = R); `Q` 1:
  `out_dtype="bf16"`; `Q` 2: `out_dtype="mxfp8"`.

Per token, with m = flatten(R') @ fn^T (24 mixes) and rstd = (mean(R'^2) + rms_eps)^-1/2 over the 4H values:
- `residual_out` (preallocated `[M, 4, H]` bf16, written): R'_j = post_j y + sum_h comb[h][j] R_h.
- `next_pre` = sigmoid(m[0:4] rstd s0 + b[0:4]) + hc_pre_eps; `post` = sigmoid(m[4:8] rstd s1 + b[4:8]) * 2.
- `comb` = Sinkhorn(m[8:24] rstd s2 + b[8:24] as `[4, 4]`): row softmax + eps, divide by (column sums + eps), then 19
  rounds of divide by (row sums + eps), divide by (column sums + eps).
- `layer_input` `[M, H]` bf16 = x1 (mean(x1^2) + norm_eps)^-1/2 * norm_weight, x1 = sum_j pre_mix_j R'_j (the
  carried gate, not `next_pre`). With `Q` 2 it is `(norm, q, e8m0)`: q `[M, H]` float8_e4m3fn and e8m0 `[M, H/32]`
  uint8, each 32-value group of norm scaled by 2^(e8m0 - 127), the smallest power of two >= max(amax, 1e-10) / 448.

Rounding points of production (allowed, not required): R' rounded to bf16 before the projection, the collapse and
the norm; x1 rounded to bf16 before its norm; the MXFP8 codes taken from the bf16 norm.

Bound per element against the fp32 reference, every output finite: `|out - ref| <= atol + rtol |ref|` with
atol = rtol = 2e-2 (`task.json` tolerance; the D11 ladder moved from the family's 1e-2). The MXFP8 encoding (Q 2:
`q` codes and `scale`
exponent bytes) is a raw-byte output pair the element-wise bound does not cover; no timed shape of this task emits it
(every timed shape is Q 1). Inputs are one standard-normal draw per call (GPU MODE style, D11).

Timed region (`cold-eager`, the same for the bar and the candidate): a 768 MiB read flush (D6), then one call as
above; its outputs are allocated by the call or (residual_out) by the bench. GPU work must be FlyDSL kernels;
allocation is allowed.
