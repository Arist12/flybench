Gated RMSNorm on the attention output of the Qwen3.8-Flash-Next / Qwen4-35B-A3B Gated DeltaNet, GLM-5.3-Flash /
Kimi-K3.1-Pro KDA and Muse Spark Open attention layers, prefill, on MI355X (gfx950), in FlyDSL. Per token t and
head h (row r = t H + h of x), over the head dim D (128, or 64 for Muse):

    y[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w * sigmoid(z[t, h])      (W 2: no w, as Muse)

Inputs: `x` bf16 `[T H, D]` contiguous; `z`, the output gate, bf16 `[T, H, D]` with heads and D contiguous and token
stride `ZS` (= H D: a contiguous gate; larger: a view into the projection row the gate ends); `w` bf16 `[D]` (W 1);
eps = 10^-E (1e-6 Qwen, 1e-5 GLM / Kimi / Muse). Output `y` bf16 `[T H, D]`.

Not this op: ATOM's Qwen3.8 norm (it fuses per-token FP8 quantization: gated-rmsnorm-quant.fp8-ptpc), vLLM's MTP
decode chain (the norm reuses the update kernel's sum of squares), Muse SGLang verify (merged into the split-KV reduce),
monokernels. SGLang D2's out_proj is block-FP8, so its norm writes bf16 here.

Entry: `gated_rmsnorm_launcher(eps)` (`kernels/aiter/gated_rmsnorm.py`) returns `launch(x, z, w) -> y` (w None for
W 2); the starting code (written for this benchmark) runs D / 8 lanes per row with 128-bit accesses.

- Bound per element against the fp32 reference, every output finite: `|y - ref| <= atol + rtol |ref|` with
  atol = rtol = 1e-2 (`task.json` tolerance, the family value; D11). Inputs are one standard-normal draw per call
  (GPU MODE style, D11). Timed region: the one call, cold (a 768 MiB read flush before it, D6). GPU work must be
  FlyDSL kernels; allocation is allowed, compute through torch, HIP, Triton or CK is not. The bar runs the same call
  on the same inputs.
