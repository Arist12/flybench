# rmsnorm.bf16.hy4-flash

**Model and deployment.** Hy4-flash (vLLM TP8, DFly 5; vllm_aiter::rms_norm). The kernel is called at input_layernorm and q_a_layernorm of the vLLM HYV4 model, N 3072; the scored shapes are M 6, 12, 24 (decode) and 8,192 (prefill) (bf16).

**Bar.** Production is aiter's `rms_norm` (`module_rmsnorm_quant`, aiter 285579b6), run from the release's external environment; it is the bar on the decode shapes (M 6, 24) and the starting code is the bar on the other two (M 12, 8,192) under the release calibration's point estimates.

**Contract.** The kernel contract below is the release task layer's; the constants above are this model's.

---

RMSNorm forward for MI355X (gfx950), written in FlyDSL.

`build_rmsnorm_module(N, dtype_str, store_rstd=False, eps=1e-5, BLOCK_THREADS=None,
weight_dtype_str=None, ...)` returns a launcher, typically a `@flyc.jit` function:

    launch(Input, Gamma, Output, m_in, stream)

- `Input` is a row-major `[M, N]` tensor of `dtype_str` (`"f32"`, `"f16"` or
  `"bf16"`) whose rows may sit at a stride `S >= N` (a column slice of a wider
  buffer, as production's MLA q_a / kv_a norms read the fused projection's
  `[M, S]` output: GLM-5.3 S 2,624, Kimi-K3.1-Pro 2,112); its columns are
  contiguous. The view may start at a column offset `O` of that buffer (shape
  parameter `O`, 0 unless stated; the tensor's `data_ptr()` already includes
  it). The bench passes it as that view; a launcher must read row i at `i * S`. `Gamma` is a contiguous `[N]` of `weight_dtype_str` (defaults to
  `dtype_str`); `Output` is a contiguous `[M, N]` of `dtype_str`;
  `m_in` is the row count M as a 32-bit integer; `stream` is the stream to
  launch on (`torch.cuda.current_stream()` is passed).
- Each row: `Output[i, :] = Input[i, :] / sqrt(mean(Input[i, :]^2) + eps) * Gamma`,
  accumulated in fp32 and rounded once to `dtype_str`. The bench builds the
  launcher with each shape's `eps` (1e-5, or 1e-6 where production's model
  norm uses it).
- Numerics (the contract): the sum of squares, `rrms`, the normalization and the weight multiply in fp32,
  rounded once to `dtype_str` at the store. Any fp32 reduction order a GPU kernel uses is valid (one
  wave64 per row, a multi-wave block, strided or contiguous per-lane chunks); Kahan summation is not
  required. Rounding `x * rrms` to bf16 before the weight multiply (framework-native double rounding: vLLM
  `RMSNorm.forward_native`, HF Llama) is out of contract and fails.
- Bound per element against the fp32 reference, every output finite: `|out - ref| <= atol + rtol |ref|` with
  atol = rtol = 1e-2 (`task.json` tolerance, the family value; D11). Inputs are one standard-normal draw per call
  (GPU MODE style, D11).

- `N` is fixed when the launcher is built; `M` varies per call. Every M >= 1 and
  every N >= 1 must be handled, including N that is not a multiple of any
  vector width or tile size.
- `store_rstd=True` inserts an fp32 `Rstd[M]` argument before `m_in` and writes
  `1 / sqrt(mean(x^2) + eps)` per row. The bench scores the `store_rstd=False`
  launcher.
- GPU work must be FlyDSL kernels; allocation is allowed, compute through torch
  or other libraries is not.
