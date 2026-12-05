Fused residual add + RMSNorm forward for MI355X (gfx950), written in FlyDSL.

`build_fused_add_rmsnorm_module(N, dtype_str, store_rstd=False, eps=1e-5,
weight_dtype_str=None)` returns a launcher, typically a `@flyc.jit` function:

    launch(Input, ResidualIn, Gamma, Output, ResidualOut, m_in, stream)

- `Input`, `ResidualIn`, `Output` and `ResidualOut` are contiguous row-major
  `[M, N]` tensors of `dtype_str` (`"f32"`, `"f16"` or `"bf16"`); `Gamma` is
  `[N]` of `weight_dtype_str` (defaults to `dtype_str`); `m_in` is the row
  count M as a 32-bit integer; `stream` is the stream to launch on
  (`torch.cuda.current_stream()` is passed).
- Each row: `ResidualOut[i, :] = Input[i, :] + ResidualIn[i, :]`, rounded to
  `dtype_str`; then `Output[i, :] = ResidualOut[i, :] / sqrt(mean(ResidualOut[i, :]^2) + eps) * Gamma`,
  computed from the rounded `ResidualOut`, accumulated in fp32 and rounded once
  to `dtype_str`.
- `N` is fixed when the launcher is built; `M` varies per call. Every M >= 1 and
  every N >= 1 must be handled, including N that is not a multiple of any
  vector width or tile size.
- `store_rstd=True` inserts an fp32 `Rstd[M]` argument before `m_in` and writes
  `1 / sqrt(mean(ResidualOut^2) + eps)` per row. The bench scores the
  `store_rstd=False` launcher.
- GPU work must be FlyDSL kernels; allocation is allowed, compute through torch
  or other libraries is not.
