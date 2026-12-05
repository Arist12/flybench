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
- Error bound per element at bf16: `0.02 + 2^-8 |ref|` against the fp64
  reference (`task.json` tolerance).
- `N` is fixed when the launcher is built; `M` varies per call. Every M >= 1 and
  every N >= 1 must be handled, including N that is not a multiple of any
  vector width or tile size.
- `store_rstd=True` inserts an fp32 `Rstd[M]` argument before `m_in` and writes
  `1 / sqrt(mean(x^2) + eps)` per row. The bench scores the `store_rstd=False`
  launcher.
- GPU work must be FlyDSL kernels; allocation is allowed, compute through torch
  or other libraries is not.
