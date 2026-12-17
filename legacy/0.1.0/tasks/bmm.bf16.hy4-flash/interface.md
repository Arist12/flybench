bf16 batched GEMM (Hy4-flash's MLA query and output projections) for MI355X (gfx950), written in FlyDSL inside
aiter's tree (`kernels/aiter/`).

`kernels.aiter.bmm_a16w16.bmm_a16w16(a, b, out, layout="nn", stream=None)` writes `out` and returns it.

- `a` is bf16 `[B, M, K]`, contiguous.
- `b` is bf16 `[B, K, N]` in the served layout: `layout="nn"` is row-major `[B, K, N]`; `layout="nt"` is
  column-major per batch, i.e. a view of a contiguous `[B, N, K]` operand (`b.stride() == (N*K, 1, N)`).
- `out` is bf16 `[B, M, N]`, contiguous; every element is written. `out[b] = a[b] @ b[b]`, accumulated in fp32.
- `layout` is the shape's served layout (`nn` for the `W_UK` call site, `nt` for the `W_UV` one); both are in
  `task.json`'s shapes.
- Shapes: `B` 8 (attention heads of the 30 full layers at TP8) or 4 (the 12 sliding-window layers), `M` 6/12/24
  (decode) or 8192 (chunked prefill), `(K, N)` 192x512 or 512x256.
- Timed region: one call, decode shapes captured in a HIP graph and replayed once (prefill shapes run eagerly), after
  a 768 MiB cache flush, the same for the bar and the candidate. Scratch allocated inside the call comes from the
  graph's pool (extra memory is capped).
- Bound per element: `|out - ref| <= atol + rtol |ref|`, `ref` PyTorch's `torch.bmm` on the exact operands (bf16
  operands, fp32 accumulation) cast to bf16, atol and rtol the task's family `tolerance` in `task.json`: one bound
  for every side.
- GPU work inside the call must be FlyDSL kernels.
