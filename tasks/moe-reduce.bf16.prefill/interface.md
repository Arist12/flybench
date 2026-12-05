MoE top-k reduction for MI355X (gfx950), written in FlyDSL inside aiter.

`kernels.aiter.kernels.moe_reduce.compile_moe_reduction(*, topk, model_dim, dtype_str="f16", use_mask=False,
num_experts=0, skip_dropped=False, out_dtype_str=None, use_weight=False, scale_blk=None, pitch_align=None,
streaming_loads=False)` returns a launcher (one per argument set, cached), a `@flyc.jit` function taking raw pointers:

    launch(X, Y, expert_mask, topk_ids, topk_weights, i32_m_tokens, stream)

- Every pointer argument is an `fx.Pointer` built with
  `flyc.from_c_void_p(fx.Uint8, tensor.data_ptr())`; `i32_m_tokens` is the token
  count M as a 32-bit integer; `stream` is the stream to launch on
  (`torch.cuda.current_stream()` is passed).
- `X` is a contiguous `[M, topk, model_dim]` tensor of `dtype_str` (`"f16"`,
  `"bf16"` or `"f32"`); `Y` is a contiguous `[M, model_dim]` tensor of the same dtype.
- Each token: `Y[t, :] = sum_k X[t, k, :]`, accumulated in fp32 and rounded once to
  `dtype_str`.
- `use_mask=True` drops the slots of disabled experts:
  `Y[t, :] = sum_k X[t, k, :] * (expert_mask[topk_ids[t, k]] != 0)`, with
  `topk_ids` a contiguous int32 `[M, topk]` tensor and `expert_mask` an int32
  `[num_experts]` tensor; a negative `topk_ids[t, k]` drops its slot too.
  `skip_dropped=True` drops the slots whose `topk_ids[t, k]` is negative (their rows of `X` are never read as values).
  `use_weight=True` scales slot `k` by `topk_weights[t, k]` (a contiguous fp32 `[M, topk]` tensor) before the sum.
  Where none of these is set, `expert_mask`, `topk_ids` and `topk_weights` are not read.
- `dtype_str="fp8"` or `"fp4"` reduces MX route rows into `Y` of `out_dtype_str` (`"bf16"` or `"f16"`; `None` is
  bf16): row `t * topk + k` of the byte buffer `X` holds that slot's `model_dim` e4m3 codes (fp8) or `model_dim / 2`
  bytes of e2m1 codes, two a byte, low nibble first (fp4), then one e8m0 scale per `scale_blk` values (fp8: by default
  the largest of 32, 16 and 8 that divides model_dim; fp4: 32), the row's bytes rounded up to `pitch_align` (default
  64); each value is its code times its scale.
- `topk` and `model_dim` are fixed when the launcher is built; M varies per call.
  Every M >= 1, every topk in 1..16 and every model_dim that is a multiple of 8
  must be handled, including model_dim that is not a multiple of any tile size.
- Nothing outside `Y[0:M, :]` may be written.
- Error bound per element: `|Y - ref| <= rtol * |ref| + atol * scale + s`, where `ref` is the fp64
  sum, `scale = sqrt(sum_k X[t, k, :]^2)` is the element's own RMS scale and `s` the output dtype's
  smallest subnormal; rtol is one ulp of the output dtype and atol is the task's
  `tolerance` in `task.json` (production's kernels reach at most 50% of it in the release run).
- The bench scores the launcher with `use_mask`, `skip_dropped` and `use_weight` off, `out_dtype_str=None` and
  `streaming_loads=False`, with a dense `dtype_str`; every other argument set must keep working.
- GPU work must be FlyDSL kernels; allocation is allowed, compute through torch
  or other libraries is not.
