# rmsnorm-fp8group.bf16.mimo-v2.6-flash

**Model and deployment.** MiMo-V2.6-Flash on vLLM TP4 (fp8 KV; vLLM 0.35.0rc1.dev376+g899943466,
`vllm/vllm-openai-rocm:nightly@sha256:ae33d5e7`). One call site: vLLM
`rocm_aiter_rmsnorm_fp8_group_quant`, i.e. aiter's Triton
`fused_rms_fp8_group_quant` with `group_size=128`, on `[M, 4096]` bf16 with
`eps=1e-6`. Scored M: 1, 24, 512 (decode) and 16384 (prefill chunk).

**Contract.** RMSNorm over the last dimension, then one fp8 e4m3 code per
element and one fp32 scale per 128-value group:

```
y      = x / sqrt(mean(x^2) + eps) * weight        # fp32
scale  = max(max(|y|), 1e-10) / 448                # fp32, per group
q      = clamp(y / scale, -448, 448)               # fp8 e4m3fn
```

`build_rmsnorm_fp8_group_quant_module(N, group=128, dtype_str="bf16", eps=1e-6)`
returns a launcher:

```
launch(Input, Weight, Output, YScale, m_in, stream)
```

- `Input` is `[M, N]` bf16 contiguous; `Weight` is `[N]` bf16; `Output` is
  `[M, N]` fp8 e4m3fn bytes (the task declares it `torch.uint8` so the check
  can dequantize it); `YScale` is `[M, N / group]` fp32; `m_in` is M as int32;
  `stream` is the current stream.
- The reduction order of the fp32 sum of squares, the max and the rounding
  inside e4m3 are free; the reference is the unquantized fp32 norm and the
  bound allows one e4m3 code step plus half a step for final rounding:
  `|out - ref| <= t (|ref| + S) + 1.5 step`, `t = 1e-2`, `S = |ref|`.
- `N` is fixed when the launcher is built; `M` varies per call. `N` must be a
  multiple of `group`, and this starter handles `group = 128`.
- GPU work must be FlyDSL kernels; allocation is allowed, compute through
  torch or other libraries is not.

**Starter origin.** No FlyDSL kernel for this op and format exists in FlyDSL
v0.5.5 or aiter's FlyDSL tree at the release pins. The starting code is
adapted from FlyDSL v0.5.5 `kernels/norm/rmsnorm_kernel.py`'s quantized-norm
path (per-row i8 dynamic quant, block reductions) to per-group fp8 e4m3; it is
plain and untuned on purpose. Production's aiter Triton kernel is replayed as
the external side.
