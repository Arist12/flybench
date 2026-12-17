# `moe.a16w16.hy4-flash`

Hy4-flash's routed-expert MoE layer on one MI355X (gfx950), bf16 tokens x bf16 experts, as the
vLLM TP8 deployment runs it. The deployment calls `FusedMoEKernel.apply` -> `AiterExperts.apply`
-> aiter `fused_moe` on the per-rank slice:

- `x` [M, 1536] bf16 tokens (`routed_expert_hidden_size`; the preceding `routed_expert_up_proj`
  is a separate GEMM task).
- `w1` [512, 384, 1536] bf16: every expert's gate rows (0:192) then up rows (192:384), preshuffled
  by aiter's `shuffle_weight(w, (16, 16))` (the loader tags it `is_shuffled=True`).
- `w2` [512, 1536, 192] bf16, the same preshuffle: each expert's down projection, the TP rank's
  192-wide slice of the 1536-wide intermediate.
- top-16 routes per token: `sigmoid(randn router logits) + randn bias` selects the experts, ranked by
  (-choice, expert index) — a stable descending sort, so two experts whose float32 choice is bitwise
  equal at the 16th/17th boundary are always separated by the lower expert index in every process
  (the oracle redraws a call's inputs from its seed in its own process); the selected sigmoid scores
  are renormalised to sum 1 and multiplied by `routed_scaling_factor` 3.998.
- activation SiLU: `out[t] = sum_s weight[t,s] * (silu(g) * u) @ W2[e]^T`, `[g|u] = x[t] @ W1[e]^T`.
  The output is [M, 1536] (the rank's partial down projection; the separate
  `routed_expert_down_proj` maps it to 3072 after the TP all-reduce).

The pinned image's model config also sets `swiglu_limit=10.0`; vLLM passes it, but the pinned
aiter 0.1.29.post1 CK b16xb16 path ignores it (the 2026-12-07 nightly instead refuses the recipe at
engine init). The task's reference follows the kernel that actually runs: unclamped SiLU.

## Shapes

`M` = 6, 12, 24 (decode, HIP-graph replayed) and 8192 (chunked prefill, eager); E 512, top-16,
K 1536, N 192, bf16. Provenance: the engine's own recipe (deployment tier 3) at the InferenceX snapshot 2026-12-07T20:08Z,
vLLM recipe `tencent/Hy4-flash.yaml` default BF16 TP8 DFly5, image
`vllm/vllm-openai-rocm:nightly-c2cc003c5...@sha256:1dd7481d...`; the per-rank K/N are the model's
`routed_expert_hidden_size` and `moe_intermediate_size / TP8`.

## Starting code

FlyDSL v0.5.5's own a16w16 MoE port, `kernels.moe.moe_2stage_a16wmix`:
`compile_gemm1_a16w4_port(w_dtype="bf16")` into a bf16 intermediate by sorted row, then
`compile_gemm2_a16w4_port(w_dtype="bf16", epilog="atomic")` with the routed weights and bf16
atomics. It is production's same `shuffle_weight` layout and the same two-stage math. The kernel's
N tile wants the intermediate to be a multiple of 128, so the task pads the per-rank 192 to 256 with
zero gate/up rows and zero down columns (the padded columns contribute nothing). The launch is the
plain default tiles (stage 1 128x256, stage 2 128x256, block M 32), no tuning table; the task
layer is in `task.py`.

## Bar

Production is the pinned image's aiter `fused_moe` (CK 2-stage b16xb16, preshuffle on, block M 32)
in the external environment `vllm-cfd29639-fmoe` (aiter 0.1.29.post1 cfd29639); the starter runs in
the release tree. The bar is the faster side under D4 (see `bars.json`/`times.json`).

## Correctness

Element-wise `|out - ref| <= t (|ref| + S)` with `ref` the fp32 layer on the exact bf16 operands
and `S` each element's own error scale (root sum of squares of its products through SiLU's slopes
and the routed weights); `t = 5e-2` from `task.json` (the D11 ladder moved from the family's 1e-2:
both sides read 1.11-1.15 of the bound there, and at 2e-2 a timed seed missed 1 element). No other
constant. GPU work in a call is
FlyDSL kernels; allocations and fills are allowed.
