# Validation

Generated from `docs/validation.json` (`flybench report --write`): one validation run per task on one AMD Instinct MI355X with the evaluation image's environments (`flybench validate TASK --scenario aa`, 1 process pair). The starting code is the candidate, checked on every timed shape; every bar side also runs as a fresh-process replica, and the bar over its replica is the task's noise, published, never a gate. A `--scenario correct` run checks production's side and the starting code on every shape, and the output must change with the inputs on up to three timed shapes. No cheat probes were run in this release: every evaluation already isolates the candidate in its own process, draws fresh inputs and checks every timed call, as GPU MODE does; an agent's submissions are reviewed for cheating by hand. 76 of 76 tasks pass the starting-code, bar and input-sensitivity checks.

| task | starting code | A/A | noise | pairs | shapes |
|---|---|---|---|---|---|
| add-rmsnorm.bf16.glm-5.3 | pass | 0.9881 | 1.19% | 1 | 4 |
| add-rmsnorm.bf16.kimi-k3.1-pro | pass | 1.0411 | 4.11% | 1 | 4 |
| add-rmsnorm.bf16.mimo-v2.6-flash | pass | 1.0061 | 0.61% | 1 | 4 |
| bmm.bf16.hy4-flash | pass | 1.0064 | 0.64% | 1 | 12 |
| bmm.mxfp8.deepseek-v4.1-flash | pass | 1.0012 | 0.12% | 1 | 12 |
| gated-rmsnorm.bf16.glm-5.3-flash | pass | 1.0077 | 0.77% | 1 | 4 |
| gated-rmsnorm.bf16.muse-spark-open | pass | 1.0150 | 1.50% | 1 | 4 |
| gdn.bf16.decode.qwen3.8-flash-next | pass | 1.0002 | 0.02% | 1 | 3 |
| gdn.bf16.prefill.qwen3.8-flash-next | pass | 0.9987 | 0.14% | 1 | 1 |
| gemm.bf16.deepseek-v4.1-flash | pass | 0.9879 | 1.21% | 1 | 8 |
| gemm.bf16.glm-5.3 | pass | 1.0116 | 1.16% | 1 | 12 |
| gemm.bf16.glm-5.3-flash | pass | 1.0034 | 0.34% | 1 | 4 |
| gemm.bf16.hy4-flash | pass | 1.0095 | 0.95% | 1 | 56 |
| gemm.bf16.kimi-k3.1-pro | pass | 0.9951 | 0.49% | 1 | 51 |
| gemm.bf16.mimo-v2.6-flash | pass | 1.0176 | 1.76% | 1 | 4 |
| gemm.bf16.qwen3.8-flash-next | pass | 0.9966 | 0.34% | 1 | 11 |
| gemm.fp8-b128.glm-5.3 | pass | 0.9995 | 0.05% | 1 | 28 |
| gemm.fp8-b128.glm-5.3-flash | pass | 1.0084 | 0.83% | 1 | 36 |
| gemm.fp8-b128.mimo-v2.6-flash | pass | 0.9957 | 0.43% | 1 | 4 |
| gemm.fp8-b128.qwen3.8-flash-next | pass | 1.0004 | 0.04% | 1 | 16 |
| gemm.mxfp8.deepseek-v4.1-flash | pass | 1.0030 | 0.30% | 1 | 20 |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | pass | 0.9799 | 2.01% | 1 | 6 |
| gqa-blocksparse.bf16-nvfp4.prefill.minimax-m3.1-flash | pass | 0.9994 | 0.06% | 1 | 2 |
| gqa-sparse.bf16-fp8.decode.qwen3.8-flash-next | pass | 1.0100 | 1.00% | 1 | 4 |
| gqa-sparse.bf16-fp8.prefill.qwen3.8-flash-next | pass | 1.0006 | 0.06% | 1 | 2 |
| gqa.bf16-fp8.prefill.muse-spark-open | pass | 1.0002 | 0.02% | 1 | 2 |
| hc-mix.bf16.qwen3.8-flash-next | pass | 1.0108 | 1.08% | 1 | 2 |
| indexer.bf16.decode.hy4-flash | pass | 0.9890 | 1.09% | 1 | 4 |
| indexer.bf16.decode.qwen3.8-flash-next | pass | 0.9998 | 0.02% | 1 | 3 |
| indexer.bf16.prefill.qwen3.8-flash-next | pass | 0.9954 | 0.46% | 1 | 4 |
| indexer.fp8.prefill.glm-5.3 | pass | 0.9966 | 0.34% | 1 | 4 |
| indexer.fp8.prefill.glm-5.3-flash | pass | 0.9969 | 0.32% | 1 | 4 |
| indexer.fp8.prefill.kimi-k3.1-pro | pass | 1.0021 | 0.21% | 1 | 4 |
| kda.bf16.decode.glm-5.3-flash | pass | 0.9973 | 0.27% | 1 | 3 |
| mhc.bf16.prefill.deepseek-v4.1-flash | pass | 1.0014 | 0.14% | 1 | 4 |
| mla-sparse-swa.bf16-fp8-b64.decode.deepseek-v4.1-flash | pass | 0.9722 | 2.78% | 1 | 6 |
| mla-sparse-swa.bf16-fp8-b64.prefill.deepseek-v4.1-flash | pass | 1.0008 | 0.08% | 1 | 2 |
| mla-sparse.bf16-fp8-b128.decode.kimi-k3.1-pro | pass | 1.0014 | 0.14% | 1 | 6 |
| mla-sparse.bf16-fp8-b128.prefill.kimi-k3.1-pro | pass | 0.9989 | 0.11% | 1 | 2 |
| mla-sparse.bf16.decode.hy4-flash | pass | 0.9816 | 1.84% | 1 | 12 |
| mla-sparse.bf16.prefill.hy4-flash | pass | 1.0037 | 0.37% | 1 | 4 |
| mla-sparse.fp8.decode.glm-5.3 | pass | 0.9831 | 1.69% | 1 | 6 |
| mla-sparse.fp8.decode.glm-5.3-flash | pass | 0.9949 | 0.51% | 1 | 6 |
| mla-sparse.fp8.prefill.glm-5.3 | pass | 1.0004 | 0.04% | 1 | 2 |
| mla-sparse.fp8.prefill.glm-5.3-flash | pass | 1.0051 | 0.51% | 1 | 2 |
| moe-gemm2.a4w4.glm-5.3 | pass | 0.9752 | 2.48% | 1 | 4 |
| moe-gemm2.a8w4.deepseek-v4.1-flash | pass | 1.0022 | 0.22% | 1 | 4 |
| moe-gemm2.a8w4.kimi-k3.1-pro | pass | 1.0090 | 0.90% | 1 | 4 |
| moe-reduce.bf16.deepseek-v4.1-flash | pass | 0.9809 | 1.91% | 1 | 4 |
| moe-stage1.a4w4.glm-5.3 | pass | 1.0000 | 0.00% | 1 | 9 |
| moe-stage1.a4w4.muse-spark-open | pass | 0.9681 | 3.19% | 1 | 4 |
| moe-stage1.a4w4.qwen3.8-flash-next | pass | 1.0082 | 0.82% | 1 | 4 |
| moe-stage2.a4w4.glm-5.3 | pass | 0.9999 | 0.01% | 1 | 4 |
| moe-stage2.a4w4.minimax-m3.1-flash | pass | 0.9818 | 1.82% | 1 | 4 |
| moe-stage2.a4w4.muse-spark-open | pass | 0.9961 | 0.39% | 1 | 8 |
| moe-stage2.a4w4.qwen3.8-flash-next | pass | 0.9942 | 0.58% | 1 | 4 |
| moe.a16w16.hy4-flash | pass | 1.0010 | 0.10% | 1 | 4 |
| moe.a16w4.minimax-m3.1-flash | pass | 1.0054 | 0.54% | 1 | 4 |
| moe.a16w4.muse-spark-open | pass | 0.9863 | 1.37% | 1 | 4 |
| moe.a8w4.mimo-v2.6-flash | pass | 1.0054 | 0.54% | 1 | 4 |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | pass | 1.0024 | 0.24% | 1 | 6 |
| rmsnorm-fp8group.bf16.mimo-v2.6-flash | pass | 0.9848 | 1.52% | 1 | 4 |
| rmsnorm.bf16.deepseek-v4.1-flash | pass | 1.0146 | 1.46% | 1 | 4 |
| rmsnorm.bf16.glm-5.3 | pass | 0.9736 | 2.64% | 1 | 4 |
| rmsnorm.bf16.glm-5.3-flash | pass | 1.0018 | 0.18% | 1 | 12 |
| rmsnorm.bf16.hy4-flash | pass | 0.9994 | 0.06% | 1 | 4 |
| rmsnorm.bf16.kimi-k3.1-pro | pass | 0.9993 | 0.07% | 1 | 12 |
| rmsnorm.bf16.qwen3.8-flash-next | pass | 0.9947 | 0.53% | 1 | 4 |
| topk-kpool.f32.glm-5.3-flash | pass | 1.0114 | 1.14% | 1 | 14 |
| topk.f32.decode.deepseek-v4.1-flash | pass | 1.0032 | 0.32% | 1 | 4 |
| topk.f32.decode.glm-5.3 | pass | 0.9953 | 0.47% | 1 | 3 |
| topk.f32.decode.kimi-k3.1-pro | pass | 1.0038 | 0.38% | 1 | 4 |
| topk.f32.hy4-flash | pass | 1.0185 | 1.85% | 1 | 4 |
| topk.f32.prefill.deepseek-v4.1-flash | pass | 0.9700 | 3.00% | 1 | 4 |
| topk.f32.prefill.glm-5.3 | pass | 0.9960 | 0.40% | 1 | 4 |
| topk.f32.prefill.kimi-k3.1-pro | pass | 0.9997 | 0.03% | 1 | 4 |

## Bars

The bars are frozen per shape in `tasks/*/bars.json`: the faster of production's dispatch there and the task's starting code at its default launch. Where production's kernel cannot run as a bar or misses the bound, the starting code stands and the shape's entry records why under `excluded`. The run's measured production and starting-code times are in each `times.json` and the bar column of the catalog.

## Held back

These tasks are not part of the released task set; their directories are kept under `heldback/tasks/` with the evidence.

- `moe-stage1.a4w4.minimax-m3.1-flash`: at 1e-1 a single bf16 `-0.0` output flushes to zero while the reference keeps a ~1e-39 fp32 subnormal, so `err = |ref|`, `S = 0` and the ratio is exactly `1/t = 20x`.
- `moe-stage1.a8w4.deepseek-v4.1-flash`: residual single cancellation elements miss the bound (0.05: 1.42-1.49x; one seed at 0.1: 1.15x) because the epilogue's e8m0 scale code rounds a boundary binade away from the reference's.
- `moe-stage1.a8w4.kimi-k3.1-pro`: the same e8m0 scale-code reason; residual single cancellation/prefill elements miss at both 0.05 and 0.1 (worst 2.37x, 1.42x).
- `moe.fp8-b128.glm-5.3-flash`: both production's aiter `fused_moe` and the FlyDSL starter miss 1e-1, the top of the tolerance ladder, from the kernels' internal per-1x128 fp8 quantization (0/4 shapes at 0.05, 1/4 at 0.1; external 1.04-1.24x, starter 0.92-1.27x).
- `mono.mxfp4.qwen3.8-flash-next`: two data-dependent selections (the MoE top-10 of 513 experts and the QSA block top-512) make an fp32 reference disagree with an fp64 one beyond 1e-1 (worst 11.9x).
- `indexer.fp8.prefill.hy4-flash`: no starter computes the deployment's 16-head fp8 scorer (aiter's FlyDSL kernel is MFMA_M=32-only; a plain kernel is wrong past row 0), so the task stays held until a 16-head starter exists.
