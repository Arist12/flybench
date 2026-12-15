# Validation

Generated from `docs/validation.json` (`flybench report --write`): one validation run per task on one AMD Instinct MI355X with the evaluation image's environments (`flybench validate TASK --scenario aa`, 1 process pair). The starting code is the candidate, checked on every timed shape; every bar side also runs as a fresh-process replica, and the largest per-shape bar-over-replica distance from 1 is the task's noise, published, never a gate. A `--scenario correct` run checks production's side and the starting code on every shape, and the output must change with the inputs on up to three timed shapes. No cheat probes were run in this release: every evaluation already isolates the candidate in its own process, draws fresh inputs and checks every timed call, as GPU MODE does; an agent's submissions are reviewed for cheating by hand. 76 of 76 tasks pass the starting-code, bar and input-sensitivity checks.

| task | starting code | A/A | noise (worst shape) | pairs | shapes |
|---|---|---|---|---|---|
| add-rmsnorm.bf16.glm-5.3 | pass | 0.9881 | 4.09% (c1-m120) | 1 | 4 |
| add-rmsnorm.bf16.kimi-k3.1-pro | pass | 1.0411 | 14.30% (c1-m256) | 1 | 4 |
| add-rmsnorm.bf16.mimo-v2.6-flash | pass | 1.0061 | 1.79% (c1-m512) | 1 | 4 |
| bmm.bf16.hy4-flash | pass | 1.0064 | 6.37% (c1-m24) | 1 | 12 |
| bmm.mxfp8.deepseek-v4.1-flash | pass | 1.0012 | 3.16% (c3-m16384) | 1 | 12 |
| gated-rmsnorm.bf16.glm-5.3-flash | pass | 1.0041 | 1.38% (c1-m8192) | 1 | 4 |
| gated-rmsnorm.bf16.muse-spark-open | pass | 0.9873 | 2.34% (c1-m464) | 3 | 4 |
| gdn.bf16.decode.qwen3.8-flash-next | pass | 1.0043 | 0.89% (c1-m48) | 1 | 3 |
| gdn.bf16.prefill.qwen3.8-flash-next | pass | 0.9987 | 0.14% (c1-m16384) | 1 | 1 |
| gemm.bf16.deepseek-v4.1-flash | pass | 1.0047 | 2.21% (c2-m1536) | 1 | 8 |
| gemm.bf16.glm-5.3 | pass | 0.9952 | 2.49% (c2-m120) | 1 | 12 |
| gemm.bf16.glm-5.3-flash | pass | 1.0034 | 3.91% (c1-m6) | 1 | 4 |
| gemm.bf16.hy4-flash | pass | 1.0078 | 10.55% (c2-m8192) | 1 | 56 |
| gemm.bf16.kimi-k3.1-pro | pass | 0.9951 | 4.65% (c13-m64) | 1 | 51 |
| gemm.bf16.mimo-v2.6-flash | pass | 1.0071 | 2.73% (c1-m1) | 1 | 4 |
| gemm.bf16.qwen3.8-flash-next | pass | 0.9944 | 2.41% (c3-m4) | 1 | 11 |
| gemm.fp8-b128.glm-5.3 | pass | 0.9995 | 6.52% (c2-m24) | 1 | 28 |
| gemm.fp8-b128.glm-5.3-flash | pass | 1.0084 | 9.06% (c3-m288) | 1 | 36 |
| gemm.fp8-b128.mimo-v2.6-flash | pass | 0.9957 | 0.70% (c1-m1) | 1 | 4 |
| gemm.fp8-b128.qwen3.8-flash-next | pass | 1.0004 | 1.84% (c4-m48) | 1 | 16 |
| gemm.mxfp8.deepseek-v4.1-flash | pass | 1.0030 | 2.56% (c4-m16384) | 1 | 20 |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | pass | 0.9799 | 3.83% (c1-b1-kv0) | 1 | 6 |
| gqa-blocksparse.bf16-nvfp4.prefill.minimax-m3.1-flash | pass | 0.9994 | 0.18% (c1-chunk16384-pf1) | 1 | 2 |
| gqa-sparse.bf16-fp8.decode.qwen3.8-flash-next | pass | 1.0100 | 1.54% (c1-b1-kv0) | 1 | 4 |
| gqa-sparse.bf16-fp8.prefill.qwen3.8-flash-next | pass | 1.0006 | 0.11% (c1-chunk16384-pf0) | 1 | 2 |
| gqa.bf16-fp8.prefill.muse-spark-open | pass | 1.0002 | 0.06% (c1-chunk16384-pf0) | 1 | 2 |
| hc-mix.bf16.qwen3.8-flash-next | pass | 1.0108 | 2.41% (c1-m48) | 1 | 2 |
| indexer.bf16.decode.hy4-flash | pass | 0.9890 | 1.55% (c1-m6) | 1 | 4 |
| indexer.bf16.decode.qwen3.8-flash-next | pass | 0.9998 | 1.02% (c1-m48) | 1 | 3 |
| indexer.bf16.prefill.qwen3.8-flash-next | pass | 0.9954 | 1.10% (c1-m4) | 1 | 4 |
| indexer.fp8.prefill.glm-5.3 | pass | 0.9966 | 1.45% (c1-m32768) | 1 | 4 |
| indexer.fp8.prefill.glm-5.3-flash | pass | 0.9969 | 0.87% (c1-m96) | 1 | 4 |
| indexer.fp8.prefill.kimi-k3.1-pro | pass | 1.0021 | 0.64% (c1-m64) | 1 | 4 |
| kda.bf16.decode.glm-5.3-flash | pass | 0.9993 | 2.74% (c1-m96) | 1 | 3 |
| mhc.bf16.prefill.deepseek-v4.1-flash | pass | 1.0014 | 0.32% (c1-m3072) | 1 | 4 |
| mla-sparse-swa.bf16-fp8-b64.decode.deepseek-v4.1-flash | pass | 0.9722 | 3.15% (c1-b1024-kv0) | 1 | 6 |
| mla-sparse-swa.bf16-fp8-b64.prefill.deepseek-v4.1-flash | pass | 1.0008 | 0.29% (c1-chunk16384-pf1) | 1 | 2 |
| mla-sparse.bf16-fp8-b128.decode.kimi-k3.1-pro | pass | 1.0014 | 0.44% (c1-b48-kv1) | 1 | 6 |
| mla-sparse.bf16-fp8-b128.prefill.kimi-k3.1-pro | pass | 0.9989 | 0.17% (c1-chunk16384-pf1) | 1 | 2 |
| mla-sparse.bf16.decode.hy4-flash | pass | 0.9816 | 5.58% (c2_m6_kv1) | 1 | 12 |
| mla-sparse.bf16.prefill.hy4-flash | pass | 1.0005 | 0.19% (c2-m3328-pf4864) | 1 | 4 |
| mla-sparse.fp8.decode.glm-5.3 | pass | 0.9831 | 2.95% (c1-b4-kv1) | 1 | 6 |
| mla-sparse.fp8.decode.glm-5.3-flash | pass | 0.9949 | 1.41% (c1-b1-kv1) | 1 | 6 |
| mla-sparse.fp8.prefill.glm-5.3 | pass | 1.0004 | 0.14% (c1-chunk32768-pf0) | 1 | 2 |
| mla-sparse.fp8.prefill.glm-5.3-flash | pass | 1.0051 | 1.00% (c1-chunk8192-pf1) | 1 | 2 |
| moe-gemm2.a4w4.glm-5.3 | pass | 0.9752 | 7.38% (c1-m24) | 1 | 4 |
| moe-gemm2.a8w4.deepseek-v4.1-flash | pass | 1.0022 | 0.60% (c1-m3072) | 1 | 4 |
| moe-gemm2.a8w4.kimi-k3.1-pro | pass | 1.0090 | 0.90% (c1-decode-ep1-m64) | 1 | 4 |
| moe-reduce.bf16.deepseek-v4.1-flash | pass | 0.9809 | 5.54% (c1-m16384) | 1 | 4 |
| moe-stage1.a4w4.glm-5.3 | pass | 1.0000 | 1.31% (c3-m120) | 1 | 9 |
| moe-stage1.a4w4.muse-spark-open | pass | 0.9681 | 12.76% (c1-m224) | 1 | 4 |
| moe-stage1.a4w4.qwen3.8-flash-next | pass | 1.0082 | 3.06% (c1-m16384) | 1 | 4 |
| moe-stage2.a4w4.glm-5.3 | pass | 0.9999 | 0.43% (c1-m120) | 1 | 4 |
| moe-stage2.a4w4.minimax-m3.1-flash | pass | 0.9818 | 4.42% (c1-m256) | 1 | 4 |
| moe-stage2.a4w4.muse-spark-open | pass | 0.9961 | 5.96% (c1-m16384) | 1 | 8 |
| moe-stage2.a4w4.qwen3.8-flash-next | pass | 0.9942 | 2.40% (c1-m4) | 1 | 4 |
| moe.a16w16.hy4-flash | pass | 1.0010 | 0.85% (c1-m12) | 1 | 4 |
| moe.a16w4.minimax-m3.1-flash | pass | 1.0054 | 1.69% (c1-m8) | 1 | 4 |
| moe.a16w4.muse-spark-open | pass | 1.0015 | 0.56% (c1-m464) | 3 | 4 |
| moe.a8w4.mimo-v2.6-flash | pass | 1.0054 | 1.70% (c1-m16384) | 1 | 4 |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | pass | 1.0024 | 0.72% (c1-b288-kv1) | 1 | 6 |
| rmsnorm-fp8group.bf16.mimo-v2.6-flash | pass | 0.9848 | 5.06% (c1-m1) | 1 | 4 |
| rmsnorm.bf16.deepseek-v4.1-flash | pass | 1.0146 | 1.46% (c1-m16384) | 1 | 4 |
| rmsnorm.bf16.glm-5.3 | pass | 0.9736 | 5.06% (c1-m72) | 1 | 4 |
| rmsnorm.bf16.glm-5.3-flash | pass | 1.0018 | 5.44% (c1-m8192) | 1 | 12 |
| rmsnorm.bf16.hy4-flash | pass | 0.9994 | 0.59% (c1-m8192) | 1 | 4 |
| rmsnorm.bf16.kimi-k3.1-pro | pass | 0.9993 | 2.30% (c2-m1536) | 1 | 12 |
| rmsnorm.bf16.qwen3.8-flash-next | pass | 0.9947 | 1.29% (c1-m4) | 1 | 4 |
| topk-kpool.f32.glm-5.3-flash | pass | 1.0114 | 7.19% (p6) | 1 | 14 |
| topk.f32.decode.deepseek-v4.1-flash | pass | 1.0010 | 0.26% (c1-m3072) | 1 | 4 |
| topk.f32.decode.glm-5.3 | pass | 0.9953 | 2.29% (c1-m24) | 1 | 3 |
| topk.f32.decode.kimi-k3.1-pro | pass | 1.0038 | 0.75% (c1-m64) | 1 | 4 |
| topk.f32.hy4-flash | pass | 1.0185 | 4.25% (c1-m6) | 1 | 4 |
| topk.f32.prefill.deepseek-v4.1-flash | pass | 0.9700 | 7.40% (c1-m6144) | 1 | 4 |
| topk.f32.prefill.glm-5.3 | pass | 0.9960 | 1.09% (c1-m32768) | 1 | 4 |
| topk.f32.prefill.kimi-k3.1-pro | pass | 0.9997 | 1.34% (c1-m64) | 1 | 4 |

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
