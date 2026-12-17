# Validation

Generated from `docs/validation.json` (`flybench report --write`): one validation run per task on one AMD Instinct MI355X with the evaluation image's environments (`flybench validate TASK --scenario aa`, 1 process pair). The starting code is the candidate, checked on every timed shape; every bar side also runs as a fresh-process replica, and the largest per-shape bar-over-replica distance from 1 is the task's noise, published, never a gate. A `--scenario correct` run checks production's side and the starting code on every shape, and the output must change with the inputs on up to three timed shapes. No cheat probes were run in this release: every evaluation already isolates the candidate in its own process, draws fresh inputs and checks every timed call, as GPU MODE does; an agent's submissions are reviewed for cheating by hand. 36 of 36 tasks pass the starting-code, bar and input-sensitivity checks.

| task | starting code | A/A | noise (worst shape) | pairs | shapes |
|---|---|---|---|---|---|
| add-rmsnorm.bf16.kimi-k3.1-pro | pass | 1.0078 | 1.90% (c1-m1536) | 1 | 4 |
| bmm.mxfp8.deepseek-v4.1-flash | pass | 0.9940 | 2.12% (c1-m6144) | 1 | 12 |
| gated-rmsnorm.bf16.muse-spark-open | pass | 0.9983 | 0.62% (c1-m224) | 1 | 4 |
| gdn.bf16.decode.qwen3.8-flash-next | pass | 0.9984 | 0.55% (c1-m48) | 1 | 3 |
| gdn.bf16.prefill.qwen3.8-flash-next | pass | 1.0029 | 0.29% (c1-m16384) | 1 | 1 |
| gemm.bf16.deepseek-v4.1-flash | pass | 0.9961 | 1.50% (c2-m1536) | 1 | 8 |
| gemm.bf16.kimi-k3.1-pro | pass | 0.9957 | 3.12% (c21-m64) | 1 | 48 |
| gemm.bf16.qwen3.8-flash-next | pass | 1.0005 | 2.26% (c3-m4) | 1 | 11 |
| gemm.fp8-b128.qwen3.8-flash-next | pass | 0.9839 | 4.71% (c4-m4) | 1 | 16 |
| gemm.mxfp8.deepseek-v4.1-flash | pass | 1.0114 | 2.93% (c5-m3072) | 1 | 16 |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | pass | 1.0070 | 2.00% (c1-b1-kv0) | 1 | 6 |
| gqa-blocksparse.bf16-nvfp4.prefill.minimax-m3.1-flash | pass | 0.9980 | 0.38% (c1-chunk16384-pf0) | 1 | 2 |
| gqa-sparse.bf16-fp8.decode.qwen3.8-flash-next | pass | 0.9994 | 0.39% (c1-b12-kv0) | 1 | 4 |
| gqa-sparse.bf16-fp8.prefill.qwen3.8-flash-next | pass | 1.0004 | 0.16% (c1-chunk16384-pf0) | 1 | 2 |
| gqa.bf16-fp8.prefill.muse-spark-open | pass | 0.9987 | 0.18% (c1-chunk16384-pf0) | 1 | 2 |
| hc-mix.bf16.qwen3.8-flash-next | pass | 1.0003 | 0.21% (c1-m48) | 1 | 2 |
| indexer.bf16.decode.qwen3.8-flash-next | pass | 0.9684 | 7.09% (c1-m4) | 1 | 3 |
| indexer.bf16.prefill.qwen3.8-flash-next | pass | 0.9996 | 1.40% (c1-m16384) | 1 | 4 |
| indexer.fp8.prefill.kimi-k3.1-pro | pass | 1.0058 | 2.04% (c1-m256) | 1 | 4 |
| mhc.bf16.prefill.deepseek-v4.1-flash | pass | 1.0018 | 0.60% (c1-m1536) | 1 | 4 |
| mla-sparse-swa.bf16-fp8-b64.decode.deepseek-v4.1-flash | pass | 1.0177 | 2.63% (c1-b512-kv1) | 1 | 6 |
| mla-sparse-swa.bf16-fp8-b64.prefill.deepseek-v4.1-flash | pass | 0.9992 | 0.21% (c1-chunk16384-pf0) | 1 | 2 |
| mla-sparse.bf16-fp8-b128.decode.kimi-k3.1-pro | pass | 0.9975 | 0.87% (c1-b264-kv0) | 1 | 6 |
| mla-sparse.bf16-fp8-b128.prefill.kimi-k3.1-pro | pass | 0.9987 | 0.22% (c1-chunk16384-pf0) | 1 | 2 |
| moe-gemm2.a8w4.kimi-k3.1-pro | pass | 1.0013 | 0.29% (c1-decode-ep1-m256) | 1 | 3 |
| moe-reduce.bf16.deepseek-v4.1-flash | pass | 1.0034 | 1.30% (c1-m1536) | 1 | 4 |
| moe-stage1.a4w4.qwen3.8-flash-next | pass | 0.9987 | 1.07% (c1-m4) | 1 | 4 |
| moe-stage2.a4w4.minimax-m3.1-flash | pass | 0.9922 | 1.56% (c1-m256) | 1 | 4 |
| moe-stage2.a4w4.qwen3.8-flash-next | pass | 0.9978 | 1.29% (c1-m4) | 1 | 4 |
| moe.a16w4.minimax-m3.1-flash | pass | 0.9965 | 0.81% (c1-m256) | 1 | 4 |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | pass | 0.9976 | 0.75% (c1-b464-kv1) | 1 | 6 |
| rmsnorm.bf16.deepseek-v4.1-flash | pass | 1.0145 | 2.23% (c1-m6144) | 1 | 4 |
| rmsnorm.bf16.kimi-k3.1-pro | pass | 1.0079 | 5.92% (c2-m16384) | 1 | 12 |
| topk.f32.decode.kimi-k3.1-pro | pass | 0.9995 | 0.24% (c1-m64) | 1 | 4 |
| topk.f32.prefill.deepseek-v4.1-flash | pass | 1.0008 | 0.11% (c1-m16384) | 1 | 4 |
| topk.f32.prefill.kimi-k3.1-pro | pass | 0.9818 | 6.45% (c1-m16384) | 1 | 4 |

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

## Retired in 0.2.0 P0

These tasks are not in the 0.2.0 catalog (owner decision 80); their directories are under `heldback/tasks/` with their evidence.

- `moe-gemm2.a8w4.deepseek-v4.1-flash`: zero-reach: no served configuration produces E=48/N=288 (aiter fused_moe runs flydsl_moe_stage1/2 at E=48/N=2304 or E=384/N=288, not mxmoe mxfp4_moe_gemm2).
- `moe.a16w4.muse-spark-open`: zero-reach: Muse Spark Open serves E=64/N=4096/topk=8 (SGLang muse_moe_gemm), not the task's E=64/N=1024/topk=1.
- `moe-stage1.a4w4.muse-spark-open`: zero-reach: SGLang TP4EP4 serves E=64/N=4096/topk=8 via muse_moe_gemm, not E=64/N=1024/topk=1.
- `moe-stage2.a4w4.muse-spark-open`: zero-reach: SGLang TP4EP4 serves E=64/N=4096/topk=8 via muse_moe_gemm; the task's E=8/N=8192 and E=64/N=4096/topk=2/expand=8 shapes are served by no configuration.
- `topk.f32.decode.deepseek-v4.1-flash`: zero-reach: vLLM DP8 per-rank decode M is 192-768 (max 1152 at TP1/DP2); the task's M 1536-16384 are global CONC, and the decode entry now routes to top_k_per_row_decode.
- `rmsnorm.bf16.qwen3.8-flash-next`: replaced: Qwen4ExpModel deletes model.norm and input/post_attention_layernorm; production has no standalone RMSNorm call to benchmark.

## Not in 0.2.0 (0.1.0 families)

0.2.0 ships the five-family catalog (owner decision 80). The 34 tasks of the other four 0.1.0 families are out of `tasks/`: their directories are under `legacy/0.1.0/tasks/` and the 0.1.0 release reproduces from its tag.

- GLM-5.3 (12): `add-rmsnorm.bf16.glm-5.3`, `gemm.bf16.glm-5.3`, `gemm.fp8-b128.glm-5.3`, `indexer.fp8.prefill.glm-5.3`, `mla-sparse.fp8.decode.glm-5.3`, `mla-sparse.fp8.prefill.glm-5.3`, `moe-gemm2.a4w4.glm-5.3`, `moe-stage1.a4w4.glm-5.3`, `moe-stage2.a4w4.glm-5.3`, `rmsnorm.bf16.glm-5.3`, `topk.f32.decode.glm-5.3`, `topk.f32.prefill.glm-5.3`
- GLM-5.3-Flash (9): `gated-rmsnorm.bf16.glm-5.3-flash`, `gemm.bf16.glm-5.3-flash`, `gemm.fp8-b128.glm-5.3-flash`, `indexer.fp8.prefill.glm-5.3-flash`, `kda.bf16.decode.glm-5.3-flash`, `mla-sparse.fp8.decode.glm-5.3-flash`, `mla-sparse.fp8.prefill.glm-5.3-flash`, `rmsnorm.bf16.glm-5.3-flash`, `topk-kpool.f32.glm-5.3-flash`
- Hy4-flash (8): `bmm.bf16.hy4-flash`, `gemm.bf16.hy4-flash`, `indexer.bf16.decode.hy4-flash`, `mla-sparse.bf16.decode.hy4-flash`, `mla-sparse.bf16.prefill.hy4-flash`, `moe.a16w16.hy4-flash`, `rmsnorm.bf16.hy4-flash`, `topk.f32.hy4-flash`
- MiMo-V2.6-Flash (5): `add-rmsnorm.bf16.mimo-v2.6-flash`, `gemm.bf16.mimo-v2.6-flash`, `gemm.fp8-b128.mimo-v2.6-flash`, `moe.a8w4.mimo-v2.6-flash`, `rmsnorm-fp8group.bf16.mimo-v2.6-flash`
