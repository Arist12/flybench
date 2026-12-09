# Catalog

Generated from `tasks/` (`flybench report --write`). Each task's page: `flybench show TASK --summary`. Starting code: `upstream` is the FlyDSL kernel upstream ships for the op; `adoption` is a plain FlyDSL kernel written for flybench where upstream has none.

| task | starting code | timed | range | where it runs | bars |
|---|---|---|---|---|---|
| add-rmsnorm.bf16.glm-5.3 | upstream | 4 | M 24-32768 | 1 model, 1 deployment (SGLang) | HIP: 4 |
| add-rmsnorm.bf16.kimi-k3.1-pro | upstream | 4 | M 64-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 1; HIP: 3 |
| add-rmsnorm.bf16.mimo-v2.6-flash | upstream | 4 | M 1-16384 | 1 model, 1 deployment (vLLM) | HIP: 4 |
| bmm.bf16.hy4-flash | adoption | 12 | M 6-8192 | 1 model, 1 deployment (vLLM) | hipBLASLt: 12 |
| bmm.mxfp8.deepseek-v4.1-flash | upstream | 12 | M 1536-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 1; FlyDSL (starting code): 11 |
| gated-rmsnorm.bf16.glm-5.3-flash | adoption | 4 | T 6-8192 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 4 |
| gated-rmsnorm.bf16.muse-spark-open | adoption | 4 | T 224-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 4 |
| gdn.bf16.decode.qwen3.8-flash-next | upstream | 3 | T 4 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 2; Triton: 1 |
| gdn.bf16.prefill.qwen3.8-flash-next | upstream | 1 | - | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 1 |
| gemm.bf16.deepseek-v4.1-flash | upstream | 8 | M 1536-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 4; hipBLASLt: 4 |
| gemm.bf16.glm-5.3 | upstream | 12 | M 24-32768 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 6; FlyDSL (starting code): 2; hipBLASLt: 4 |
| gemm.bf16.glm-5.3-flash | upstream | 4 | M 6-8192 | 1 model, 1 deployment (SGLang) | hipBLASLt: 4 |
| gemm.bf16.hy4-flash | upstream | 56 | M 6-8192 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 3; FlyDSL (starting code): 5; Triton: 3; hipBLASLt: 45 |
| gemm.bf16.kimi-k3.1-pro | upstream | 51 | M 64-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 42; FlyDSL (starting code): 9 |
| gemm.bf16.mimo-v2.6-flash | upstream | 4 | M 1-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 2; hipBLASLt: 2 |
| gemm.bf16.qwen3.8-flash-next | upstream | 11 | M 4-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 3; FlyDSL (starting code): 6; hipBLASLt: 2 |
| gemm.fp8-b128.glm-5.3 | upstream | 28 | M 24-32768 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 6; CK: 22 |
| gemm.fp8-b128.glm-5.3-flash | upstream | 36 | M 6-8192 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 7; CK: 27; asm: 2 |
| gemm.fp8-b128.mimo-v2.6-flash | upstream | 4 | M 1-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 2; CK: 2 |
| gemm.fp8-b128.qwen3.8-flash-next | upstream | 16 | M 4-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 6; CK: 10 |
| gemm.mxfp8.deepseek-v4.1-flash | upstream | 20 | M 1536-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 11; Triton: 9 |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | upstream | 6 | M 8-256 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 6 |
| gqa-blocksparse.bf16-nvfp4.prefill.minimax-m3.1-flash | upstream | 2 | M 16384 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 2 |
| gqa-sparse.bf16-fp8.decode.qwen3.8-flash-next | upstream | 4 | M 4-48 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 4 |
| gqa-sparse.bf16-fp8.prefill.qwen3.8-flash-next | upstream | 2 | M 16384 | 1 model, 1 deployment (SGLang) | Triton: 2 |
| gqa.bf16-fp8.prefill.muse-spark-open | adoption | 2 | - | 1 model, 1 deployment (SGLang) | Triton: 2 |
| hc-mix.bf16.qwen3.8-flash-next | upstream | 2 | M 4-48 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 2 |
| indexer.bf16.decode.hy4-flash | upstream | 4 | M 6-8192 | 1 model, 1 deployment (vLLM) | Triton: 4 |
| indexer.bf16.decode.qwen3.8-flash-next | upstream | 3 | - | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 1; HIP: 2 |
| indexer.bf16.prefill.qwen3.8-flash-next | upstream | 4 | - | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 4 |
| indexer.fp8.prefill.glm-5.3 | upstream | 4 | M 24-32768 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 4 |
| indexer.fp8.prefill.glm-5.3-flash | upstream | 4 | M 6-8192 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 4 |
| indexer.fp8.prefill.kimi-k3.1-pro | upstream | 4 | M 64-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 3; Triton: 1 |
| kda.bf16.decode.glm-5.3-flash | adoption | 3 | T 6 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 3 |
| mhc.bf16.prefill.deepseek-v4.1-flash | upstream | 4 | M 1536-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 3; HIP: 1 |
| mla-sparse-swa.bf16-fp8-b64.decode.deepseek-v4.1-flash | adoption | 6 | S 142016-549504 | 1 model, 1 deployment (vLLM) | Triton: 6 |
| mla-sparse-swa.bf16-fp8-b64.prefill.deepseek-v4.1-flash | adoption | 2 | S 65536 | 1 model, 1 deployment (vLLM) | Triton: 2 |
| mla-sparse.bf16-fp8-b128.decode.kimi-k3.1-pro | upstream | 6 | M 64-1536 | 1 model, 1 deployment (vLLM) | Triton: 6 |
| mla-sparse.bf16-fp8-b128.prefill.kimi-k3.1-pro | upstream | 2 | M 16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 2 |
| mla-sparse.bf16.decode.hy4-flash | adoption | 12 | M 6-24 | 1 model, 1 deployment (vLLM) | Triton: 12 |
| mla-sparse.bf16.prefill.hy4-flash | adoption | 4 | M 3328-8192 | 1 model, 1 deployment (vLLM) | Triton: 4 |
| mla-sparse.fp8.decode.glm-5.3 | adoption | 6 | M 24-120 | 1 model, 1 deployment (SGLang) | HIP: 6 |
| mla-sparse.fp8.decode.glm-5.3-flash | adoption | 6 | M 6-288 | 1 model, 1 deployment (SGLang) | HIP: 6 |
| mla-sparse.fp8.prefill.glm-5.3 | adoption | 2 | M 32768 | 1 model, 1 deployment (SGLang) | HIP: 2 |
| mla-sparse.fp8.prefill.glm-5.3-flash | adoption | 2 | M 8192 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 1; HIP: 1 |
| moe-gemm2.a4w4.glm-5.3 | upstream | 4 | M 24-32768 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 2; FlyDSL (starting code): 2 |
| moe-gemm2.a8w4.deepseek-v4.1-flash | upstream | 4 | M 1536-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 4 |
| moe-gemm2.a8w4.kimi-k3.1-pro | upstream | 4 | M 64-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 4 |
| moe-reduce.bf16.deepseek-v4.1-flash | upstream | 4 | M 1536-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 4 |
| moe-stage1.a4w4.glm-5.3 | upstream | 9 | M 24-120 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 2; FlyDSL (starting code): 7 |
| moe-stage1.a4w4.muse-spark-open | upstream | 4 | M 224-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 4 |
| moe-stage1.a4w4.qwen3.8-flash-next | upstream | 4 | M 4-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 2; FlyDSL (starting code): 2 |
| moe-stage2.a4w4.glm-5.3 | upstream | 4 | M 24-32768 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 4 |
| moe-stage2.a4w4.minimax-m3.1-flash | upstream | 4 | M 8-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 1; FlyDSL (starting code): 3 |
| moe-stage2.a4w4.muse-spark-open | upstream | 8 | M 224-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 1; FlyDSL (starting code): 7 |
| moe-stage2.a4w4.qwen3.8-flash-next | upstream | 4 | M 4-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 1; FlyDSL (starting code): 3 |
| moe.a16w16.hy4-flash | upstream | 4 | M 6-8192 | 1 model, 1 deployment (vLLM) | CK: 4 |
| moe.a16w4.minimax-m3.1-flash | upstream | 4 | M 8-16384 | 1 model, 1 deployment (vLLM) | CK: 4 |
| moe.a16w4.muse-spark-open | upstream | 4 | M 224-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 4 |
| moe.a8w4.mimo-v2.6-flash | upstream | 4 | M 1-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 2; FlyDSL (starting code): 2 |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | adoption | 6 | M 224-464 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 6 |
| rmsnorm-fp8group.bf16.mimo-v2.6-flash | adoption | 4 | M 1-16384 | 1 model, 1 deployment (vLLM) | Triton: 4 |
| rmsnorm.bf16.deepseek-v4.1-flash | upstream | 4 | M 1536-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 3; HIP: 1 |
| rmsnorm.bf16.glm-5.3 | upstream | 4 | M 24-32768 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 1; HIP: 3 |
| rmsnorm.bf16.glm-5.3-flash | upstream | 12 | M 6-8192 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 9; HIP: 3 |
| rmsnorm.bf16.hy4-flash | upstream | 4 | M 6-8192 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 2; HIP: 2 |
| rmsnorm.bf16.kimi-k3.1-pro | upstream | 12 | M 64-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 4; HIP: 8 |
| rmsnorm.bf16.qwen3.8-flash-next | upstream | 4 | M 4-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 3; HIP: 1 |
| topk-kpool.f32.glm-5.3-flash | adoption | 14 | S 1-2 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 13; HIP: 1 |
| topk.f32.decode.deepseek-v4.1-flash | upstream | 4 | - | 1 model, 1 deployment (vLLM) | HIP: 4 |
| topk.f32.decode.glm-5.3 | upstream | 3 | - | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 2; HIP: 1 |
| topk.f32.decode.kimi-k3.1-pro | upstream | 4 | - | 1 model, 1 deployment (vLLM) | HIP: 4 |
| topk.f32.hy4-flash | adoption | 4 | M 6-8192 | 1 model, 1 deployment (vLLM) | asm: 4 |
| topk.f32.prefill.deepseek-v4.1-flash | upstream | 4 | - | 1 model, 1 deployment (vLLM) | HIP: 4 |
| topk.f32.prefill.glm-5.3 | upstream | 4 | - | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 4 |
| topk.f32.prefill.kimi-k3.1-pro | upstream | 4 | - | 1 model, 1 deployment (vLLM) | HIP: 4 |

Deployments are (model, engine, configuration); a configuration's chunk-size and speculative-width variants count once.
