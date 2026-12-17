# Catalog

Generated from `tasks/` (`flybench report --write`). Each task's page: `flybench show TASK --summary`. Starting code: `upstream` is the FlyDSL kernel upstream ships for the op; `adoption` is a plain FlyDSL kernel written for flybench where upstream has none. A realigned 0.2.0 task states whether a win is a direct upstream diff or an adoption.

| task | starting code | timed | range | where it runs | bars |
|---|---|---|---|---|---|
| add-rmsnorm.bf16.kimi-k3.1-pro | adoption | 4 | M 64-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 3; HIP: 1 |
| bmm.mxfp8.deepseek-v4.1-flash | direct upstream diff | 12 | M 1536-16384 | 1 model, 6 deployments (ATOM, SGLang, vLLM) | FlyDSL (production): 12 |
| gated-rmsnorm.bf16.muse-spark-open | adoption | 4 | T 224-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 4 |
| gdn.bf16.decode.qwen3.8-flash-next | adoption | 3 | T 4 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 2; Triton: 1 |
| gdn.bf16.prefill.qwen3.8-flash-next | adoption | 1 | - | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 1 |
| gemm.bf16.deepseek-v4.1-flash | direct upstream diff | 8 | M 1536-16384 | 1 model, 3 deployments (ATOM, vLLM) | FlyDSL (production): 4; hipBLASLt: 4 |
| gemm.bf16.kimi-k3.1-pro | direct upstream diff | 48 | M 64-16384 | 1 model, 4 deployments (SGLang, vLLM) | FlyDSL (production): 16; FlyDSL (starting code): 7; Triton: 3; hipBLASLt: 22 |
| gemm.bf16.qwen3.8-flash-next | direct upstream diff | 11 | M 4-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 6; hipBLASLt: 5 |
| gemm.fp8-b128.qwen3.8-flash-next | adoption | 16 | M 4-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 6; CK: 10 |
| gemm.mxfp8.deepseek-v4.1-flash | adoption | 16 | M 1536-16384 | 1 model, 2 deployments (ATOM, vLLM) | FlyDSL (starting code): 10; Triton: 6 |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | adoption | 6 | M 8-256 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 6 |
| gqa-blocksparse.bf16-nvfp4.prefill.minimax-m3.1-flash | adoption | 2 | M 16384 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 2 |
| gqa-sparse.bf16-fp8.decode.qwen3.8-flash-next | direct upstream diff | 4 | M 4-48 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 2; FlyDSL (starting code): 2 |
| gqa-sparse.bf16-fp8.prefill.qwen3.8-flash-next | adoption | 2 | M 16384 | 1 model, 1 deployment (SGLang) | Triton: 2 |
| gqa.bf16-fp8.prefill.muse-spark-open | adoption | 2 | - | 1 model, 1 deployment (SGLang) | Triton: 2 |
| hc-mix.bf16.qwen3.8-flash-next | direct upstream diff | 2 | M 4-48 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 2 |
| indexer.bf16.decode.qwen3.8-flash-next | adoption | 3 | - | 1 model, 1 deployment (SGLang) | HIP: 3 |
| indexer.bf16.prefill.qwen3.8-flash-next | adoption | 4 | - | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 4 |
| indexer.fp8.prefill.kimi-k3.1-pro | direct upstream diff | 4 | M 64-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 3; FlyDSL (starting code): 1 |
| mhc.bf16.prefill.deepseek-v4.1-flash | adoption | 4 | M 1536-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 4 |
| mla-sparse-swa.bf16-fp8-b64.decode.deepseek-v4.1-flash | adoption | 6 | S 142016-549504 | 1 model, 2 deployments (SGLang, vLLM) | Triton: 6 |
| mla-sparse-swa.bf16-fp8-b64.prefill.deepseek-v4.1-flash | adoption | 2 | S 65536 | 1 model, 2 deployments (SGLang, vLLM) | Triton: 2 |
| mla-sparse.bf16-fp8-b128.decode.kimi-k3.1-pro | adoption | 6 | M 64-1536 | 1 model, 1 deployment (vLLM) | Triton: 6 |
| mla-sparse.bf16-fp8-b128.prefill.kimi-k3.1-pro | direct upstream diff | 2 | M 16384 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 2 |
| moe-gemm2.a8w4.kimi-k3.1-pro | direct upstream diff | 3 | M 64-1536 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 2; FlyDSL (starting code): 1 |
| moe-reduce.bf16.deepseek-v4.1-flash | direct upstream diff | 4 | M 1536-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (production): 4 |
| moe-stage1.a4w4.qwen3.8-flash-next | direct upstream diff | 4 | M 4-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 2; FlyDSL (starting code): 2 |
| moe-stage2.a4w4.minimax-m3.1-flash | adoption | 4 | M 8-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 4 |
| moe-stage2.a4w4.qwen3.8-flash-next | direct upstream diff | 4 | M 4-16384 | 1 model, 1 deployment (SGLang) | FlyDSL (production): 1; FlyDSL (starting code): 3 |
| moe.a16w4.minimax-m3.1-flash | adoption | 4 | M 8-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 4 |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | adoption | 6 | M 224-464 | 1 model, 1 deployment (SGLang) | FlyDSL (starting code): 6 |
| rmsnorm.bf16.deepseek-v4.1-flash | adoption | 4 | M 1536-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 3; HIP: 1 |
| rmsnorm.bf16.kimi-k3.1-pro | adoption | 12 | M 64-16384 | 1 model, 1 deployment (vLLM) | FlyDSL (starting code): 9; HIP: 3 |
| topk.f32.decode.kimi-k3.1-pro | direct upstream diff | 4 | - | 1 model, 1 deployment (vLLM) | FlyDSL (production): 4 |
| topk.f32.prefill.deepseek-v4.1-flash | direct upstream diff | 4 | - | 1 model, 1 deployment (vLLM) | FlyDSL (production): 1; FlyDSL (starting code): 3 |
| topk.f32.prefill.kimi-k3.1-pro | direct upstream diff | 4 | - | 1 model, 1 deployment (vLLM) | FlyDSL (production): 3; HIP: 1 |

Deployments are (model, engine, configuration); a configuration's chunk-size and speculative-width variants count once.
