# Catalog

Generated from `tasks/` (`flybench report --write`). Each task's page: `flybench show TASK --summary`.

| task | starting code | timing | timed | range | where it runs | bars |
|---|---|---|---|---|---|---|
| add-rmsnorm.bf16.prefill | upstream | fresh-eager | 7 | M 373-32768 | 3 models, 8 deployments (sglang, vllm) | HIP: 7 |
| bmm.mxfp8.decode | upstream | cold-graph | 8 | M 5-1152 | 1 model, 5 deployments (vllm) | FlyDSL (production): 3; FlyDSL (starting code): 5 |
| bmm.mxfp8.prefill | upstream | cold-eager | 7 | M 1-2094 | 1 model, 2 deployments (vllm) | FlyDSL (production): 2; FlyDSL (upstream main): 1; FlyDSL (starting code): 4 |
| gemm.bf16.decode | upstream | cold-graph | 12 | M 2-100 | 7 models, 17 deployments (sglang, vllm) | FlyDSL (production): 4; FlyDSL (starting code): 1; hipBLASLt: 7 |
| gemm.bf16.prefill | upstream | cold-eager | 8 | M 448-32768 | 4 models, 8 deployments (sglang, vllm) | FlyDSL (production): 6; FlyDSL (starting code): 2 |
| gemm.fp8-b128.decode | upstream | cold-graph | 12 | M 1-32 | 4 models, 8 deployments (sglang, vllm) | CK: 10; Triton: 2 |
| gemm.fp8-b128.prefill | upstream | cold-eager | 12 | M 48-32768 | 3 models, 9 deployments (sglang, vllm) | FlyDSL (production): 3; FlyDSL (starting code): 6; CK: 3 |
| gemm.fp8-ptpc.prefill | upstream | cold-eager | 4 | M 448-14208 | 1 model, 2 deployments (sglang) | FlyDSL (production): 3; FlyDSL (starting code): 1 |
| gemm.mxfp8.prefill | upstream | cold-eager | 12 | M 1920-32768 | 1 model, 9 deployments (atom, sglang, vllm) | FlyDSL (production): 1; FlyDSL (starting code): 11 |
| indexer.fp8.decode | upstream | cold-graph | 7 | - | 2 models, 3 deployments (sglang) | Triton: 7 |
| indexer.fp8.prefill | upstream | cold-eager | 10 | M 373-8192 | 3 models, 7 deployments (sglang, vllm) | FlyDSL (starting code): 5; Triton: 5 |
| mla.bf16.prefill | adoption | cold-eager | 10 | M 85-4096 | 1 model, 1 deployment (vllm) | HIP: 10 |
| moe-gemm1.a4w4.decode | upstream | cold-graph | 8 | M 5-40 | 3 models, 3 deployments (sglang, vllm) | FlyDSL (production): 8 |
| moe-gemm1.a4w4.prefill | upstream | cold-eager | 4 | M 64-8192 | 2 models, 2 deployments (vllm) | FlyDSL (production): 3; FlyDSL (starting code): 1 |
| moe-gemm2.a4w4.decode | upstream | cold-graph | 8 | M 5-240 | 3 models, 3 deployments (sglang, vllm) | FlyDSL (production): 8 |
| moe-gemm2.a4w4.prefill | upstream | cold-eager | 9 | M 128-32768 | 4 models, 5 deployments (sglang, vllm) | FlyDSL (production): 8; FlyDSL (starting code): 1 |
| moe-gemm2.a8w4.decode | upstream | cold-graph | 6 | M 1-24 | 2 models, 2 deployments (sglang, vllm) | FlyDSL (production): 5; FlyDSL (starting code): 1 |
| moe-gemm2.a8w4.prefill | upstream | cold-eager | 10 | M 64-32768 | 4 models, 10 deployments (sglang, vllm) | FlyDSL (production): 6; FlyDSL (starting code): 3; HIP: 1 |
| moe-reduce.bf16.prefill | upstream | fresh-eager | 8 | M 2112-32768 | 5 models, 6 deployments (sglang, vllm) | FlyDSL (production): 3; FlyDSL (upstream main): 1; FlyDSL (starting code): 4 |
| moe-stage1.a4w4.decode | upstream | cold-graph | 8 | M 6-100 | 3 models, 3 deployments (sglang, vllm) | FlyDSL (production): 8 |
| moe-stage1.a4w4.prefill | upstream | cold-eager | 8 | M 128-32768 | 5 models, 7 deployments (sglang, vllm) | FlyDSL (production): 8 |
| moe-stage1.a8w4.decode | upstream | cold-graph | 8 | M 1-96 | 2 models, 3 deployments (sglang, vllm) | FlyDSL (production): 4; FlyDSL (starting code): 2; HIP: 2 |
| moe-stage1.a8w4.prefill | upstream | cold-eager | 12 | M 64-16384 | 2 models, 8 deployments (sglang, vllm) | FlyDSL (production): 8; FlyDSL (starting code): 3; HIP: 1 |
| moe-stage2.a4w4.decode | upstream | cold-graph | 8 | M 6-320 | 2 models, 2 deployments (sglang) | FlyDSL (production): 8 |
| moe.a16w4.decode | upstream | cold-graph | 4 | M 1-12 | 1 model, 1 deployment (sglang) | asm: 4 |
| moe.fp8-b128.decode | adoption | cold-graph | 8 | M 1-72 | 3 models, 6 deployments (sglang, vllm) | FlyDSL (starting code): 3; CK: 3; asm: 2 |
| moe.fp8-b32.decode | adoption | cold-graph | 4 | M 4-32 | 1 model, 1 deployment (vllm) | Triton: 4 |
| mono.dsv41-vllm-layer.decode | upstream | cold-graph | 12 | S 6-48 | 1 model, 3 deployments (vllm) | FlyDSL (production): 12 |
| mono.glm53-sgl-layer.decode | upstream | cold-graph | 12 | S 4-8 | 1 model, 2 deployments (sglang) | FlyDSL (production): 2; FlyDSL (upstream main): 2; FlyDSL (starting code): 8 |
| paged-attn.bf16.decode | adoption | cold-graph | 8 | M 1-8 | 1 model, 1 deployment (sglang) | FlyDSL (starting code): 6; HIP: 2 |
| rmsnorm.bf16.prefill | upstream | fresh-eager | 7 | M 2936-32768 | 5 models, 15 deployments (atom, sglang, vllm) | FlyDSL (starting code): 5; HIP: 2 |
| topk.f32.decode | upstream | fresh-eager | 4 | - | 1 model, 2 deployments (vllm) | FlyDSL (production): 4 |
| topk.f32.prefill | upstream | fresh-eager | 4 | - | 1 model, 2 deployments (vllm) | FlyDSL (production): 4 |

Deployments are (model, engine, configuration); a configuration's chunk-size and speculative-width variants count once.
