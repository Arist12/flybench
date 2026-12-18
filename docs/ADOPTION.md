# Adoption coverage

Generated from `tasks/` (`flybench report --write`): the served shapes a direct-upstream task does not time because production sends the op to another backend there (`starter.production_reach` is not `production`; RULES D14, owner decision 93). The task's editable kernel is not the code production runs at these shapes, so they stay in `task.json` `shapes.excluded` with their production dispatch, their reason and an adoption pointer, and belong to adoption coverage: a 0.3.0 adoption task scores a new kernel and its dispatch against production's kernel at the recorded served configuration and dispatch (owner decision 87).

44 excluded served shapes carry their production dispatch below; 2 more are excluded without a recorded dispatch (a later section).

| model | kernel family | production backend | shapes | tasks |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash | gemm | hipblaslt | 4 | gemm.bf16.deepseek-v4.1-flash |
| Kimi-K3.1-Pro | gemm | asm | 2 | gemm.bf16.kimi-k3.1-pro |
| Kimi-K3.1-Pro | gemm | flydsl | 1 | gemm.bf16.kimi-k3.1-pro |
| Kimi-K3.1-Pro | gemm | hipblaslt | 27 | gemm.bf16.kimi-k3.1-pro |
| Kimi-K3.1-Pro | gemm | triton | 3 | gemm.bf16.kimi-k3.1-pro |
| Kimi-K3.1-Pro | indexer | hip | 1 | topk.f32.prefill.kimi-k3.1-pro |
| Kimi-K3.1-Pro | moe | opus | 1 | moe-gemm2.a8w4.kimi-k3.1-pro |
| Qwen3.8-Flash-Next | gemm | hipblaslt | 5 | gemm.bf16.qwen3.8-flash-next |

## gemm.bf16.deepseek-v4.1-flash

| shape | production backend | dispatched kernel | tuned row | served configurations |
|---|---|---|---|---|
| c1-m1536 | hipblaslt | `F.linear (hipBLASLt)` | default | atom-tp8ep1, vllm-tp8ep1 |
| c1-m16384 | hipblaslt | `F.linear (hipBLASLt)` | default | atom-tp8ep1, vllm-tp8ep1 |
| c1-m3072 | hipblaslt | `F.linear (hipBLASLt)` | default | atom-tp8ep1, vllm-tp8ep1 |
| c1-m6144 | hipblaslt | `F.linear (hipBLASLt)` | default | atom-tp8ep1, vllm-tp8ep1 |

## gemm.bf16.kimi-k3.1-pro

| shape | production backend | dispatched kernel | tuned row | served configurations |
|---|---|---|---|---|
| c10-m1536 | hipblaslt | `F.linear (hipBLASLt)` | exact (tuned at M=1536) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c10-m16384 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c11-m1536 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c11-m16384 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c11-m256 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c11-m64 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c13-m1536 | hipblaslt | `F.linear (hipBLASLt)` | padded-coarse (tuned at M=2048) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c13-m16384 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c14-m1536 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c14-m16384 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c14-m256 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c14-m64 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c15-m1536 | hipblaslt | `F.linear (hipBLASLt)` | exact (tuned at M=1536) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c15-m16384 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c18-m1536 | hipblaslt | `F.linear (hipBLASLt)` | exact (tuned at M=1536) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c18-m16384 | asm | `_ZN5aiter24bf16gemm_bf16_tn_256x256E` | padded-coarse (tuned at M=8192) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c18-m256 | triton | `auto` | exact (tuned at M=256) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c18-m64 | triton | `auto` | exact (tuned at M=64) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c19-m1536 | hipblaslt | `F.linear (hipBLASLt)` | padded-coarse (tuned at M=2048) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c19-m64 | flydsl | `flydsl_hgemm_abf16_wbf16_bf16_t64x96x128x3_ks1_w2x2x1_bias0_k...` | exact (tuned at M=64) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c21-m1536 | hipblaslt | `F.linear (hipBLASLt)` | padded-coarse (tuned at M=2048) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c21-m16384 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c22-m1536 | hipblaslt | `F.linear (hipBLASLt)` | padded-coarse (tuned at M=2048) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c22-m16384 | asm | `_ZN5aiter24bf16gemm_bf16_tn_256x256E` | exact (tuned at M=16384) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c22-m256 | hipblaslt | `F.linear (hipBLASLt)` | exact (tuned at M=256) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c23-m256 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-tp8ep1-dcp8 |
| c23-m64 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-tp8ep1-dcp8 |
| c26-m1536 | hipblaslt | `F.linear (hipBLASLt)` | padded-coarse (tuned at M=2048) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c26-m16384 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c26-m64 | triton | `auto` | exact (tuned at M=64) | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |
| c9-m1536 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8 |
| c9-m256 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8 |
| c9-m64 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8 |

## gemm.bf16.qwen3.8-flash-next

| shape | production backend | dispatched kernel | tuned row | served configurations |
|---|---|---|---|---|
| c1-m320 | hipblaslt | `torch.matmul (hipBLASLt)` | default | sglang-tp1ep1-fp4, sglang-tp1ep1-fp8 |
| c1-m4 | hipblaslt | `torch.matmul (hipBLASLt)` | default | sglang-tp1ep1-fp4, sglang-tp1ep1-fp8 |
| c1-m48 | hipblaslt | `torch.matmul (hipBLASLt)` | default | sglang-tp1ep1-fp4, sglang-tp1ep1-fp8 |
| c2-m16384 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-tp1ep1-fp4, sglang-tp1ep1-fp8 |
| c3-m16384 | hipblaslt | `F.linear (hipBLASLt)` | default | sglang-tp1ep1-fp4, sglang-tp1ep1-fp8 |

## moe-gemm2.a8w4.kimi-k3.1-pro

| shape | production backend | dispatched kernel | tuned row | served configurations |
|---|---|---|---|---|
| c1-decode-ep1-m1536 | opus | `opus_moe2_layout_afp8_wfp4_fp8_t64x256x256_sbm64_rbn3584` | token-2048 | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |

## topk.f32.prefill.kimi-k3.1-pro

| shape | production backend | dispatched kernel | tuned row | served configurations |
|---|---|---|---|---|
| c1-m64 | hip | `top_k_per_row_prefill_sampled` | dispatched | sglang-disagg-tp8ep1-dcp8, sglang-tp8ep1-dcp1, sglang-tp8ep1-dcp8, vllm-agg-tp8ep1, vllm-pd-tp8ep8-to-tp8ep1 |

Each shape's full production dispatch is in its task's `task.json` `shapes.excluded`; its served configurations (engine, TP/EP, recipe, M range, engine and aiter commits) are in `shapes.served`.

## Excluded without a recorded dispatch

These served shapes of direct-upstream tasks were excluded because production runs another kernel at them, before the 0.2.0 provenance records existed: their production dispatch and served configurations must be captured before an adoption task is built on them.

| task | shape | kernel family | recorded reason |
|---|---|---|---|
| hc-mix.bf16.qwen3.8-flash-next | c1-m16384 | hyper-connection | production runs a different mix at this row count (SGLang 08e2fbd5's torch.compile mix is pending below 2,048 rows and its prefill mix is a different kernel); its hcnorm-sglang-08e2fbd5 external environment is not in the release image, and the task's FlyDSL hc_mix is not what production serves there |
| hc-mix.bf16.qwen3.8-flash-next | c1-m320 | hyper-connection | production runs a different mix at this row count (SGLang 08e2fbd5's torch.compile mix is pending below 2,048 rows); its hcnorm-sglang-08e2fbd5 external environment is not in the release image, and the task's FlyDSL hc_mix is not what production serves there |
