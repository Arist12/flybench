# Starting code faster than production

Generated from `tasks/` (`flybench report --write`): the 31 timed shapes where the task's FlyDSL starting code at its default launch was faster than the kernel production dispatches there when the bars were picked; on these shapes the starting code is the bar. A gain within the task's noise ([VALIDATION.md](VALIDATION.md)) is a tie; a larger one is a candidate routing change upstream.

![The starting code against production's kernel on 31 shapes](figures/opportunities.svg)

| task | shape | model (engine) | production kernel | library | production us | FlyDSL us | speedup |
|---|---|---|---|---|---|---|---|
| add-rmsnorm.bf16.kimi-k3.1-pro | c1-m1536 | Kimi-K3.1-Pro (vLLM) | `-` | - | 18.1 | 17.9 | 1.01x |
| gated-rmsnorm.bf16.muse-spark-open | c1-m224 | Muse Spark Open (SGLang) | `-` | - | 3.7 | 3.7 | 1.00x |
| gated-rmsnorm.bf16.muse-spark-open | c1-m288 | Muse Spark Open (SGLang) | `-` | - | 3.7 | 3.7 | 1.01x |
| gated-rmsnorm.bf16.muse-spark-open | c1-m464 | Muse Spark Open (SGLang) | `-` | - | 3.8 | 3.7 | 1.02x |
| gemm.bf16.kimi-k3.1-pro | c18-m16384 | Kimi-K3.1-Pro (vLLM) | `_ZN5aiter24bf16gemm_bf16_tn_256x256E` | asm | 277.8 | 277.6 | 1.00x |
| gemm.fp8-b128.qwen3.8-flash-next | c1-m320 | Qwen3.8-Flash-Next (SGLang) | `gemm_a8w8_blockscale_ck` | ck | 77.5 | 34.9 | 2.22x |
| gemm.fp8-b128.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.gemm_a8w...` | triton | 3668.2 | 638.0 | 5.75x |
| gemm.fp8-b128.qwen3.8-flash-next | c2-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.gemm_a8w...` | triton | 1381.4 | 233.1 | 5.93x |
| gemm.fp8-b128.qwen3.8-flash-next | c3-m320 | Qwen3.8-Flash-Next (SGLang) | `gemm_a8w8_blockscale_ck` | ck | 68.4 | 34.7 | 1.97x |
| gemm.fp8-b128.qwen3.8-flash-next | c3-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.gemm_a8w...` | triton | 2975.4 | 501.2 | 5.94x |
| gemm.fp8-b128.qwen3.8-flash-next | c4-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.gemm_a8w...` | triton | 146.5 | 36.2 | 4.05x |
| moe-stage1.a4w4.qwen3.8-flash-next | c1-m4 | Qwen3.8-Flash-Next (SGLang) | `flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2` | flydsl | 18.3 | 18.3 | 1.00x |
| moe-stage1.a4w4.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `flydsl_moe1_afp4_wfp4_bf16_t64x128x256_w4_bnt0` | flydsl | 805.1 | 804.5 | 1.00x |
| moe-stage2.a4w4.minimax-m3.1-flash | c1-m8 | MiniMax-M3.1-Flash (vLLM) | `flydsl_moe2_abf16_wfp4_bf16_t16x128x256_atomic_bnt2_sh32x...` | flydsl | 21.2 | 20.3 | 1.04x |
| moe-stage2.a4w4.minimax-m3.1-flash | c1-m256 | MiniMax-M3.1-Flash (vLLM) | `flydsl_moe2_layout_afp4_wfp4_bf16_t16x128x128_atomic_nt_s...` | flydsl | 63.2 | 61.2 | 1.03x |
| moe-stage2.a4w4.minimax-m3.1-flash | c1-m16384 | MiniMax-M3.1-Flash (vLLM) | `flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x256_scatter_sb...` | flydsl | 694.7 | 689.5 | 1.01x |
| moe-stage2.a4w4.qwen3.8-flash-next | c1-m48 | Qwen3.8-Flash-Next (SGLang) | `flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2` | flydsl | 62.3 | 62.3 | 1.00x |
| moe-stage2.a4w4.qwen3.8-flash-next | c1-m320 | Qwen3.8-Flash-Next (SGLang) | `flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2` | flydsl | 99.2 | 98.7 | 1.01x |
| moe-stage2.a4w4.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `flydsl_moe2_afp4_wfp4_bf16_t64x128x256_atomic` | flydsl | 855.0 | 852.8 | 1.00x |
| rmsnorm.bf16.deepseek-v4.1-flash | c1-m1536 | DeepSeek-V4.1-Flash (vLLM) | `-` | - | 8.7 | 8.5 | 1.03x |
| rmsnorm.bf16.deepseek-v4.1-flash | c1-m3072 | DeepSeek-V4.1-Flash (vLLM) | `-` | - | 14.7 | 13.9 | 1.05x |
| rmsnorm.bf16.deepseek-v4.1-flash | c1-m6144 | DeepSeek-V4.1-Flash (vLLM) | `-` | - | 23.4 | 23.4 | 1.00x |
| rmsnorm.bf16.kimi-k3.1-pro | c1-m64 | Kimi-K3.1-Pro (vLLM) | `-` | - | 3.7 | 3.6 | 1.02x |
| rmsnorm.bf16.kimi-k3.1-pro | c1-m256 | Kimi-K3.1-Pro (vLLM) | `-` | - | 3.9 | 3.7 | 1.05x |
| rmsnorm.bf16.kimi-k3.1-pro | c1-m1536 | Kimi-K3.1-Pro (vLLM) | `-` | - | 6.9 | 6.6 | 1.03x |
| rmsnorm.bf16.kimi-k3.1-pro | c2-m64 | Kimi-K3.1-Pro (vLLM) | `-` | - | 3.6 | 3.6 | 1.01x |
| rmsnorm.bf16.kimi-k3.1-pro | c2-m256 | Kimi-K3.1-Pro (vLLM) | `-` | - | 3.6 | 3.6 | 1.03x |
| rmsnorm.bf16.kimi-k3.1-pro | c2-m1536 | Kimi-K3.1-Pro (vLLM) | `-` | - | 11.9 | 4.6 | 2.61x |
| rmsnorm.bf16.kimi-k3.1-pro | c3-m64 | Kimi-K3.1-Pro (vLLM) | `-` | - | 8.3 | 3.6 | 2.31x |
| rmsnorm.bf16.kimi-k3.1-pro | c3-m256 | Kimi-K3.1-Pro (vLLM) | `-` | - | 3.7 | 3.6 | 1.03x |
| rmsnorm.bf16.kimi-k3.1-pro | c3-m1536 | Kimi-K3.1-Pro (vLLM) | `-` | - | 3.8 | 3.7 | 1.02x |
