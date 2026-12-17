# Starting code faster than production

Generated from `tasks/` (`flybench report --write`): the 73 timed shapes where the task's FlyDSL starting code at its default launch was faster than the kernel production dispatches there when the bars were picked; on these shapes the starting code is the bar. A gain within the task's noise ([VALIDATION.md](VALIDATION.md)) is a tie; a larger one is a candidate routing change upstream.

![The starting code against production's kernel on 73 shapes](figures/opportunities.svg)

| task | shape | model (engine) | production kernel | library | production us | FlyDSL us | speedup |
|---|---|---|---|---|---|---|---|
| add-rmsnorm.bf16.kimi-k3.1-pro | c1-m1536 | Kimi-K3.1-Pro (vLLM) | `-` | - | 18.1 | 17.9 | 1.01x |
| gated-rmsnorm.bf16.muse-spark-open | c1-m224 | Muse Spark Open (SGLang) | `-` | - | 3.7 | 3.7 | 1.00x |
| gated-rmsnorm.bf16.muse-spark-open | c1-m288 | Muse Spark Open (SGLang) | `-` | - | 3.7 | 3.7 | 1.01x |
| gated-rmsnorm.bf16.muse-spark-open | c1-m464 | Muse Spark Open (SGLang) | `-` | - | 3.8 | 3.7 | 1.02x |
| gated-rmsnorm.bf16.muse-spark-open | c1-m16384 | Muse Spark Open (SGLang) | `_rms_norm_gate_fwd_kernel` | triton | 57.7 | 29.8 | 1.94x |
| gdn.bf16.decode.qwen3.8-flash-next | c1-m4 | Qwen3.8-Flash-Next (SGLang) | `fused_recurrent_gated_delta_rule_packed_decode_kernel` | triton | 22.9 | 16.8 | 1.37x |
| gdn.bf16.decode.qwen3.8-flash-next | c1-m320 | Qwen3.8-Flash-Next (SGLang) | `fused_recurrent_gated_delta_rule_packed_decode_kernel` | triton | 882.4 | 805.1 | 1.10x |
| gdn.bf16.prefill.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `chunk_gated_delta_rule` | triton | 2106.8 | 819.9 | 2.57x |
| gemm.bf16.kimi-k3.1-pro | c10-m16384 | Kimi-K3.1-Pro (vLLM) | `F.linear (hipBLASLt)` | hipblaslt | 1269.9 | 1117.5 | 1.14x |
| gemm.bf16.kimi-k3.1-pro | c13-m16384 | Kimi-K3.1-Pro (vLLM) | `F.linear (hipBLASLt)` | hipblaslt | 517.0 | 446.0 | 1.16x |
| gemm.bf16.kimi-k3.1-pro | c18-m16384 | Kimi-K3.1-Pro (vLLM) | `_ZN5aiter24bf16gemm_bf16_tn_256x256E` | asm | 277.8 | 277.6 | 1.00x |
| gemm.fp8-b128.qwen3.8-flash-next | c1-m320 | Qwen3.8-Flash-Next (SGLang) | `gemm_a8w8_blockscale_ck` | ck | 77.5 | 34.9 | 2.22x |
| gemm.fp8-b128.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.gemm_a8w...` | triton | 3668.2 | 638.0 | 5.75x |
| gemm.fp8-b128.qwen3.8-flash-next | c2-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.gemm_a8w...` | triton | 1381.4 | 233.1 | 5.93x |
| gemm.fp8-b128.qwen3.8-flash-next | c3-m320 | Qwen3.8-Flash-Next (SGLang) | `gemm_a8w8_blockscale_ck` | ck | 68.4 | 34.7 | 1.97x |
| gemm.fp8-b128.qwen3.8-flash-next | c3-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.gemm_a8w...` | triton | 2975.4 | 501.2 | 5.94x |
| gemm.fp8-b128.qwen3.8-flash-next | c4-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.gemm_a8w...` | triton | 146.5 | 36.2 | 4.05x |
| gemm.mxfp8.deepseek-v4.1-flash | c1-m3072 | DeepSeek-V4.1-Flash (vLLM), DeepSeek-V4.1-Flash (ATOM) | `_block32_tiled_kernel` | triton | 29.3 | 24.9 | 1.18x |
| gemm.mxfp8.deepseek-v4.1-flash | c1-m6144 | DeepSeek-V4.1-Flash (vLLM), DeepSeek-V4.1-Flash (ATOM) | `_block32_tiled_kernel` | triton | 58.2 | 48.1 | 1.21x |
| gemm.mxfp8.deepseek-v4.1-flash | c1-m16384 | DeepSeek-V4.1-Flash (vLLM), DeepSeek-V4.1-Flash (ATOM) | `_block32_tiled_kernel` | triton | 146.4 | 97.5 | 1.50x |
| gemm.mxfp8.deepseek-v4.1-flash | c2-m3072 | DeepSeek-V4.1-Flash (vLLM), DeepSeek-V4.1-Flash (ATOM) | `_block32_tiled_kernel` | triton | 33.8 | 22.4 | 1.51x |
| gemm.mxfp8.deepseek-v4.1-flash | c2-m6144 | DeepSeek-V4.1-Flash (vLLM), DeepSeek-V4.1-Flash (ATOM) | `_block32_tiled_kernel` | triton | 64.1 | 42.4 | 1.51x |
| gemm.mxfp8.deepseek-v4.1-flash | c2-m16384 | DeepSeek-V4.1-Flash (vLLM), DeepSeek-V4.1-Flash (ATOM) | `_block32_tiled_kernel` | triton | 152.3 | 101.4 | 1.50x |
| gemm.mxfp8.deepseek-v4.1-flash | c3-m16384 | DeepSeek-V4.1-Flash (vLLM), DeepSeek-V4.1-Flash (ATOM) | `_block32_tiled_kernel` | triton | 115.4 | 62.7 | 1.84x |
| gemm.mxfp8.deepseek-v4.1-flash | c5-m3072 | DeepSeek-V4.1-Flash (vLLM), DeepSeek-V4.1-Flash (ATOM) | `_block32_tiled_kernel` | triton | 20.3 | 16.5 | 1.23x |
| gemm.mxfp8.deepseek-v4.1-flash | c5-m6144 | DeepSeek-V4.1-Flash (vLLM), DeepSeek-V4.1-Flash (ATOM) | `_block32_tiled_kernel` | triton | 37.7 | 30.9 | 1.22x |
| gemm.mxfp8.deepseek-v4.1-flash | c5-m16384 | DeepSeek-V4.1-Flash (vLLM), DeepSeek-V4.1-Flash (ATOM) | `_block32_tiled_kernel` | triton | 91.3 | 72.8 | 1.25x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b1-kv0 | MiniMax-M3.1-Flash (vLLM) | `minimax_m3_nvfp4_sparse_decode_fly` | flydsl | 10.4 | 8.5 | 1.23x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b1-kv1 | MiniMax-M3.1-Flash (vLLM) | `minimax_m3_nvfp4_sparse_decode_fly` | flydsl | 10.4 | 8.5 | 1.23x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b8-kv0 | MiniMax-M3.1-Flash (vLLM) | `minimax_m3_nvfp4_sparse_decode_fly` | flydsl | 11.4 | 9.9 | 1.16x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b8-kv1 | MiniMax-M3.1-Flash (vLLM) | `minimax_m3_nvfp4_sparse_decode_fly` | flydsl | 11.5 | 9.9 | 1.16x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b64-kv0 | MiniMax-M3.1-Flash (vLLM) | `minimax_m3_nvfp4_sparse_decode_fly` | flydsl | 17.3 | 16.3 | 1.06x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b64-kv1 | MiniMax-M3.1-Flash (vLLM) | `minimax_m3_nvfp4_sparse_decode_fly` | flydsl | 17.4 | 16.8 | 1.04x |
| gqa-sparse.bf16-fp8.decode.qwen3.8-flash-next | c1-b1-kv0 | Qwen3.8-Flash-Next (SGLang) | `flydsl_qsa_sparse_decode` | flydsl | 18.2 | 17.9 | 1.01x |
| gqa-sparse.bf16-fp8.decode.qwen3.8-flash-next | c1-b1-kv1 | Qwen3.8-Flash-Next (SGLang) | `flydsl_qsa_sparse_decode` | flydsl | 18.4 | 18.3 | 1.01x |
| indexer.bf16.prefill.qwen3.8-flash-next | c1-m4 | Qwen3.8-Flash-Next (SGLang) | `_tilelang_qsa_mqa_prefill_relative_kernel` | tilelang | 43.7 | 9.2 | 4.74x |
| indexer.bf16.prefill.qwen3.8-flash-next | c1-m48 | Qwen3.8-Flash-Next (SGLang) | `_tilelang_qsa_mqa_prefill_relative_kernel` | tilelang | 46.8 | 11.3 | 4.13x |
| indexer.bf16.prefill.qwen3.8-flash-next | c1-m320 | Qwen3.8-Flash-Next (SGLang) | `_tilelang_qsa_mqa_prefill_relative_kernel` | tilelang | 61.4 | 35.7 | 1.72x |
| indexer.bf16.prefill.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `_tilelang_qsa_mqa_prefill_relative_kernel` | tilelang | 1847.2 | 909.5 | 2.03x |
| indexer.fp8.prefill.kimi-k3.1-pro | c1-m16384 | Kimi-K3.1-Pro (vLLM) | `flydsl_fp8_mqa_logits` | flydsl | 15650.4 | 14351.9 | 1.09x |
| mhc.bf16.prefill.deepseek-v4.1-flash | c1-m1536 | DeepSeek-V4.1-Flash (vLLM) | `mhc_fused_post_pre_delayed_rmsnorm` | triton | 70.4 | 49.8 | 1.41x |
| mhc.bf16.prefill.deepseek-v4.1-flash | c1-m3072 | DeepSeek-V4.1-Flash (vLLM) | `mhc_fused_post_pre_delayed_rmsnorm` | triton | 114.3 | 94.8 | 1.21x |
| mhc.bf16.prefill.deepseek-v4.1-flash | c1-m6144 | DeepSeek-V4.1-Flash (vLLM) | `mhc_fused_post_pre_delayed_rmsnorm` | triton | 213.4 | 185.0 | 1.15x |
| mhc.bf16.prefill.deepseek-v4.1-flash | c1-m16384 | DeepSeek-V4.1-Flash (vLLM) | `mhc_fused_post_pre_delayed_rmsnorm` | triton | 528.8 | 372.7 | 1.42x |
| moe-stage1.a4w4.qwen3.8-flash-next | c1-m4 | Qwen3.8-Flash-Next (SGLang) | `flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2` | flydsl | 18.3 | 18.3 | 1.00x |
| moe-stage1.a4w4.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `flydsl_moe1_afp4_wfp4_bf16_t64x128x256_w4_bnt0` | flydsl | 805.1 | 804.5 | 1.00x |
| moe-stage2.a4w4.minimax-m3.1-flash | c1-m8 | MiniMax-M3.1-Flash (vLLM) | `flydsl_moe2_abf16_wfp4_bf16_t16x128x256_atomic_bnt2_sh32x...` | flydsl | 21.2 | 20.3 | 1.04x |
| moe-stage2.a4w4.minimax-m3.1-flash | c1-m256 | MiniMax-M3.1-Flash (vLLM) | `flydsl_moe2_layout_afp4_wfp4_bf16_t16x128x128_atomic_nt_s...` | flydsl | 63.2 | 61.2 | 1.03x |
| moe-stage2.a4w4.minimax-m3.1-flash | c1-m16384 | MiniMax-M3.1-Flash (vLLM) | `flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x256_scatter_sb...` | flydsl | 694.7 | 689.5 | 1.01x |
| moe-stage2.a4w4.qwen3.8-flash-next | c1-m48 | Qwen3.8-Flash-Next (SGLang) | `flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2` | flydsl | 62.3 | 62.3 | 1.00x |
| moe-stage2.a4w4.qwen3.8-flash-next | c1-m320 | Qwen3.8-Flash-Next (SGLang) | `flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2` | flydsl | 99.2 | 98.7 | 1.01x |
| moe-stage2.a4w4.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `flydsl_moe2_afp4_wfp4_bf16_t64x128x256_atomic` | flydsl | 855.0 | 852.8 | 1.00x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b224-kv0 | Muse Spark Open (SGLang) | `_reduce_norm_gate + verify_fly_partials` | triton | 122.0 | 116.1 | 1.05x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b224-kv1 | Muse Spark Open (SGLang) | `_reduce_norm_gate + verify_fly_partials` | triton | 122.0 | 116.0 | 1.05x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b288-kv0 | Muse Spark Open (SGLang) | `_reduce_norm_gate + verify_fly_partials` | triton | 149.2 | 142.6 | 1.05x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b288-kv1 | Muse Spark Open (SGLang) | `_reduce_norm_gate + verify_fly_partials` | triton | 149.4 | 142.3 | 1.05x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b464-kv0 | Muse Spark Open (SGLang) | `_reduce_norm_gate + verify_fly_partials` | triton | 227.5 | 214.2 | 1.06x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b464-kv1 | Muse Spark Open (SGLang) | `_reduce_norm_gate + verify_fly_partials` | triton | 227.2 | 214.0 | 1.06x |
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
| topk.f32.prefill.deepseek-v4.1-flash | c1-m1536 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_radix_topk_one_block_decode` | flydsl | 261.4 | 261.1 | 1.00x |
| topk.f32.prefill.deepseek-v4.1-flash | c1-m3072 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_radix_topk_one_block_decode` | flydsl | 498.7 | 496.5 | 1.00x |
| topk.f32.prefill.deepseek-v4.1-flash | c1-m16384 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_radix_topk_one_block_decode` | flydsl | 2420.6 | 2391.2 | 1.01x |
