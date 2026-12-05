# FlyDSL already faster

Generated from `tasks/` (`flybench report --write`): the 53 timed shapes where FlyDSL code (the task's starting code at its default launch, or the upstream target's main dispatch) beats the kernel
production dispatches there by at least the 2% win margin in the calibration run; on these shapes that code is the bar. Each is a ready upstream routing change.
Held-out shapes are evaluator-only and not listed.

![FlyDSL already beats what production runs on 53 shapes](figures/opportunities.svg)

| task | shape | model (engine) | production kernel | library | production us | FlyDSL us | speedup |
|---|---|---|---|---|---|---|---|
| bmm.mxfp8.decode | t3 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t64x32x512_w4x1_nb3_sk2` | flydsl | 13.0 | 12.6 | 1.03x |
| bmm.mxfp8.decode | t5 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t96x128x128_w2x2_nb4_sk1_nt_xcd` | flydsl | 21.9 | 21.4 | 1.02x |
| bmm.mxfp8.prefill | t1 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t16x32x256_w1x2_nb5_sk1_nt_sps` | flydsl | 6.4 | 6.1 | 1.04x |
| bmm.mxfp8.prefill | t7 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t256x256x128_w1x4_nb2_sk1_bd1_xcd` | flydsl | 63.4 | 49.6 | 1.28x |
| gemm.bf16.decode | t6 | GLM-5.3 (SGLang) | `torch.matmul (hipBLASLt)` | hipblaslt | 112.6 | 109.7 | 1.03x |
| gemm.fp8-b128.prefill | t4 | GLM-5.3 (SGLang) | `aiter's default CK gemm_a8w8_blockscale_bpreshuffle at ai...` | ck | 74.9 | 53.7 | 1.39x |
| gemm.fp8-b128.prefill | t7 | GLM-5.3-Flash (SGLang) | `aiter's default CK gemm_a8w8_blockscale_bpreshuffle at ai...` | ck | 108.0 | 57.1 | 1.89x |
| gemm.fp8-b128.prefill | t8 | GLM-5.3 (SGLang) | `aiter's default CK gemm_a8w8_blockscale_bpreshuffle at ai...` | ck | 967.0 | 492.7 | 1.96x |
| gemm.fp8-b128.prefill | t10 | GLM-5.3 (SGLang) | `aiter's default CK gemm_a8w8_blockscale_bpreshuffle at ai...` | ck | 1124.8 | 547.0 | 2.06x |
| gemm.fp8-b128.prefill | t11 | GLM-5.3 (SGLang) | `aiter's default CK gemm_a8w8_blockscale_bpreshuffle at ai...` | ck | 2211.1 | 1019.0 | 2.17x |
| gemm.fp8-b128.prefill | t12 | GLM-5.3 (SGLang) | `aiter's default CK gemm_a8w8_blockscale_bpreshuffle at ai...` | ck | 170.1 | 108.0 | 1.58x |
| gemm.fp8-ptpc.prefill | t2 | Qwen3.8-Flash-Next (SGLang) | `flydsl_bpreshuflle_128x192x256_F8_F8_B16_1x0x4x2_default` | flydsl | 43.6 | 38.6 | 1.13x |
| gemm.mxfp8.prefill | t1 | DeepSeek-V4.1-Flash (SGLang), DeepSeek-V4.1-Flash (vLLM) | `_gemm_afp8wfp8_kernel` | triton | 61.3 | 47.8 | 1.28x |
| gemm.mxfp8.prefill | t2 | DeepSeek-V4.1-Flash (SGLang), DeepSeek-V4.1-Flash (vLLM) | `_gemm_afp8wfp8_kernel` | triton | 74.0 | 46.1 | 1.61x |
| gemm.mxfp8.prefill | t4 | DeepSeek-V4.1-Flash (SGLang), DeepSeek-V4.1-Flash (ATOM) +1 | `mxfp8_flydsl_gfx95.mxfp8_gemm` | flydsl | 159.0 | 138.0 | 1.15x |
| gemm.mxfp8.prefill | t6 | DeepSeek-V4.1-Flash (ATOM), DeepSeek-V4.1-Flash (SGLang) | `mxfp8_flydsl_gfx95.mxfp8_gemm` | flydsl | 98.6 | 72.1 | 1.37x |
| gemm.mxfp8.prefill | t7 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 288.4 | 199.5 | 1.45x |
| gemm.mxfp8.prefill | t8 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 186.8 | 117.5 | 1.59x |
| gemm.mxfp8.prefill | t9 | DeepSeek-V4.1-Flash (ATOM), DeepSeek-V4.1-Flash (SGLang) | `mxfp8_flydsl_gfx95.mxfp8_gemm` | flydsl | 173.7 | 151.8 | 1.14x |
| gemm.mxfp8.prefill | t10 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 483.8 | 275.9 | 1.75x |
| gemm.mxfp8.prefill | t11 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 513.5 | 380.2 | 1.35x |
| gemm.mxfp8.prefill | t12 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 189.8 | 178.4 | 1.06x |
| indexer.fp8.prefill | t2 | GLM-5.3 (vLLM) | `_gluon_fp8_mqa_logits_kernel` | triton | 2050.3 | 248.4 | 8.25x |
| indexer.fp8.prefill | t3 | Kimi-K3.1-Pro (SGLang) | `_gluon_fp8_mqa_logits_kernel` | triton | 279.8 | 230.8 | 1.21x |
| indexer.fp8.prefill | t4 | GLM-5.3 (vLLM) | `_gluon_fp8_mqa_logits_kernel` | triton | 4118.1 | 755.6 | 5.45x |
| indexer.fp8.prefill | t9 | GLM-5.3-Flash (SGLang) | `_gluon_fp8_mqa_logits_kernel` | triton | 1548.8 | 1308.1 | 1.18x |
| indexer.fp8.prefill | t10 | GLM-5.3-Flash (SGLang) | `_gluon_fp8_mqa_logits_kernel` | triton | 2140.4 | 1843.5 | 1.16x |
| moe-gemm2.a4w4.prefill | t1 | Kimi-K3 (vLLM), Kimi-K3.1-Pro (vLLM) | `flydsl_moe1_afp4_wfp4_bf16_t32x64x256_w4_kw2_fp4` | flydsl | 120.8 | 112.0 | 1.08x |
| moe-gemm2.a8w4.decode | t2 | DeepSeek-V4-Pro (vLLM) | `flydsl_moe1_afp8_wfp4_bf16_t32x64x256_w3_gui_kw2_fp8` | flydsl | 15.1 | 14.8 | 1.02x |
| moe-gemm2.a8w4.prefill | t1 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_moe1_afp8_wfp4_bf16_t32x64x256_w3_gui_kw2_fp8` | flydsl | 118.4 | 111.9 | 1.06x |
| moe-gemm2.a8w4.prefill | t4 | Kimi-K3.1-Pro (SGLang), Kimi-K3 (SGLang) | `opus_moe2_layout_afp8_wfp4_fp8_t64x256x256_sbm64_rbn3584` | opus | 360.4 | 310.7 | 1.16x |
| moe-reduce.bf16.prefill | t5 | Kimi-K3.1-Pro (vLLM) | `moe_reduce (_pick_reduce_block: 512 or 1024 threads)` | flydsl | 385.3 | 370.3 | 1.04x |
| moe-reduce.bf16.prefill | t6 | GLM-5.3 (SGLang) | `moe_reduce (_pick_reduce_block: 512 or 1024 threads)` | flydsl | 741.3 | 714.5 | 1.04x |
| moe-reduce.bf16.prefill | t8 | GLM-5.3 (SGLang) | `moe_reduce (_pick_reduce_block: 512 or 1024 threads)` | flydsl | 777.3 | 731.9 | 1.06x |
| moe-stage1.a8w4.decode | t8 | DeepSeek-V4.1-Flash (SGLang) | `flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w2_gui` | flydsl | 110.6 | 107.9 | 1.03x |
| moe-stage1.a8w4.prefill | t2 | DeepSeek-V4-Pro (vLLM) | `flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w2_gui_fp8` | flydsl | 66.8 | 59.8 | 1.12x |
| moe.fp8-b128.decode | t2 | GLM-5.3-Flash (vLLM) | `fmoe_fp8_blockscale_g1u1` | asm | 77.6 | 69.8 | 1.11x |
| moe.fp8-b128.decode | t5 | GLM-5.3 (SGLang) | `ck_moe_stage1 + ck_moe_stage2` | ck | 145.4 | 141.9 | 1.02x |
| moe.fp8-b128.decode | t7 | GLM-5.3 (SGLang) | `fmoe_fp8_blockscale_g1u1` | asm | 125.8 | 104.9 | 1.20x |
| mono.glm53-sgl-layer.decode | t8 | GLM-5.3 (SGLang) | `glm53_hip` | flydsl-fork | 167.8 | 164.4 | 1.02x |
| mono.glm53-sgl-layer.decode | t9 | GLM-5.3 (SGLang) | `glm53_hip` | flydsl-fork | 176.5 | 172.6 | 1.02x |
| mono.glm53-sgl-layer.decode | t10 | GLM-5.3 (SGLang) | `glm53_hip` | flydsl-fork | 220.7 | 215.7 | 1.02x |
| mono.glm53-sgl-layer.decode | t11 | GLM-5.3 (SGLang) | `glm53_hip` | flydsl-fork | 224.5 | 216.9 | 1.04x |
| paged-attn.bf16.decode | t1 | Qwen3.8-2.4T-A95B (SGLang) | `paged_attention_ragged (pa_ragged, GOLDEN)` | hip | 89.5 | 69.5 | 1.29x |
| paged-attn.bf16.decode | t3 | Qwen3.8-2.4T-A95B (SGLang) | `paged_attention_ragged (pa_ragged, GOLDEN)` | hip | 50.3 | 43.4 | 1.16x |
| paged-attn.bf16.decode | t4 | Qwen3.8-2.4T-A95B (SGLang) | `paged_attention_ragged (pa_ragged, GOLDEN)` | hip | 144.9 | 110.0 | 1.32x |
| paged-attn.bf16.decode | t6 | Qwen3.8-2.4T-A95B (SGLang) | `paged_attention_ragged (pa_ragged, GOLDEN)` | hip | 82.6 | 66.0 | 1.25x |
| paged-attn.bf16.decode | t7 | Qwen3.8-2.4T-A95B (SGLang) | `paged_attention_ragged (pa_ragged, GOLDEN)` | hip | 42.7 | 38.0 | 1.12x |
| paged-attn.bf16.decode | t8 | Qwen3.8-2.4T-A95B (SGLang) | `paged_attention_ragged (pa_ragged, GOLDEN)` | hip | 401.9 | 313.0 | 1.28x |
| rmsnorm.bf16.prefill | t4 | Kimi-K3.1-Pro (SGLang), Kimi-K3.1-Pro (vLLM) +2 | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 18.3 | 16.1 | 1.14x |
| rmsnorm.bf16.prefill | t5 | DeepSeek-V4.1-Flash (ATOM), DeepSeek-V4.1-Flash (SGLang) +1 | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 58.6 | 55.9 | 1.05x |
| rmsnorm.bf16.prefill | t6 | GLM-5.3 (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 168.6 | 44.6 | 3.78x |
| rmsnorm.bf16.prefill | t7 | GLM-5.3 (SGLang), Kimi-K3.1-Pro (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 142.6 | 14.1 | 10.12x |
