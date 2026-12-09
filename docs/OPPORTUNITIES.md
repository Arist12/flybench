# Starting code faster than production

Generated from `tasks/` (`flybench report --write`): the 200 timed shapes where the task's FlyDSL starting code at its default launch was faster than the kernel production dispatches there when the bars were picked; on these shapes the starting code is the bar. A gain within the task's noise ([VALIDATION.md](VALIDATION.md)) is a tie; a larger one is a candidate routing change upstream.

![The starting code against production's kernel on 200 shapes](figures/opportunities.svg)

| task | shape | model (engine) | production kernel | library | production us | FlyDSL us | speedup |
|---|---|---|---|---|---|---|---|
| add-rmsnorm.bf16.kimi-k3.1-pro | c1-m1536 | Kimi-K3.1-Pro (vLLM) | `add_rmsnorm_quant_kernel (aiter HIP add_rmsnorm, module_r...` | hip | 18.1 | 17.9 | 1.01x |
| bmm.mxfp8.deepseek-v4.1-flash | c1-m1536 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t128x128x128_w1x4_nb4_sk1_bd3_xcd` | flydsl | 22.6 | 19.5 | 1.16x |
| bmm.mxfp8.deepseek-v4.1-flash | c1-m3072 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t128x256x128_w1x4_nb3_sk1_bd2_xcd` | flydsl | 34.7 | 34.1 | 1.02x |
| bmm.mxfp8.deepseek-v4.1-flash | c1-m6144 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t256x256x128_w1x4_nb2_sk1_bd1_xcd` | flydsl | 65.0 | 49.5 | 1.31x |
| bmm.mxfp8.deepseek-v4.1-flash | c1-m16384 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t256x256x128_w1x4_nb2_sk1_bd1_xcd` | flydsl | 134.0 | 109.0 | 1.23x |
| bmm.mxfp8.deepseek-v4.1-flash | c2-m1536 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t128x256x128_w1x4_nb3_sk1_bd2_xcd` | flydsl | 34.3 | 30.8 | 1.11x |
| bmm.mxfp8.deepseek-v4.1-flash | c2-m3072 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t256x256x128_w1x4_nb2_sk1_bd1_xcd` | flydsl | 65.6 | 54.9 | 1.19x |
| bmm.mxfp8.deepseek-v4.1-flash | c2-m6144 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t192x256x128_w1x4_nb3_sk1_bd2_xcd` | flydsl | 97.3 | 96.0 | 1.01x |
| bmm.mxfp8.deepseek-v4.1-flash | c2-m16384 | DeepSeek-V4.1-Flash (vLLM) | `opus_bmm_a8w8_mxscale_bpreshuffle_wavetm1_256x128x256x128...` | opus | 258.1 | 224.2 | 1.15x |
| bmm.mxfp8.deepseek-v4.1-flash | c3-m1536 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t192x256x128_w1x4_nb3_sk1_bd2_xcd` | flydsl | 51.2 | 51.0 | 1.00x |
| bmm.mxfp8.deepseek-v4.1-flash | c3-m6144 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t192x256x128_w1x4_nb3_sk1_bd2_xcd` | flydsl | 189.1 | 161.0 | 1.17x |
| bmm.mxfp8.deepseek-v4.1-flash | c3-m16384 | DeepSeek-V4.1-Flash (vLLM) | `flydsl_bmm_mxfp8_mfma_t192x256x128_w1x4_nb3_sk1_bd2_xcd` | flydsl | 540.9 | 437.9 | 1.24x |
| gated-rmsnorm.bf16.glm-5.3-flash | c1-m6 | GLM-5.3-Flash (SGLang) | `Triton layer_norm_gated_fwd_kernel (fla fused_norm_gate)` | triton | 3.6 | 3.5 | 1.02x |
| gated-rmsnorm.bf16.glm-5.3-flash | c1-m96 | GLM-5.3-Flash (SGLang) | `Triton layer_norm_gated_fwd_kernel (fla fused_norm_gate)` | triton | 3.8 | 3.6 | 1.04x |
| gated-rmsnorm.bf16.glm-5.3-flash | c1-m288 | GLM-5.3-Flash (SGLang) | `Triton layer_norm_gated_fwd_kernel (fla fused_norm_gate)` | triton | 4.0 | 3.7 | 1.09x |
| gated-rmsnorm.bf16.glm-5.3-flash | c1-m8192 | GLM-5.3-Flash (SGLang) | `Triton layer_norm_gated_fwd_kernel (fla fused_norm_gate)` | triton | 24.0 | 15.7 | 1.52x |
| gated-rmsnorm.bf16.muse-spark-open | c1-m224 | Muse Spark Open (SGLang) | `SGLang Triton _rms_norm_gate_fwd_kernel (rocm_muse_spark)` | triton | 3.7 | 3.7 | 1.00x |
| gated-rmsnorm.bf16.muse-spark-open | c1-m288 | Muse Spark Open (SGLang) | `SGLang Triton _rms_norm_gate_fwd_kernel (rocm_muse_spark)` | triton | 3.7 | 3.7 | 1.01x |
| gated-rmsnorm.bf16.muse-spark-open | c1-m464 | Muse Spark Open (SGLang) | `SGLang Triton _rms_norm_gate_fwd_kernel (rocm_muse_spark)` | triton | 3.8 | 3.7 | 1.02x |
| gated-rmsnorm.bf16.muse-spark-open | c1-m16384 | Muse Spark Open (SGLang) | `SGLang Triton _rms_norm_gate_fwd_kernel (rocm_muse_spark)` | triton | 57.0 | 29.8 | 1.91x |
| gdn.bf16.decode.qwen3.8-flash-next | c1-m4 | Qwen3.8-Flash-Next (SGLang) | `fused_recurrent_gated_delta_rule_packed_decode_kernel (SG...` | triton | 23.2 | 16.3 | 1.42x |
| gdn.bf16.decode.qwen3.8-flash-next | c1-m320 | Qwen3.8-Flash-Next (SGLang) | `fused_recurrent_gated_delta_rule_packed_decode_kernel (SG...` | triton | 988.9 | 863.1 | 1.15x |
| gdn.bf16.prefill.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `SGLang FLA chunk_gated_delta_rule chain (a841149815; l2no...` | triton | 2322.1 | 807.3 | 2.88x |
| gemm.bf16.glm-5.3 | c1-m24 | GLM-5.3 (SGLang) | `torch.matmul (hipBLASLt)` | hipblaslt | 108.8 | 108.3 | 1.00x |
| gemm.bf16.glm-5.3 | c2-m32768 | GLM-5.3 (SGLang) | `torch.matmul (hipBLASLt)` | hipblaslt | 146.1 | 138.4 | 1.06x |
| gemm.bf16.hy4-flash | c1-m24 | Hy4-flash (vLLM) | `F.linear (hipBLASLt)` | hipblaslt | 22.2 | 21.8 | 1.02x |
| gemm.bf16.hy4-flash | c3-m8192 | Hy4-flash (vLLM) | `F.linear (hipBLASLt)` | hipblaslt | 144.3 | 143.4 | 1.01x |
| gemm.bf16.hy4-flash | c4-m8192 | Hy4-flash (vLLM) | `F.linear (hipBLASLt)` | hipblaslt | 148.9 | 136.8 | 1.09x |
| gemm.bf16.hy4-flash | c13-m8192 | Hy4-flash (vLLM) | `F.linear (hipBLASLt)` | hipblaslt | 63.9 | 60.1 | 1.06x |
| gemm.bf16.hy4-flash | c15-m8192 | Hy4-flash (vLLM) | `F.linear (hipBLASLt)` | hipblaslt | 605.6 | 563.2 | 1.08x |
| gemm.bf16.kimi-k3.1-pro | c10-m16384 | Kimi-K3.1-Pro (vLLM) | `aiter tuned_gemm.gemm_a16w16_out dispatch at aiter 90ee93...` | flydsl | 1248.1 | 1101.6 | 1.13x |
| gemm.bf16.kimi-k3.1-pro | c13-m16384 | Kimi-K3.1-Pro (vLLM) | `aiter tuned_gemm.gemm_a16w16_out dispatch at aiter 90ee93...` | flydsl | 506.6 | 440.8 | 1.15x |
| gemm.bf16.kimi-k3.1-pro | c18-m1536 | Kimi-K3.1-Pro (vLLM) | `aiter tuned_gemm.gemm_a16w16_out dispatch at aiter 90ee93...` | flydsl | 47.7 | 47.1 | 1.01x |
| gemm.bf16.kimi-k3.1-pro | c18-m16384 | Kimi-K3.1-Pro (vLLM) | `aiter tuned_gemm.gemm_a16w16_out dispatch at aiter 90ee93...` | flydsl | 277.8 | 277.6 | 1.00x |
| gemm.bf16.kimi-k3.1-pro | c19-m256 | Kimi-K3.1-Pro (vLLM) | `aiter tuned_gemm.gemm_a16w16_out dispatch at aiter 90ee93...` | flydsl | 154.7 | 152.3 | 1.02x |
| gemm.bf16.kimi-k3.1-pro | c19-m1536 | Kimi-K3.1-Pro (vLLM) | `aiter tuned_gemm.gemm_a16w16_out dispatch at aiter 90ee93...` | flydsl | 587.8 | 325.1 | 1.81x |
| gemm.bf16.kimi-k3.1-pro | c26-m16384 | Kimi-K3.1-Pro (vLLM) | `aiter tuned_gemm.gemm_a16w16_out dispatch at aiter 90ee93...` | flydsl | 162.4 | 162.1 | 1.00x |
| gemm.bf16.kimi-k3.1-pro | c27-m1536 | Kimi-K3.1-Pro (vLLM) | `aiter tuned_gemm.gemm_a16w16_out dispatch at aiter 90ee93...` | flydsl | 93.3 | 92.7 | 1.01x |
| gemm.bf16.qwen3.8-flash-next | c1-m4 | Qwen3.8-Flash-Next (SGLang) | `torch.matmul (hipBLASLt)` | hipblaslt | 243.3 | 223.2 | 1.09x |
| gemm.bf16.qwen3.8-flash-next | c2-m4 | Qwen3.8-Flash-Next (SGLang) | `flydsl_hgemm_abf16_wbf16_bf16_t256x256x64x2_ks1_w2x4x1_bi...` | flydsl | 46.2 | 19.4 | 2.38x |
| gemm.bf16.qwen3.8-flash-next | c2-m48 | Qwen3.8-Flash-Next (SGLang) | `flydsl_hgemm_abf16_wbf16_bf16_t256x256x64x2_ks1_w2x4x1_bi...` | flydsl | 47.0 | 23.0 | 2.05x |
| gemm.bf16.qwen3.8-flash-next | c3-m4 | Qwen3.8-Flash-Next (SGLang) | `flydsl_hgemm_abf16_wbf16_bf16_t32x64x64x5_ks1_w1x2x1_bias...` | flydsl | 22.3 | 21.5 | 1.04x |
| gemm.bf16.qwen3.8-flash-next | c3-m320 | Qwen3.8-Flash-Next (SGLang) | `flydsl_hgemm_abf16_wbf16_bf16_t32x64x64x5_ks1_w1x2x1_bias...` | flydsl | 69.7 | 62.4 | 1.12x |
| gemm.bf16.qwen3.8-flash-next | c3-m16384 | Qwen3.8-Flash-Next (SGLang) | `flydsl_hgemm_abf16_wbf16_bf16_t32x64x64x5_ks1_w1x2x1_bias...` | flydsl | 2623.1 | 617.4 | 4.25x |
| gemm.fp8-b128.glm-5.3 | c1-m32768 | GLM-5.3 (SGLang) | `aiter's default CK gemm_a8w8_blockscale_bpreshuffle at ai...` | ck | 964.4 | 481.6 | 2.00x |
| gemm.fp8-b128.glm-5.3 | c2-m32768 | GLM-5.3 (SGLang) | `aiter's default CK gemm_a8w8_blockscale_bpreshuffle at ai...` | ck | 330.1 | 195.1 | 1.69x |
| gemm.fp8-b128.glm-5.3 | c3-m32768 | GLM-5.3 (SGLang) | `aiter ck row (M 48) of gemm_a8w8_blockscale_bpreshuffle a...` | ck | 794.8 | 696.7 | 1.14x |
| gemm.fp8-b128.glm-5.3 | c4-m32768 | GLM-5.3 (SGLang) | `aiter's default CK gemm_a8w8_blockscale_bpreshuffle at ai...` | ck | 2294.0 | 1036.2 | 2.21x |
| gemm.fp8-b128.glm-5.3 | c6-m32768 | GLM-5.3 (SGLang) | `aiter's default CK gemm_a8w8_blockscale_bpreshuffle at ai...` | ck | 1114.5 | 535.1 | 2.08x |
| gemm.fp8-b128.glm-5.3 | c7-m32768 | GLM-5.3 (SGLang) | `aiter ck row (M 512) of gemm_a8w8_blockscale_bpreshuffle ...` | ck | 416.7 | 265.2 | 1.57x |
| gemm.fp8-b128.glm-5.3-flash | c2-m8192 | GLM-5.3-Flash (SGLang) | `aiter's default CK gemm_a8w8_blockscale_bpreshuffle at ai...` | ck | 108.6 | 56.1 | 1.94x |
| gemm.fp8-b128.glm-5.3-flash | c3-m8192 | GLM-5.3-Flash (SGLang) | `aiter ck row (M 48) of gemm_a8w8_blockscale_bpreshuffle a...` | ck | 206.9 | 173.1 | 1.20x |
| gemm.fp8-b128.glm-5.3-flash | c6-m8192 | GLM-5.3-Flash (SGLang) | `a8w8_blockscale_cktile_192x256x128_4x2x1_16x16x128_intraw...` | ck | 144.2 | 116.4 | 1.24x |
| gemm.fp8-b128.glm-5.3-flash | c7-m8192 | GLM-5.3-Flash (SGLang) | `a8w8_blockscale_bpreshuffle_1x128x128_256x64x256x128_16x1...` | ck | 101.1 | 59.9 | 1.69x |
| gemm.fp8-b128.glm-5.3-flash | c8-m8192 | GLM-5.3-Flash (SGLang) | `aiter ck row (M 512) of gemm_a8w8_blockscale_bpreshuffle ...` | ck | 109.2 | 66.9 | 1.63x |
| gemm.fp8-b128.glm-5.3-flash | c9-m8192 | GLM-5.3-Flash (SGLang) | `a8w8_blockscale_bpreshuffle_1x128x128_256x64x256x128_16x1...` | ck | 150.7 | 93.0 | 1.62x |
| gemm.fp8-b128.glm-5.3-flash | c10-m8192 | GLM-5.3-Flash (SGLang) | `a8w8_blockscale_bpreshuffle_1x128x128_256x64x128x256_16x1...` | ck | 88.3 | 64.1 | 1.38x |
| gemm.fp8-b128.mimo-v2.6-flash | c1-m512 | MiMo-V2.6-Flash (vLLM) | `aiter default gemm_a8w8_blockscale` | ck | 51.2 | 45.0 | 1.14x |
| gemm.fp8-b128.mimo-v2.6-flash | c1-m16384 | MiMo-V2.6-Flash (vLLM) | `aiter default gemm_a8w8_blockscale` | ck | 1306.7 | 220.5 | 5.93x |
| gemm.fp8-b128.qwen3.8-flash-next | c1-m320 | Qwen3.8-Flash-Next (SGLang) | `aiter default gemm_a8w8_blockscale` | ck | 77.5 | 34.9 | 2.22x |
| gemm.fp8-b128.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter default gemm_a8w8_blockscale` | ck | 3668.2 | 638.0 | 5.75x |
| gemm.fp8-b128.qwen3.8-flash-next | c2-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter default gemm_a8w8_blockscale` | ck | 1381.4 | 233.1 | 5.93x |
| gemm.fp8-b128.qwen3.8-flash-next | c3-m320 | Qwen3.8-Flash-Next (SGLang) | `aiter default gemm_a8w8_blockscale` | ck | 68.4 | 34.7 | 1.97x |
| gemm.fp8-b128.qwen3.8-flash-next | c3-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter default gemm_a8w8_blockscale` | ck | 2975.4 | 501.2 | 5.94x |
| gemm.fp8-b128.qwen3.8-flash-next | c4-m16384 | Qwen3.8-Flash-Next (SGLang) | `aiter default gemm_a8w8_blockscale` | ck | 146.5 | 36.2 | 4.05x |
| gemm.mxfp8.deepseek-v4.1-flash | c1-m3072 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 29.4 | 25.5 | 1.15x |
| gemm.mxfp8.deepseek-v4.1-flash | c1-m6144 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 59.2 | 48.6 | 1.22x |
| gemm.mxfp8.deepseek-v4.1-flash | c1-m16384 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 150.4 | 98.1 | 1.53x |
| gemm.mxfp8.deepseek-v4.1-flash | c2-m3072 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 33.9 | 23.4 | 1.45x |
| gemm.mxfp8.deepseek-v4.1-flash | c2-m6144 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 64.5 | 43.9 | 1.47x |
| gemm.mxfp8.deepseek-v4.1-flash | c2-m16384 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 154.4 | 103.4 | 1.49x |
| gemm.mxfp8.deepseek-v4.1-flash | c3-m16384 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 115.2 | 63.1 | 1.83x |
| gemm.mxfp8.deepseek-v4.1-flash | c4-m16384 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 70.6 | 63.3 | 1.11x |
| gemm.mxfp8.deepseek-v4.1-flash | c5-m3072 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 20.8 | 16.9 | 1.23x |
| gemm.mxfp8.deepseek-v4.1-flash | c5-m6144 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 38.2 | 31.2 | 1.22x |
| gemm.mxfp8.deepseek-v4.1-flash | c5-m16384 | DeepSeek-V4.1-Flash (vLLM) | `_block32_tiled_kernel` | triton | 91.7 | 74.4 | 1.23x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b1-kv0 | MiniMax-M3.1-Flash (vLLM) | `amd_kernels FlyDSL nvfp4_sparse_decode (fp16 compute, Fly...` | flydsl | 10.0 | 8.7 | 1.15x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b1-kv1 | MiniMax-M3.1-Flash (vLLM) | `amd_kernels FlyDSL nvfp4_sparse_decode (fp16 compute, Fly...` | flydsl | 10.1 | 8.7 | 1.17x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b8-kv0 | MiniMax-M3.1-Flash (vLLM) | `amd_kernels FlyDSL nvfp4_sparse_decode (fp16 compute, Fly...` | flydsl | 11.8 | 10.1 | 1.17x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b8-kv1 | MiniMax-M3.1-Flash (vLLM) | `amd_kernels FlyDSL nvfp4_sparse_decode (fp16 compute, Fly...` | flydsl | 11.8 | 10.1 | 1.17x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b64-kv0 | MiniMax-M3.1-Flash (vLLM) | `amd_kernels FlyDSL nvfp4_sparse_decode (fp16 compute, Fly...` | flydsl | 17.2 | 16.5 | 1.04x |
| gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash | c1-b64-kv1 | MiniMax-M3.1-Flash (vLLM) | `amd_kernels FlyDSL nvfp4_sparse_decode (fp16 compute, Fly...` | flydsl | 17.3 | 16.9 | 1.02x |
| indexer.bf16.decode.qwen3.8-flash-next | c1-m4 | Qwen3.8-Flash-Next (SGLang) | `SGLang TileLang _tilelang_qsa_mqa_decode_kernel (gfx95 la...` | tilelang | 9.2 | 8.4 | 1.10x |
| indexer.bf16.prefill.qwen3.8-flash-next | c1-m4 | Qwen3.8-Flash-Next (SGLang) | `SGLang TileLang _tilelang_qsa_mqa_prefill_relative_kernel` | tilelang | 45.5 | 9.1 | 5.02x |
| indexer.bf16.prefill.qwen3.8-flash-next | c1-m48 | Qwen3.8-Flash-Next (SGLang) | `SGLang TileLang _tilelang_qsa_mqa_prefill_relative_kernel` | tilelang | 48.9 | 11.0 | 4.46x |
| indexer.bf16.prefill.qwen3.8-flash-next | c1-m320 | Qwen3.8-Flash-Next (SGLang) | `SGLang TileLang _tilelang_qsa_mqa_prefill_relative_kernel` | tilelang | 63.1 | 35.0 | 1.80x |
| indexer.bf16.prefill.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `SGLang TileLang _tilelang_qsa_mqa_prefill_relative_kernel` | tilelang | 1775.4 | 898.2 | 1.98x |
| indexer.fp8.prefill.glm-5.3 | c1-m24 | GLM-5.3 (SGLang) | `_gluon_fp8_mqa_logits_kernel` | triton | 103.9 | 36.1 | 2.87x |
| indexer.fp8.prefill.glm-5.3 | c1-m72 | GLM-5.3 (SGLang) | `_gluon_fp8_mqa_logits_kernel` | triton | 136.8 | 93.0 | 1.47x |
| indexer.fp8.prefill.glm-5.3 | c1-m120 | GLM-5.3 (SGLang) | `_gluon_fp8_mqa_logits_kernel` | triton | 227.7 | 149.8 | 1.52x |
| indexer.fp8.prefill.glm-5.3 | c1-m32768 | GLM-5.3 (SGLang) | `_gluon_fp8_mqa_logits_kernel` | triton | 28769.3 | 27860.6 | 1.03x |
| indexer.fp8.prefill.glm-5.3-flash | c1-m6 | GLM-5.3-Flash (SGLang) | `_gluon_fp8_mqa_logits_kernel` | triton | 93.8 | 8.6 | 10.94x |
| indexer.fp8.prefill.glm-5.3-flash | c1-m96 | GLM-5.3-Flash (SGLang) | `_gluon_fp8_mqa_logits_kernel` | triton | 109.6 | 28.8 | 3.80x |
| indexer.fp8.prefill.glm-5.3-flash | c1-m288 | GLM-5.3-Flash (SGLang) | `_gluon_fp8_mqa_logits_kernel` | triton | 150.0 | 75.3 | 1.99x |
| indexer.fp8.prefill.glm-5.3-flash | c1-m8192 | GLM-5.3-Flash (SGLang) | `_gluon_fp8_mqa_logits_kernel` | triton | 2144.4 | 1858.9 | 1.15x |
| indexer.fp8.prefill.kimi-k3.1-pro | c1-m64 | Kimi-K3.1-Pro (vLLM) | `aiter fp8_mqa_logits (Gluon _gluon_fp8_mqa_logits_kernel)...` | triton | 104.3 | 69.3 | 1.50x |
| indexer.fp8.prefill.kimi-k3.1-pro | c1-m256 | Kimi-K3.1-Pro (vLLM) | `aiter fp8_mqa_logits (Gluon _gluon_fp8_mqa_logits_kernel)...` | triton | 284.1 | 259.1 | 1.10x |
| indexer.fp8.prefill.kimi-k3.1-pro | c1-m16384 | Kimi-K3.1-Pro (vLLM) | `aiter fp8_mqa_logits (Gluon _gluon_fp8_mqa_logits_kernel)...` | triton | 16463.8 | 13917.4 | 1.18x |
| kda.bf16.decode.glm-5.3-flash | c1-m6 | GLM-5.3-Flash (SGLang) | `SGLang KDA verify (fused conv+recurrence / conv update + ...` | triton | 30.0 | 27.0 | 1.11x |
| kda.bf16.decode.glm-5.3-flash | c1-m96 | GLM-5.3-Flash (SGLang) | `SGLang KDA verify (fused conv+recurrence / conv update + ...` | triton | 148.8 | 148.3 | 1.00x |
| kda.bf16.decode.glm-5.3-flash | c1-m288 | GLM-5.3-Flash (SGLang) | `SGLang KDA verify (fused conv+recurrence / conv update + ...` | triton | 393.6 | 382.8 | 1.03x |
| mhc.bf16.prefill.deepseek-v4.1-flash | c1-m1536 | DeepSeek-V4.1-Flash (vLLM) | `aiter HIP Mega-mHC (aiter.ops.mega_mhc.mega_mhc, module_m...` | hip | 51.5 | 50.1 | 1.03x |
| mhc.bf16.prefill.deepseek-v4.1-flash | c1-m6144 | DeepSeek-V4.1-Flash (vLLM) | `aiter HIP Mega-mHC (aiter.ops.mega_mhc.mega_mhc, module_m...` | hip | 192.4 | 185.3 | 1.04x |
| mhc.bf16.prefill.deepseek-v4.1-flash | c1-m16384 | DeepSeek-V4.1-Flash (vLLM) | `aiter HIP Mega-mHC (aiter.ops.mega_mhc.mega_mhc, module_m...` | hip | 423.9 | 404.8 | 1.05x |
| mla-sparse.bf16-fp8-b128.prefill.kimi-k3.1-pro | c1-chunk16384-pf0 | Kimi-K3.1-Pro (vLLM) | `vLLM FlyDSL sparse_mla_fp8ds_fwd at image kimi-k31-278c36...` | flydsl | 2296.0 | 2289.5 | 1.00x |
| mla-sparse.bf16-fp8-b128.prefill.kimi-k3.1-pro | c1-chunk16384-pf1 | Kimi-K3.1-Pro (vLLM) | `vLLM FlyDSL sparse_mla_fp8ds_fwd at image kimi-k31-278c36...` | flydsl | 3061.5 | 3059.7 | 1.00x |
| moe-gemm2.a4w4.glm-5.3 | c1-m72 | GLM-5.3 (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 73.4 | 73.4 | 1.00x |
| moe-gemm2.a4w4.glm-5.3 | c1-m32768 | GLM-5.3 (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 1306.9 | 1301.0 | 1.00x |
| moe-gemm2.a8w4.deepseek-v4.1-flash | c1-m1536 | DeepSeek-V4.1-Flash (vLLM) | `-` | - | 95.2 | 94.8 | 1.00x |
| moe-gemm2.a8w4.deepseek-v4.1-flash | c1-m3072 | DeepSeek-V4.1-Flash (vLLM) | `-` | - | 187.9 | 186.9 | 1.01x |
| moe-gemm2.a8w4.deepseek-v4.1-flash | c1-m6144 | DeepSeek-V4.1-Flash (vLLM) | `-` | - | 351.6 | 351.5 | 1.00x |
| moe-gemm2.a8w4.deepseek-v4.1-flash | c1-m16384 | DeepSeek-V4.1-Flash (vLLM) | `-` | - | 902.1 | 901.6 | 1.00x |
| moe-gemm2.a8w4.kimi-k3.1-pro | c1-decode-ep1-m64 | Kimi-K3.1-Pro (vLLM) | `opus_moe2_afp8_wfp4_atomic_t32x128x256_sbm32_occ1_cache_b...` | opus | 80.9 | 80.1 | 1.01x |
| moe-reduce.bf16.deepseek-v4.1-flash | c1-m1536 | DeepSeek-V4.1-Flash (vLLM) | `moe_reduce (_pick_reduce_block: 512 or 1024 threads)` | flydsl | 53.6 | 53.3 | 1.01x |
| moe-reduce.bf16.deepseek-v4.1-flash | c1-m3072 | DeepSeek-V4.1-Flash (vLLM) | `moe_reduce (_pick_reduce_block: 512 or 1024 threads)` | flydsl | 38.3 | 37.8 | 1.01x |
| moe-reduce.bf16.deepseek-v4.1-flash | c1-m6144 | DeepSeek-V4.1-Flash (vLLM) | `moe_reduce (_pick_reduce_block: 512 or 1024 threads)` | flydsl | 92.0 | 90.6 | 1.02x |
| moe-reduce.bf16.deepseek-v4.1-flash | c1-m16384 | DeepSeek-V4.1-Flash (vLLM) | `moe_reduce (_pick_reduce_block: 512 or 1024 threads)` | flydsl | 624.6 | 580.0 | 1.08x |
| moe-stage1.a4w4.glm-5.3 | c1-m72 | GLM-5.3 (SGLang) | `-` | - | 127.4 | 126.5 | 1.01x |
| moe-stage1.a4w4.glm-5.3 | c1-m120 | GLM-5.3 (SGLang) | `-` | - | 144.8 | 144.7 | 1.00x |
| moe-stage1.a4w4.glm-5.3 | c2-m24 | GLM-5.3 (SGLang) | `-` | - | 84.1 | 83.9 | 1.00x |
| moe-stage1.a4w4.glm-5.3 | c2-m120 | GLM-5.3 (SGLang) | `-` | - | 144.3 | 143.6 | 1.00x |
| moe-stage1.a4w4.glm-5.3 | c3-m24 | GLM-5.3 (SGLang) | `-` | - | 81.7 | 81.6 | 1.00x |
| moe-stage1.a4w4.glm-5.3 | c3-m72 | GLM-5.3 (SGLang) | `-` | - | 125.7 | 125.3 | 1.00x |
| moe-stage1.a4w4.glm-5.3 | c3-m120 | GLM-5.3 (SGLang) | `-` | - | 145.2 | 144.3 | 1.01x |
| moe-stage1.a4w4.muse-spark-open | c1-m224 | Muse Spark Open (SGLang) | `-` | - | 52.5 | 36.1 | 1.45x |
| moe-stage1.a4w4.muse-spark-open | c1-m288 | Muse Spark Open (SGLang) | `-` | - | 38.9 | 38.9 | 1.00x |
| moe-stage1.a4w4.muse-spark-open | c1-m464 | Muse Spark Open (SGLang) | `-` | - | 45.3 | 45.3 | 1.00x |
| moe-stage1.a4w4.muse-spark-open | c1-m16384 | Muse Spark Open (SGLang) | `-` | - | 65.6 | 65.2 | 1.01x |
| moe-stage1.a4w4.qwen3.8-flash-next | c1-m4 | Qwen3.8-Flash-Next (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 18.3 | 18.3 | 1.00x |
| moe-stage1.a4w4.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 805.1 | 804.5 | 1.00x |
| moe-stage2.a4w4.glm-5.3 | c1-m24 | GLM-5.3 (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 51.7 | 47.4 | 1.09x |
| moe-stage2.a4w4.glm-5.3 | c1-m72 | GLM-5.3 (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 73.4 | 70.8 | 1.04x |
| moe-stage2.a4w4.glm-5.3 | c1-m120 | GLM-5.3 (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 79.2 | 77.5 | 1.02x |
| moe-stage2.a4w4.glm-5.3 | c1-m32768 | GLM-5.3 (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 1537.1 | 1535.6 | 1.00x |
| moe-stage2.a4w4.minimax-m3.1-flash | c1-m8 | MiniMax-M3.1-Flash (vLLM) | `the task's FlyDSL kernel at production's launch` | flydsl | 21.2 | 20.3 | 1.04x |
| moe-stage2.a4w4.minimax-m3.1-flash | c1-m256 | MiniMax-M3.1-Flash (vLLM) | `the task's FlyDSL kernel at production's launch` | flydsl | 63.2 | 61.2 | 1.03x |
| moe-stage2.a4w4.minimax-m3.1-flash | c1-m16384 | MiniMax-M3.1-Flash (vLLM) | `the task's FlyDSL kernel at production's launch` | flydsl | 694.7 | 689.5 | 1.01x |
| moe-stage2.a4w4.muse-spark-open | c1-m224 | Muse Spark Open (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 69.3 | 68.0 | 1.02x |
| moe-stage2.a4w4.muse-spark-open | c1-m288 | Muse Spark Open (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 75.7 | 75.6 | 1.00x |
| moe-stage2.a4w4.muse-spark-open | c1-m464 | Muse Spark Open (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 92.3 | 92.3 | 1.00x |
| moe-stage2.a4w4.muse-spark-open | c1-m16384 | Muse Spark Open (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 168.2 | 162.3 | 1.04x |
| moe-stage2.a4w4.muse-spark-open | c1-m288-p | Muse Spark Open (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 45.1 | 44.6 | 1.01x |
| moe-stage2.a4w4.muse-spark-open | c1-m464-p | Muse Spark Open (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 52.5 | 52.1 | 1.01x |
| moe-stage2.a4w4.muse-spark-open | c1-m16384-p | Muse Spark Open (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 660.2 | 659.3 | 1.00x |
| moe-stage2.a4w4.qwen3.8-flash-next | c1-m48 | Qwen3.8-Flash-Next (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 62.3 | 62.3 | 1.00x |
| moe-stage2.a4w4.qwen3.8-flash-next | c1-m320 | Qwen3.8-Flash-Next (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 99.2 | 98.7 | 1.01x |
| moe-stage2.a4w4.qwen3.8-flash-next | c1-m16384 | Qwen3.8-Flash-Next (SGLang) | `the task's FlyDSL kernel at production's launch` | flydsl | 855.0 | 852.8 | 1.00x |
| moe.a16w4.muse-spark-open | c1-m224 | Muse Spark Open (SGLang) | `muse_moe_gemm (FlyDSL, image aiter 4ad99832 on FlyDSL 0.3.2)` | flydsl | 118.1 | 105.2 | 1.12x |
| moe.a16w4.muse-spark-open | c1-m288 | Muse Spark Open (SGLang) | `muse_moe_gemm (FlyDSL, image aiter 4ad99832 on FlyDSL 0.3.2)` | flydsl | 124.2 | 109.2 | 1.14x |
| moe.a16w4.muse-spark-open | c1-m464 | Muse Spark Open (SGLang) | `muse_moe_gemm (FlyDSL, image aiter 4ad99832 on FlyDSL 0.3.2)` | flydsl | 132.6 | 117.4 | 1.13x |
| moe.a16w4.muse-spark-open | c1-m16384 | Muse Spark Open (SGLang) | `muse_moe_gemm (FlyDSL, image aiter 4ad99832 on FlyDSL 0.3.2)` | flydsl | 478.7 | 405.4 | 1.18x |
| moe.a8w4.mimo-v2.6-flash | c1-m1 | MiMo-V2.6-Flash (vLLM) | `-` | - | 25.4 | 25.1 | 1.01x |
| moe.a8w4.mimo-v2.6-flash | c1-m512 | MiMo-V2.6-Flash (vLLM) | `the task's FlyDSL kernel at production's launch` | flydsl | 163.1 | 160.6 | 1.02x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b224-kv0 | Muse Spark Open (SGLang) | `Triton _swa_verify_partials + Triton _reduce_norm_gate` | triton | 123.6 | 115.5 | 1.07x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b224-kv1 | Muse Spark Open (SGLang) | `Triton _swa_verify_partials + Triton _reduce_norm_gate` | triton | 124.2 | 115.5 | 1.08x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b288-kv0 | Muse Spark Open (SGLang) | `Triton _swa_verify_partials + Triton _reduce_norm_gate` | triton | 152.7 | 142.6 | 1.07x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b288-kv1 | Muse Spark Open (SGLang) | `Triton _swa_verify_partials + Triton _reduce_norm_gate` | triton | 152.6 | 142.7 | 1.07x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b464-kv0 | Muse Spark Open (SGLang) | `Triton _swa_verify_partials + Triton _reduce_norm_gate` | triton | 229.5 | 214.7 | 1.07x |
| paged-attn-norm-gate.bf16-fp8.decode.muse-spark-open | c1-b464-kv1 | Muse Spark Open (SGLang) | `Triton _swa_verify_partials + Triton _reduce_norm_gate` | triton | 230.0 | 214.8 | 1.07x |
| rmsnorm.bf16.deepseek-v4.1-flash | c1-m1536 | DeepSeek-V4.1-Flash (vLLM) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 8.7 | 8.5 | 1.03x |
| rmsnorm.bf16.deepseek-v4.1-flash | c1-m3072 | DeepSeek-V4.1-Flash (vLLM) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 14.7 | 13.9 | 1.05x |
| rmsnorm.bf16.deepseek-v4.1-flash | c1-m6144 | DeepSeek-V4.1-Flash (vLLM) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 23.4 | 23.4 | 1.00x |
| rmsnorm.bf16.glm-5.3 | c1-m32768 | GLM-5.3 (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 117.7 | 116.3 | 1.01x |
| rmsnorm.bf16.glm-5.3-flash | c1-m6 | GLM-5.3-Flash (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 8.4 | 3.5 | 2.41x |
| rmsnorm.bf16.glm-5.3-flash | c1-m96 | GLM-5.3-Flash (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 9.0 | 3.6 | 2.53x |
| rmsnorm.bf16.glm-5.3-flash | c1-m288 | GLM-5.3-Flash (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 9.7 | 3.6 | 2.66x |
| rmsnorm.bf16.glm-5.3-flash | c1-m8192 | GLM-5.3-Flash (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 31.9 | 13.7 | 2.33x |
| rmsnorm.bf16.glm-5.3-flash | c2-m6 | GLM-5.3-Flash (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 8.6 | 3.6 | 2.38x |
| rmsnorm.bf16.glm-5.3-flash | c2-m96 | GLM-5.3-Flash (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 8.7 | 3.6 | 2.43x |
| rmsnorm.bf16.glm-5.3-flash | c2-m288 | GLM-5.3-Flash (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 3.6 | 3.6 | 1.00x |
| rmsnorm.bf16.glm-5.3-flash | c2-m8192 | GLM-5.3-Flash (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 18.7 | 8.0 | 2.33x |
| rmsnorm.bf16.glm-5.3-flash | c3-m6 | GLM-5.3-Flash (SGLang) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 3.6 | 3.6 | 1.00x |
| rmsnorm.bf16.hy4-flash | c1-m12 | Hy4-flash (vLLM) | `rmsnorm / add_rmsnorm_quant_kernel (aiter HIP rmsnorm, mo...` | hip | 3.6 | 3.5 | 1.04x |
| rmsnorm.bf16.hy4-flash | c1-m24 | Hy4-flash (vLLM) | `rmsnorm / add_rmsnorm_quant_kernel (aiter HIP rmsnorm, mo...` | hip | 3.6 | 3.6 | 1.02x |
| rmsnorm.bf16.kimi-k3.1-pro | c1-m1536 | Kimi-K3.1-Pro (vLLM) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 6.9 | 6.6 | 1.03x |
| rmsnorm.bf16.kimi-k3.1-pro | c1-m16384 | Kimi-K3.1-Pro (vLLM) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 37.8 | 37.4 | 1.01x |
| rmsnorm.bf16.kimi-k3.1-pro | c2-m1536 | Kimi-K3.1-Pro (vLLM) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 11.9 | 4.6 | 2.61x |
| rmsnorm.bf16.kimi-k3.1-pro | c3-m64 | Kimi-K3.1-Pro (vLLM) | `add_rmsnorm_quant_kernel (aiter HIP rmsnorm, module_rmsno...` | hip | 8.3 | 3.6 | 2.31x |
| rmsnorm.bf16.qwen3.8-flash-next | c1-m4 | Qwen3.8-Flash-Next (SGLang) | `rmsnorm / add_rmsnorm_quant_kernel (aiter HIP rmsnorm, mo...` | hip | 3.6 | 3.6 | 1.00x |
| rmsnorm.bf16.qwen3.8-flash-next | c1-m48 | Qwen3.8-Flash-Next (SGLang) | `rmsnorm / add_rmsnorm_quant_kernel (aiter HIP rmsnorm, mo...` | hip | 3.6 | 3.6 | 1.01x |
| rmsnorm.bf16.qwen3.8-flash-next | c1-m320 | Qwen3.8-Flash-Next (SGLang) | `rmsnorm / add_rmsnorm_quant_kernel (aiter HIP rmsnorm, mo...` | hip | 3.8 | 3.7 | 1.02x |
| topk-kpool.f32.glm-5.3-flash | t1 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 36.8 | 22.3 | 1.65x |
| topk-kpool.f32.glm-5.3-flash | t5 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 95.6 | 39.0 | 2.45x |
| topk-kpool.f32.glm-5.3-flash | t2 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 83.5 | 37.3 | 2.24x |
| topk-kpool.f32.glm-5.3-flash | t6 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 103.1 | 41.4 | 2.49x |
| topk-kpool.f32.glm-5.3-flash | t3 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 83.4 | 37.3 | 2.24x |
| topk-kpool.f32.glm-5.3-flash | t4 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 83.1 | 40.6 | 2.05x |
| topk-kpool.f32.glm-5.3-flash | p1 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 117.9 | 75.7 | 1.56x |
| topk-kpool.f32.glm-5.3-flash | p6 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 100.9 | 68.5 | 1.47x |
| topk-kpool.f32.glm-5.3-flash | p4 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 702.2 | 410.5 | 1.71x |
| topk-kpool.f32.glm-5.3-flash | p7 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 50.3 | 42.8 | 1.17x |
| topk-kpool.f32.glm-5.3-flash | p5 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 1248.4 | 598.1 | 2.09x |
| topk-kpool.f32.glm-5.3-flash | p2 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 245.7 | 196.7 | 1.25x |
| topk-kpool.f32.glm-5.3-flash | p3 | GLM-5.3-Flash (SGLang) | `SGLang JIT HIP kpool_topk_transform_kernel<512> (fast_kpo...` | hip | 386.6 | 288.5 | 1.34x |
| topk.f32.decode.glm-5.3 | c1-m72 | GLM-5.3 (SGLang) | `SGLang top-k v2 JIT (topk_transform_paged)` | hip | 48.4 | 47.4 | 1.02x |
| topk.f32.decode.glm-5.3 | c1-m120 | GLM-5.3 (SGLang) | `SGLang top-k v2 JIT (topk_transform_paged)` | hip | 58.4 | 52.4 | 1.11x |
| topk.f32.prefill.glm-5.3 | c1-m24 | GLM-5.3 (SGLang) | `SGLang top-k v2 JIT (topk_transform_ragged)` | hip | 48.8 | 46.9 | 1.04x |
| topk.f32.prefill.glm-5.3 | c1-m72 | GLM-5.3 (SGLang) | `SGLang top-k v2 JIT (topk_transform_ragged)` | hip | 51.5 | 49.1 | 1.05x |
| topk.f32.prefill.glm-5.3 | c1-m120 | GLM-5.3 (SGLang) | `SGLang top-k v2 JIT (topk_transform_ragged)` | hip | 53.3 | 51.6 | 1.03x |
| topk.f32.prefill.glm-5.3 | c1-m32768 | GLM-5.3 (SGLang) | `SGLang top-k v2 JIT (topk_transform_ragged)` | hip | 4711.0 | 4690.8 | 1.00x |
