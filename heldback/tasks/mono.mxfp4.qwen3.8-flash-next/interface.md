One middle verify launch of sgl-amd-mono's Qwen3.8-Flash-Next monokernel for MI355X (gfx950), TP1: four decoder
layers (Gated DeltaNet, Gated DeltaNet, Gated DeltaNet, QSA), each with its two hyper-connection mixers and its MoE, for
R requests x 4 NEXTN verify tokens (S = 4 R rows, row t = request t // 4, draft step t % 4).

`launch = build_qwen38_flash_next_kernel(MonoBuild(plan="gdn,gdn,gdn,qsa", nreq=R, ntok=4, ssm_bf16=True,
seq_p0=True, ring=4, first_src="global", ...))`; `launch(h_in, h_out, ptab, scratch, epoch, launch_id=2, stream)`
(`kernels/monokernel/kimi_k3_sgl/qwen38_flash_next/gfx950/kernel.py`, sgl-amd-mono's `qwen38_flash_next/gfx950/`;
pointer table as `runner.VerifyRunner._tables_for` builds it: `packing.gdn_ptr_row` / `qsa_ptr_row` /
`global_ptr_row`). One launch kind is compiled per R. Shape: `R` (1-8) and `N1` .. `NR`, each request's committed
context (SGLang's `seq_lens`, 320 to 254,729 in the shape family); request r's rows sit at positions N[r] .. N[r] + 3.

- Streams: `h_in` / `h_out` `[S, 10240]` bf16 (4 branches of 2560), and their sum-of-squares partials `[S, 4, 160]`
  f32 (16 columns each; `h_in_ssq` is an input, as the previous launch writes it) in the global row. Per layer, the
  mixer: per-branch Gemma RMSNorm (`hc_norm`, eps 1e-6) -> Hn (bf16); `x = mean_b(sigmoid(W_up silu(W_down Hn / 4))
  * Hn)` (bf16 [S, 2560]); combine `h = bf16(h + block_out * 2 sigmoid(Hn . W_inj_b / 4))` per branch b.
- GDN: W8A8 `in_proj_qkvz` [16384, 2560] and `in_proj_ba` [128 (96 real), 2560] (E4M3, AITER (16, 16) shuffle,
  per-channel f32 scales; per-token dynamic FP8 x, s = amax / 448); causal conv1d (k 4) + SiLU over the committed
  conv state `[slot, 10240, 3]`; l2-normalized q (x 128^-0.5) and k, 16 key / 48 value heads; `beta = sigmoid(b)`,
  `decay = exp(-exp(A_log) softplus(a + dt_bias))`; gated delta rule on the committed bf16 SSM state
  `[slot, 48, 128 (v), 128 (k)]` (f32 recurrence); `og = bf16(rmsnorm(o) w sigmoid(z))`; W8A8 `out_proj`.
  Writes SGLang's verify scratch: request r's state after every token (`L<i>.issm` row r, bf16) and conv window
  (`L<i>.iconv`, `[R, 10240, 6]`).
- QSA: W8A8 `qkv_proj` [13312] (per head q | gate, then k, v) and `index_qk_proj` [640]; Gemma q / k norms, NeoX RoPE
  on the first 64 dims (SGLang's bf16 cos/sin table); K / V written to the bf16 KV cache `[slot, 2, 256]` at
  `out_cache_loc`; raw index keys into the request's 4-slot ring (`req * 4 + pos % 4`, with their positions); each
  completed 4-token group compressed (mean -> norm -> RoPE at its first member) into `comp[req_to_token[first] / 4]`;
  per row, index logits `sum_h relu(q_h . K_b) / sqrt(128)` over its complete blocks, top-512 blocks (all if fewer),
  sparse attention over those blocks' tokens plus the row's open tail (24 q / 2 kv heads, scale 1/16), output
  `bf16(o sigmoid(gate))`, W8A8 `o_proj`.
- MoE: bf16 router `[513, 2560]` (512 experts + shared gate); top-10 softmax renormalized, shared expert weight
  sigmoid(logit 512); MXFP4 experts read in place (SGLang's FusedMoE `w13` `[513, 1536, 1280]`, `w2`
  `[513, 2560, 384]`, AITER layout, intermediate 640 padded to 768): `mid = bf16(silu(x G^T) (x U^T))` on bf16 x,
  `y = sum_e w_e mid D_e^T`.
- Before each call (`pre_call`, outside the timed window, every side): the launch is bound to the call's inputs (layer
  views packed from them, a fresh pointer table) and epoch word 0 moves to a new step. After it (`post_call`): the
  pool writes (KV rows, ring rows and positions, compressed keys, GDN verify scratch) and the `h_out` partials are
  gathered into the checked outputs.
- Timed: the launch alone (compiled once per R by `flyc.compile`, then run compiled), one call per cold HIP-graph
  replay (768 MiB read flush before it, D6), identical for the starting code, production's launch and a candidate.
- Checked against the fp32 reference (`task.py`), every output: `|out - ref| <= atol + rtol |ref|` with
  atol = rtol = 1e-1 (`task.json` tolerance, the fp16/fp4-KV family value; D11); the index-key ring positions
  (`ring_pos`) exactly, an index output. Inputs are one standard-normal draw per call, the router logits included
  (GPU MODE style, D11): each layer's routes are the top-10 of its randn logits.
- Weights and caches are SGLang's layouts and are read in place; host-side packs of the small bf16 tensors (mixers,
  router) may change. GPU work must be FlyDSL kernels. The other launch kinds (prelude, PLE, final mixer, MTP draft)
  are built by the same kernel and must keep building and running for an upstream change.
