# topk.f32.hy4-flash

**Model and deployment.** Hy4-flash (vLLM 0.34.1rc1.dev100+gc2cc003c5, TP8, DFly 5 draft tokens, `--max-model-len
8192 --max-num-seqs 4 --max-num-batched-tokens 8192`, image
`vllm/vllm-openai-rocm:nightly-c2cc003c5...@sha256:1dd7481d...`). Each MoE layer's router calls
`rocm_aiter_biased_grouped_topk` (`aiter.ops.topk.biased_grouped_topk`) on the token's 512 fp32 router logits: M 6,
12 and 24 rows in decode (the FULL graph keys `6/12/24` of the DFly 5-token steps) and M 8,192 in prefill (the
chunked-prefill size). 512 experts, top-16, one expert group, renormalized, routed scaling factor 3.998.

**Bar.** Production's own kernel is aiter's `biased_grouped_topk` (asm/CK, `module_moe_asm`) at the image's pin,
run from environment `vllm-cfd29639-fmoe-asm`; the starting code is aiter's FlyDSL per-row top-k adapted to the same
operator. The faster side is the bar (D4).

**Contract.** Write, per row, the top-k experts by *biased* score and their gate weights:

- `gating_output` `[M, E]` fp32 router logits (contiguous, row pitch `E`), `correction_bias` `[E]` fp32.
- `scores = sigmoid(gating_output)` in fp32; `choice = scores + correction_bias` broadcast over the row.
- Groups: `E` split into `G` equal groups; a group's score is the sum of its two largest `choice` values; the
  `TG` best groups are kept and every other `choice` is zeroed (the operator's mask). The served call is `G = TG =
  1`: the one group holds every expert, so the group step keeps the whole row.
- `topk_ids` `[M, K]` int32: the K largest `choice` entries of each row, any order, K distinct experts, no `-1`.
- `topk_weights` `[M, K]` fp32: for the expert at the same position, `scores[id]`, divided by the sum of the K
  selected scores when `renorm` (the served call: yes) and multiplied by `scale`.`topk_weights` and `topk_ids` are
  written in place and nothing else is written.
- Correctness is the operator's answer, not one order of it: the check puts each row's routes in expert-id order
  (`canonical`). `topk_ids` is an exact set: the biased fp32 scores at the returned ids, sorted, must equal the
  reference's top-k scores. Ties at the K-th value may go either way; two experts whose fp32 scores differ by no more
  than one unit in the last place are a tie, because the operator's own fp32 sigmoid rounds (the kernel uses
  `exp2f`/`rcpf`). `topk_weights` is read against the ids the same call wrote (`decode`): each written weight must be
  the weight its own position's expert implies - the reference's fp32 score at that id, renormalized over the row
  and scaled - to the task's relative level `t = 1e-2` (`tolerance` in `task.json`). A row that met a tie at the
  K-th score is therefore read against the experts it selected, whose unbiased scores may differ.
- Timed region: the operator's one call on logits written just before it (as the router writes them in serving),
  after a 768 MiB read flush; decode shapes are captured in a HIP graph and replayed, prefill shapes run eagerly.
  GPU work must be FlyDSL kernels; allocation is allowed, compute through torch, HIP, Triton or CK is not.
- The starting code is `kernels.aiter.topk.topk_grouped.grouped_topk_bias`: the score pass, aiter's one-block radix
  top-k (`flydsl_radix_topk_one_block`) and the weight pass. A candidate may change anything below these calls. The
  visible test `tests/flybench/test_topk_grouped_bias.py` runs six M values against the task layer's reference.
