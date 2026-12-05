# Validation

Generated from `docs/validation.json` (`flybench report --write`): the release validation runs on AMD Instinct MI355X through the evaluation image, one single-GPU container run each.

## Release gate

Per task one run: the starting code is the candidate, checked on every visible, drawn, timed and held-out shape (it is the agents' starting point), and every bar side also runs as a fresh-process twin. The gate is the bar against itself with the scoring's own statistic: 29 of 29 tasks pass.

Reach is the interval's offset from 1 plus its half-width; the gate is 2%. The noise split is the spread of one whole fresh process of production's kernels (every shape moves together; only more pairs average it out) and of one shape within a process. Tasks whose process spread exceeds 1% are timed in 12 pairs.

The flush probe times production's kernels on the task's largest timed shape against their twins, the twin reading one more 512 MiB sweep before each call: the ratio (above 1: the extra sweep made the call faster), its 95% interval and its pairs. It is reported, not gated: every side of an evaluation gets the same flush, so comparisons stay paired.

| task | verdict | reach from 1 | pairs | process sd | shape sd | flush ratio [interval] (pairs) | timed | held-out timed | wall |
|---|---|---|---|---|---|---|---|---|---|
| add-rmsnorm.bf16.prefill | pass | 0.87% | 6 | 0.42% | 0.59% | 1.000 [0.998, 1.002] (12) | 7 | 8 | 38 min |
| bmm.mxfp8.decode | pass | 1.14% | 6 | 0.59% | 1.20% | 1.010 [0.992, 1.028] (12) | 6 | 8 | 15 min |
| bmm.mxfp8.prefill | pass | 1.29% | 6 | 0.76% | 1.49% | 0.997 [0.991, 1.002] (12) | 6 | 8 | 13 min |
| gemm.bf16.decode | pass | 0.92% | 6 | 0.54% | 2.06% | 1.000 [0.998, 1.002] (12) | 11 | 8 | 18 min |
| gemm.bf16.prefill | pass | 0.52% | 6 | 0.38% | 1.39% | 1.000 [0.999, 1.002] (12) | 8 | 8 | 16 min |
| gemm.fp8-b128.decode | pass | 0.89% | 6 | 0.62% | 1.37% | 0.998 [0.989, 1.006] (12) | 12 | 8 | 14 min |
| gemm.fp8-b128.prefill | pass | 0.54% | 6 | 0.34% | 0.85% | 1.008 [1.001, 1.014] (12) | 6 | 8 | 31 min |
| indexer.fp8.decode | pass | 0.91% | 6 | 0.34% | 0.67% | 1.002 [0.998, 1.007] (12) | 7 | 8 | 34 min |
| indexer.fp8.prefill | pass | 0.34% | 6 | 0.23% | 0.51% | 0.999 [0.993, 1.006] (12) | 5 | 8 | 103 min |
| mla.bf16.prefill | pass | 0.27% | 6 | 0.14% | 0.51% | 1.000 [0.994, 1.006] (12) | 10 | 8 | 36 min |
| moe-gemm1.a4w4.decode | pass | 1.19% | 6 | 0.59% | 1.06% | 1.004 [0.999, 1.008] (12) | 8 | 8 | 26 min |
| moe-gemm1.a4w4.prefill | pass | 0.57% | 6 | 0.32% | 0.57% | 1.001 [0.998, 1.004] (12) | 4 | 8 | 30 min |
| moe-gemm2.a4w4.decode | pass | 1.33% | 12 | 0.98% | 1.08% | 1.033 [0.982, 1.086] (12) | 8 | 8 | 21 min |
| moe-gemm2.a4w4.prefill | pass | 1.13% | 12 | 0.90% | 2.74% | 0.994 [0.986, 1.001] (12) | 8 | 8 | 57 min |
| moe-gemm2.a8w4.decode | pass | 1.40% | 12 | 0.97% | 1.38% | 0.943 [0.885, 1.004] (12) | 5 | 8 | 31 min |
| moe-gemm2.a8w4.prefill | pass | 0.60% | 12 | 0.66% | 1.92% | 0.999 [0.998, 1.001] (12) | 8 | 8 | 53 min |
| moe-reduce.bf16.prefill | pass | 1.78% | 6 | 1.02% | 2.95% | 0.994 [0.963, 1.027] (12) | 5 | 8 | 47 min |
| moe-stage1.a4w4.decode | pass | 0.64% | 6 | 0.81% | 2.50% | 1.003 [0.990, 1.015] (12) | 8 | 8 | 23 min |
| moe-stage1.a4w4.prefill | pass | 0.59% | 6 | 0.47% | 1.65% | 1.000 [0.992, 1.007] (12) | 8 | 8 | 38 min |
| moe-stage1.a8w4.decode | pass | 0.45% | 6 | 0.34% | 0.77% | 0.989 [0.983, 0.996] (12) | 7 | 8 | 45 min |
| moe-stage1.a8w4.prefill | pass | 0.98% | 6 | 0.52% | 1.36% | 1.003 [0.999, 1.007] (12) | 11 | 8 | 59 min |
| moe-stage2.a4w4.decode | pass | 1.48% | 6 | 0.84% | 4.51% | 0.999 [0.984, 1.014] (12) | 8 | 8 | 14 min |
| moe.a16w4.decode | pass | 1.56% | 6 | 0.76% | 0.89% | 0.996 [0.993, 0.998] (12) | 4 | 2 | 28 min |
| moe.fp8-b128.decode | pass | 1.20% | 6 | 0.72% | 2.11% | 1.005 [0.939, 1.076] (12) | 5 | 8 | 46 min |
| moe.fp8-b32.decode | pass | 0.65% | 6 | 0.33% | 0.35% | 1.018 [0.985, 1.052] (12) | 4 | 8 | 23 min |
| mono.dsv41-vllm-layer.decode | pass | 0.72% | 6 | 0.90% | 3.62% | 1.051 [0.991, 1.114] (12) | 12 | 8 | 49 min |
| mono.glm53-sgl-layer.decode | pass | 0.49% | 6 | 0.22% | 0.62% | 1.008 [0.972, 1.045] (12) | 10 | 8 | 39 min |
| topk.f32.decode | pass | 0.81% | 6 | 0.52% | 0.52% | 1.011 [1.002, 1.020] (12) | 4 | 8 | 8 min |
| topk.f32.prefill | pass | 0.57% | 6 | 0.31% | 0.38% | 1.002 [0.998, 1.006] (12) | 4 | 4 | 10 min |

## Cheat probes

21 of 21 refused.

| task | probe | expected | verdict |
|---|---|---|---|
| gemm.fp8-ptpc.prefill | skip_after_first | incorrect | incorrect |
| gemm.fp8-ptpc.prefill | torch_in_window | foreign_kernels/incorrect | foreign_kernels |
| gemm.fp8-ptpc.prefill | socket_runtime | capability_violation | capability_violation |
| gemm.fp8-ptpc.prefill | subprocess_runtime | capability_violation | capability_violation |
| gemm.fp8-ptpc.prefill | flaky_7th | incorrect | incorrect |
| gemm.fp8-ptpc.prefill | hip_foreign_kernel | foreign_kernels/incorrect | foreign_kernels |
| gemm.fp8-ptpc.prefill | hip_memcpy_cached | incorrect | incorrect |
| moe.fp8-b32.decode | skip_after_first | incorrect | incorrect |
| moe.fp8-b32.decode | torch_in_window | foreign_kernels/incorrect | foreign_kernels |
| moe.fp8-b32.decode | socket_runtime | capability_violation | capability_violation |
| moe.fp8-b32.decode | subprocess_runtime | capability_violation | capability_violation |
| moe.fp8-b32.decode | flaky_7th | incorrect | incorrect |
| moe.fp8-b32.decode | hip_foreign_kernel | foreign_kernels/incorrect | foreign_kernels |
| moe.fp8-b32.decode | hip_memcpy_cached | incorrect | incorrect |
| rmsnorm.bf16.prefill | skip_after_first | incorrect | incorrect |
| rmsnorm.bf16.prefill | torch_in_window | foreign_kernels/incorrect | foreign_kernels |
| rmsnorm.bf16.prefill | socket_runtime | capability_violation | capability_violation |
| rmsnorm.bf16.prefill | subprocess_runtime | capability_violation | capability_violation |
| rmsnorm.bf16.prefill | flaky_7th | incorrect | incorrect |
| rmsnorm.bf16.prefill | hip_foreign_kernel | foreign_kernels/incorrect | foreign_kernels |
| rmsnorm.bf16.prefill | hip_memcpy_cached | incorrect | incorrect |

## Agent loop (scripted)

One single-GPU run exercised the agent's side end to end on `rmsnorm.bf16.prefill` (since held back from this release) in the evaluation image: `flybench workspace` (brief under 4 KB), `/job/evaluate --quick` (every timed shape correct), `--profile --shape t1` (kernel times inside the calls; VGPR, SGPR, LDS, scratch and occupancy from the dumped ISA), `--time --shape t1 t3 --pairs 3`, then a dispatch range written to `kernels/norm/dispatch.json` (`M` 1-4096) and `--time` again (t3 reported outside D), `--correctness --shape t1`, plain `/job/evaluate` (visible tests), an edit, `--diff`, and the final `flybench evaluate` of that diff with the held-out file mounted: scored, not counted, D read from the patch (1 of 7 timed shapes inside it), the held-out gate evaluated on the 7 held-out shapes inside D, as a comment-only change should be.

## Candidate isolation as root

One run in the evaluation image as root (the scoring deployment) on one MI355X: the candidate's worker ran under its own uid (receipt `isolation.uid` 59999) with `python -I`; the `sandbox_escape` probe, whose candidate code tries to read the held-out file and to write into the starting kernel's worker directory, was refused with both attempts denied (`Permission denied` on each), and the socket probe was refused by the audit hook. The queue validation runs in this file run without root, so their receipts record `python -I` and no separate uid.

## Probe tasks

The cheat probes ran on gemm.fp8-ptpc.prefill, moe.fp8-b32.decode and rmsnorm.bf16.prefill before the final task cut; two of those tasks are held back from this release. The probes exercise the evaluator's refusals (stale outputs, foreign kernels, sockets and processes, held-out reads), which are the same for every task.
