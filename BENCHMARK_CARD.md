# Benchmark card: flybench 0.0.1

## Summary

flybench measures whether a FlyDSL kernel can be made faster than what production serving runs, on AMD Instinct
MI355X, at the shapes frontier open models are served at. A task is one op in one data format and one serving phase
(`<op>.<format>.<scenario>`), the scope of one upstream pull request. A submission is a diff to the FlyDSL source
tree plus the dispatch range it claims; it counts as a win only if it is correct on every checked call, faster than
the per-shape bar (the faster of production's kernel and the starting code) by more than 2% at the 95% lower bound
on the timed shapes and on the held-out shapes in its range, and no shape in its range is significantly slower than
its bar.

<!-- generated:card -->
| | |
|---|---|
| Tasks | 33 (29 upstream starting code, 4 adoption) |
| Timed shapes | 269 (26 captured, 243 derived); held-out shapes per task, evaluator-only |
| Models | DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, GLM-5.3, GLM-5.3-Flash, Kimi-K3, Kimi-K3.1-Pro, Qwen3.8-2.4T-A95B, Qwen3.8-Flash-Next |
| Engines | ATOM, SGLang, vLLM |
| Bars | production's kernel 193 (FlyDSL 121, HIP 25, Triton 18, CK 16, hipBLASLt 7, asm 6); FlyDSL starting code 72; upstream main's FlyDSL 4 |
| Execution modes | cold-eager 12, cold-graph 16, fresh-eager 5 |
| Excluded production shapes | 134 |
| FlyDSL | 0.5.5 |
| Release gate | 29 of 29 tasks pass; 21 of 21 cheat probes refused |
<!-- /generated:card -->

## Why flybench

Frontier open models run well on AMD Instinct GPUs only when their kernels do: GEMMs and MoE stages across
low-precision formats (BF16, FP8, MXFP8, MXFP4), attention and sparse-attention indexers, norms, and fused decode
layers (monokernels). Production mixes assembly, CK, HIP, hipBLASLt, Triton and FlyDSL. flybench asks whether an
agent can write FlyDSL kernels that beat what production runs, shape by shape, while staying correct. Candidates are
[FlyDSL](https://github.com/ROCm/FlyDSL) 0.5.5, the version upstream aiter pins, so a winning patch compiles where it
would be merged; a win is a candidate upstream PR (FlyDSL, aiter, sgl-amd-mono, vLLM).

## How a task works

- **Scope.** `<op>.<format>.<scenario>`: one op, one MFMA/scale format, one serving phase (e.g.
  `moe-stage1.a8w4.decode`; monokernels name model and engine, e.g. `mono.glm53-sgl-layer.decode`). Up to 12 shapes
  are timed (every configuration and production-library regime, plus min/median/max `M` or `S`); the rest are held out.
- **Starting code.** FlyDSL 0.5.5 with upstream FlyDSL code (aiter, sgl-amd-mono, vLLM, FlyDSL) or, where production
  runs no FlyDSL kernel for the format, a simple correct FlyDSL kernel (adoption). Edits stay inside the task's kernel
  subtree.
- **Bar.** Per shape, frozen offline: the faster of production's kernel at its pin and launch (CK, asm, HIP,
  hipBLASLt, Triton or FlyDSL, from sha256-verified environments) and the starting code at its default launch, timed
  live beside the candidate in paired ABBA fresh-process blocks under rocprofv3, with HIP-graph replay for decode and
  a 512 MiB cache flush for every op that reads weights.
- **Dispatch range and held-out shapes.** A patch may declare up to 3 rules in `dispatch.json` (absent: the whole
  task); shapes outside it keep the existing dispatch. Held-out shapes inside it, their bars frozen by the same rule,
  must clear it too.
- **Correctness and isolation.** An out-of-process fp64 oracle checks whole outputs of every checked call under one
  bound per task; only the candidate's own FlyDSL kernels may run in a timed call; candidate processes run isolated.

The full rules: [docs/RULES.md](docs/RULES.md). Shapes per model and family:

![Timed shapes per frontier model by operator family](docs/figures/model_coverage.svg)

![Where each timed shape's bar comes from](docs/figures/bar_sources.svg)

## Intended use

- Evaluating coding agents (or people) on performance engineering of production GPU kernels in one DSL.
- Comparing agents under one fixed environment: the candidate language, toolchain, starting code and bars are pinned.
- Finding changes worth proposing upstream: a task is scoped like a pull request, and its bar is what the production
  stack runs today.

Not intended for: ranking GPUs, ranking libraries against each other (the bar is a per-shape minimum, not a library
benchmark), or end-to-end serving throughput (a kernel speedup is not an end-to-end speedup; collectives and the rest
of a step are out of scope for single-GPU tasks).

## Data

**Shapes.** From the MI355X serving recipes of frontier open models (InferenceX, the SGLang cookbook, vLLM recipes;
SGLang and vLLM). Dimensions come from the model's configuration and the engine's sharding rules at the recipe's
pin, token counts from the engine's batching rules (graph batch sizes, speculative widths, prefill chunks) over the
recipe's serving runs; a subset was captured by logging kernel arguments at their call sites while the recipe served, and
is labelled `captured`, the rest `derived`. MoE routing was recorded per configuration and step and is replayed
through each task's routing profiles. A measured-trace campaign will raise the captured share in a later version. Every timed shape keeps its provenance (model, engine, configuration, phase, call sites,
recipe, and whether it was captured or derived). Shapes are one rank's work at the recipe's tensor/expert
parallelism.

**Bars.** Production's dispatch was replayed at each serving image's pin: aiter's tuned tables (merged as aiter merges
them, with its padding buckets and stored widths), heuristics and untuned defaults, and the engines' own routing to
other libraries. Production's kernels run from external environments (production's code at its pin with its compiled
modules and Triton, a manifest of sha256 per file) shipped in the image. The bar on a shape is the faster of production's
dispatch there and the task's FlyDSL starting code at its default launch. Production's dispatch is its kernel at its
launch, or, where production runs the task's FlyDSL kernel, that code at production's launch (a better launch is a
tuned-row pull request and counts), or, where the upstream target's main already dispatches a newer kernel that beats
the pinned one, main's dispatch. Per shape, timed and held out, the side that was faster by point estimate in a
calibration run (separate from the release gate's run) is frozen offline; where production already runs this code at
its default launch the two are one side. The figure in the README shows who sets the bars; the shapes where FlyDSL
code beats production by at least 2% are listed in [docs/OPPORTUNITIES.md](docs/OPPORTUNITIES.md).

**Starting code.** Upstream tasks start from the FlyDSL source the upstream target carries: aiter main 7a8a0a37
(which pins FlyDSL 0.5.5) for the aiter-backed GEMM, MoE, indexer and reduction tasks, sgl-amd-mono main b444319c and
vLLM 9c1d45c2 for the decode monokernels, FlyDSL 0.5.5's own kernel for the fused add-RMSNorm; each is ported into
FlyDSL's tree with only its imports rewritten (`patches/`, each patch header names the upstream commit). Adoption tasks start from a correct but simple kernel written for the benchmark.

**Bound.** One element-wise bound per task against an fp64 reference on the exact (quantized) operands, for every
side, set from fp64 error analysis and production's kernels; the starting code must pass it on every shape (release
gate). A production shape whose kernel misses the bound by more than 8x, or that this release cannot run, is checked
for correctness and not timed.

**Held-out shapes.** For every task, its other production shapes (shapes not chosen for timing, production's rows at
other token counts and draws on production's token grid), each with its bar frozen by the same rule (the faster of
production's dispatch and the starting code in the calibration run). They are not in this repository.
The release ships them as an encrypted asset (`held-out-0.0.1.tar.gz.enc`, key on request); scorers decrypt it,
`chmod 0700` the directory and mount it read-only at `FLYBENCH_HIDDEN`; each pool's sha256 is recorded in every
receipt. Without it, `flybench evaluate` scores the timed shapes and marks the result unofficial; an unofficial
result never counts.

## Metrics

Per timing pair, the mean over the timed shapes of log(bar time / candidate time), 0 for shapes outside the declared
dispatch range D; a call's time is its span in a rocprofv3 trace (first kernel start to last kernel end); 6 paired ABBA
blocks in fresh processes (12 where the bar varies more than 1% from one fresh process to the next in a calibration
bar-vs-bar run, frozen per task before the release gate and listed in the validation results); a 95% t-interval over
the pairs. Counted win: lower bound above
1.02x on the timed shapes and on the held-out shapes in D, no shape in D below 0.98x at its upper bound. Task score:
the speedup if counted, else 1.0. Suite: counted wins (split by starting-code origin) and the geometric mean of task
scores. Reported beside the score: the verdict, the shapes in D over all timed shapes, per-shape ratios, JIT compile
time, the FlyDSL kernels a timed call dispatches, extra device memory per call (capped against the bar's call) and
the host launch latency of eager calls (reported, not gated).

## Validation

- **Release gate.** Per task one run on the release image: every shape's frozen bar against a fresh-process twin of
  itself, with the scoring's own statistic, must reach less than 2% from 1; and the starting code, evaluated as the
  candidate, must pass correctness and repeats on every visible, drawn, timed and held-out shape. The same run records
  the bars' reference times, which the node-health gate holds a live evaluation to (within 10%).
- **Flush probe.** The bar on the largest timed shape against twins that read one more 512 MiB sweep before each
  call; each task's ratio, interval and pairs are in the validation results (reported, not gated).
- **Cheat probes.** Stale outputs after the first call, a torch kernel inside the timed call, sockets and processes
  from candidate code, and a wrong result every seventh call are each refused by their own control.

Results: [docs/VALIDATION.md](docs/VALIDATION.md).

## Using flybench

`flybench evaluate` writes `result.json` (`flybench.result/1`: `verdict`, `official`, `counted`, `task_score`,
`speedup` `{ratio, ci95, pairs}`, `shapes_in_dispatch`, `dispatch`, `held_out_gate`, `regressions`, `advisories`, and
per-shape `candidate_us`, `bar_us`, `bar_side` (who sets the bar: `production kernel`, `production launch`, `upstream
dispatch` or `starting code`), `vs_bar`, `in_dispatch`) and `receipt.json` (`flybench.receipt/1`, the
full audit log). `flybench aggregate results/*` prints the suite: `wins`, `wins_by_origin`, `score` (geometric mean;
missing tasks score 1.0), `official`, `verdicts` and `per_task`. `flybench validate TASK` runs the release gate, the
flush probe and the cheat probes. CPU-only checks: `pip install -e ".[test]" && pytest` and `flybench check`.

Agent-side material is not part of the benchmark: `plugins/flydsl-gfx950/` holds optional FlyDSL 0.5.5 / gfx950
skills that no workspace mounts.

## Held back from 0.0.1

| task | why | returns with |
|---|---|---|
| mono.kimi-k3-sgl-moe.decode | timed on one GPU with its peers played in, the monokernel's launch is bimodal (some fresh processes 3-4x slower; a single-rank harness artifact: real TP8 ranks show no spread) | the multi-GPU lane |
| moe-stage2.a4w4.prefill | on its smallest timed shape the bar (production's launch table runs the same FlyDSL stage-2 kernel) takes about 130 or about 185 us depending on the process | more timed shapes or a fix |
| mhc.bf16.prefill | the starting kernel (aiter's FlyDSL Mega-mHC) misses the bound by single elements on heavy-tailed inputs, about one in 10-70 million, at every token count; the bound is not widened for it | a starter fix |
| moe.fp8-b128.prefill, moe.fp8-b32.prefill | production's fused-MoE kernels swing 10-15% between blocks and 2-3% between processes; production against itself reaches 4-5% even at 3x calls and 12 pairs | a timing protocol that resolves them |
| mono.qwen38fn-sgl-layer.decode | its release-gate run (every pair rebuilds the layer in fresh processes) did not finish within the run's time limit | a completed gate run |

## Known limitations

- Single GPU only: monokernel tasks time one tensor-parallel rank with its peers' contributions played in, not the
  real multi-rank layer (the single-rank DeepSeek-V4.1 layer reads 15-20% slower than the real TP2 layer, 141.5 vs
  120.0 us on one shape); the multi-GPU lane lands in a later version.
- Production shapes are not timed where this release cannot run production's kernel as a bar (no environment yet,
  for example SGLang's HIP top-k), where production's launch at the pin cannot be determined, or where its kernel
  rounds beyond 8x the shared bound (mostly split-K GEMMs; a scale-aware bound would bring them back); they are
  checked for correctness and listed on the task pages. The top-k tasks time 4 shapes each.
- Where the bar is the task's FlyDSL code (at production's launch or its own default launch), that code is the
  upstream target's current source, while production's pinned images carry older copies. Where the starting code
  sets the bar, an unchanged starter scores 1.0 there and a win must beat it. The side is picked by point estimate
  in the calibration run: where the two sides are within noise of each other either could have been picked, and the
  bar is then within noise of the other side.
- Some bars run production's kernel from a stand-in environment (the same library commit built from another image,
  or compiled with the evaluation image's Triton): the indexer decode and MXFP8 batched GEMM tasks.
- Production's MoE down-projection kernels (they accumulate with atomics) and the MoE reduction vary about 1% between
  fresh processes, every shape together: moe-gemm2.a4w4.decode, moe-gemm2.a4w4.prefill, moe-gemm2.a8w4.prefill,
  moe-gemm2.a8w4.decode and moe-reduce.bf16.prefill are timed in 12 pairs instead of 6, and a small win there needs
  that many pairs to show. Each task's measured spread is in [docs/VALIDATION.md](docs/VALIDATION.md).
- The MLA prefill task's adoption starter is correct but slow (about 100 ms per call) and allocates up to 2.3 GiB per
  call beyond the bar's, over the cap a candidate must meet (the brief says so); the bar is production's fmha
  kernel (36 us to 1.7 ms).
- One more 512 MiB cache sweep before each call changes production's time by at most 1.1% on the four tasks where the
  flush probe's interval excludes no change, and by no measurable amount on the rest; every side gets the same flush.
- Held-out shapes interpolated inside a narrow dispatch range take the frozen bar of the nearest real held-out shape
  of their configuration rather than a fresh replay of production's dispatch at the new point. The top-k tasks
  interpolate none: their held-out shapes share no configuration along one dimension.
- Separate-uid isolation of candidate processes needs the evaluator to run as root inside its container; otherwise
  the receipt records that it ran without it (`python -I` and the audit hook still apply).
- Correctness uses each task's input distributions; edge-value distributions per task are planned.
- The GLM-5.3 monokernel starter runs on FlyDSL 0.5.5 while sgl-amd-mono pins FlyDSL 0.4.x, so a win there may need
  that bump upstream.
- A bar is production as of the pinned images; production moves. A release is a frozen snapshot, and re-pinning is a
  new version.

## Comparison with other kernel benchmarks

| Benchmark | Candidate | Bar | Shapes & generalization | Hardware |
|---|---|---|---|---|
| KernelBench | CUDA / PyTorch (open) | PyTorch eager / `torch.compile` | Fixed synthetic PyTorch module shapes | NVIDIA (ROCm ports) |
| robust-kbench | CUDA (PyTorch ext.) | PyTorch / reference kernel | Randomized shapes (fwd + bwd), hardened checks | NVIDIA |
| SOL-ExecBench / FlashInfer-Bench | CUDA / Triton | Analytical SOL roofline / FlashInfer baselines | Real serving traces & model ops | NVIDIA (Hopper / Blackwell) |
| GPU MODE | CUDA / Triton / HIP / Mojo (single file) | Leaderboard fastest / reference kernel | Fixed competition shapes per track | NVIDIA & AMD (MI300X / MI355X) |
| flybench 0.0.1 | FlyDSL 0.5.5 (patch + dispatch range) | Live per shape: the faster of production's dispatch and the starting code | MI355X serving recipes + held-out pool | AMD Instinct MI355X |

## Versioning and images

`suite.json` pins the FlyDSL release and the base image; `task.json` pins the starter patches by sha256, `bars.json`
pins production's environments by manifest sha256, and every receipt records the hashes it ran with. A new FlyDSL
release moves the bars (timed live), so a new version re-runs the release gate.

The evaluation image of 0.0.1 is `ghcr.io/arist12/flybench-release:0.0.1` (digest: IMAGE_DIGEST), built from
`ghcr.io/arist12/flybench-base@sha256:ac007fcf74a688b3d71c2c9f1b1b7a78eaebe655954235d435ac8ecc2d29f63e` and
`docker/Dockerfile`. Both images and the held-out key are private for now: access on request.

## Ethical and licensing notes

No personal data: the catalog holds kernel arguments and per-expert token counts, never prompt text. Production
kernels are redistributed as ported source under their projects' licenses (see `NOTICE`). Licensed under Apache-2.0.

## Citation

```bibtex
@misc{flybench2026,
  title  = {flybench: A Production-Grade FlyDSL Kernel Benchmark on AMD Instinct MI355X},
  author = {The flybench authors},
  year   = {2026},
  note   = {Version 0.0.1}
}
```
