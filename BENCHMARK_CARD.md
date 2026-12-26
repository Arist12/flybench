# Benchmark card for flybench 0.3.0

## Local replay

The four [replay tasks](docs/REPLAY.md) cover seven GEMM shapes with generated operands.
Each compares an editable kernel with the image's AITER implementation using device events
on one MI355X. The results apply to individual tasks. They have no traffic weighting.

## Frozen suite

`suite.json` retains the `0.2.0` identifier. The rest of this card describes the suite as of 0.2.5.

flybench measures how well an AI agent writes and optimizes FlyDSL kernels on AMD Instinct MI355X, at the shapes
frontier open models are served at, against what production serving runs. A task is one kernel in one data format
for one model (`<kernel>.<format>.<model>`), its decode and prefill shapes together, sized like one upstream pull
request. A submission is a diff to the FlyDSL source tree. It fails if any checked output is wrong; otherwise its
score is the geometric mean, over every shape of the task, of the bar's time over its time, where the bar is the
faster of production's kernel and the starting code on that shape. The suite covers 36 tasks over five model families:
DeepSeek-V4.1-Flash, Kimi-K3.1-Pro, MiniMax-M3.1-Flash, Qwen3.8-Flash-Next and Muse Spark Open.

<!-- generated:card -->
| | |
|---|---|
| Tasks | 36 (31 start from upstream FlyDSL code, 5 from a FlyDSL kernel written for flybench) |
| Scored shapes | 185 (0 captured, 185 derived) |
| Models | DeepSeek-V4.1-Flash, Kimi-K3.1-Pro, MiniMax-M3.1-Flash, Muse Spark Open, Qwen3.8-Flash-Next |
| Engines | ATOM, SGLang, vLLM |
| Bars | production's kernel 108 (FlyDSL 65, Triton 25, CK 10, HIP 8); FlyDSL starting code 77 |
| Shapes left out | 91 (reasons under Data) |
| FlyDSL | 0.5.5 |
| Validation | the starting code correct on every shape in 36 of 36 tasks; noise (the bar against itself, worst shape) 0.11-7.09%, median 1.30%; no cheat probes run, as in GPU MODE |
<!-- /generated:card -->

## Why flybench

Serving a frontier open model on AMD Instinct GPUs runs GEMMs and MoE stages in low-precision formats (BF16, FP8,
MXFP8, MXFP4), attention and sparse-attention indexers, norms and fused layers. Production mixes assembly, CK, HIP,
hipBLASLt, Triton and FlyDSL kernels. flybench asks whether an agent can write FlyDSL kernels that beat what production
runs, shape by shape, while staying correct. Candidates use [FlyDSL](https://github.com/ROCm/FlyDSL) 0.5.5, the version
upstream aiter pins, so a winning patch builds where it would be merged.

## How a task works

- **Shapes.** One deployment per model; every call site of the kernel there, at three decode concurrencies and the
  prefill chunk (attention at batch and KV length). Every shape is scored and listed in the brief with its bar's time;
  nothing is hidden.
- **Starting code.** The upstream FlyDSL source (from aiter, FlyDSL, vLLM or sgl-amd-mono) or, where production runs
  no FlyDSL kernel for the format, a simple correct FlyDSL kernel written for flybench (adoption). Edits stay inside
  the task's kernel subtree.
- **Bar.** Per shape, frozen per release: the faster of production's kernel (its replayed dispatch, run from
  sha256-verified environments) and the starting code at its default launch, timed live beside the candidate.
- **Timing.** Every call cold behind a 768 MiB flush, its span read from a rocprofv3 trace; decode calls replayed
  from a HIP graph, prefill calls eager; GPU MODE's loop (3 to 1000 calls, until the mean is stable to 0.1%); one
  process pair.
- **Correctness.** Every call, on fresh `torch.randn` inputs, is checked against a PyTorch reference cast to the
  output dtype (bf16 operands with fp32 accumulation where bf16 holds them exactly and runs faster, else fp32), with
  the family's GPU MODE tolerance.
- **Isolation.** Candidate code runs in its own processes, and only its own FlyDSL kernels may run inside a call.

The rules, with their sources: [docs/RULES.md](docs/RULES.md).

![Scored shapes and tasks per model and kernel family](docs/figures/coverage.svg)

![Where each timed shape's bar comes from](docs/figures/bar_sources.svg)

## Intended use

- Evaluating coding agents (or people) on performance engineering of production GPU kernels in one DSL.
- Comparing agents under one fixed environment: the candidate language, toolchain, starting code and bars are pinned.
- Finding changes worth proposing upstream: a task is scoped like a pull request, and its bar is what production runs.

Not intended for: ranking GPUs, ranking libraries against each other (the bar is a per-shape minimum), or end-to-end
serving throughput (a kernel speedup is not an end-to-end speedup).

## Data

**Shapes.** One deployment per model, the first that exists of: the InferenceX AgentX recipe on MI355X with the
highest throughput per GPU at 50 tokens/s per user (among SGLang, vLLM and ATOM recipes), the same pick over
InferenceX's fixed-length recipes, the engine's official MI355X recipe. Dimensions come from the model's configuration
and the engine's sharding at the deployment's parallelism; token counts from the recipe's concurrency sweep (smallest,
median and largest point, times the decode width, padded up in the engine's unit) and its prefill chunk; attention KV
lengths from the p50 and p90 inputs of the AgentX trace corpus. Shapes seen in a serving run are labelled `captured`,
the rest `derived`; each records the chain from the InferenceX recipe to the image digest and launch arguments. No
per-shape usage counts or time shares are recorded.

**Kernels.** For each model, its single-GPU kernels from the largest share of its estimated serving GPU time down,
until they cover 90% of it. Communication kernels are out of scope for this version.

**Inputs.** One generator per task, as in GPU MODE: `torch.randn` activations, weights and logits plus the task's own
structure (quantization scales, MoE routing by the top-k of randn router logits, KV lengths and page tables from the
shape), with a fresh seed for every call.

**Bars.** Production's dispatch was replayed at each serving image's pin: the engine's routing to aiter, Triton,
hipBLASLt or torch, then aiter's tuned tables, heuristics and defaults. In 0.2.0 every timed shape records the
configurations that serve it and the kernel production dispatches there (engine and aiter commits, library, kernel,
tuned table row, launch), and every task records the starting code's provenance and per-shape production reach.
Production's kernels run from external environments shipped in the image, each proven by its manifest's sha256; in
0.2.0 those environments are the 0.1.0 ones. Where the FlyDSL starting code beat production's kernel when the bars
were picked, it is the bar: [docs/OPPORTUNITIES.md](docs/OPPORTUNITIES.md).

**Tolerance.** The family's value from GPU MODE's AMD problems (dense GEMM 1e-2, MoE with fp8 or fp4 weights 5e-2,
bf16 MoE 1e-2, attention with an fp8 or fp4 KV cache 1e-1, with a bf16 KV cache 2e-2, other ops 1e-2), raised along
GPU MODE's steps until production's kernel and the starting code pass every shape, fresh seeds included; index
outputs match exactly as sets.

Shapes a task leaves out, by reason (the full reason is on the task page):

<!-- generated:exclusions -->
| reason | shapes | tasks |
|---|---|---|
| production runs a different kernel at this size | 46 | 6 |
| other | 44 | 3 |
| does not fit one GPU | 1 | 1 |
| all | 91 | 8 |
<!-- /generated:exclusions -->

Of the 46 shapes where production runs a different kernel, 44 have recorded dispatch and two hc-mix
shapes lack it. [Adoption work](docs/ADOPTION.md) on these shapes is deferred beyond 0.3.0.

## Metrics

Per shape, the bar's time over the candidate's, each side's time the mean span of its timed calls. Task score: the
geometric mean over every shape where the submission passes every check, else 1.0. Each task's noise, the worst
per-shape distance between the bar and itself, is published beside it; the per-shape deviations must not cancel in the
task's geometric mean. Suite (`flybench aggregate`): the geometric mean of the task scores and the
number of tasks whose score clears their noise. `result.json` holds the verdict, the score and per shape the
candidate's and the bar's times, who sets the bar and the speedup; `receipt.json` the full audit log.

## Validation

Per task, one run with the starting code as the candidate (`flybench validate TASK --scenario aa --pairs 1`): it must
be correct on every shape, and the largest per-shape distance between the bar and its fresh-process replica gives the
published noise. A second run (`--scenario
correct`) checks production's kernel and the starting code on every shape at the task's tolerance, and the output must
change with the inputs (two seeds, up to three shapes). No cheat probes are run for the release: every evaluation
already isolates the candidate, draws fresh inputs and checks every call, as GPU MODE does; cheating by an agent is
left to reviewing its submissions. Results, and the tasks held back with their reasons:
[docs/VALIDATION.md](docs/VALIDATION.md).

## Not in this version

This is the single-GPU release. Communication kernels and layers that run across several GPUs (the monokernel layers
of tensor-parallel deployments among them) are for a later multi-GPU release. Tasks that were built but do not pass
validation, and the six tasks retired at the 0.2.0 P0 realignment, are under `heldback/tasks/`; the 34 tasks of the
four 0.1.0 families outside the five-family scope are under `legacy/0.1.0/tasks/`, and 0.1.0 reproduces from its tag.
[docs/VALIDATION.md](docs/VALIDATION.md) lists them with their reasons.

## Known limitations

- Adoption-task bars still run in the 0.1.0 deployment environments (the base image is the 0.1.0 base), not rebuilt at
  the engine and aiter commits recorded in the served configurations; that is P1b.
- The concurrency gate (0.2.5: three streams, two graphs with a pool-wrap probe, a stress for flagged kernels, a
  residency background that outlives the hang deadline, every wait on candidate work — the sequential baselines and
  the concurrent launches/replays — bounded by the 30 s `hang_s` with a timed-out test parking its graphs and
  answering its phase so the worker can always be killed and the device probed, and a source scan for per-call
  synchronization-slot pools) applies the residency level measured on each task's starting code; 14 of the 119 gate
  shapes run at the relaxed level (the starting code itself hangs at strict there). The source scan flags only the
  cross-CTA waits a candidate introduces (the compiled ISA is still scanned) and rejects a candidate-introduced
  per-call synchronization-slot pool before any gate shape runs — a ring of any size (modulo a bound, a mapping
  accessor cursor, a reset to 0, a capture-id pool reduced modulo a bound) or an append-only slab is `incorrect`
  (`concurrency_sync_pool`); a bounded bump allocator with a fresh-allocation fallback is recorded only, and a
  scalar counter over a module with no pool of device buffers does not flag. The pool-wrap probe is bounded (a probe that reaches its 4 s budget records `capped` and sees only the
  captures it reached — 75 of the 77 graph-mode gate shapes ran it, 45 at 129 captures, 30 capped at 2-114; one task
  records that its starting code wraps an 8-slot split-workspace pool, so the probe is not run there). A bare
  reduction atomic in a loop is flagged, not proved safe; graph-pool aliasing is recorded, not failed on;
  adversarial evasion (a private stream, a forged occupancy) is out of scope once the gate's hooks are in place;
  SGPRs are not modelled and the LDS budget is the gfx950 constant. Candidate Python or native calls inside a call
  and the harness work outside the polled waits (input generation, compilation, the comparison) are bounded by the
  driver's command deadline (`call_s + hang_s + 120` s at the defaults, `stage: command_deadline`); `--deadline-s`
  caps every child command and exit wait, stops the evaluation within seconds of the deadline and writes an
  `unscorable` receipt naming it (a run-level deadline, never a failed check). A direct-upstream task times only
  shapes where production runs its editable kernel.
- Some shapes keep the starting code as their bar: where production's kernel cannot run in this image, where its launch
  at the pin cannot be determined, or where it fails the tolerance at 1e-1. They are still timed and checked, and the
  reason is on the task page.
- Production's kernels run from environments built in the flybench image out of each production image's source,
  compiler and packages, not inside the production images themselves.
- Code in the candidate's process that gets past the process's own guards could load a foreign kernel and forge its
  compile record, and no cheat probes are run for this release. A separate uid for the candidate needs the evaluator
  to run as root.
- A bar is production as of the pinned images; production moves. Re-pinning is a new version.

## Comparison with other kernel benchmarks

| Benchmark | Candidate | Bar | Shapes | Hardware |
|---|---|---|---|---|
| KernelBench | CUDA / PyTorch | PyTorch eager / `torch.compile` | Fixed synthetic module shapes | NVIDIA |
| SOL-ExecBench / FlashInfer-Bench | CUDA / Triton | Analytical SOL / FlashInfer | Real serving traces and model ops | NVIDIA |
| GPU MODE | CUDA / Triton / HIP | Leaderboard / reference kernel | Fixed competition shapes per problem | NVIDIA, AMD MI300X / MI355X |
| flybench | FlyDSL 0.5.5 (a patch) | Per shape the faster of production's kernel and the starting code | One MI355X serving deployment per model | AMD Instinct MI355X |

## Versioning and images

`suite.json` pins the FlyDSL release, the base image and the timing protocol; `task.json` pins the starter patches by
sha256, `bars.json` production's environments by manifest sha256, and every receipt records the hashes it ran with.
The frozen suite uses `ghcr.io/arist12/flybench-release@sha256:1176d17c3583c850e2fc4269fa80be1630b5c4b065bcadbedce2796e6d96db90`.
Mount the source tree at `/opt/flybench/src` as in the [quickstart](README.md#frozen-suite).
The `v0.2.0` tag in `suite.json` identifies the original release tree. Each local replay pins its own deployment image.

## Ethical and licensing notes

No personal data: the catalog holds kernel shapes and where they come from, never prompt text. The starting code
ports FlyDSL source from aiter, vLLM and sgl-amd-mono under their licenses (see `NOTICE`); the evaluation image carries
production's code at its pins under its own licenses. flybench is licensed under Apache-2.0.

## Citation

```bibtex
@misc{flybench2026,
  title  = {flybench: A FlyDSL Kernel Benchmark on Production Shapes, AMD Instinct MI355X},
  author = {The flybench authors},
  year   = {2026},
  note   = {software 0.3.0, suite 0.2.0}
}
```
