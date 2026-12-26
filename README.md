# flybench

FlyBench 0.3.0 adds [local GEMM replay](docs/REPLAY.md) for DeepSeek, Qwen, Kimi and MiniMax.
[Check the package offline](#local-replay) and export one of four tasks for a fresh run on a single MI355X.

The benchmark below keeps the `0.2.0` suite identifier and the 36 tasks, 185 scored shapes and bars
from 0.2.5. Replay results stay separate from the suite score.

flybench measures how well an AI agent writes and optimizes [FlyDSL](https://github.com/ROCm/FlyDSL) kernels on real
production workloads: the kernels open models run when they are served on AMD Instinct MI355X, at the shapes their
deployments call them with. A kernel made faster here can go upstream to FlyDSL, aiter or sgl-amd-mono.

![How a flybench task is built and scored](docs/figures/pipeline.svg)

## What a task is

One kernel, in one data format, for one model, with every shape that model's deployment calls it with:

<!-- generated:task -->
| part | rule | example: `gemm.bf16.deepseek-v4.1-flash` |
|---|---|---|
| Kernel and format | the op the engine calls, in one data format (operand widths and scale granularity); decode and prefill share a task unless the engine runs different kernels for them | bf16 GEMM |
| Model | one deployment per model: the InferenceX MI355X recipe (SGLang, vLLM or ATOM; agentic traffic first) with the highest throughput per GPU at 50 tokens/s per user, else the engine's own MI355X recipe | DeepSeek-V4.1-Flash on vLLM (`dsv41flash-fp4-mi355x-vllm-agentic`) |
| Shapes | every call site of the kernel there × 4 token counts: the smallest, median and largest decode batch of the recipe's sweep and the prefill chunk (attention: batch × KV length); every shape is scored | 4: 1 call site × M 1536, 3072, 6144, 16384 |
| Starting code | the FlyDSL kernel upstream ships for the op, or a plain FlyDSL kernel written for flybench where upstream has none | `kernels/aiter/kernels/gemm_a16w16_gfx950.py` |
| Submission | a patch to the task's subtree of FlyDSL's source tree | `kernels/aiter/` |
| Bar | per shape, the faster of production's kernel and the starting code | production's FlyDSL kernel on 4 shapes |
| Tolerance | the family's GPU MODE value, raised along GPU MODE's steps until production's kernel and the starting code pass | 5e-2 (GPU MODE `mxfp4-mm`) |
<!-- /generated:task -->

The agent sees all of it, each shape's bar time included, and can run the evaluation itself. Production picks a
kernel per shape (aiter's GEMM tables are keyed by the exact M, N and K), so a kernel tuned to exactly these shapes is
one production can adopt. Tasks are per model because models rarely share these constants; a task is sized like one
upstream pull request.

## How a task is scored

- **Speedup** per shape: the bar's time over the submission's, both timed in the same evaluation on the same GPU,
  each in its own fresh process.
- **Task score**: the geometric mean of the speedups over every shape, all weighted equally, as GPU MODE ranks its AMD
  problems. The suite score is the geometric mean of the task scores over the tasks not out of N.
- **Correctness**: one wrong output on any checked call fails the submission, which then scores 1.0, as if unchanged.
- **Noise**: each task publishes its bar timed against itself on every shape ([per task](docs/VALIDATION.md)); the
  worst shape's distance from 1 is the task's noise, so a shape-level win or regression inside the rerun spread is not
  called.

## Correctness and timing

Most rules follow GPU MODE's AMD problems ([reference-kernels](https://github.com/gpu-mode/reference-kernels)); the
last column says where each one comes from.

| rule | flybench | source |
|---|---|---|
| Reference | PyTorch on the GPU, on the operands the kernel gets, cast to the output dtype: bf16 with fp32 accumulation where bf16 holds the operands exactly and runs faster, fp32 otherwise (norms, index outputs, fp8 block-scaled GEMM); the oracle compares the output and reference element-wise in fp64 | GPU MODE's 2025 AMD problems (PyTorch references in bf16 and fp16); the choice of bf16 or fp32 measured per family on MI355X |
| Tolerance | per element `\|out - ref\| <= t + t \|ref\|`, the scale-aware `t \|ref\| + t S` where an element sums many terms (S its own scale), or an indexer's separable `t F_r G_j`; t starts at the family's GPU MODE value and steps up 1e-2, 2e-2, 5e-2, 1e-1 until production's kernel and the starting code pass; index outputs are exact sets with the task's tie handling | values and steps: `mxfp4-mm`, `moe-mxfp4`, `mixed-mla` (2026), `moe`, `mla-decode` (2025); the scale-aware form is flybench's: correct fp8 block-scaled GEMMs miss the plain form even at 1e-1 |
| Inputs | fresh `torch.randn` inputs on every call, from a seed the candidate cannot predict; every warmup and timed call is checked | GPU MODE's input generators and recheck |
| Cache | a 768 MiB read flush before every call, so every operand comes from HBM | cold, as GPU MODE times (in serving, weights and KV cache are cold too); 768 MiB measured on MI355X: the smallest flush within 1% of fully cold |
| Time | the call's span on the GPU in a rocprofv3 trace, from its first GPU op's start to its last GPU op's end (kernels, the runtime's copies and fills), gaps included; decode calls replay a HIP graph, prefill calls run eagerly; the score reads this span | GPU time, as aiter's tests measure; graph and eager as the engines run each phase |
| Samples | one warmup call, then 3 to 1000 timed calls until the standard error of their CUDA-event times is under 0.1% of their mean (at most 50 s of that GPU time or 120 s wall; the wall cap can end a loop earlier); clocks are not locked | GPU MODE 2026 `eval.py` |
| Isolation | the candidate runs in its own processes; inside a call only FlyDSL kernels it compiled (and the HIP runtime's copy and fill kernels) may run | GPU MODE's separate processes; FlyDSL-only is flybench's, since a task measures FlyDSL |

Every rule and constant with its source: [docs/RULES.md](docs/RULES.md).

## Coverage

0.2.0 ships 36 tasks over five model families: DeepSeek-V4.1-Flash, Kimi-K3.1-Pro, MiniMax-M3.1-Flash,
Qwen3.8-Flash-Next and Muse Spark Open. Per model, the single-GPU kernels that make up 90% of its estimated serving
GPU time. Communication kernels and layers that need several GPUs are not in this release.

![Scored shapes and tasks per model and kernel family](docs/figures/coverage.svg)

Every task with its shapes and bars: [task catalog](docs/CATALOG.md).

## What changed in 0.2.0

- **Bars re-pinned per shape.** Every timed shape records the configurations that serve it and the kernel production
  dispatches there: engine and aiter commits, library, kernel, tuned table row and launch. The bar is that kernel's
  replay or the starting code, shape by shape.
- **Starter provenance.** Each task records the starting code's repository, path and commit, production's reach on
  every shape, and whether a win is a direct upstream diff or an adoption.
- **Reach check at freeze time.** `flybench check` and `flybench freeze` fail when a shape, a bar or a production
  commit no longer matches the recorded dispatch (`flybench/reach.py`), and when a direct-upstream task times a
  shape whose production reach is not `production` (RULES: direct-upstream tasks).
- **Five families, 36 tasks.** The six tasks this release retires (no served configuration reaches them) are in `heldback/tasks/`; the 34 tasks of
  the four 0.1.0 families outside the five-family scope are in `legacy/0.1.0/tasks/`. 0.1.0 reproduces from its tag.
  [Changelog](CHANGELOG.md).

## Known limits

- Adoption-task bars still run in the 0.1.0 deployment environments (the base image is the 0.1.0 base), not rebuilt at
  the engine and aiter commits recorded in the served configurations; a later release rebuilds them.
- The concurrency gate (0.2.5: three streams, two graphs with a pool-wrap probe, a stress for flagged kernels, a
  residency background that outlives the hang deadline, every wait on candidate work — the sequential baselines and
  the concurrent launches/replays — bounded by the 30 s `hang_s` with a timed-out test parking its graphs and
  answering its phase so the worker can always be killed and the device probed, and a source scan for per-call
  synchronization-slot pools) applies the residency level measured on each task's starting code; 14 of the 119 gate
  shapes run at the relaxed level, where the starting code itself hangs when the device is squeezed below its
  one-wave room, so a candidate may rely on one-wave co-residency on exactly those shapes. The source scan flags only
  the cross-CTA waits a candidate introduces (waits on unchanged starting code are reported, never flagging; the
  compiled ISA is still scanned) and rejects a candidate-introduced per-call synchronization-slot pool before any
  gate shape runs: a ring of any size (`% N`, `& (N - 1)`, a mapping-accessor cursor, a cursor reset to 0, or a
  capture-id pool reduced modulo a bound) or an append-only slab fails `incorrect` (`concurrency_sync_pool`); a
  bounded bump allocator with a fresh-allocation fallback is recorded in `checks.concurrency.sides.<side>.scan.source.sync_pools`
  and does not fail, and a scalar counter over a module with no pool of device buffers does not flag. The scan is
  static over the candidate's changed Python files: a pool reached through a wrapper object's attribute or a native
  helper is not seen. The pool-wrap probe is bounded: a
  probe that reaches its 4 s budget records `capped` and sees only the captures it reached (in the 36-starter sweep,
  75 of the 77 graph-mode gate shapes ran it: 45 at 129 captures in 2.0-3.67 s, 30 capped at 2-114 captures; 2 are
  excepted on the `gqa-blocksparse.bf16-nvfp4.decode.minimax-m3.1-flash` task, which records
  `concurrency.pool_wrap`). A kernel whose cross-CTA wait is a bare reduction atomic is flagged by the source/ISA
  scan, not proved safe: the stress decides. Graph-pool aliasing is recorded, not failed on; adversarial evasion
  (a private stream, a forged occupancy, stalling capture to reach the budget) is out of scope once the gate's hooks
  are in place; SGPRs are not modelled and the LDS budget is the gfx950 constant. A strict residency background that
  leaves fewer than ~4 free candidate slots per XCD starves a 16-32 CTA grid; no gate shape is below 6 free slots
  per XCD. Candidate Python or native calls inside a call and the harness work outside the polled waits (input
  generation, compilation, the comparison) are bounded by the driver's command deadline (`call_s + hang_s + 120` s
  at the defaults, `stage: command_deadline`); `--deadline-s` caps every child command and exit wait, stops the
  evaluation within seconds of the deadline and writes an `unscorable` receipt naming it (a run-level deadline, never
  a failed check).
- Bars are re-picked where production's dispatch is slower than the starting code at its default launch (38 shapes
  in 10 tasks, plus 4 launch bars in 2 tasks, 0.2.1); `flybench freeze` refuses and `flybench check` reports a
  validation run or task whose unchanged starting code already beats the bars production sets (its own kernels and
  its own launch of the task's FlyDSL kernel) beyond the published noise (RULES D4).
- A direct-upstream task times only shapes where production runs its editable kernel. Adoption work on
  [44 excluded shapes](docs/ADOPTION.md) with recorded production dispatch is deferred beyond 0.3.0.
  Two earlier hc-mix exclusions still lack dispatch records.
- Some shapes keep the starting code as their bar: where production's kernel cannot run in this image, where its launch
  at the pin cannot be determined, or where it fails the tolerance at 1e-1. The reason is on the task page.

## Quickstart

### Local replay

With Python 3.10 or later, run from this source tree or install the wheel in a clean environment.
The replay commands include seven input shapes and need no external data.

```sh
unset FLYBENCH_ROOT
python3 -m flybench replay list
python3 -m flybench replay check --json
python3 -m flybench replay export deepseek --out ../deepseek
python3 -I -S ../deepseek/replay.py check --json
```

Offline checks validate the package. A [new measurement](docs/REPLAY.md#what-passes) requires
Linux, Docker, one MI355X and the task's pinned image.

### Frozen suite

Use one AMD Instinct MI355X with the amdgpu driver, Docker and about 100 GB of disk for the image
(a 23 GB download). From this source root, mount the tree over `/opt/flybench/src` in the existing image.
Pick the GPU's render node as in [docker/README.md](docker/README.md#running).

```bash
IMAGE=ghcr.io/arist12/flybench-release@sha256:1176d17c3583c850e2fc4269fa80be1630b5c4b065bcadbedce2796e6d96db90
GPU=/dev/dri/renderD128
docker pull $IMAGE
mkdir -p ../out
docker run --rm -it --device /dev/kfd --device $GPU \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g $GPU) \
  -v "$PWD:/opt/flybench/src:ro" -v "$PWD/../out:/out" $IMAGE bash
```

Inside the container:

```bash
flybench check                                   # release ok
flybench list                                    # the 36 tasks
flybench workspace gemm.bf16.deepseek-v4.1-flash --dir /job   # a task with 4 shapes
/job/evaluate --quick                            # the starting code, checked on every shape
echo "# an agent's edit" >> /job/repo/kernels/aiter/kernels/gemm_a16w16_gfx950.py
/job/evaluate --diff > /out/my.patch             # the submission
flybench evaluate gemm.bf16.deepseek-v4.1-flash --patch /out/my.patch --out /out/run1
flybench validate gemm.bf16.deepseek-v4.1-flash --scenario aa --pairs 1 --out /out/aa
```

`/out/run1/result.json` holds the score and each shape's times. The edit is a comment, so the score is about 1: on
every timed shape the bar is production's launch of the starting code itself (the 4 hipBLASLt-bar shapes were
excluded from timing, [docs/ADOPTION.md](docs/ADOPTION.md)). `/out/aa` is the task's validation run (the
bar against itself, and the starting code checked on every shape). An agent works in `/job` and calls `/job/evaluate`
([agent contract](docs/AGENT_CONTRACT.md)); an official score comes from a fresh container without network
([docker/README.md](docker/README.md#scoring)).

## Documents

[Rules](docs/RULES.md) · [Agent contract](docs/AGENT_CONTRACT.md) · [Benchmark card](BENCHMARK_CARD.md) ·
[Task catalog](docs/CATALOG.md) · [Validation](docs/VALIDATION.md) ·
[Starting code faster than production](docs/OPPORTUNITIES.md) · [Deferred shapes](docs/ADOPTION.md) ·
[Changelog](CHANGELOG.md) ·
[Add a model or kernel](skills/flybench-add-task/SKILL.md) · [Images](docker/README.md) ·
[Maintaining flybench](AGENTS.md)

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE))
