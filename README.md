# flybench

flybench measures how well an AI agent writes and optimizes [FlyDSL](https://github.com/ROCm/FlyDSL) kernels on real
production workloads: the kernels open models run when they are served on AMD Instinct MI355X, at the shapes their
deployments call them with. A kernel made faster here can go upstream to FlyDSL, aiter or sgl-amd-mono.

![How a flybench task is built and scored](docs/figures/pipeline.svg)

## What a task is

One kernel, in one data format, for one model, with every shape that model's deployment calls it with:

<!-- generated:task -->
| part | rule | example: `gemm.fp8-b128.glm-5.3` |
|---|---|---|
| Kernel and format | the op the engine calls, in one data format (operand widths and scale granularity); decode and prefill share a task unless the engine runs different kernels for them | fp8 GEMM, 128x128 weight-block and 1x128 activation-group scales |
| Model | one deployment per model: the InferenceX MI355X recipe (SGLang, vLLM or ATOM; agentic traffic first) with the highest throughput per GPU at 50 tokens/s per user, else the engine's own MI355X recipe | GLM-5.3 on SGLang (`glm5.3-fp4-mi355x-sglang-agentic`) |
| Shapes | every call site of the kernel there × 4 token counts: the smallest, median and largest decode batch of the recipe's sweep and the prefill chunk (attention: batch × KV length); every shape is scored | 28: 7 call sites × M 24, 72, 120, 32768 |
| Starting code | the FlyDSL kernel upstream ships for the op, or a plain FlyDSL kernel written for flybench where upstream has none | `kernels/aiter/gemm_a8w8_blockscale.py` |
| Submission | a patch to the task's subtree of FlyDSL's source tree | `kernels/aiter/` |
| Bar | per shape, the faster of production's kernel and the starting code | production's CK kernel on 22 shapes, the starting code on 6 shapes |
| Tolerance | the family's GPU MODE value, raised along GPU MODE's steps until production's kernel and the starting code pass | 1e-2 (GPU MODE `mxfp4-mm`) |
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

Per model, the single-GPU kernels that make up 90% of its estimated serving GPU time. Communication kernels and layers
that need several GPUs are not in 0.1.0.

![Scored shapes and tasks per model and kernel family](docs/figures/coverage.svg)

Every task with its shapes and bars: [task catalog](docs/CATALOG.md).

## Quickstart

One AMD Instinct MI355X with the amdgpu driver, Docker, and about 100 GB of disk for the image (a 23 GB download).
Pick the GPU's render node as in [docker/README.md](docker/README.md#running):

```bash
IMAGE=ghcr.io/arist12/flybench-release@sha256:1176d17c3583c850e2fc4269fa80be1630b5c4b065bcadbedce2796e6d96db90
GPU=/dev/dri/renderD128
docker pull $IMAGE
mkdir -p out
docker run --rm -it --device /dev/kfd --device $GPU \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g $GPU) -v $PWD/out:/out $IMAGE bash
```

Inside the container:

```bash
flybench check                                   # release ok
flybench list                                    # every task
flybench workspace gemm.fp8-b128.mimo-v2.6-flash --dir /job   # a task with 4 shapes
/job/evaluate --quick                            # the starting code, checked on every shape
echo "# an agent's edit" >> /job/repo/kernels/aiter/gemm_a8w8_blockscale.py
/job/evaluate --diff > /out/my.patch             # the submission
flybench evaluate gemm.fp8-b128.mimo-v2.6-flash --patch /out/my.patch --out /out/run1
flybench validate gemm.fp8-b128.mimo-v2.6-flash --scenario aa --pairs 1 --out /out/aa
```

`/out/run1/result.json` holds the score and each shape's times. The edit is a comment, so the score is about 0.64:
at M 1 and 24 the bar is production's CK kernel, 16 us against the starting code's 40 us. `/out/aa` is the task's
validation run (the bar against itself, and the starting code checked on every shape). An agent works in `/job` and
calls `/job/evaluate` ([agent contract](docs/AGENT_CONTRACT.md)); an official score comes from a fresh container
without network ([docker/README.md](docker/README.md#scoring)).

## Documents

[Rules](docs/RULES.md) · [Agent contract](docs/AGENT_CONTRACT.md) · [Benchmark card](BENCHMARK_CARD.md) ·
[Task catalog](docs/CATALOG.md) · [Validation](docs/VALIDATION.md) ·
[Starting code faster than production](docs/OPPORTUNITIES.md) ·
[Add a model or kernel](skills/flybench-add-task/SKILL.md) · [Images](docker/README.md) ·
[Maintaining flybench](AGENTS.md)

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE))
