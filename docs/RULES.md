# Rules

The rules every flybench task, bar and evaluation follows. They hold for the bar and the candidate alike. Rules carry
their design point (D1-D20), the number the code cites. Where a rule follows GPU MODE's AMD problems
([gpu-mode/reference-kernels](https://github.com/gpu-mode/reference-kernels) at `5b8c7e9`: `problems/amd` from 2025,
`problems/amd_202602` from 2026), it says so.

## Tasks

- **A task** is one kernel in one data format for one model, named `<kernel>.<format>.<model>`. The kernel is the op
  the engine calls. The format changes when the MFMA operand bit-width or the scale granularity changes (bf16,
  fp8-b128, mxfp8, a8w4, a4w4 and a16w4 are different formats). Models with identical constants for the kernel share
  one task. (D14)
- **Decode and prefill together.** A task holds the kernel's decode and prefill shapes. Only where the engine calls
  different kernels in the two phases (paged decode and prefill attention, the indexer, top-k) are there two tasks,
  with `decode` or `prefill` in the name. (D14)
- **Which kernels.** For each model, its single-GPU kernels from the largest share of its estimated serving GPU time
  down, until they cover 90% of it. Communication and layers that need several GPUs are not in this version; they are
  for a later multi-GPU release. (D18, D20)
- **What the agent gets:** the starting code, every shape with its bar's time, the correctness rule and a command that
  runs the evaluation locally. (D1)
- A task whose output does not change with its inputs is not a benchmark: validation runs two seeds on up to three of
  its shapes and requires different outputs. (D17)

## Shapes

- **Deployment.** Each model has one deployment, the first that exists of (D13, D14):
  1. the InferenceX AgentX recipe on MI355X with the highest throughput per GPU at 50 tokens/s per user (the point
     InferenceX compares at), among SGLang, vLLM and ATOM recipes, the engines whose dispatch flybench replays;
  2. the same pick over InferenceX's fixed-length MI355X recipes;
  3. the engine's official MI355X recipe (SGLang cookbook, then vLLM recipes, then ATOM) at its default parallelism.

  The InferenceX snapshot date is recorded. In a disaggregated recipe, decode shapes come from the decode instance and
  prefill shapes from the prefill instance.
- **Configurations.** Every call site of the kernel in that deployment is one configuration: its constants (N and K;
  experts, top-k, hidden and expert sizes; heads, KV heads, head size, page size, KV dtype) at the deployed tensor and
  expert parallelism. (D14)
- **Four token counts per configuration.** Decode M at the smallest, median and largest concurrency point of the
  recipe's sweep, times the decode width (1 + draft tokens), padded up in the engine's own unit (SGLang's graph sizes
  count requests, vLLM's capture sizes count tokens; above the largest capture size M stays as is; never padded down).
  Prefill M is the chunked-prefill size rounded up to a power of two. A recipe without a sweep takes the smallest
  batch (1 request), the graph batch cap and their geometric midpoint. (D14)
- **Attention** varies batch and KV length: decode takes the three concurrency points times the p50 and p90 input
  lengths of the AgentX trace corpus the recipe serves; prefill takes the chunk with no cached prefix and with the p90
  length as prefix. GPU MODE's `mixed-mla` varies batch and KV length the same way. (D14)
- **Every shape is scored** and listed in the brief with its bar's time; there is no cap per task. Identical shapes
  are listed once. A shape runs as declared: one that cannot run on one GPU (memory, a launch limit) is dropped with its
  reason, never shrunk; so is a derived shape at which the deployment turns out to run another kernel or none.
  (D2, D14, D15)
- **Provenance.** Every shape is `captured` (seen in a serving run) or `derived` (from the model's configuration and
  the engine's code) and records the chain: InferenceX scenario and recipe script (repository, path, commit or date),
  engine and version, image digest, launch arguments and parallelism, capture file. (D13)
- Decode shapes run as HIP-graph replays and prefill shapes eagerly, as the engines run them. (D14)

## Bars

- **Production's kernel** on a shape is found by replaying production's dispatch at the deployment's image: the
  engine's routing (aiter, Triton, hipBLASLt or torch), then aiter's dispatch (its tuned table at the exact M, then at
  aiter's padded M levels, then its default; MoE by its power-of-two token bucket). It runs from an environment built
  from that image's source and checked by sha256. (D4, D13)
- **The bar** is the faster of production's kernel and the task's starting code at its default launch, timed under
  these rules: the starting code is the bar only where production's time over its time is above 1.00. Bars are frozen
  per release and re-picked when a pin moves. (D4)
- A bar's time is never scaled, and a launch found by a sweep is never a bar. Where production's kernel cannot run
  here or fails the tolerance at 1e-1, the starting code is the bar and the reason is recorded; the shape is still
  timed and checked. (D4, D11)

## Correctness

- **Reference.** PyTorch on the GPU, on the task's exact operands, cast to the task's output dtype. Where bf16 holds
  the operands exactly (bf16 inputs; fp8 and fp4 codes with power-of-two scales) and that makes the reference faster,
  they stay bf16 and every matmul accumulates in fp32; fp32 block scales multiply fp32 partial sums, one K block at a
  time, and norm statistics, softmax and other reductions stay fp32. Everything else runs in fp32, including every
  index output (top-k), the norms and fp8 block-scaled GEMM, where bf16 operands measured outside the tolerance or
  slower. GPU MODE's 2025 AMD references are PyTorch in bf16 or fp16, and its 2026 problems check against aiter's own
  kernels; flybench keeps an independent PyTorch reference and computes it for every checked call. (D11)
- **Check.** Every output element: `|out - ref| <= atol + rtol * |ref|`, with atol = rtol = t. A NaN or Inf fails.
  Index outputs (top-k ids, sampled ids) must match as sets, with the task's tie handling. (D11)
- **Scale-aware form.** A task whose elements sum many terms may check `|out - ref| <= t * |ref| + t * S` instead,
  where S is the element's own scale (for a GEMM element, `sqrt(sum_k (a_mk * b_nk)^2)`). The form may add at most
  half an ulp of the output dtype for the final rounding and, for an fp8 or fp4 output, one quantization step; it has
  no other term. (D11)
- **Tolerance.** t starts at the family's GPU MODE value (table below) and moves up GPU MODE's steps
  1e-2 -> 2e-2 -> 5e-2 -> 1e-1 until production's kernel and the starting code both pass every shape, fresh seeds
  included. A shape on which the starting code still fails at 1e-1 is dropped with its reason. (D11)
- **Inputs.** One generator per task, as in GPU MODE: `torch.randn` activations, weights and logits, then the task's
  real structure: quantization with its scales, MoE routing by the top-k of randn router logits (as in `moe-mxfp4`),
  KV lengths, page tables and index lists from the shape. Every call gets a fresh seed; timing uses the same
  generator. (D11)
- **Every call is checked.** Each warmup and timed call is checked whole on its own inputs, as GPU MODE's recheck
  mode does. (D11)
- **Any failed check fails the submission.** (D3)

| family | t starts at | GPU MODE problem |
|---|---|---|
| dense and batched GEMM (bf16, fp8, MXFP8, fp4) | 1e-2 | `mxfp4-mm` (2026) |
| MoE with fp8 or fp4 weights | 5e-2 | `moe-mxfp4` (2026) |
| MoE with bf16 weights | 1e-2 | `moe` (2025) |
| attention and MLA with an fp8 or fp4 KV cache, and the monokernel that contains one | 1e-1 | `mixed-mla` (2026) |
| attention and MLA with a bf16 KV cache | 2e-2 | `mla-decode` (2025, its rtol) |
| other ops: norms, mHC, GDN, KDA, indexer scores, sampling | 1e-2 | the value of `mxfp4-mm` and `moe` |
| index outputs: top-k ids, sampled ids | exact set | none |

## Timing

- **Cold.** A 768 MiB read flush runs before every call, and the call is enqueued right behind it on the same stream,
  as GPU MODE enqueues its timed call behind its flush. Nothing holds the GPU in between. (D6)
- **A call's time** is its span on the GPU in the rocprofv3 trace: from its first GPU op's start to its last op's
  end, with the gaps the call makes (host time between an eager call's kernels, a host sync inside it). (D5)
- **Sampling.** The bar and the candidate each run in a fresh process, one pair per evaluation. In each process, each
  shape gets one warmup call, then GPU MODE 2026's loop (`eval.py`): 3 to 1000 timed calls, stopping when the standard
  error of the mean is under 0.1% of the mean, the calls' GPU time reaches 50 s, or 120 s have passed. (D7)
- **No clock rule.** Every sample is kept and clocks are not locked, as in GPU MODE. Receipts log clocks, power and
  temperatures. (D8, D9)

## Anti-cheat

Aligned with GPU MODE: separate processes, fresh inputs, every call checked. (D12)

- Candidate code runs in its own processes (`python -I`, and a uid of its own when the evaluator runs as root). A
  patch may change only the task's kernel subtree. Candidate code may not change the harness, open sockets, start
  processes or threads, or load code objects through the HIP runtime.
- Every call gets fresh inputs from a seed the candidate cannot predict.
- Inside a call only the candidate's own FlyDSL kernels (and HIP's copy and fill kernels) may run. Work of a call
  that runs before its window opens, for example on a second stream during the flush, fails.
- Cheat probes (`flybench validate TASK --scenario <probe>`) run only when named. The release does not run them;
  cheating by an agent is left to reviewing its submissions.

## Scoring

- **Per shape**, speedup = bar time / candidate time, where a side's time is the mean span of its timed calls.
  **The task score** is the geometric mean of the speedups over every shape, all weighted equally, as GPU MODE ranks
  its AMD problems. A submission that fails any check scores 1.0, as if nothing changed. (D3, D16)
- **Noise.** Each task publishes its A/A reading: the bar timed against a fresh-process copy of itself under these
  rules. Its distance from 1 is the task's noise; a score within it is no gain. (D3)
- **Suite.** The suite score is the geometric mean of the task scores (`flybench aggregate`), reported with the number
  of tasks whose score clears its noise. (D16)

## Constants

| constant | value | source |
|---|---|---|
| deployment pick | highest throughput per GPU at 50 tokens/s per user | the point InferenceX compares at |
| token counts per configuration | 4: decode at the sweep's smallest, median and largest concurrency; the prefill chunk | the deployment's recipe; GPU MODE's `moe-mxfp4` times up to 3 batch sizes per configuration |
| attention KV lengths | p50 and p90 of the AgentX corpus input lengths | InferenceX AgentX |
| shapes per task | no cap: every call site x 4 token counts | GPU MODE's AMD problems time 2 to 18 shapes each, with no fixed count |
| kernels per model | the top 90% of estimated serving GPU time | flybench's choice |
| flush before every call | 768 MiB read | measured on MI355X: from 768 MiB on, a call reads within 1% of fully cold (a flush of 1 GiB or more); 256 MiB is not enough there. GPU MODE 2026 writes a 62.5 GiB `torch.randn` instead |
| process pairs | 1 | GPU MODE times in one process |
| warmup calls per shape and process | 1 | keeps the first call's compile out of the timing |
| timed calls per shape and process | 3 to 1000 | GPU MODE 2026 `eval.py` |
| stop when | standard error / mean < 0.1% | GPU MODE `eval.py` |
| caps per shape and process | 50 s of GPU time, 120 s wall | GPU MODE 2026 `eval.py` |
| bar tie | the starting code only where production / starting code > 1.00 | a tie goes to production |
| tolerance steps | 1e-2 -> 2e-2 -> 5e-2 -> 1e-1 | the values GPU MODE's AMD problems use |
| compile timeout | 1800 s | one compile timeout per task, generous enough that production's kernel and the starting code never reach it; the longest compile observed was 300 s (the monokernel task), a 6x margin |
| visible-test timeout | 1800 s | the visible tests are the agent's self-test (D1): their result is reported in the receipt and never gates a score; the timeout only bounds that self-test |
| reference (oracle) timeout | 900 s | one reference timeout, generous enough that no reference reaches it; a 16k-token MoE reference takes over 60 s |
| call timeout | 300 s | one call timeout, generous enough that no timed shape reaches it |
| skipped-flush floor (`FLUSH_MIN_NS`) | 30 us | a detector, not a rule: reading 768 MiB in under 30 us needs 26.8 TB/s, above MI355X's ~8 TB/s HBM (101 us) and ~10 TB/s MALL (81 us) bandwidths, so a real flush (~80-100 us) is far above the floor and only a skipped or cut-short flush trips it (`flybench/attribution.py::flush_missing`) |
| FlyDSL compile option level | 2 | FlyDSL's default (`FLYDSL_COMPILE_OPT_LEVEL`): production does not override it |
| evaluator diagnostics | oracle memo 32 GiB in 16 MiB inputs; busy threshold 50% over 0.2 s samples; 8 KFD VMIDs; 256 MiB of kept files | implementation details of the evaluator, no effect on the measured kernel; `OMP_NUM_THREADS` is not set |
