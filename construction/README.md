# Construction

How the catalog was built. Nothing here is needed to evaluate; these tools run offline against serving engines and
production checkouts. The capture and environment tools are in this directory; the deployment pick and the dispatch
replay are described here as methods. The rules they follow are in [docs/RULES.md](../docs/RULES.md).

## 1. Deployment

Each model has one deployment, the first that exists of: the InferenceX AgentX recipe on MI355X with the highest
throughput per GPU at 50 tokens/s per user (the point InferenceX compares at), among SGLang, vLLM and ATOM recipes;
the same pick over InferenceX's fixed-length MI355X recipes; the engine's official MI355X recipe (SGLang cookbook,
then vLLM recipes, then ATOM) at its default parallelism. The InferenceX snapshot date is recorded with the shapes. In
a disaggregated recipe, decode shapes come from the decode instance and prefill shapes from the prefill instance.

## 2. Shapes (`capture/`)

A shape is one rank's call at the deployment's tensor and expert parallelism. Every call site of the kernel in the
deployment is one configuration: its dimensions come from the model's configuration and the engine's sharding rules
at the recipe's pin (hidden sizes, head counts, expert counts and widths split over the ranks). Each configuration
takes four token counts: decode at the smallest, median and largest concurrency point of the recipe's sweep (requests
x width, padded up in the engine's own unit, never down) and prefill at the chunked-prefill size rounded up to a power
of two. Attention takes batch and KV length instead: the three concurrency points x the p50 and p90 input lengths of
the AgentX trace corpus the recipe serves, and the prefill chunk with no cached prefix and with the p90 length.

Shapes taken from the configuration and the engine's code are labelled `derived`. Where the deployment was served
with its recipe (SGLang, vLLM or ATOM at the recipe's image) and the capture hook in every server process, the hook
recorded every kernel call's arguments at its call site (library functions, dispatcher ops, Triton and FlyDSL
launches, attention backends) and the HIP-graph replays per graph key; shapes seen there are labelled `captured`.
Each shape's provenance in `task.json` records the chain from the InferenceX recipe to the engine, image digest,
launch arguments and capture file. No frequency or time share of a shape is recorded or used.

The shapes of a kernel, format and model form one task, decode and prefill together. Where the engine calls different
kernels in the two phases (paged decode and prefill attention, the indexer, top-k), each phase is its own task.
Identical shapes are listed once, and a shape that cannot run on one GPU is dropped with its reason, never shrunk.
Every shape is scored.

## 3. Production's dispatch (method)

For every shape, the kernel production runs was found by replaying the dispatch at the serving image's pin:

- the serving engine's own routing (vLLM's Triton GEMM for tuned (N, K) pairs, the engine's fallbacks to
  `torch.nn.functional.linear` / hipBLASLt, asm one-stage MoE at small M and CK two-stage above);
- aiter's tuned tables, merged the way aiter merges them (the base table and every model-specific table), filtered
  by architecture and CU count, looked up at the exact M and then at aiter's padded M levels (`get_padded_m`),
  including widths stored padded in the tables; MoE by its power-of-two token bucket;
- aiter's heuristics and untuned defaults where no row matches.

Where production runs another kernel, a task-layer function (`external_<name>` in `task.py`) calls production's kernel
exactly as production does, in its external environment; where it runs the task's own FlyDSL kernel, production's
pick (decoded from the kernel name or the tuned row at the pin) becomes a launch on that code. The captured calls
confirm the replay where they name the kernel.

## 4. External environments (`environments/`)

`xenv_build.py` builds an environment from a production image's parts: production's aiter source at its pin with its
JIT modules built (CK, asm, HIP) by production's compiler where the spec names one, production's Triton, and any
engine module a kernel lives in, plus a manifest listing every file's sha256. It runs in a container of the flybench
image. The evaluator proves the manifest before a production kernel runs. A production kernel this release cannot run
from an environment keeps the starting code as that shape's bar; the shape is still timed and checked, and the reason
is recorded.

## 5. Correctness, bars, validation

The reference is PyTorch on the exact operands, cast to the task's output dtype: bf16 operands with fp32
accumulation where bf16 holds them exactly and that is faster, else fp32 (RULES, Correctness). Inputs come from one
`torch.randn` generator per task with the task's structure on top (quantization, MoE routing by the top-k of randn
router logits, KV lengths and page tables from the shape), a fresh seed per call. Every output element is checked with
`|out - ref| <= atol + rtol * |ref|` (or the task's scale-aware form), atol = rtol = the family's GPU MODE value,
raised along 1e-2 -> 2e-2 -> 5e-2 -> 1e-1 only until production's kernel and the starting code both pass every shape.
Index outputs keep their exact-set checks. NaN/Inf fails, and every call is checked on its own fresh inputs.

The bar on every shape is the faster of production's dispatch there and the task's starting code at its default
launch, by point estimate in a calibration run (production's dispatch as the bar, the starting code as the
candidate), frozen offline before validation. A shape where production's kernel cannot run as a bar, or fails the
tolerance at 1e-1, keeps the starting code as its bar and records the reason.

Every task is timed in one process pair. Its validation evaluates the starting code as the candidate (it must pass
every shape), with every bar also running as a fresh-process copy of itself: the bar over its copy is the task's
published A/A noise. A second run checks production's kernel and the starting code on every shape, and that the output
changes with the inputs. No cheat probes run in the release's validation.
