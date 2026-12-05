# Construction

How the catalog was built. Nothing here is needed to evaluate; these tools run offline against serving engines and
production checkouts. The tools in this directory are the ones used for the capture steps; the dispatch replay is
described here as a method.

## 1. Shapes (`capture/`)

A shape is one rank's call at a recipe's tensor/expert parallelism. Its dimensions come from the model's configuration
and the engine's sharding rules at the recipe's pin (hidden sizes, head counts, expert counts and widths split over
the ranks); its token count M (or width S) comes from the engine's batching rules over the recipe's serving runs: CUDA-graph
batch sizes times speculative verify widths in decode, prefill chunk sizes and prompt lengths in prefill. Such shapes
are labelled `derived`.

A subset was `captured`: the model was served with its MI355X recipe (SGLang, vLLM or ATOM at the recipe's image)
with the capture hook in every server process and driven with multi-turn requests; the hook records every kernel call's
arguments at its call site (library functions, dispatcher ops, Triton and FlyDSL launches, attention backends), the
CUDA-graph replays per graph key, and per step the batch composition. Each shape's provenance in `task.json` says
which, per deployment that serves it. No frequency or time share of a shape is recorded or used anywhere.

The shapes of an op, format and phase form a task. Within a task they are deduplicated by parameters (within one
configuration and production kernel, token counts within 1.5x of each other are one cluster); the timed shapes cover
every configuration and production-library regime plus the smallest, median and largest token count, 8 to 12 (at
least 4 where production can run no more as a bar), ties broken by the number of deployments that serve the shape;
the rest are held out.

## 2. MoE routing (`routing/`)

MoE shapes are not just (tokens, experts, top-k): the time of a grouped GEMM depends on how tokens spread over
experts. The routing hook records per-expert token loads per layer and step under the same requests; `profiles.py` and
`decode_profiles.py` reduce them to routing profiles per model configuration and step size. A task's
`served-routing.json` holds those profiles, and its task layer routes each MoE shape by the profile the shape names
(`routing` in the shape), so the candidate sees production's load imbalance, not a uniform draw.

## 3. Production's dispatch (method)

For every shape, the kernel production runs was found by replaying the dispatch at the serving image's pin:

- aiter's tuned tables, merged the way aiter merges them (the base table and every model-specific table), filtered
  by architecture and CU count, looked up at the exact M and then at aiter's padded M levels (`get_padded_m`),
  including widths stored padded in the tables;
- aiter's heuristics and untuned defaults where no row matches;
- the serving engine's own routing (vLLM's Triton GEMM for tuned (N, K) pairs, the engine's fallbacks to
  `torch.nn.functional.linear` / hipBLASLt, asm one-stage MoE at small M and CK two-stage above).

Where production runs another kernel, a task-layer function (`external_<name>` in `task.py`) calls production's kernel
exactly as production does, in its external environment; where it runs the task's own FlyDSL kernel, production's
pick (decoded from the kernel name or the tuned row at the pin) becomes a launch on that code. Where the upstream
target's main already dispatches a newer kernel that beats the pinned one, the bar is main's dispatch. The captured
calls confirm the replay where they name the kernel.

## 4. External environments (`environments/`)

`xenv_build.py` builds an environment from a production image: production's aiter checkout at its pin with its JIT
modules built (CK, asm, HIP), production's Triton, and any engine module a kernel lives in, plus a manifest listing
every file's sha256. The evaluator proves the manifest before a production kernel runs. Production kernels this
release cannot run from an environment are not used as bars: their shapes are checked for correctness and not timed.

## 5. Bound, bars, release gate

One element-wise bound per task, for every side, against the fp64 reference on the exact operands, set from fp64
error analysis and production's kernels (visible shapes, one shape per edge rule, drawn family members, several
seeds, every input distribution, with a margin over the largest error seen); the starting code must pass it on every
shape. A shape where production's kernel needs more than 8x is excluded from timing (split-K partial sums that round
beyond the bound are the main case).

The bar on every shape is the faster of production's dispatch there and the task's starting code at its default
launch, by point estimate in a calibration run (production's dispatch as the bar, the starting code as the
candidate), frozen offline before the release gate runs; where production already runs this code at its default
launch the two are one side. The same calibration run sets 12 pairs for a task whose bar varies more than 1% between
fresh processes. The release's validation run per task then evaluates the starting code as the candidate (it must
pass every shape) with every frozen bar also running as a fresh-process twin: the bar against its twin, with the
scoring's statistic, must reach less than 2% from 1 (the harness gate), and the bars' correctness-pass times become
the node-health reference (`flybench freeze`).

## 6. Held-out shapes

Per task, the held-out file holds its production shapes not chosen for timing, production's rows at other token
counts and draws on production's token grid (decode: graph batch sizes times the verify width; prefill: token steps)
for the same model configurations, never a public shape. Each row's bar is frozen by the same rule: production's
dispatch there, found by the same replay, and the starting code are timed on every row in a calibration run
(`flybench validate TASK --scenario calibrate`, sharded over rows), and the faster by point estimate is the row's
bar.
