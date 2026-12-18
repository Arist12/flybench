---
name: flybench-add-task
description: Add a task (or a new model's tasks) to flybench, the FlyDSL kernel benchmark on MI355X: pick the model's deployment by the three-tier rule, list the kernel's call sites and four M values (or batch x KV length for attention), replay production's dispatch (engine routing + aiter), reuse a sibling task's starter, randn input generator and PyTorch reference, set the tolerance by the GPU MODE ladder, pick bars by timing, validate (correctness, A/A, input sensitivity), and write the task page with full provenance. Use when a new model, recipe or kernel needs coverage.
---

# Adding a flybench task

The repository's `docs/RULES.md` is the authority; this is the working procedure. A task exists so that an agent's
FlyDSL win on real served shapes makes production faster and can go upstream. GPU MODE's AMD problems
(gpu-mode/reference-kernels `problems/amd_202602`) are the model for how a problem, its shapes and its inputs look.

## 0. Which task
- Task = kernel (the op the engine actually calls) x data format x model: `<kernel>.<format>.<model>`. A new format
  when the MFMA operand bit-width or the scale granularity changes.
- Decode and prefill together: one task holds small and large M. Only when the engine calls different kernels in the two
  phases (paged decode vs prefill attention, indexer, top-k) are they two tasks (`.decode` / `.prefill` in the name);
  decide from each shape's call site.
- Models with identical constants for the kernel share one task.
- In scope: single-GPU kernels in the model's top 90% of serving time (dense GEMM, MoE stages, attention, indexer and
  top-k, GDN, sampling, prefill-heavy norm/mHC, single-GPU monokernels). Out: rope-kv, router, embedding, decode-only
  small ops, and anything that needs peers (multi-GPU lane).

## 1. Deployment (the model's one production configuration)
1. InferenceX AgentX recipes on MI355X, engines SGLang / vLLM / ATOM only: the recipe with the highest throughput per
   GPU at the per-user speed InferenceX compares at (50 tokens/s per user unless its page says otherwise).
2. Else InferenceX's fixed-length MI355X recipes, same pick.
3. Else the engine's official MI355X recipe, first that exists: SGLang cookbook, vLLM recipes, ATOM; its default
   parallelism.
Record the InferenceX snapshot date. A disaggregated recipe: decode values from its decode instance, prefill values
from its prefill instance.

## 2. Shapes
- Configurations: every call site of the kernel in that deployment, with its constants (N, K; experts, top-k, hidden
  and expert dims; heads, KV heads, head dims, page size, KV dtype), from a capture of the recipe, or derived from
  `config.json` and the engine's model code at the deployment's parallelism and cross-checked against captures at
  other parallelisms.
- GEMM / MoE M, four values per configuration: decode at the smallest, median and largest concurrency point of the
  recipe's sweep (requests x width, width = 1 + draft tokens), padded up in the engine's own unit (SGLang graph sizes
  count requests, vLLM capture sizes count tokens; above the largest capture size M stays unpadded; never pad down),
  plus prefill = the chunked-prefill size rounded up to a power of two. Tier 3 (no sweep): smallest 1 request, largest
  the graph batch cap, middle their geometric midpoint.
- Attention: decode = the three concurrency points (query length = width) x KV lengths p50 and p90 of the AgentX trace
  corpus the recipe runs; prefill = chunk x (no prefix, the p90 length as prefix).
- These are the only shapes; correctness runs on them too. No cap; identical shapes
  once. Run each shape as declared: one that cannot run on one GPU (memory, a launch limit) is dropped with its reason
  (`shapes.excluded`), never shrunk.
- Each shape records its phase (decode shapes are graph-replayed, prefill shapes run eagerly), its provenance:
  basis `captured` or `derived`, and InferenceX scenario and recipe script (repo, path, commit or date) -> engine and
  version -> image digest -> launch arguments and parallelism -> capture file; its served configurations
  (`shapes.served`: config id, engine, TP/EP, recipe, M range and engine/aiter commits); and the production dispatch
  its bar is pinned to (`shapes.dispatch`: config, engine and commit, aiter commit, library, kernelName, tuned table
  row and launch). A shape no production configuration serves is dropped with its reason (`shapes.excluded`).
- `starter` states the starting code's repository, path, commit, per-shape production reach and `win`
  (`direct-upstream-diff` when the starter is production's kernel source, else `adoption`).
- A direct-upstream task times only shapes whose `starter.production_reach` is `production` (owner decision 93,
  RULES: direct-upstream tasks). A served shape at which production sends the op to another backend
  (`other-backend`) or replaces it (`replaced`) stays in `shapes.excluded` as an object with its production
  `dispatch`, its `reason` and an `adoption` pointer (`docs/ADOPTION.md#<task>`); a shape production no longer
  calls the kernel at (`moved`/`none`) is excluded with a reason string. `flybench check` and `flybench freeze`
  refuse a direct-upstream task that times a non-production shape, and an excluded record without its dispatch,
  reason or adoption pointer.

## 3. Production, starter, inputs, reference, tolerance
- Production's kernel per shape: replay both layers at the image's pin: the engine's routing (which library: aiter,
  Triton GEMM, hipBLASLt, torch) and aiter's dispatch (tuned table at exact M, then at aiter's padded M levels, then
  the default; MoE at the power-of-two token bucket). Never copy a launch from another M. It must run in the release's
  pinned production environment; a new engine image needs its environment built first.
- Reuse first: a sibling task with the same kernel and format (another model) supplies the starter, the input
  generator, the reference and the production callable; only shapes and provenance change. No starter and no
  runnable production: hold the entry back with a one-line reason; do not write new kernels here.
- Inputs: one generator, `make_inputs(shape, seed, device)`, as GPU MODE: `torch.randn` activations, weights and
  logits, then the task's real structure (quantization with its scales; MoE routing by top-k of randn router logits;
  KV lengths, page tables and index lists from the shape). No other distributions; a fresh seed per call; timing uses
  the same generator.
- Reference: PyTorch on the exact operands, cast to the output dtype: bf16 operands with fp32 accumulation
  where bf16 holds them exactly and that is faster, else fp32 (always for index outputs, norms and fp8 block-scaled
  GEMM); see RULES, Correctness.
- Check: element-wise `|out - ref| <= t + t |ref|`, or a scale-aware `bound` `t |ref| + t S` (S the element's own
  scale, e.g. a GEMM element's `sqrt(sum_k (a b)^2)`) that may add only half an output ulp for the final rounding and
  one quantization step (q = 1) for fp8/fp4 outputs. No other constant; no row or whole-output L2 check.
- Tolerance t: start at the family's GPU MODE value (dense GEMM 1e-2; fp8/fp4 MoE 5e-2; bf16 MoE 1e-2; fp8/fp4-KV
  attention 1e-1; bf16-KV attention 2e-2; others 1e-2), move up 1e-2 -> 2e-2 -> 5e-2 -> 1e-1 until production and the
  starter both pass every shape, fresh seeds included. Beyond 1e-1: production fails -> it is not that shape's bar
  (reason noted); the starter fails -> fix the task layer or drop the shape. Index outputs (top-k, sampling ids) keep
  exact-set checks with their tie handling.
- Files: `task.json` (shapes, phase, provenance, tolerance with family/base/level/source, entry, editable subtree,
  visible tests), `task.py` (`output_specs`, `make_inputs`, `reference`, `bound` if any, `prepare` / `run`, one
  `external_<name>` per production kernel), `interface.md` (the contract, at most a page), `visible_test.py`.

## 4. Bars
Per shape, the faster of production and the starter under the release timing (768 MiB flush before each call, device
time of the call, GPU MODE's 3-1000 calls with stderr/mean < 0.1%, one process pair); the starter is the bar only where
production's time / its time > 1.00. Calibrate with `flybench validate TASK --scenario calibrate` on a tree whose bars
are production's sides; write `bars.json`. Frozen per release; never a swept launch, never a scaled time.

## 5. Validate (MI355X)
- `flybench check` on the CPU first.
- `flybench validate TASK --scenario correct`: production and the starter pass every shape; the output changes when
  the inputs change.
- `flybench validate TASK --scenario aa --pairs 1`: the starter is correct on every shape; the bar against itself is
  the task's noise (recorded, not a gate). `flybench freeze TASK DIR/aa/receipt.json --write` writes `times.json`.
- The visible tests are the agent's self-test: they must run, but they gate nothing. No determinism repeats. No cheat
  probes unless one is named (`--scenario <probe>`).

## 6. Write-up
Task page: what it computes; model, deployment, engine, parallelism; shape table (id, variables, origin, starter us,
bar us, bar side, provenance); starter origin; known limitations. The agent brief is generated from the task
(`flybench show TASK`); `flybench report --write` regenerates the catalog pages. No internal tool names, upstream-flow
notes or modeled time shares.

## Done when
Name per section 0; every shape has provenance, an origin and a replayed production kernel; production and starter
pass every shape at the task's tolerance; bars frozen; A/A recorded; the page and brief render; `flybench check` passes.
