# Rules

The rules every flybench task, bar and evaluation follows. The goal behind each one: a counted win is a FlyDSL kernel
that, dispatched where it wins, makes real serving workloads faster than production today, correct on every checked
call: a candidate for an upstream PR. Every constraint applies to the bar and the candidate alike. The task's starting
code is the agent's starting point; where it is faster than production's kernel on a shape, it is that shape's bar.

## 1. Scoping and naming

1. **A task is one op in one data format and one scenario**, across models, tensor/expert parallelism, engines and
   bars, named `<op>.<format>.<scenario>` (for example `moe-stage1.a8w4.decode`, `gemm.fp8-b128.prefill`). Levels:
   op (a grouping tag), task (the unit an agent works on, the evaluation scores and an upstream pull request
   carries), shape. The starting file is task metadata; several tasks may share one.
2. **A new format** when the MFMA operand bit-width or the scale granularity changes (a8w4, a4w4, a16w4, fp8-b128,
   fp8-b32, mxfp8, bf16 are separate). Epilogue dtype, weight layout and inline vs pre-quantized input are shape
   attributes.
3. **Scenario = serving phase**: decode or prefill, plus long-ctx for attention and indexer. No further splitting:
   the declared dispatch range (section 2) handles sub-regimes. Shapes keep their phase. A slice with fewer than 4
   deduplicated shapes merges into its neighbour.
4. **Never cut by** bar identity, starting-code origin, engine or model (monokernels carry the model and engine in
   the op, for example `mono.dsv41-vllm-layer.decode`), or by evaluation cost: a task too slow for one job is
   evaluated in shards under its one name, invisibly to the agent and the score.
5. **Shapes.** Deduplicate by parameters: within one configuration and production kernel, token counts (M or S)
   within 1.5x of each other are one cluster. Time 8-12 shapes covering every configuration x production-library
   regime plus the min, median and max of the dynamic M (or S), ties broken by the number of deployments that serve
   the shape; at least 4 where a bar can run, else the task is held back. The rest of the scenario's shapes are held
   out (evaluator-only), each with its bar frozen by the rule of 3.1. If fewer than 2 real held-out shapes fall
   inside a submission's D, the evaluator adds interpolated shapes inside D at real configurations, intermediate
   values of the task's own dynamic dimension (`shapes.interpolate`: M by default; S, N or R where the task says),
   each taking the frozen bar of the nearest real held-out shape of that configuration (production's dispatch or the
   starting code); a configuration with no such shape gets none.

## 2. Scoring

1. A submission is a patch plus a manifest, `dispatch.json` at the root of the task's kernel subtree, that declares
   the dispatch range D: at most 3 rules in production's grammar (contiguous M intervals or padded-M buckets,
   optional configuration predicates); no manifest means the whole task. Shapes inside D run the candidate; shapes
   outside it keep the existing dispatch. Correctness, decode graph capture and the memory cap hold on the whole
   task contract and on every held-out shape inside D.
2. Per timing pair p and shape i: r = log(t_bar / t_candidate) if i is in D, else 0. Negative values inside D are
   never clipped.
3. Aggregate per pair first: the timed y_p is the mean of r over all K judged timed shapes (0 outside D); the
   held-out y_p is the mean over the held-out shapes inside D. Equal weights. Then a paired t-interval over the
   pairs: 6 per task, 12 for a task whose bar varies more than 1% from one fresh process to the next in a
   calibration bar-vs-bar run (that spread moves every shape of a process together, so only more pairs average it
   out; the candidate's own spread is already in its interval). The pair count is frozen per task before the release
   gate runs.
4. A **counted win** needs exp(lower bound of the timed y) > 1 + delta and exp(lower bound of the held-out y) >
   1 + delta, with a fixed materiality margin delta = 0.02, and no shape inside D whose upper bound is below
   1 - 0.02. Task score = exp(mean y) if counted, else 1.0. An evaluation without the held-out pool runs the timed
   shapes only, is marked unofficial and never counts. The release gate of the harness is bar against bar: every
   shape's frozen bar against a fresh-process twin of itself, with this same statistic, must reach less than delta
   from 1 (offset plus half-width); never a per-task floor. Suite summary: the number of counted wins and the
   geometric mean of the task scores.

## 3. Symmetry, fidelity and anti-gaming

1. **Bar** = the faster of production's dispatched kernel and the task's FlyDSL starting code at its default launch,
   under the same cache mode and the same accuracy bound as the candidate. Production's side is its own kernel at its
   pinned images and launch, in its environment, or, where production runs the task's FlyDSL kernel, that code at
   production's launch (a better launch is a tuned-row pull request and counts); where the upstream target's main
   already dispatches a newer kernel that beats the pinned one, main's dispatch. Frozen per shape offline: the side
   that is faster by point estimate in a calibration run separate from the release gate's run (where production
   already runs this code at its default launch, the two are one side). No static scale factors; never a launch
   found by a sweep. Shapes whose production kernel cannot run as a bar are excluded from every timing and
   regression gate.
2. **One accuracy bound** for every side, set from fp64 error analysis and production's kernels. A shape where
   production's kernel misses it by a wide margin is excluded with a note (and reported upstream when it is a bug).
   Correctness checks whole outputs.
3. **Determinism**: 3-5 same-seed repeats within the bound everywhere; bitwise equality only where upstream requires
   it (outputs replicated across tensor-parallel ranks).
4. **FlyDSL**: candidates run on the upstream target's FlyDSL pin. The starting code is the upstream target's current
   FlyDSL source; a starting kernel written for this benchmark (`starter_origin: adoption`) makes a win an adoption
   pull request.
5. **Timing**: decode ops that read weights or a KV cache run one call per HIP-graph replay after a 512 MiB cache
   flush (outside the timing markers); prefill weight-reading ops run eagerly with the same flush; activation-only
   ops get fresh seeded inputs written right before the call (realistic L2 residency, nothing carried between
   calls). One time measure for single and batched calls, for the bar and the candidate alike: the per-call span,
   from a call's first kernel start to its last kernel end (gaps between one call's kernels count; gaps between the
   calls of a batched window do not). Input staging is identical for every side.
6. **Attribution**: only code objects the candidate's own FlyDSL compile produced may run in a timed call inside D;
   the candidate's processes run isolated (`python -I`, no tree on `PYTHONPATH`, a uid of their own); patches are
   limited to the task's kernel subtree.
7. **Caps and advisories**: extra device memory beyond the bar's call on the same shape is capped at max(64 MiB,
   0.25x its peak) and at most 256 MiB, on every timed shape and every held-out shape inside D; JIT compile time, the
   number of specializations and the host launch latency of eager calls are reported, never gated; a node-health
   gate holds the bar's live times within +-10% of their reference.
8. **Agent entry point**: flybench defines the workspace, one tool (`/job/evaluate`) and what may change, not how
   an agent works or for how long (a wall-time limit is the harness's option). The diagnostic `--time` judges the
   timed shapes only; a profile command captures FlyDSL kernels (rocprofv3 and ISA); the brief is at most 4 KB and
   lists every timed shape with its bar, the bar's time and the starting code's time over it (a % of speed-of-light
   column is deferred to 0.0.2).
9. **Release gate**: the starting code passes correctness on every shape of its task (checked once at release, not
   in an evaluation; a failing shape is fixed, never dropped), and the bar-vs-bar interval of 2.4 holds.

## 4. No serving-time weights

flybench does not weight shapes or tasks by any modeled or measured share of serving time or usage. Each task states
where it runs (model, engine, tensor/expert parallelism, phase, recipe); shapes come from the model's configuration
and the engine's sharding rules (dimensions) and the engine's batching rules (token counts), with the captured subset
labelled.

## 5. Multi-GPU tasks

- Timing: every participating rank under rocprofv3; an evaluator-owned cross-rank barrier before the window (after
  each rank's flush for weight-reading ops); the score is the group makespan (latest end minus earliest start) per
  call.
- Bar: as in 3.1, production's multi-rank layer or collective sequence or the starting code, run live and frozen
  per shape offline.
- Oracle: fp64 over every rank's seeded inputs (served routing for expert parallelism); every rank's outputs checked;
  bitwise cross-rank equality on tensor-parallel replicated outputs.
- Noise: the same per-pair aggregation and interval (6 ABBA pairs of fresh multi-rank launches); A/A as the release
  gate.
- Node: an exclusive 8x MI355X node, NUMA-local affinity, XGMI-symmetric card subsets, a node-health gate.
- Everything else as for one GPU: naming, (patch, D) with parallelism allowed in D, one bound, the FlyDSL pin,
  attribution (plus HIP IPC calls), caps.
