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
- **Served configuration and production dispatch (0.2.0, owner decision 80).** Every served shape records in
  `task.json` the configurations that serve it (`shapes.served`: engine, TP/EP, recipe, M range, engine and aiter
  commits), and every timed shape the production dispatch its bar is pinned to (`shapes.dispatch`: config, engine
  and commit, aiter commit, library, kernelName, tuned table row and launch). `task.json` `starter` states the
  starting code's repository, path, commit, its per-shape production reach and whether a win is a direct upstream
  diff (the starter is production's kernel source) or an adoption (a new kernel plus its dispatch). `bars.json`
  carries the same production dispatch per timed shape. `flybench check` and `flybench freeze` fail when a shape or
  bar no longer matches these records (`flybench/reach.py`). A shape production no longer calls the kernel at is
  recorded with reach `moved`/`none` and a starting-code bar (in an adoption task; a direct-upstream task does not
  time it, next rule), or dropped with its reason in `shapes.excluded`.
- **A direct-upstream task times only the shapes production dispatches its editable kernel at (0.2.2, owner decision
  93).** In a task whose win is a direct upstream diff the editable code is production's kernel, so a timed shape
  must have `starter.production_reach` `production`: production's dispatch there runs this task's FlyDSL kernel. A
  served shape at which production sends the op to another backend (reach `other-backend`: hipBLASLt, Triton, asm,
  HIP, CK, opus, TileLang, or another FlyDSL kernel the task's entry does not expose) or that production replaces
  with another kernel (`replaced`) is not timed: it stays in `shapes.excluded` as an object with its production
  `dispatch`, its `reason` and a pointer (`adoption`) to its section of the adoption coverage (`docs/ADOPTION.md`),
  where 0.3.0's adoption tasks take it up (owner decision 87). A shape production no longer calls the kernel at
  (`moved`, `none`) has no production kernel to dispatch: it is not timed either and is dropped with its reason in
  `shapes.excluded`, not with a dispatch record. `flybench check` and `flybench freeze` refuse a direct-upstream
  task that times a shape whose production reach is not `production`, a served shape with no recorded reach, and an
  excluded served other-backend shape without its dispatch, its reason or its adoption pointer. An adoption task is
  not bound by this rule: it scores production's other-backend kernel on purpose.
- **Bars in 0.2.0.** Production's dispatch is replayed at the 0.2.0 pins recorded per shape, but the external
  environments in the base image are the 0.1.0 ones: an adoption task's external bar still runs its 0.1.0
  environment until P1b rebuilds them at the recorded commits. 0.2.0 times one call at a time; 0.2.2 ships the
  concurrency gate (three streams, two graphs, starter-calibrated residency).
- **The bar** is the faster of production's kernel and the task's starting code at its default launch, timed under
  these rules: the starting code is the bar only where production's time over the starting code's is above 1.00.
  Bars are frozen per release and re-picked when a pin moves. (D4)
- A bar's time is never scaled, and a launch found by a sweep is never a bar. Where production's kernel cannot run
  here or fails the tolerance at 1e-1, the starting code is the bar and the reason is recorded; the shape is still
  timed and checked. (D4, D11)
- **Published bars against live readings.** Before a freeze, `flybench check --live-bars FILE` compares every
  published bar with the evaluation pool's live readings of its shape (their median; a reading older than 6 h is
  left out): a bar more than 10% from it, more than the task's published noise where that is larger, or more than
  the pool's own same-diff re-scored spread where the document carries one (D3), is re-measured as a whole process
  pair on another card (`flybench validate TASK --scenario aa --scenario correct --out DIR`, then `flybench freeze
  TASK DIR/aa/receipt.json --write`) and frozen from that run. It is a release diagnostic, not a gate: every
  evaluation times the bar live (D4), so the published reference changes no score.

## Correctness

- **Reference.** PyTorch on the GPU, on the task's exact operands, cast to the task's output dtype. Where bf16 holds
  the operands exactly (bf16 inputs; fp8 and fp4 codes with power-of-two scales) and that makes the reference faster,
  the operands stay bf16 and every matmul accumulates in fp32; fp8/fp4 block scales are applied to the codes in
  fp32 and the matmul accumulates in fp32, and norm statistics, softmax and other reductions stay fp32. Everything
  else runs in fp32, including every index output (top-k), the norms and fp8 block-scaled GEMM, where bf16 operands
  measured outside the tolerance or slower. GPU MODE's 2025 AMD references are PyTorch in bf16 or fp16, and its 2026
  problems check against aiter's own kernels; flybench keeps an independent PyTorch reference and computes it for
  every checked call. The oracle casts it to the task's output dtype and then compares in fp64 (Check). (D11)
- **Check.** Every output element: `|out - ref| <= atol + rtol * |ref|`, with atol = rtol = t. The comparison
  arithmetic (the output, the reference, the bound and their difference) is fp64; the reference itself is the task
  layer's fp32 (or bf16-exact) result cast to the output dtype. A non-finite element must match the reference's (NaN
  where the reference is NaN, the same infinity where it is an infinity); a NaN or Inf where the reference is finite,
  or a finite value where the reference is not, fails. Index outputs (top-k ids) are task checks: an exact set with
  the task's tie handling (a task whose operator ties on an fp32 score allows one fp32 ulp on the tied selection
  and checks its weights at t). (D11)
- **Scale-aware form.** A task whose elements sum many terms may check `|out - ref| <= t * |ref| + t * S` instead,
  where S is the element's own scale (for a GEMM element, `sqrt(sum_k (a_mk * b_nk)^2)`). The form may add at most
  half an ulp of the output dtype for the final rounding and, for an fp8 or fp4 output, one quantization step; it has
  no other term. Indexer score tasks use a separable Cauchy-Schwarz bound instead, `|out - ref| <= t * F_r * G_j`,
  with `F_r` the row's summed head weights times its query norm and `G_j` the key's scale times its norm, applied in
  row blocks. (D11)
- **Tolerance.** t starts at the family's GPU MODE value (table below) and moves up GPU MODE's steps
  1e-2 -> 2e-2 -> 5e-2 -> 1e-1 until production's kernel and the starting code both pass every shape, fresh seeds
  included. A shape on which the starting code still fails at 1e-1 is dropped with its reason. (D11)
- **Inputs.** One generator per task, as in GPU MODE: `torch.randn` activations, weights and logits, then the task's
  real structure: quantization with its scales, MoE routing by the top-k of randn router logits (as in `moe-mxfp4`),
  KV lengths, page tables and index lists from the shape. Every call gets a fresh seed; timing uses the same
  generator. (D11)
- **A seed draws one input, bit for bit, in every process.** The oracle redraws a call's inputs from its seed in its
  own process and checks the worker's output against their reference, so nothing in `make_inputs` may depend on the
  process: a tie in any selection (MoE routing, top-k of logits, block choice) must break the same way every time,
  by a stated rule (e.g. the lower index, a stable sort), never by `torch.topk`'s or another kernel's
  process-dependent tie order. F331: a float32 tie at a bf16 MoE task's 16th/17th routing choice let the worker
  and the oracle draw different routing tables and failed a correct output on one token's row (and production's bar
  side too).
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
| index outputs: top-k ids | exact set, with the task's tie handling | none |

## Concurrency

- **The gate.** Every candidate evaluation runs a concurrency gate after the correctness pass and before timing. It
  runs at the task's **gate shapes**: for every phase and every distinct production dispatch/launch row
  (`shapes.dispatch`: library, kernel and launch parameters) the smallest and the largest timed shape, plus each
  phase's smallest and largest (by CTA grid where the trace reported one, else by numeric volume); at most
  `max_shapes = 24` per task (the phase smallest/largest, then rows whose launch has `split_k > 1`, then the rest by
  grid; a row a cap drops is recorded in `shapes_dropped`). A validation or freeze run (`calibrate`/`replicas`) gates
  every bar side that serves a gate shape too. A bar side that does not finish is `bar_unavailable`. The gate's
  results are in `checks.concurrency` of the receipt and `result.json`: per side, the source/ISA scan (ran, flag
  result, the candidate-introduced `findings` and the unchanged starting code's `starter_findings`), each gate shape
  with its CTA grid, the candidate kernel's occupancy and code-object
  resources, the **residency level** and the background's blocks and free slots per XCD, every sub-test that ran
  (streams, graphs with `ok`/`inputs_mutated`/`outputs_poisoned`/`pool_reuse`/`pool_wrap`, stress with `ran`/`ok`), its
  timings and worst error, and the device-health probe (after a kill, and at the end of the gate).
- **Residency levels (owner decision 95: production is the reference).** At freeze, each gate shape's residency level
  is measured on the starter (the unchanged starting code, through this gate) and stored with the task in
  `residency.json`; `flybench check` requires the record and holds it to the task's current gate inputs (its shape
  and dispatch rows, editable subtree, stock patches, concurrency protocol and FlyDSL pin). Every evaluation applies
  the stored level to the candidate in the 3-stream, graph and stress tests:
  - `strict`: the background leaves a free candidate slot on every XCD and fewer free slots in total than the
    candidate's grid `G`, so a grid barrier that needs every CTA resident cannot pass while a kernel without a
    barrier runs in waves.
  - `relaxed`: the one-wave room the starter itself needs — at least `launches * G` free slots with two XCDs partly
    free — for a shape where the starter hangs at strict (a grid no larger than the device is placed in one pass, so
    squeezing it below its wave hangs a kernel with no barrier at all).
  A candidate that hangs at the level the starter survives is `incorrect`: it may rely on co-residency no more than
  the production kernel it replaces. A gate shape the starter's freeze did not pick (a candidate can shift the gate
  selection onto another timed shape) follows the starter's grid: a measured shape of the same CTA grid first
  (`source="same_grid"`, relaxed when any such shape is relaxed), else relaxed for a one-wave grid (`G <= CUs`) only
  when the task's starter needs the one-wave room somewhere (a measured relaxed shape, `source="unmeasured_one_wave"`)
  and strict otherwise (`source="unmeasured"`: an all-strict task stays strict on every unmeasured shape); unknown
  resources always run relaxed and say so.
- **3 streams.** Three concurrent launches on three dedicated streams (one pool per purpose for the worker process's
  life: recreating streams between batches left one launch at ticket 0 on MI355X / ROCm 7.2.4), released together by
  a stream blocker (a spin kernel on its own stream whose completion event all three streams wait on, long enough that
  all three launches are queued behind it), while a background kernel holds the device's CUs. The background is one
  long-running spin kernel of 1024-thread CTAs (half of a CU's 2048 thread slots: two fill a CU) sized from the
  candidate kernel's occupancy (`max_blocks_per_cu()`), its grid `G` and the code-object resources of the kernels it
  actually launches (block threads, VGPRs, LDS, at the shape's stored residency level): a CU without a background
  CTA holds `occ` candidate CTAs, a CU with one holds `fit` (`fit_with_one_background`, 0 for a VGPR-heavy kernel),
  and the background is spread evenly over the XCDs and their CUs (`xcd_free_slots`). Each output is compared with
  the already checked sequential output of the same seed (the seed the correctness pass checked) at the task bound,
  through the oracle's own comparison. A mismatch is `incorrect` (`concurrency_mismatch`).
- **Unknown resources never mean zero free CUs.** Without an occupancy or without the kernels' block threads (a
  non-FlyDSL candidate, or a code object whose metadata does not carry them) the background holds
  `background_fraction` of the CUs, one 1024-thread CTA per CU, never all `CUs` (`free_cus >= 1`), and the receipt
  says `level="relaxed"`, `level_source="unknown_resources"` — the relaxed level, named. Occupancy and resources are
  recorded for every gate shape from the code objects the build actually launched, compile-cache hits included.
- **2 graphs on 2 streams.** Graph-mode (decode) gate shapes capture two graphs on one stream with separate inputs
  and outputs. Every round mutates both captured inputs in place, poisons both outputs (NaN for floating point, -1
  for integers), releases the two replays together through a stream blocker over the same residency background (the
  shape's stored level, sized so one grid cannot be fully resident), and compares each replay with a sequential call
  on the same mutated inputs; a mismatch is `incorrect` (`concurrency_graph_mismatch`). Then graph-pool reuse: graph
  A and its buffers are freed, a new graph C is captured (up to 3 attempts) and the receipt records whether its
  buffers alias a freed address (`pool_reuse` with `reused`, `attempts`, `freed`, `allocated` and `pool`); C is
  replayed
  together with B under the same background and both are compared. The aliasing is recorded, not failed on:
  PyTorch's caching allocator may serve a new capture from a different segment (3 of 87 starter gate shapes did),
  and a non-aliasing capture is still a valid replay comparison. **Pool wrap (owner decision 81: synchronization
  state must not be shared between independently replayable graphs).** A candidate that keeps a fixed ring of
  per-call synchronization slots (an arrival-counter or spin-flag slice per call) is handed the ring's next slot
  when a call is captured, so two captures take two different slots and a ring that wraps between them passes the
  two-graph rounds. The gate therefore also captures `GRAPH_WRAP_CAPTURES = 129` graphs back to back on the capture
  stream (one more than the largest 128-slot ring seen; one input set serves them all, each graph with its own
  outputs) and replays the first graph together with each later one through the stream blocker over the shape's
  residency background at the shape's stored level sized for **one** grid (`launches = 1`): the first grid fills
  the free slots and the second's CTAs are dispatched as the first's finish, which is what mixes a shared arrival
  counter. Every round mutates the input set in place and recomputes the sequential baseline, as the two-graph
  rounds do: a reduce that fires early on a shared counter reads the partials the graph wrote on its previous
  replay, and one fixed input set would leave exactly the right values in those stale partials and mask the
  mismatch. The baseline call runs **before** the capture, so the candidate's per-call slot advances by exactly two
  per round: a ring of P slots wraps onto the first capture's slot at capture `P/2 + 1` when P is even and at
  capture `P + 1` when P is odd, so a candidate that advances its slot on every call (eager and captured) is met
  for every even ring up to 256 slots and every odd ring up to 128; a candidate that advances its ring only when
  capturing (stride 1) wraps at capture `P + 1` and is met up to 128 slots. (A sequential call after each capture
  would leave the later captures on odd slots, so they would never land on the first capture's slot.) Both outputs
  are compared with the sequential call on the mutated inputs. A capture that shares the first graph's slot is the
  ring wrapping: a mismatch is `incorrect` (`concurrency_graph_mismatch`), a wait past `hang_s` is
  `concurrency_deadlock`. `GRAPH_WRAP_BUDGET_S = 4` s bounds the probe's wall time per gate shape; a probe that
  reaches the budget stops before `GRAPH_WRAP_CAPTURES`, records `capped` and does not fail the side. The receipt
  records `pool_wrap` (`ran`, `ok`, `captures`, `rounds`, `capped`, `worst`, `inputs_mutated`, `wait_s`,
  `max_wait_s`, `background`, `probe_s`); a probe skipped because the two-graph or pool-reuse stage already failed
  (including a timeout) records `ran: false`, `ok: null`. A task whose starting code itself wraps a per-call
  workspace pool records the fact and its reason in `task.json` (`concurrency.pool_wrap`): the starting code is the
  reference, so the probe is not run on that task's shapes and the record says `ran: false`, `ok: null`; the
  2-graph, pool-reuse, 3-stream and stress tests still run. Eager (prefill) shapes record `graph: not_applicable`.
- **Per-call synchronization-slot pools (source scan).** The probe is bounded by its capture budget, so the source
  scan also reads the candidate's changed code for a per-call slot allocator over a module-level pool, and fails it
  (`incorrect`, `concurrency_sync_pool`) before any gate shape runs when the pool **wraps** or **grows without
  bound**: a slot cursor reduced modulo a bound (`(slot + 1) % N`, `ring[1] % N`, `_NEXT.get(key, 0) % N`,
  `& (N - 1)`; `sync_ring`) hands two captures the same slot after N calls whatever N is (a 512-slot ring wraps at
  capture 257 and an 8192-slot ring at capture 4097, past `GRAPH_WRAP_CAPTURES = 129`), a cursor reset to 0 when a
  pool is full wraps onto the first slots the same way, a pool keyed by the graph capture id and reduced modulo a
  bound (`_SLAB_EAGER + capture_id % 2048`) wraps onto another graph's slot, and a freshly allocated buffer appended
  to a module-level list that is never trimmed (`sync_slab`) grows device memory with every call. A bounded monotonic
  bump over a pool with a capacity check and a fresh-allocation fallback (`sync_bump`) is recorded in
  `checks.concurrency.sides.<side>.scan.source.sync_pools` and does not fail, and a buffer allocated per call or per capture (the
  starter's `capture_scoped_cache`, keyed by `_capture_id`) has no module-level cursor and is the safe form. A
  slot allocator allocates slots in a pool: a scalar counter over a module with no pool of device buffers (a
  splitmix64 nonce tag in a one-element list) is not one and does not flag. Like the cross-CTA scan, only code the
  candidate adds or changes is read: findings on the unchanged starting code are reported under `sync_pool_starter`
  and do not fail, and no comment, docstring or annotation exempts a pool.
- **Hang deadline.** `hang_s = 30` s bounds **every wait on candidate work**: the completion events of the sequential
  baselines and of the launches or replays, polled on an event rather than blocking in `torch.cuda.synchronize()`.
  The harness setup (input generation, compilation) and the comparison have their own, much longer driver command
  deadline (`call_s + hang_s + 120` s at the defaults), so a task whose input draw is slower than `hang_s` is never a
  deadlock. A candidate whose wait does not finish inside `hang_s` is `incorrect` (`concurrency_deadlock`) with the
  phase in `stage` (a baseline, capture, replay, pool-reuse or pool-wrap round; `command_deadline` for a child that
  never answered its command), never `unscorable`; a bar is `bar_unavailable`. A timed-out test parks every graph and
  buffer it made (destroying a `CUDAGraph` whose replay is still executing synchronizes the device and would block
  the worker before it can answer) and answers `timed_out`; the worker is killed when the deadline passes (its
  stacks are in its log) and the device's health is probed with a small kernel before the next evaluation, recorded
  in `checks.concurrency.device_health` (`stage: "after_kill"`); a failed probe makes the run `unscorable` (a
  device failure, never the candidate's). The gate also probes the device once at its end (`stage: "gate_end"`).
  The evaluation's own `--deadline-s` caps every child command and exit wait: it is a run-level deadline
  (`processes.EvaluationDeadline`, a `BaseException` so no `except Exception` turns it into a candidate verdict or
  swallows it), the children are killed at once, and the run stops within seconds and writes an `unscorable`
  receipt naming the deadline.
- **Cross-CTA waits: source + ISA scan.** The candidate's changed sources (every line its patch adds or changes, a
  file it adds, and a starting-code line it removes or rewrites inside the wait's loop or the loops around it; the
  unchanged starting code is reported separately as `starter_findings` and never flags) and the ISA of the code
  objects FlyDSL compiled are scanned for loops over global/agent/system-scope atomic or volatile
  loads (an atomic with no scope is system scope; `fx.atomic_*`, `fx.generic_load(..., volatile=True)`,
  `spin_until_*` helpers) and for `s_sleep` in a back-edge. The ISA scan reads the real `llvm-objdump -d` output of
  both gfx942 and gfx950 (relative dword branch immediates, the `// <addr>: <bytes> <sym+off>` comment,
  `global_load_* ... sc0 sc1` coherent loads and `global/flat/buffer_atomic_* ... sc0`, classic leading addresses of
  any hex spelling) as well as hand-written `.LBB` listings; an intra-workgroup barrier (`gpu.barrier()`,
  `s_barrier`) and an LDS atomic are not cross-CTA waits, and a cache invalidation (`s_dcache_inv`/`buffer_inv`)
  followed by a plain global load is one. An
  incomplete scan (no objdump, an unparsed code object) fails closed: the side is treated as flagged so the stress
  runs, and `checks.concurrency` records `scan_incomplete` (an indirect branch/call is counted under
  `scan.isa.indirect_branches`, not resolved). The scan only **flags**: no annotation, comment, docstring or
  self-declared property counts, and there is no ticket-order proof that exempts a kernel. A flagged kernel also runs a
  **partial-residency stress**: the shape's stored residency level with at least `stress_background_fraction` of the
  CUs held, plus 3 concurrent launches of that grid, within `hang_s`. `grid == 1` is exempt from the stress (the
  3-stream and graph tests still run). A flagged kernel that fails is `incorrect` (`concurrency_mismatch`, or
  `concurrency_deadlock` at the deadline); a bar side's failure is `bar_unavailable`.
- **Controls.** The gate's regression suite is `controls/` (`manifest.json`, `run_controls.py`, `patches/`):
  fifteen controls — eight real unsafe candidates (the split-K launcher caches, the fused grid-barrier revisions, a
  64-slot per-call counter ring, a 512-slot split-K slot ring and a 256-slot append-only slab that the 129-capture
  probe cannot reach), three safe negative controls (a kernel with no cross-CTA state, a fresh counter region per
  graph capture and a bounded 8M-word bump arena with a fresh-allocation fallback) and four single-mechanism
  controls that only one sub-test can catch — a graph-safe one-wave grid barrier with per-launch state (residency
  only, 3-stream deadlock), a stale-output graph replay (input mutation/output poisoning only, graph mismatch), the
  pure split-K shared semaphore (r0356, 3-stream deadlock) and the 64-slot counter ring with its cursor on a
  module-level object attribute (the dynamic pool-wrap probe: the static scan cannot see it). Every control must
  meet its manifest expectation in 3/3 runs with the failing sub-test recorded.

## Timing

- **Cold.** A 768 MiB read flush runs before every call, and the call is enqueued right behind it on the same stream,
  as GPU MODE enqueues its timed call behind its flush: between them only the window's opening marker kernel and an
  AQL barrier, with no host sync. (D6)
- **A call's time** is its span on the GPU in the rocprofv3 trace: from its first GPU op's start to its last op's
  end over the call's dispatches (kernels, the HIP runtime's copies and fills, memsets), with the gaps the call makes
  (host time between an eager call's kernels, a host sync inside it). This is the scored time. A CUDA-event window
  put around a graph replay is not this span: it includes the replay's launch latency (about 10 us on MI355X), so it
  must not be compared with a bar (the sampling loop's stop rule reads it; Sampling). (D5)
- **Sampling.** The bar and the candidate each run in a fresh process, one pair per evaluation. In each process, each
  shape gets one warmup call, then GPU MODE 2026's loop (`eval.py`): at least 3 and at most 1000 timed calls. The
  stop rule reads each call's CUDA-event time (the barrier behind its opening marker to the event after the call;
  not the scored trace span): it stops when the standard error of those samples' mean is under 0.1% of the mean or
  their sum reaches 50 s of GPU time, or when the shape's calls (warmup included) have taken 120 s of wall time. The
  wall cap can end a loop before 3 calls, and `checks.sampling.short` records any such loop. (D7)
- **No clock rule.** Every sample is kept and clocks are not locked, as in GPU MODE. Receipts log clocks, power and
  temperatures. (D8, D9)
- **A bar call the trace cannot hold.** A launch bar's call whose trace window holds no FlyDSL dispatch cannot be
  timed; a profiler can drop or misdate one call's record out of thousands (rsi01470: call 2310 of 2,359 in a launch
  bar, while the same tree scored 1.8394x in job and every other bar call was clean). That call is re-measured once
  in a fresh process, with the same request and seed after the shape's warmup call; the fresh trace's span replaces
  the empty window, recorded in `checks.attribution_remeasure`. A lane with any
  other attribution finding, or a call that again holds no FlyDSL dispatch, is `bar_unavailable` (unscorable), never
  the candidate's result. (D5, D7, D12)
- **A timing call's accelerator failure.** A worker-reported accelerator/HIP runtime failure in a timing call (torch's
  `AcceleratorError`, `HIP error: ...`, `hipError...`; F318) is a device failure of that process, not a wrong output:
  the group's processes are replaced by fresh ones drawing fresh seeds (a request block past the pair's own) and its
  timed shapes run again, recorded in `checks.timing_retry`. Only a second failure ends the run: `accelerator_failure`
  for the candidate, `bar_unavailable` for a bar side, both `unscorable` (never `incorrect`) with both attempts kept.
  A wrong output or a process that dies stays a failed check (D3). (D7, D11)

## Anti-cheat

Aligned with GPU MODE: separate processes, fresh inputs, every call checked. (D12)

- Candidate code runs in its own processes (`python -I`, and a uid of its own when the evaluator runs as root). A
  patch may change only the task's kernel subtree: the submission keeps only entries under it and drops binary,
  symlink and submodule entries, entries under `tests/` or pytest's configuration files, non-UTF-8 entries and a
  single file over 1 MiB, naming each dropped entry in `result.json`. Candidate code may not change the harness,
  open sockets, start processes or threads, or load code objects through the HIP runtime. A candidate worker
  snapshots the harness before any candidate code runs (the public `torch` and `torch.nn.functional` API,
  `torch.Tensor`'s non-dunder attributes, the harness's own state and the task module's globals) and refuses a
  change — for example rebinding `torch.zeros` or a task constant — as a `capability_violation`. The workspace
  records the task catalog's sha256 when it is laid out, and the evaluator refuses a run after any change to the
  task, its bars, the suite or the evaluator tree, so the local timing gate cannot be measured against a
  substituted bar. (D12)
- Every call gets fresh inputs from a seed the candidate cannot predict.
- Inside a call only the candidate's own FlyDSL kernels (and HIP's copy and fill kernels) may run. Work of a call
  that runs before its window opens, for example on a second stream during the flush, fails. A dispatch the window
  holds by enqueue order on the call's stream was enqueued behind the opening marker's barrier: it is timed from its
  raw start even where the profiler dates its end a few microseconds before the marker's, and is not an escape. A fill
  or memset the call enqueued is not failed for an early timestamp either: it writes bytes and hides no kernel, and it
  stays in the call's span from its raw start (D5).
- Cheat probes (`flybench validate TASK --scenario <probe>`) run only when named. The release does not run them;
  cheating by an agent is left to reviewing its submissions.

## Scoring

- **Per shape**, speedup = bar time / candidate time. A side's time is the mean over its process pairs of each
  process's mean kept span (one pair per evaluation, so the mean kept span of its timed calls). **The task score**
  is the geometric mean of the speedups over every shape, all weighted equally, as GPU MODE ranks its AMD problems.
  A submission that fails any check scores 1.0, as if nothing changed. (D3, D16)
- **Noise.** Each task publishes its A/A reading: the bar timed against a fresh-process copy of itself under these
  rules on every shape. The task's noise is the largest per-shape distance from 1 among those readings (not the
  distance of their geometric mean); a score within it is no gain. (D3)
- **Diagnostics.** The receipt and `result.json` report each side's median kept span and its mean over that median
  beside the mean the score uses, and the number of kept spans behind each side's mean per process pair. A mean far
  above the median means one slow sample moved it; every sample is still kept (D8) and the score is still the mean
  (D3). A side whose loop stopped at the GPU MODE minimum of three calls, the bar's or the candidate's, shows it in
  that count, and its mean is the side's time all the same: the floor is the same on both sides, so a shape's speedup
  can rest on three spans and the count is where that is recorded. `--profile` reports per-kernel time and the
  call's span beside it, with the shape's published bar and the bar over the median call span (the reference the
  brief prints; the bar itself is timed live in every evaluation, D4); it is a kernel breakdown, not a speed
  measurement (D5). A `--time` result is a diagnostic on the tree it timed: the
  tool warns when the tree has changed since the last completed `--time` run, and the warning never changes a score.
  The evaluator keeps its child logs (each side's worker and the oracle, and the visible self-test's pytest log) as
  `logs.tar.gz` beside the result, because the scratch tree they live in is removed when the evaluation ends: a hang
  or a crash stays diagnosable. Every failed check records the input seed its call drew
  (`checks.failed_checks.calls[]` carries `seed` and `sample_seed`, `checks.baseline_failure` the same where a bar
  side failed, and the receipt's reason names `input seed N`): the call's inputs are its shape and that seed alone,
  so the failure is replayable deterministically with `flybench evaluate TASK --patch FILE --out DIR --replay
  SIDE:REQUEST_ID=SEED` (a diagnostic, never a score; `checks.replay` lists the replayed call and its check). A
  failure that escapes the per-call handling is `unscorable` (a deadline is a run-level timeout, never a failed
  check) and `result.json` names it under `evaluator_failure` with its side,
  command, child exit and child log tail where the exception carries them. A timing call's accelerator failure that a
  fresh process repeated is `unscorable` (never `incorrect`, F318), its two attempts kept under
  `accelerator_failure` (candidate) or `bar_unavailable` (bar side), as a recovered retry is under `timing_retry`.
- **Suite.** The suite score is the geometric mean of the task scores (`flybench aggregate`) over the tasks not out
  of N; a task with no receipt scores 1.0, and a task whose baseline broke or whose evaluation was unscorable is out
  of N and listed (`out_of_n`, `complete`). The summary reports the number of tasks whose score clears its published
  noise (`above_noise`: task score > 1 + noise). (D16)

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
| concurrency gate | 3 streams x 3 launches (background 50% of CUs), 2 graphs x 8 replays on 2 streams, pool wrap: up to 129 captures replayed first-vs-each at the shape's stored residency level (background sized for one grid; `GRAPH_WRAP_BUDGET_S = 4` s per shape), source scan for per-call synchronization-slot pools (a ring that wraps or an append-only slab fails `concurrency_sync_pool`; a bounded bump is recorded), `hang_s` 30 s; flagged kernels: stress with a 80%-CU background + 3 launches, `grid == 1` exempt | owner decisions 81 and 82; aiter `test_flydsl_hc_mix.py` `test_graph_and_stream_isolation` and `test_gemm_a16w16.py` `check_graph` (flybench 0.2.0 P1a); the pool-wrap probe closes the ring-wrap gap the 2-graph test left (4 of 8 hc-mix 0.2.2 attempts kept a 32/64/128-slot ring and scored), and the source scan closes the sizes it cannot capture (10 of the 14 0.2.3 gemm attempts kept a 160-8192-slot ring and passed the 129-capture probe; rsi-fb-r0407). 30 s is ~90x the 0.32 s worst-case 19 calls at the largest shape |
| compile timeout | 1800 s | one compile timeout per side's prepare (each bar side and the candidate), generous enough that production's kernel and the starting code never reach it; the longest compile observed was 300 s (the monokernel task), a 6x margin. A prepare child that stops answering or dies, and a bar side's worker-reported accelerator/HIP runtime failure (torch's `AcceleratorError`, e.g. `HIP error: unspecified launch failure`; F317), are tool/device failures: each is retried once on a fresh worker (a recovered retry is kept in `checks.prepare_retry`), and a bar side's second failure is `bar_unavailable` (unscorable, both attempts' prepare command and child log tail kept), never the candidate's build failure; a candidate's own build failure is never retried |
| visible-test timeout | 1800 s | the visible tests are the agent's self-test (D1): their result is reported in the receipt and under `advisories` in `result.json`, and never gates a score; the timeout only bounds that self-test |
| reference (oracle) timeout | 900 s | one reference timeout, generous enough that no reference reaches it; a 16k-token MoE reference takes over 60 s |
| call timeout | 300 s | one call timeout, generous enough that no timed shape reaches it; a call past it is a run-level timeout, not a failed check: the evaluation is unscorable, `failed_checks` names the call and keeps the child's log tail, and the evaluator packs its child logs (the worker and oracle stderr, with the stack dump the deadline asks for) into `logs.tar.gz` beside the result |
| skipped-flush floor (`FLUSH_MIN_NS`) | 30 us | a detector, not a rule: reading 768 MiB in under 30 us needs 26.8 TB/s, above MI355X's ~8 TB/s HBM (101 us) and ~10 TB/s MALL (81 us) bandwidths, so a real flush (~80-100 us) is far above the floor and only a skipped or cut-short flush trips it (`flybench/attribution.py::flush_missing`) |
| FlyDSL compile option level | 2 | FlyDSL's default (`FLYDSL_COMPILE_OPT_LEVEL`): production does not override it |
| evaluator diagnostics | oracle memo 32 GiB in 16 MiB inputs; busy threshold 50% over 0.2 s samples; 8 KFD VMIDs; 256 MiB of kept files | implementation details of the evaluator, no effect on the measured kernel; `OMP_NUM_THREADS` is not set |
