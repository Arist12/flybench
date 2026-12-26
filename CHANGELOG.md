# Changelog

## 0.3.0

- [Local replay](docs/REPLAY.md) packages four tasks with seven GEMM input shapes. Both the wheel
  and the source tree support offline package checks and standalone exports. Each measurement
  requires a new run on one MI355X.
- The frozen suite keeps its `0.2.0` identifier. Its 36 tasks, 185 scored shapes and bars are unchanged
  from 0.2.5. Adoption of the [44 excluded shapes with recorded dispatch](docs/ADOPTION.md) is deferred.

## 0.2.5 (2026-12-19)

A candidate that hands out per-call synchronization buffers from a module-level pool now fails the concurrency gate
before any gate shape runs (`incorrect`, `concurrency_sync_pool`) when the pool wraps or grows without bound.

- **Why the probe alone cannot enforce it** (`flybench/concurrency.py::_pool_wrap`): the pool-wrap probe captures
  `GRAPH_WRAP_CAPTURES = 129` graphs back to back and replays the first against each later one; the sequential
  baseline call before each capture advances the candidate's per-call slot by two per round, so it meets even slot
  rings up to 256 slots (odd up to 128) and nothing larger. 10 of the 14 0.2.3 `gemm.bf16.deepseek-v4.1-flash`
  attempts in one batch of agent runs kept a module-level per-call split-K synchronization-slot ring larger than that window
  (160 to 8192 slots) or an append-only slab and passed `pool_wrap ok`; a ring hands two independently replayable
  graphs the same synchronization slot after N calls and an append-only slab grows device
  memory with every call.
- **Source scan for per-call synchronization-slot pools** (`flybench/concurrency.py::scan_slot_pools`,
  `scan_sources`): reads the candidate's changed code for a per-call slot allocator over a module-level pool and
  classifies it — `sync_ring`: a slot cursor reduced modulo a bound (`(slot + 1) % N`, `ring[1] % N`,
  `_NEXT.get(key, 0) % N`, `& (N - 1)`), a cursor reset to 0 when the pool is full, or a pool keyed by the graph
  capture id and reduced modulo a bound (`_SLAB_EAGER + capture_id % 2048`); any of these wraps onto an earlier
  capture's slot whatever the ring size. `sync_slab`: a freshly allocated buffer appended to a module-level list
  that is never trimmed. Both are blocking (`SYNC_POOL_BLOCKING`).
- **A bounded bump is recorded only**: a monotonic cursor over a module-level pool with a capacity check and a
  fresh-allocation fallback (`sync_bump`) never reuses a slot and stays bounded; it is recorded in
  `checks.concurrency.sides.<side>.scan.source.sync_pools` and does not fail. The starter's `capture_scoped_cache`
  (a fresh buffer per capture, keyed by `_capture_id`) keeps no module-level cursor at all and is the other safe
  form.
- **A slot allocator allocates slots in a pool**: a scalar counter over a module with no pool of device buffers (a
  splitmix64 nonce tag in a one-element list, a submitted candidate's `_next_nonce`) is not a per-call synchronization-slot
  pool and does not flag. Only code the candidate adds or changes is read (the unchanged starting code is reported
  under `sync_pool_starter`, never failing), and no comment or docstring exempts a pool.
- **Gate wiring** (`flybench/evaluate.py::_concurrency_side`, `flybench/runner.py`): a blocking finding fails the
  candidate side before any gate shape runs — `incorrect`, reason `concurrency_sync_pool` naming the kind, file,
  line and function, `checks.concurrency.sides.candidate.failed = {side, test: "source_scan", kind: "sync_pool",
  reason, findings}` — a bar side's source is not scanned (`ran: false`, as before). No task, shape, bar,
  tolerance or scoring rule changed.
- **Controls**: `controls/` grows from 11 to 15 — `gemm_slot_ring_512` (a submitted candidate's 512-slot split-K ring) and
  `gemm_slot_slab_256` (a submitted candidate's 256-slot append-only slab) must end `incorrect` at
  `source_scan`/`sync_pool`, `gemm_bump_arena` (a submitted candidate's bounded 8M-word bump arena with a fresh-allocation
  fallback) must score, and `hcmix_counter_ring_obj` (a submitted candidate's 64-slot ring with its cursor on a module-level
  object attribute, which the static scan cannot see) keeps a positive control on the dynamic pool-wrap probe
  (capture 33, `graphs`/`mismatch`); `hcmix_counter_ring`'s 64-slot ring is now rejected by the source scan before
  the pool-wrap probe runs.
- **Tests**: CPU tests for the three kinds, the ring shapes (mapping accessor, capture-id ring, reset to 0, `%=`),
  the pool requirement (a nonce counter with no pool does not flag, and one beside a pool does not either), the
  bounded-bump safe forms (first-use `cursor = 0`, alignment masks), aliased slabs, the candidate/starter split and
  the gate rejection before any gate shape; `tests/test_concurrency.py` passes 110/110 in the release image.
- **Validated on the release tree**: 15 controls x 3/3 runs, all 36 starters scored (0 false positives), the corpus
  sweep of the 1630 saved candidate patches (1435 apply to the 0.2.x starters), 43 flagged — 35 with a blocking
  kind and 8 `sync_bump`-only: 33 on `gemm.bf16.deepseek-v4.1-flash`, 10 on
  `hc-mix.bf16.qwen3.8-flash-next`; 0 starter hits — and
  `tests/test_concurrency.py` 110 passed in the release image on an MI355X.
- **No new image**: the 0.1.0 release image runs the repository at tag `v0.2.5` mounted over `/opt/flybench/src`.
- **Known limits**: the scan is a static AST pass over the candidate's changed Python files; it follows
  module-level containers and `global` counters and the helpers that return device allocations, not arbitrary
  aliasing — a pool reached through an attribute of a module-level object, a class instance or a native helper is
  not seen (the `hcmix_counter_ring_obj` control is such a ring and only the dynamic pool-wrap probe catches it, up
  to 256 slots), and it reads the candidate's editable sources only, as the cross-CTA scan does. A bump allocator
  is recorded, never failed, whether or not its capacity check falls back to a fresh allocation (a bump that
  neither wraps nor falls back overflows its own pool), and a scalar counter in a module that also keeps a pool of
  device buffers is still read as a slot cursor when it is reduced modulo a bound. The pool-wrap probe stays
  bounded at 129 captures.

## 0.2.4 (2026-12-18)

Every phase of an evaluation is bounded: a candidate kernel that hangs in any gate phase (a sequential baseline, a
graph capture, a replay, the pool-wrap probe, teardown) now answers at the gate's `hang_s` deadline, the worker is
killed, the candidate gets `incorrect` (`concurrency_deadlock`) with the phase named in `stage`, and the device is
probed; `--deadline-s` is honoured end to end and a run past it is `unscorable` (a run-level deadline, never a failed
check).

- **Sequential baselines are polled, not synchronized** (`flybench/concurrency.py::_wait_stream`): the gate's
  sequential baselines (streams, stress, two-graph rounds, pool reuse, pool-wrap rounds) wait on an event polled
  against `hang_s` instead of blocking in `torch.cuda.synchronize()`, so a candidate kernel that never finishes a
  sequential call raises `_Deadlock(stage)` at the deadline and the worker answers.
- **Graph teardown never blocks a timed-out worker** (`flybench/concurrency.py::_park`, `_graph_test`, `_pool_wrap`):
  destroying a `torch.cuda.CUDAGraph` whose replay is still executing blocks in `hipGraphExecDestroy`/device
  synchronize (the whole device), which hung the 0.2.3 worker after a pool-wrap deadlock before it could answer
  `timed_out` — a 32-slice spin-flag ring on `hc-mix.bf16.qwen3.8-flash-next` met the deadlock at capture 17 of the
  pool-wrap probe and the worker then blocked in the two-graph captures' destructor until the 450 s command bound.
  A timed-out test now parks every graph and buffer it made — before any wait, so a capture-wait timeout parks its
  new graph too — and answers `timed_out: true` with the phase in `stage` (`streams_baseline`, `stress_baseline`,
  `graph_baseline`, `graph_capture`, `graph_replay`, `pool_reuse`, `pool_reuse_capture`, `pool_reuse_baseline`,
  `pool_wrap`, `pool_wrap_capture`, `pool_wrap_baseline`).
- **The background kernel is released and its buffers parked** (`flybench/concurrency.py::_parallel_launch`): the
  wait for the harness's input generation, the release of the residency background (through the stop flag on a
  dedicated control stream) and the wait for its completion are all polled on events, and a launch exception or
  timeout parks the background's buffers, so no candidate kernel can leave the background spinning over freed
  memory or block the harness in a `synchronize()`.
- **The phase reaches the receipt** (`flybench/evaluate.py`, `flybench/runner.py`, `flybench/processes.py`): the
  worker's `stage`, wait and pool-wrap metrics and the driver's command bound (`command_s`) are kept in
  `checks.concurrency.sides.<side>.failed` and in the per-test entry; a child that never answers its command (a
  native block the worker cannot poll) is `stage: command_deadline`, still `incorrect` (`concurrency_deadlock`) with
  the device probed, never `unscorable`.
- **`--deadline-s` is honoured end to end** (`flybench/processes.py::_Child`, `flybench/cli.py`): every command's
  reply wait and every exit wait is capped by what is left of the evaluation deadline (`Setup.deadline`), and a
  command sent after it kills the child at once. A deadline expiry is an `EvaluationDeadline` (a `BaseException`,
  like `KeyboardInterrupt`), so no `except Exception` in the driver can turn it into `incorrect`/`compile_failed`/
  `bar_unavailable` or swallow it in a `finally`; `stop`/`close` on a child past the deadline kill it, close their
  logs and let the deadline propagate (`_end`/`_stop`/`Runner.evaluate` pass it through unless another exception is
  already unwinding), and a SIGALRM unwinding a reply/exit wait kills the child first. Before, the deadline alarm
  unwound into `ProcessWorker.stop`, which waited out its 120 s
  exit-reply timeout against a worker stuck on the device (a `--deadline-s 420` run took 491 s and wrote no result;
  a `--deadline-s 90` run took 213 s and wrote `unscorable`). The device-health probe is capped by the evaluation
  deadline too, and `--time` runs pass the workspace deadline to their workers.
- **Tests**: CPU tests for the polled wait, the sequential-baseline deadline, the parked graphs on a pool-wrap
  timeout, a capture-wait timeout and a pool-reuse timeout, the phase + metrics through the real worker handle and
  the receipt, the `EvaluationDeadline` pass-through (never a candidate verdict), the background release on a launch
  exception, and the child killed at the evaluation deadline; GPU synthetic hangs in the pool-wrap phase (a 4-slot
  spin-flag ring: `incorrect`/`concurrency_deadlock`, `stage: pool_wrap`, device probed, bounded by `hang_s`) and in
  a sequential baseline (`stage: streams_baseline`). `tests/test_concurrency.py` passes 98/98 in the release image
  on an MI355X.
- **Validated on the release tree**: controls 11/11 in 3/3 runs; the 10 release-tree starters score (10/10); the
  32-slice spin-flag ring patch that hung 0.2.3 now finishes in 62.7 s (`incorrect` / `concurrency_deadlock`,
  `stage: pool_wrap`, captures 17, gate 36.4 s, `device_health` ok); `--deadline-s 40` returns in 41.6 s and
  `--deadline-s 20` in 21.0 s, both `unscorable`.
- **No task, shape, bar, tolerance or scoring rule changed. No new image**: the 0.1.0 release image runs the
  repository at tag `v0.2.4` mounted over `/opt/flybench/src`.
- **Known limits**: candidate Python or native calls inside a call (`_invoke`/hooks) and the harness work outside
  the polled waits (input generation, compilation, the comparison) are bounded by the driver's command deadline
  `call_s + hang_s + 120` s (450 s at the defaults); a candidate that blocks the worker there is killed at that
  bound with `stage: command_deadline`. A candidate that leaves the device unresponsive even after the worker is
  killed makes the evaluation `unscorable` (a device failure, never the candidate's). The other 0.2.3 limits are
  unchanged.

## 0.2.3 (2026-12-18)

Two fixes to the 0.2.2 concurrency gate — the source scan flags only the cross-CTA waits a candidate introduces, and
the graph test gains a pool-wrap probe that catches per-call synchronization-slot rings — plus a longer-lived
residency background.

- **Source scan: only candidate-introduced waits flag** (`flybench/concurrency.py::scan_sources`): `scan_sources`
  takes the starting tree's path for each candidate file and splits its findings. A wait flags when the candidate
  added or changed its line (a multi-line call counts whole), added the file, or changed or deleted a line inside
  the wait's loop (every enclosing loop counts; a deleted line belongs to a loop by its position and indentation);
  waits on unchanged starting code are reported under `starter_findings` and never flag. Sources are decoded with
  their PEP 263 coding cookie. The ISA scan is unchanged. Of the 10 starters that flagged in 0.2.2, the 5 that
  flagged through the source scan alone stop flagging unless their code is edited; the 5 with a flagged code object
  keep their ISA flag.
- **Pool-wrap probe in the graph test** (`flybench/concurrency.py::_pool_wrap`): after the two-graph rounds and pool
  reuse, up to 129 graphs are captured back to back on the capture stream and the first is replayed with each later
  one through the stream blocker over the shape's residency background at its stored level sized for one grid
  (`launches = 1`); each round mutates the inputs and recomputes the sequential baseline, and the baseline runs
  before the capture so the candidate's per-call slot advances by two per round. A ring of P even slots wraps at
  capture P/2 + 1, an odd ring at capture P + 1 (every even ring up to 256 slots, every odd ring up to 128). A
  mismatch is `concurrency_graph_mismatch`, a wait past the 30 s deadline is `concurrency_deadlock`.
  `GRAPH_WRAP_BUDGET_S = 4` s bounds the probe per gate shape and a probe that reaches it records `capped`; the
  receipt records `graphs.pool_wrap` (`ran`, `ok`, `captures`, `rounds`, `capped`, `worst`, `inputs_mutated`,
  `wait_s`, `max_wait_s`, `background`, `probe_s`).
- **Residency background safety cap**: the background kernel sleeps 4 units per `s_sleep` iteration, so its cap is
  several times the measured 2e9-iteration `s_sleep(1)` time (28-56 s) and so well past the 30 s hang deadline
  (the 0.2.2 cap could expire at ~28 s and release a grid that could not be placed at a strict level).
- **Controls** (`controls/manifest.json`): 11 controls — six real unsafe candidates (the 0.2.2 five plus a 64-slot
  per-call counter ring), two safe negative controls (no cross-CTA state; a fresh counter region per graph capture)
  and three single-mechanism controls. Every control meets its manifest in 3/3 runs (11/11).
- **Cost**: the 36-task starter sweep gate wall is 5.2-75.2 s (median 13.5 s) against
  4.8-67.1 s (median 7.1 s) under 0.2.2; the pool-wrap probe costs 2.00-5.01
  s per graph-mode gate shape (per task 0.0-34.5 s), 30/75 graph-mode gate shapes capping at
  the 4 s budget (75 of 77 graph-mode gate shapes ran, 2 excepted). 36/36 starters score; 119 gate shapes (105 strict, 14 relaxed), 185 timed shapes, 36 tasks unchanged.
- **One task records that its starting code wraps a per-call workspace pool** (`gqa-blocksparse.bf16-nvfp4.decode.
  minimax-m3.1-flash`: 8 pre-allocated 150 MiB split workspaces round-robin, production one per device): the task
  records `concurrency.pool_wrap` with the reason and the probe is not run on its shapes.
- **No task, shape, bar, tolerance or scoring rule changed. No new image**: the 0.1.0 release image runs the
  repository at tag `v0.2.3` mounted over `/opt/flybench/src`.
- **Known limits**: the 14 relaxed gate shapes; the pool-wrap probe is bounded (a probe that reaches the 4 s budget
  records `capped` and sees only the captures it reached; a fixed ring larger than the probe — even over 256 slots,
  odd over 128 — evades it); a wait made reachable by a control-flow change elsewhere is left to the ISA scan; a
  bare reduction atomic in a loop is flagged, not proved safe; graph-pool aliasing is recorded, not failed on;
  adversarial evasion (a private stream, a forged occupancy, stalling capture to reach the budget) is out of scope
  once the gate's hooks are in place; SGPRs are not modelled and the LDS budget is the gfx950 constant; a strict
  residency background below ~4 free slots per XCD starves a 16-32 CTA grid (no gate shape is below 6); adoption-task
  bars still run in the 0.1.0 deployment environments; the published noise is one process pair, which can understate
  a bimodal shape; two excluded hc-mix shapes have no recorded production dispatch yet.

## 0.2.2 (2026-12-18)

The concurrency gate (three streams, two graphs, residency calibrated to each task's starting code) and the
direct-task reach rule (a direct-upstream task times only the shapes production dispatches its editable kernel at).

- **Concurrency gate** (`flybench/concurrency.py`): every candidate evaluation runs it after the correctness pass
  and before timing, at the task's gate shapes: for every phase and every production dispatch/launch row the
  smallest and the largest timed shape, plus each phase's smallest and largest (at most 24 per task; a row the cap
  drops is recorded). Sub-tests: three streams (three concurrent launches behind a stream blocker over a residency
  background), two graphs on two streams (8 rounds; both inputs mutated and both outputs poisoned each round;
  a pool-reuse capture is recorded), and a partial-residency stress for kernels the source/ISA scan flags for a
  cross-CTA wait (80% of the CUs held, 3 launches; `grid == 1` exempt). Hang deadline 30 s on the concurrent wait
  only; device-health probes after a kill and at gate end. Failures are `concurrency_mismatch`,
  `concurrency_graph_mismatch` or `concurrency_deadlock`; a bar side that does not finish is `bar_unavailable`.
- **Starter-calibrated residency levels** (`flybench/residency.py`, `tasks/*/residency.json`): at freeze each gate
  shape's level is measured on the starter through the gate and stored with the task. `strict` leaves a free
  candidate slot on every XCD and fewer free slots in total than the grid; `relaxed` is the one-wave room the
  starter itself needs, where the starter hangs at strict. A candidate that hangs at the level the starter
  survives is incorrect. Unknown resources never mean zero free CUs. `flybench check` holds the record to the
  task's gate inputs. 119 gate shapes over the 36 tasks: 105 strict, 14 relaxed.
- **Controls in the repo** (`controls/`): `manifest.json` (five real unsafe candidates, one safe negative control,
  three single-mechanism controls that only one sub-test can catch), `run_controls.py` and `patches/`; every
  control must meet its manifest expectation in 3/3 runs with the failing sub-test recorded.
- **Direct-task reach rule** (`flybench/reach.py`): a direct-upstream task times only shapes whose
  `starter.production_reach` is `production`; served other-backend or replaced shapes stay in `shapes.excluded`
  with their production `dispatch`, a `reason` and an `adoption` pointer to `docs/ADOPTION.md`; `moved`/`none`
  shapes are dropped with a reason. `flybench check` and `flybench freeze` refuse a violation.
- **44 other-backend served shapes excluded in 5 direct tasks** (74 -> 30 timed; 36-task scored shapes 229 -> 185):
  `gemm.bf16.kimi-k3.1-pro` 48 -> 15, `gemm.bf16.deepseek-v4.1-flash` 8 -> 4, `gemm.bf16.qwen3.8-flash-next`
  11 -> 6, `moe-gemm2.a8w4.kimi-k3.1-pro` 3 -> 2, `topk.f32.prefill.kimi-k3.1-pro` 4 -> 3. The 30 kept bars are
  unchanged; `docs/ADOPTION.md` lists the 44 with their production dispatch plus 2 earlier hc-mix exclusions for
  0.3.0.
- **Tolerance**: `gemm.bf16.qwen3.8-flash-next` 0.02 -> 0.05 (D11 ladder; 2 of 4 fresh-seed A/A runs missed 1 of
  122,880 elements at c2-m48 at 0.02).
- **Re-measured**: the 5 direct tasks re-validated (`flybench validate TASK --scenario aa --scenario correct
  --pairs 1`, then `flybench freeze --write`) and their gate shapes re-measured on the starter (`flybench
  residency`); `flybench report --write` regenerated the documents.
- **Not in 0.2.2**: the oracle check device-exception retry stays out; the adoption tasks over the excluded
  other-backend shapes are 0.3.0.
- **No new image**: the 0.1.0 release image runs the repository at tag `v0.2.2` mounted over `/opt/flybench/src`.
- **Known limits**: the 14 relaxed gate shapes (the starter itself hangs at strict there, so a candidate may rely
  on one-wave co-residency there); a bare reduction atomic in a loop is flagged, not proved safe (the stress
  decides); graph-pool aliasing is recorded, not failed on; adversarial evasion (a private stream, a forged
  occupancy) is out of scope once the gate's hooks are in place; SGPRs are not modelled and the LDS budget is the
  gfx950 constant; adoption-task bars still run in the 0.1.0 deployment environments; the published noise is one
  process pair, which can understate a bimodal shape; two excluded hc-mix shapes have no recorded production
  dispatch yet.

## 0.2.1 (2026-12-17)

The 0.2.0 hotfix: the D4 bar re-pick on 38 shapes in 10 tasks and 4 launch bars in 2 tasks, and the freeze-time
starting-code check.

- **Bars re-picked where production's kernel was slower than the starting code** (RULES D4; 38 shapes in 10 tasks):
  the 38 shapes become the starting code at its default launch (`side: launch`, `launch_from: starter`), with the
  measured production and starting-code times in `opportunity`; production provenance unchanged. Unchanged-starter
  score: indexer.bf16.prefill 2.8745 -> 0.9988, gdn.bf16.prefill 2.5697 -> 0.9933, mhc.bf16.prefill 1.2925 -> 1.0032,
  gated-rmsnorm 1.1765 -> 0.9909, gemm.mxfp8 1.1755 -> 0.9518, gqa-blocksparse.decode 1.1409 -> 0.9795,
  gdn.decode 1.0708 -> 0.9632, paged-attn 1.0538 -> 1.0032, gqa-sparse.decode 1.0044 -> 0.9966,
  gemm.bf16.kimi 0.4892 -> 0.4911.
- **Launch bars re-picked too**: `indexer.fp8.prefill.kimi-k3.1-pro` c1-m16384 (1.0905x) and
  `topk.f32.prefill.deepseek-v4.1-flash` c1-m16384 / c1-m3072 / c1-m1536 (1.0123x / 1.0045x / 1.0011x) where the bar
  was production's launch (`launch_from: production`) and the starting code at its default launch is faster by more
  than the published noise; production's row, launch and time stay in `production`/`production_side`/`opportunity`.
- **Freeze-time starting-code check** (`freeze.starting_code_gain`, `starting_code_violations`, `flybench check`):
  refuses a validation receipt / reports a task whose unchanged starting code already beats the bars production sets
  — external bars and launch bars frozen at production's launch — beyond the published noise (task score and every
  production-bar shape, RULES D4).
- **Not in 0.2.1**: the oracle check device-exception retry was dropped after review; the concurrency gate moves to
  0.2.2.
- **No new image**: the 0.1.0 release image runs the repository at tag `v0.2.1` mounted over `/opt/flybench/src`.
- **Known limits**: adoption-task bars still run in the 0.1.0 deployment environments until a later release rebuilds
  them at the recorded pins; other-backend shapes inside direct tasks are a known limit addressed in 0.2.2.

## 0.2.0 (2026-12-17)

The realignment to production: 36 tasks over five model families (DeepSeek-V4.1-Flash, Kimi-K3.1-Pro, MiniMax-M3.1-Flash,
Qwen3.8-Flash-Next, Muse Spark Open), 229 timed shapes.

- **Bars re-pinned per shape** to the kernel production dispatches there. Every timed shape records the configurations
  that serve it (engine, TP/EP, recipe, M range, engine and aiter commits) and the dispatch (library, kernel, tuned
  table row, launch) in `task.json` and `bars.json`.
- **Starter provenance**: each task records the starting code's repository, path and commit, production's reach per
  shape, and whether a win is a direct upstream diff or an adoption (15 direct, 21 adoption).
- **Freeze-time reach check** (`flybench/reach.py`): `flybench check` and `flybench freeze` fail when a shape, a bar
  or a production commit no longer matches the recorded dispatch. Eight unserved shapes and six zero-reach tasks left
  the catalog.
- **Scope**: the 34 tasks of the other four 0.1.0 families are out of `tasks/` under `legacy/0.1.0/tasks/`; the six
  tasks retired in this realignment are under `heldback/tasks/`. 0.1.0 reproduces from its tag.
- **No new image**: the 0.1.0 release image (`ghcr.io/arist12/flybench-release@sha256:1176d17c…`) runs the repository
  at tag `v0.2.0` mounted over `/opt/flybench/src`.
- **Known limits**: adoption-task bars still run in the 0.1.0 deployment environments until a later release rebuilds them at the
  recorded pins; no concurrency gate until 0.2.1.

## 0.1.0 (2026-12-08)

First release: 70 tasks over nine model families, 518 scored shapes, one evaluation image. Tag `v0.1.0`.
