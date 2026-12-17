# Changes

## Unreleased (next, after 0.1.0)

Fixes and diagnostics on `next`, on top of the frozen 0.1.0 release. No task, shape, bar selection,
tolerance or scoring rule changed here; the protocol changes that wait for owner and outside review are
listed in `docs/0.1.1-proposals.md`. Task ids are the `<kernel>.<format>.<model>` names in `tasks/`.

### Evaluator and harness

- Evaluate: a failed correctness check names its element fraction and worst ratio in the receipt and in `result.json` (all tasks).
- Attribution: a fill or memset enqueued inside a call is timed from its raw start instead of failing the run when the profiler dates its end before the opening marker (all tasks).
- Attribution: the HIP runtime's own copy and fill blits are admitted inside a call (they compute nothing and stay in the span), so a legal `.item()` in an eager prefill call is no longer `foreign_kernels` (all tasks).
- Attribution: a dispatch the window holds by enqueue order on the call's own stream keeps its raw start when the profiler dates its end slightly before the opening marker; other streams and traces without enqueue order keep the old timing check (all tasks).
- Evaluate: a check the oracle child dies on is retried once on a fresh oracle; a second death is that side's failed check, and the receipt and `result.json` keep the exit code, request, seed, traceback and child log tail (all tasks).
- Evaluate: a worker or oracle past its reply or exit deadline is a timeout (`unscorable`), not `incorrect`, and is listed in `failed_checks` with its command and child log tail (all tasks).
- Evaluate: a prepare child that stops answering or crashes is retried once on a fresh worker; a bar side that fails twice is `bar_unavailable` (never the candidate's compile failure) and a candidate that fails twice stays `compile_failed` with both attempts' diagnostics (all tasks).
- Evaluate: `flybench evaluate` and the detached `--time` run pack the evaluator's child logs (workers, oracle, visible self-test) into `logs.tar.gz` beside the result, and an exception that escapes the per-call handling is `unscorable` with `checks.evaluator_failure` (side, kind, command, exit, traceback, log tail) (all tasks).
- Evaluate: `--time` times the candidate on every shape even when a bar is missing or unproven, records `checks.diagnostic.no_bar`, and returns an unscorable receipt with the per-shape candidate table (all tasks).
- Agent: a killed detached `--time` run is reported as failed (process exited before summary) instead of running forever; `gpu.lock` is documented as an `flock` whose pid text is diagnostic (all tasks).
- Agent: the generated `/job/evaluate` wrapper puts the flybench package first on `PYTHONPATH`, so an exported `PYTHONPATH` cannot break `python -m flybench.agent` (all tasks).
- Agent: a failed visible self-test is an advisory, not a refusal; the no-flag run's exit code follows the timed checks and `result.json` carries the visible-test counts under `advisories` (all tasks).
- Agent: `--quick`, `--diff` and `--history` name both patches when the current tree differs from the one the last completed `--time` run measured (all tasks).
- Agent: the submission and `/job/.flybench/candidate.patch` keep only entries the evaluator applies (task kernel subtree, no binary/symlink/locked files, no file over 1 MiB); dropped entries are named on stderr and in `advisories.stripped`, and a tree changed only outside the subtree is `unchanged` (all tasks).
- Brief: the "a win" sentence is chosen from the bar side as well as `starter_origin`; adoption and upstream tasks whose bar is production's kernel now name the library, the bar's time range and how far the starting code is from it (e.g. mla-sparse-swa.bf16-fp8-b64.prefill.deepseek-v4.1-flash, topk.f32.decode.deepseek-v4.1-flash; 15 all-external + 24 mixed upstream tasks).
- Brief: TASK.md adds a `call` column from the task layer's `problem(shape)` beside production's raw shape dims, so rounded or capped call dims are visible (e.g. gemm.bf16.hy4-flash c12, gemm.mxfp8.deepseek-v4.1-flash c5, gemm.fp8-b128.* c4, indexer.bf16.*).
- Worker: workers and the oracle ask the kernel to SIGKILL them when their parent exits (`PR_SET_PDEATHSIG`), so a killed `/job/evaluate` client leaves no orphan holding the GPU (all tasks).
- Worker: the candidate side snapshots the public `torch` and `torch.nn.functional` API, `torch.Tensor`'s non-dunder attributes and every task-module global, plus the fixed list of `torch.cuda`/torch paths the harness calls, before importing candidate code, and refuses a run that rebinds one; private torch state is skipped and bar sides keep the fixed path list (all tasks).
- Workspace: the workspace proves each bar's external environment manifest before the agent starts, and drops FlyDSL's unbuilt `python/` source tree (unless a built `_mlir` is there) so imports resolve to the pinned wheel (all tasks).
- Workspace: the workspace replaces whatever `/job/REPOSITORY.md` a job image wrote with flybench's own submission note (no pull request, no `recovery.patch`), and removes a job image's `repository-environment.json` / `repository-smoke.json` / `repository-environment-error.json` receipts (all tasks).
- Check and selftest: `flybench check` rejects a task's own visible test that calls a name its `task.py` does not define or a retired `make_inputs` signature, and `flybench selftest TASK` runs one visible test as the evaluator installs it, keeping the pytest tail on failure (all tasks with visible tests).
- Docs: `--quick` is named the correctness pass (there is no separate `--correctness` mode) (all tasks).

### Task fixes

- indexer.bf16.decode.hy4-flash: the oracle slices the row-block difference once, so the 8,192-row block no longer raises a shape error and ends unscorable.
- gemm.bf16.deepseek-v4.1-flash, gemm.bf16.glm-5.3, gemm.bf16.hy4-flash, gemm.bf16.mimo-v2.6-flash, gemm.bf16.qwen3.8-flash-next: the starting code starts from production's tuned row, and the starter times are frozen from the A/A runs.
- gemm.bf16.* (54 tasks): the shared aiter stock patch ships the four a16w16 gfx950 alternate kernels (band, ring, cat_x_ring, skinny) with their imports rewritten; patch sha256s updated in `patches/MANIFEST.json`, 54 task.json files and 5 held-back tasks.
- Twelve visible self-tests fixed for the 0.1.0 task layer's `make_inputs(shape, seed, device)` API: gated-rmsnorm.bf16.glm-5.3-flash, gated-rmsnorm.bf16.muse-spark-open, gdn.bf16.decode.qwen3.8-flash-next, gdn.bf16.prefill.qwen3.8-flash-next, hc-mix.bf16.qwen3.8-flash-next, kda.bf16.decode.glm-5.3-flash, mhc.bf16.prefill.deepseek-v4.1-flash, topk.f32.decode.deepseek-v4.1-flash, topk.f32.decode.kimi-k3.1-pro, topk.f32.prefill.deepseek-v4.1-flash, topk.f32.prefill.glm-5.3, topk.f32.prefill.kimi-k3.1-pro.
- mla-sparse.bf16.prefill.hy4-flash: the generator draws DSA indices as scattered top-k subsets (the visible test scatters its rows too), so an interval/band kernel is no longer exact; the task's bars, A/A (1.00049) and times are refreshed.
- moe-stage2.a4w4.minimax-m3.1-flash: the starting code rejects a stage-2 `tile_n` the packed scale path cannot cover (e.g. 192) with a `ValueError` naming the tile rule instead of returning a silently wrong output; shared patch sha256s updated (54 tasks + 5 held-back).
- moe-stage1.a4w4.muse-spark-open: the reference computes the expert products in fp32 operands with fp32 accumulation, not bf16 operands, so the visible test passes on the stock tree; `validate --scenario correct` and `--scenario aa` score the starting code 4/4.
- hc-mix.bf16.qwen3.8-flash-next: the title and interface say decode (both scored shapes are decode, run as HIP-graph replays); the stale `hc-mix.bf16.prefill` task id in the visible test is corrected.
- kda.bf16.decode.glm-5.3-flash: c1-m288 now publishes its per-shape A/A (1.00311; bar 385.096, starter 384.0377) and the task noise covers it (2.736%, worst c1-m96); bars unchanged.
- moe.a16w4.muse-spark-open: c1-m16384 re-measured with three pairs (bar 311.9467 us, A/A 0.99558; task A/A 1.00152, noise 0.565%).
- gdn.bf16.decode.qwen3.8-flash-next: c1-m320 re-measured (bar 775.2793 us, starter 789.5601, A/A 0.99946; task A/A 1.0043, noise 0.892%).
- topk.f32.decode.deepseek-v4.1-flash: c1-m16384 re-measured (bar 1748.3177 us, starter 2081.4504, A/A 0.99990; task A/A 1.00098, noise 0.26%).
- gated-rmsnorm.bf16.glm-5.3-flash: times.json re-measured (c1-m6 8.2498 -> 3.4362 us, c1-m96 3.6311 -> 3.4803, c1-m288 3.7291 -> 3.5410, c1-m8192 15.8892 -> 16.2758; task A/A 1.00405) after `--time` split a stale reference from real contention.
- gated-rmsnorm.bf16.muse-spark-open: the bars are re-measured with three pairs after a single-pair run read c1-m464 3.6648 and 4.0419 us 84 s apart (c1-m464 3.6485, A/A 0.97657; task A/A 0.98731, noise 2.34%); c1-m288 and c1-m224 now publish a per-shape A/A.
- gemm.bf16.deepseek-v4.1-flash: the c2 references are re-frozen from the A/A run (c2-m6144 25.3194, c2-m3072 18.2224, c2-m1536 14.8685, c2-m16384 30.6151 us; task A/A 1.00468).

### Timing and statistics

- Noise: a task's published A/A noise is the largest per-shape distance from 1 among its A/A readings (not the geomean over shapes), recorded as `aa.worst_shape` / `aa.worst_shape_aa`; `brief.noise` reads the same worst value and `flybench check` refuses a published noise below it (all 76 tasks; docs/validation.json and the generated documents regenerated).
- Noise: a result inside the published spread is stated as no win and no regression (all tasks; agent contract and brief).
- Evaluate: each shape row reports `median_us` and `mean_over_median` beside the scored mean, and `--time` prints an `UNSTABLE` line when a side's mean/median exceeds 1.05 (diagnostic only; no score or gate change) (all tasks).
- Result: each shape row reports the kept-span counts per side and per process pair (`samples`), so a side that stopped at the three-call floor is visible (all tasks).
- Rules: the three-call kept-span row names the candidate side as well as the bar side (the GPU MODE loop's floor applies to both) (all tasks).
- Profile: `--profile` prints the call span (opening to closing marker, host gaps included) beside kernel time and warns when kernel time is under half the call span (all tasks).

### Security of evaluator-only inputs

- Workspace: `flybench workspace` seals evaluator-only inputs (the two seeds and `hot-shapes.json`) out of the agent's job: copies staged inside the workspace are removed before anything is laid out, and a copy readable from outside it (a bind mount such as `/opt/flybench-hidden`) stops the workspace before an agent starts (all tasks).
- Seed guard: the hidden-input guard rejects only the workspace and scratch roots it owns, not every working directory (all tasks).
- Workspace: `flybench workspace` records the sha256 of the evaluator package, task layer, `bars.json`, `times.json`, `suite.json` and the stock patches when it lays out a job, makes a release tree staged under the workspace read-only, and `/job/evaluate` refuses to run if any of them changed (all tasks).
