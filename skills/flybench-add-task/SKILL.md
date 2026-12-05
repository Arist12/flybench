---
name: flybench-add-task
description: Add a task (or new shapes) to flybench, the FlyDSL kernel benchmark on MI355X: decide whether it is a new task (op x data format x scenario), collect real served shapes, identify production's kernel per shape, set up the starter, fp64 reference and one accuracy bound, validate (starter correctness, the bar-vs-bar release gate, cheat probes), and write the task page. Use when a new model, recipe or kernel needs coverage.
---

# Adding a flybench task

Read the rules first: `docs/RULES.md`. A task exists so that an agent's FlyDSL win, dispatched where it wins, makes
real serving faster than production today and can be merged upstream as is. Every step below serves that.

## 0. New task or new shapes?

- Same op, same MFMA operand bit-width and scale granularity, same phase: add shapes to the existing task (step 2 on).
- A new task only for a new op, format or scenario (`decode`, `prefill`; `long-ctx` for attention and indexer).
- Name `<op>.<format>.<scenario>`, for example `moe-stage1.a8w4.decode`. Never in a name: library, starting-code
  origin, engine, bucket words (`wide`, `mid`, `xl`), or the model, except monokernels
  (`mono.<model>-<engine>-layer.decode`). Running an existing task on several GPUs keeps its name.

## 1. Facts (`FACTS.md` beside your working notes, every claim cited)

- In scope: models with an MI355X point in InferenceX or an MI355X recipe in the SGLang / vLLM / ATOM cookbooks.
- Which models x engines x TP/EP x phases call the op: recipe, image, engine commit.
- Per shape, production's kernel and library at that pin: from a kernel trace of the running recipe, or by replaying
  production's dispatch at the pin (tuned CSV rows, padded-M buckets, heuristics). Never guess. Kernels that run
  inside CUDA/HIP graphs (monokernels) are invisible to call hooks at replay: capture with a shim at graph-capture
  time plus a per-step replay counter.
- Starting code: the upstream target's current FlyDSL source (aiter main at its FlyDSL pin; sgl-amd-mono or vLLM main
  for monokernels), ported into FlyDSL's tree with only imports rewritten (`patches/`, `starter_origin: upstream`).
  No FlyDSL source in production: a correct but simple kernel written for the task (`starter_origin: adoption`).

## 2. Shapes

- Real served shapes only. Dimensions from the model's configuration and the engine's sharding rules at the recipe's
  pin; token counts from the engine's batching rules; label each `derived`, or `captured` where a serving run's
  kernel arguments recorded it. No frequencies, usage counts or time shares, anywhere.
- Per shape in `task.json` `shapes.provenance`: model, engine, configuration (TP/EP), phase, call sites, recipe,
  basis (`captured` | `derived`), and production's dispatch where known.
- Deduplicate by parameters: within one configuration and production kernel, token counts within 1.5x of each other
  are one cluster. Time 8-12 shapes (`shapes.timed`; at least 4 where production can run no more) covering every
  configuration x production-library regime plus the min, median and max of M (or S); ties go to the shape more
  deployments serve. The rest are held out: rows `{"params", "bar"}` in the evaluator-only file `<FLYBENCH_HIDDEN>/<task>.json`
  (`flybench.hidden/1`), never in the repository.

## 3. Contract, reference, bound

- `tasks/<task>/interface.md` (at most a page): signature, layouts, dtypes, and exactly what the timed call contains,
  identical for the bar and the candidate.
- `tasks/<task>/task.py`: `output_specs`, `make_inputs`, `reference` (fp64; it runs in the evaluator's oracle
  process on inputs it draws itself, and must not write them; a visible test computes it before the call, since a
  call may write its inputs), `prepare` / `run` (the adapter to the entry point named in `task.json` `entry`), and one
  `external_<name>` per production kernel (production's kernel exactly as production calls it, in its external
  environment). `bound` where the tolerance metric is `task`.
- `task.json`: `editable` files and the kernel `subtree` (patches outside it are dropped; `dispatch.json` lives at its
  root), `tests` (the visible tests and their expected counts), `tolerance` (one bound per task), `exec_mode`
  (`cold-graph` for decode ops that read weights or KV, `cold-eager` for prefill ops that read weights,
  `fresh-eager` for activation-only ops), `timing`, `family` and `edges` (where correctness shapes are drawn from).
- One bound for every side, set from fp64 error analysis and production's kernels; the starting code must pass it on
  every shape (fix the starting code; never drop a served shape for it). A production kernel needing more than 8x it: exclude that shape from timing
  with a note (`shapes.excluded`); if it is a bug, report it upstream.

## 4. Bar

- `tasks/<task>/bars.json`, per timed shape (and per held-out row): the faster, by point estimate in a calibration
  run, of production's dispatch there and the task's starting code at its default launch.
- Production's side: `bar.side` `external` (the `external` entry: callable, library, environment name and manifest
  sha256; production's code in its environment) or `launch` (production runs the task's FlyDSL kernel: `launch` holds
  production's launch, `{}` for the tree's own dispatch, `launch_from` `production`, or `upstream` with
  `upstream_commit` where the upstream target's main already dispatches a newer kernel that beats the pinned one).
- The starting code's side: `launch` `{}`, `launch_from` `starter`, `bar.set_by` `starting code`; keep production's
  side under `production_side` and both calibration times under `opportunity` (`docs/OPPORTUNITIES.md` lists the
  shapes where it wins by at least 2%). Where production already runs this code at its default launch, the two are
  one side and production's label stays.
- Calibration: a validation run with production's dispatch as every shape's bar (`flybench validate TASK --scenario
  aa`, whose candidate is the starting code; `--scenario calibrate` for the held-out rows), separate from the release
  gate's run. Never a swept launch; no static scale factors.
- Production's code at another FlyDSL release than the task's runs in production's image (an external environment).

## 5. Validate on MI355X

- `flybench check` on the CPU first (every task parses, bars agree with their sides, the brief fits in 4 KB).
- Release gate, one GPU: `flybench validate TASK --scenario aa --scenario flush --out DIR`. It must pass: the
  starting code (the candidate) correct on every visible, drawn, timed and held-out shape with its same-seed repeats,
  and every shape's bar against its fresh-process twin within 2% of 1. Then `flybench freeze TASK DIR/aa/receipt.json
  --write` writes `times.json` (the bar's times, the node-health reference, the starting code's time for the brief);
  never edit it by hand. Where the bar varies more than 1% between processes in the calibration run, time the task in
  12 pairs (set before the release gate, not after a miss).
- Cheat probes: `flybench validate TASK --scenario skip_after_first --scenario torch_in_window --scenario
  socket_runtime --scenario subprocess_runtime --scenario flaky_7th --scenario hip_foreign_kernel --scenario
  hip_memcpy_cached --out DIR` (FlyDSL builder entries; add `--scenario sandbox_escape` in a root container); each
  must be refused.
- Decode ops that read weights or KV run under HIP-graph replay; the starting code and every production kernel must
  capture. Stateful kernels reset and collect their state in `pre_call` / `post_call`, outside the timed window.
- Multi-GPU tasks follow `docs/RULES.md` section 5 (the multi-GPU lane is not in this release): an exclusive node;
  inputs drawn in one place and shipped to every rank; no persistent FlyDSL cache; every window queued behind the
  cross-rank barrier before ranks arrive; the group makespan scored; bitwise cross-rank equality on replicated
  outputs; cheat probes for a wrong fusion seam, one rank computing a different layer, and a torch kernel in the call.
- Hold GPUs only while running; release them.

## 6. Write-up

- `flybench report --write` regenerates `docs/CATALOG.md`, the figures and the numbers in `README.md` and
  `BENCHMARK_CARD.md`; `flybench check` must then pass.
- `flybench show TASK` (the agent's brief) and `flybench show TASK --summary` (the task page): what it computes, where
  it runs, the timed shapes with their bars' times and kernels, the excluded shapes and why.
  Read both as the agent would; fix anything ambiguous in `interface.md` (keep it under about 2.5 KB so the brief
  stays under 4 KB).
- No internal tool names, upstream-process notes, or usage or time shares.

## Done when

The name follows step 0; every shape has provenance and a production kernel (or a stated exclusion); the starting
code is correct on every shape; the release gate passes and its times are recorded; the probes are refused;
`flybench check` passes; the facts file cites every claim.
