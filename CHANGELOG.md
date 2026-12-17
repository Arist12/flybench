# Changelog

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
