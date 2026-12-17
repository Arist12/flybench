# Changelog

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
