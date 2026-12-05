# Maintaining flybench

For agents (and people) who maintain this benchmark. The rules every task, bar and evaluation follows are
[docs/RULES.md](docs/RULES.md); read them before changing a task. Agents that *take* the benchmark use
[docs/AGENT_CONTRACT.md](docs/AGENT_CONTRACT.md) instead.

## Layout

- `flybench/` the evaluator, the agent tool and the CLI (`flybench --help`); `tests/` its CPU tests.
- `tasks/<task>/`: `task.json` (shapes, tolerance, timing), `task.py` (inputs, fp64 reference, bound, adapter),
  `interface.md`, `bars.json` (the bar per timed shape: the faster of production's kernel and the starting code,
  frozen offline), `times.json` (reference times from the release run), `visible_test.py`.
- `patches/` the starting code as patches on FlyDSL (sha256 in `MANIFEST.json` and each `task.json`);
  `docker/environments.json` production's environments by manifest sha256; `construction/` the shape capture, routing
  and environment builders; `skills/flybench-add-task/` the task-construction procedure.
- Held-out pools never enter this repository; they ship as an encrypted release asset.

## Common work

- **Add a task or shapes:** follow [skills/flybench-add-task/SKILL.md](skills/flybench-add-task/SKILL.md): served shapes
  with provenance, production's kernel per shape, the starter, the fp64 reference and one bound, validation, the task
  page.
- **Recalibrate bars** (a new production pin): replay production's dispatch at the new pin, rebuild the environments it
  needs (`construction/environments/xenv_build.py`; record each manifest sha256 in `docker/environments.json`), run a
  calibration (production's dispatch as the bar, the starting code as the candidate; held-out rows with
  `--scenario calibrate`), rewrite the affected `bars.json` entries and held-out rows (per shape the faster side by
  point estimate, RULES 3.1), and re-run the release gate for every changed task. A new pin is a new version.
- **Release gate** (one GPU, release image, held-out pool mounted read-only at `FLYBENCH_HIDDEN`, evaluator as root):
  `flybench validate TASK --scenario aa --scenario flush --out DIR`. A task passes when every shape's bar against its
  fresh-process twin reaches less than 2% and the starting code is correct on every shape (RULES 2.3, 2.4, 3.9).
- **Freeze:** `flybench freeze TASK DIR/aa/receipt.json --write` writes `times.json` (never edit it by hand); record
  each task's gate row in `docs/validation.json`, then `flybench report --write` regenerates `docs/CATALOG.md`,
  `docs/VALIDATION.md`, the figures and the generated blocks of README.md and BENCHMARK_CARD.md.
- **Check before any commit:** `pytest` and `flybench check` (must print `release ok`).

## Images

1. The base (ROCm, PyTorch, production checkouts and environments) changes only with the environments; push it as
   `ghcr.io/arist12/flybench-base` and pin its digest in `suite.json`.
2. Build the evaluation image (`docker/README.md`): `docker build -f docker/Dockerfile --build-arg BASE=<base@digest>
   -t ghcr.io/arist12/flybench-release:<version> .`; the build runs `flybench check`.
3. Scan before pushing: the image must hold no held-out pool (no `hidden/` directory, no `flybench.hidden/1` JSON), no
   seeds, receipts or observed timings, and no internal tooling.
4. Push, then pull it by digest on a machine that never had it, run `flybench check` inside, and re-check a few
   tasks' bars with `flybench validate`. Put the digest in README.md and BENCHMARK_CARD.md (both stay out of the
   image, `.dockerignore`).

## Publishing

- The repository is one commit per release on `main`, with no tool trailers in commit messages.
- The held-out pool is the asset `held-out-<version>.tar.gz.enc` of release `v<version>`. It is built from a
  `held-out/` directory of `<task>.json` pools with `tar -czf - held-out | openssl enc -aes-256-cbc -pbkdf2 -iter
  600000 -salt -pass file:KEY`. The key goes to scorers with repository access.
- Keep `docs/`, the card and README in the same commit as the data they describe.
