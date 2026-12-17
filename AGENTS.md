# Maintaining flybench

For agents (and people) who maintain this benchmark. The rules every task, bar and evaluation follows are
[docs/RULES.md](docs/RULES.md); read them before changing a task. Agents that *take* the benchmark use
[docs/AGENT_CONTRACT.md](docs/AGENT_CONTRACT.md) instead.

## Layout

- `flybench/` the evaluator, the agent tool and the CLI (`flybench --help`); `tests/` its CPU tests.
- `tasks/<task>/`: `task.json` (the shapes with their provenance, served configurations and production dispatch, the
  starter provenance and per-shape reach, the tolerance, the starting code's entry point and subtree), `task.py` (the input generator, the PyTorch reference, the scale-aware bound where the task has one, the
  adapter to the starting code, and production's kernels as `external_<name>`), `interface.md` (the contract in
  prose), `bars.json` (the bar per shape: the faster of production's kernel and the starting code, frozen offline),
  `times.json` (the bar's and the starting code's times and the task's A/A reading, from its validation run) and
  `visible_test.py` (the agent's self-test, not scored).
- `suite.json`: the FlyDSL pin, the base image, the evaluation image and the timing protocol (`timing.pairs`, the
  sampling loop); `realignment.models` is the five-family 0.2.0 scope.
- `heldback/tasks/` tasks built but held back from the release, with their evidence (`docs/VALIDATION.md` says why).
- `legacy/0.1.0/tasks/` the 0.1.0 tasks of the four families 0.2.0 does not ship (GLM-5.3, GLM-5.3-Flash,
  Hy4-flash, MiMo-V2.6-Flash); out of `tasks/`, kept for reference; 0.1.0 reproduces from its tag.
- `patches/` the starting code as patches on FlyDSL (sha256 in `MANIFEST.json` and each `task.json`);
  `docker/environments.json` production's environments by manifest sha256; `construction/` the shape capture and the
  environment builder; `skills/flybench-add-task/` the task-construction procedure.

## Common work

- **Add a task or shapes:** follow [skills/flybench-add-task/SKILL.md](skills/flybench-add-task/SKILL.md).
- **Re-pick bars** (a new production pin): rebuild the environments production needs
  (`construction/environments/xenv_build.py`; record each manifest sha256 in `docker/environments.json`), then on a
  tree whose bars are production's sides run `flybench validate TASK --scenario calibrate --out DIR` (the starting code
  against production on every shape). Per shape the starting code becomes the bar where the row's `speedup`
  (production's time over the starting code's) is above 1.00. A new pin is a new version.
- **Validate a task** (one GPU, the release image, the evaluator as root): `flybench selftest TASK` (the task's own
  visible tests, installed beside its task layer as the evaluator runs them, must pass and match the declared
  `tests.expect` count), `flybench validate TASK --scenario aa --pairs 1 --out DIR` (the starting code must be correct
  on every shape; the bar against itself is the task's published noise, never a gate) and `flybench validate TASK
  --scenario correct --out DIR` (production's kernel and the starting code correct on every shape, and the output
  changes with the inputs). Cheat probes run only when named with `--scenario`; the release does not run them.
- **Freeze:** `flybench freeze TASK DIR/aa/receipt.json --write` writes `times.json` (never edit it by hand); record
  each task's row in `docs/validation.json`, then `flybench report --write` regenerates `docs/CATALOG.md`,
  `docs/VALIDATION.md`, `docs/OPPORTUNITIES.md`, the figures and the blocks of README.md and BENCHMARK_CARD.md between
  `<!-- generated:NAME -->` and `<!-- /generated:NAME -->` (edit the text around them, never inside).
- **Check the published bars before a freeze:** `flybench check --live-bars READINGS.json` compares every published
  bar with the evaluation pool's live readings (a `flybench.live-bars/1` document, one reading per shape and node;
  readings older than 6 h are left out): a bar more than 10%, its task's noise, or the pool's re-scored spread
  (where larger) from the shape's live median is reported for re-measurement as a whole pair on another card before
  the freeze. A release diagnostic, not a gate (F304).
- **Replay a failed official check:** a receipt's `checks.failed_checks.calls[]` (or `checks.baseline_failure`) names
  the call's `side`, `request` and input `seed`; `flybench evaluate TASK --patch FILE --out DIR --replay
  SIDE:REQUEST_ID=SEED` re-runs that call alone on that seed and checks it whole against the oracle (a diagnostic,
  never a score: the receipt is unofficial and carries `checks.replay`).
- **Check before any commit:** `pytest` and `flybench check` (must print `release ok`).

## Images

0.2.0 ships no new image: the 0.1.0 evaluation image by digest (`suite.json` `image.evaluation`) runs the repository
at tag `v0.2.0` mounted over `/opt/flybench/src` (README Quickstart, `docker/README.md`). The base and its external
environments are the 0.1.0 ones until P1b rebuilds them at the 0.2.0 production pins.

1. The base (ROCm, PyTorch, production checkouts and environments) changes only with the environments; push it as
   `ghcr.io/arist12/flybench-base` and pin its digest in `suite.json`.
2. Build the evaluation image (`docker/README.md`): `docker build -f docker/Dockerfile --build-arg BASE=<base@digest>
   -t ghcr.io/arist12/flybench-release:<version> .`; the build runs `flybench check`.
3. Scan before pushing: no seeds, receipts or observed timings, and no tooling that is not part of the benchmark.
4. Push, then pull it by digest on a machine that never had it, run `flybench check` inside, and re-check a few
   tasks with `flybench validate`. Put its digest in README.md, BENCHMARK_CARD.md and `suite.json`; `flybench check`
   does not look for the digest (the image cannot hold its own).

## Publishing

- The repository is one commit per release on `main`, with no tool trailers in commit messages.
- Keep `docs/`, the card and README in the same commit as the data they describe.
