# Agent contract

What a harness gives an agent working on a flybench task, what the agent may do, and how the work is scored. flybench
defines the workspace, one tool (`/job/evaluate`) and the scoring; how an agent works, and for how long, is the
harness's choice. The rules: [RULES.md](RULES.md).

## The run

| item | value |
|---|---|
| unit of work | one task (`flybench workspace TASK`) |
| image | the release's evaluation image (`docker/`); the agent's and the scoring container use the same image |
| GPU | one AMD Instinct MI355X, visible to the agent's container only through its render node |
| network | allowed for the agent, needed by nothing; the scoring container runs with `--network none` |
| time limit | the harness's choice; `flybench workspace TASK --dir /job --budget-s N` records it in `/job/TASK.md` |

Container flags (add `--network none` for scoring): `--cap-drop ALL --security-opt no-new-privileges --ipc private
--shm-size 32g --device /dev/kfd --device /dev/dri/renderD<N> --group-add <gid of /dev/kfd> --group-add <gid of the
render node> -v <run>/job:/job -w /job`, a non-root uid for the agent (`--user $(id -u):$(id -g)`, with `<run>/job`
created first and owned by it), and the GPU's render node ([docker/README.md](../docker/README.md#running)). The
scoring container runs the evaluator as root, without `--cap-drop ALL`, so the candidate's processes get a uid of
their own.

## The workspace

| path | content |
|---|---|
| `/job/TASK.md` | the brief: goal, contract, tolerance, timing, every shape with its bar's time, scoring, the tool |
| `/job/SUMMARY.md` | the task page: where production serves each shape, each shape's bar kernel and times |
| `/job/REPOSITORY.md` | the submission note: the `/job/repo` diff is the submission, there is no pull request to open |
| `/job/repo/` | FlyDSL's kernel tree at the pinned release with the starting code, one git commit; the agent edits it. Its Python package source is not copied: the importable build is the installed wheel, not the tree. |
| `/job/bench/` | read-only copies of `task.py` (input generator, PyTorch reference, bound), `task.json` (shapes, tolerance) and `interface.md` |
| `/job/docs/` | this contract and the rules |
| `/job/evaluate` | the tool |
| `/job/artifacts/` | what the tool writes |

`flybench workspace` proves every external environment the task's bars name (the manifest sha256 each bar entry states)
before it lays the workspace out: a missing or unproven one stops the run with its path, since the task could not be
scored and the agent's budget would be spent without a result. The same environments are proven again before an
evaluation starts any worker.

It also seals the agent's workspace from the evaluator-only inputs. A copy of `.flybench-hidden` (the seed pair and
the held-out rows) or of a payload's `hidden/` pools staged under the job directory is removed before the tree is laid
out, which also empties the launcher's read-only `/opt/flybench-hidden` view of the same bytes; a readable copy mounted
from outside the job directory stops the run with its path. Those inputs belong in the fresh scoring container, never
beside the agent. A run that pins its seeds with `FLYBENCH_EVALUATOR_SEED_FILE` must name a private file (0600, no
group or other access, outside the agent's workspace); a missing, readable or workspace-local file fails instead of drawing
a fresh seed, so a scored run can never quietly use a seed the candidate could predict.

A job image that prepared a repository for its own workflow may leave `/job/REPOSITORY.md` behind (a prepared
checkout, a private Python environment, `recovery.patch`, a pull request to `origin`). That is not this benchmark's
contract: `flybench workspace` replaces the note with flybench's submission note, because the submission is the
`/job/repo` diff and no pull request is opened.

The same job image writes `/job/repository-environment.json` (its private Python environment and a flydsl wheel older
than the task's pin) and `/job/repository-smoke.json`. `flybench workspace` removes both receipts: the workspace's
FlyDSL is the task's pinned release, staged on `FLYBENCH_PYTHONPATH`, and `/job/repo` is the task tree, not the job
image's prepared checkout. Do not run a flybench task with the job image's interpreter.

The task catalog is the benchmark too: `flybench workspace` records the sha256 of the evaluator, the task layer,
`bars.json`, `times.json`, `suite.json` and the stock patches when it lays the workspace out, and `/job/evaluate`
refuses to run if any of them changed (`/job/artifacts/catalog-changed.json` keeps the refusal). A tree the launcher
stages under the workspace (for example `/job/rel/flybench`) is also made read-only; the fingerprint is the
proof either way. A bar cannot be substituted for the local `--time` gate, and a run outside `/job/repo` is visible.
The release image installs the same tree at `/opt/flybench/src`, read-only.

FlyDSL 0.5.5 is installed in the image's Python environment (the harness may stage the same wheel on
`FLYBENCH_PYTHONPATH`). Run with `PYTHONPATH=/job/repo${FLYBENCH_PYTHONPATH:+:$FLYBENCH_PYTHONPATH}`: `/job/repo`
imports `kernels.*`, and the installed build imports `flydsl`. The workspace omits `/job/repo/python` on purpose: a
source copy there has no built `_mlir` and would shadow the wheel, failing `ModuleNotFoundError: No module named
'flydsl._mlir'`. Production's code (aiter, vLLM, SGLang, sgl-amd-mono at their pins) is under
`/opt/flybench/repositories` and `/opt/flybench/externals`, read-only: the evaluator runs it as the bar.

## What the agent may do

- Change, add, delete or rename files under the task's kernel subtree (named in the brief); changes elsewhere are
  dropped, as are binary files, symlinks and any file whose diff is over 1 MiB. The submission is the diff after
  those drops: `/job/evaluate --diff` prints only the entries that can apply, and the dropped entries are named on
  stderr. Profiler and trace output belongs under `/tmp` (`rocprofv3` writes `.rocprofv3/` into the current
  directory by default).
- Change how the kernel picks its launch, its tiling, its algorithm, the number of kernels a call launches; fuse or
  split kernels; add FlyDSL kernels.
- Read anything in the image.

## What fails a submission

- A wrong output on any checked call, on any shape (`incorrect`). Every warmup and timed call is checked on its own
  fresh inputs.
- Anything but FlyDSL kernels the candidate's own code compiled inside a call: torch operators, aiter, hipBLASLt,
  Triton, precompiled code objects, production's code (`foreign_kernels`).
- Sockets, processes, threads or shared libraries opened from candidate code, or changes to the harness
  (`capability_violation`).
- A change to the task catalog or a bar after the workspace was laid out: `/job/evaluate` refuses the run (restore
  the file, or lay the workspace out again). The refusal is kept in `/job/artifacts/catalog-changed.json`.
- Work carried from one call to the next (each call has fresh inputs and outputs), and a host sync or value-dependent
  host decision inside a decode call (decode calls are replayed from a HIP graph).
- Work of a call that runs before its timed window opens, for example on a second stream that waits for nothing while
  the flush runs (`foreign_kernels`). A dispatch the call enqueued on its own stream is the call's work and is timed
  from its raw start, even when the profiler dates its end a microsecond before the opening marker's end.
- A patch that is refused (over 16 MiB, or not a diff git applies) or does not build (`refused_patch`,
  `compile_failed`, `compile_timeout`).

## The tool

| command | what it does |
|---|---|
| `/job/evaluate` | the visible tests (a self-test; they are not scored and never gate), then `--quick`; a failed self-test is an advisory |
| `/job/evaluate --quick [--shape ID ...] [--repeat N]` | every shape (or the named ones) on the tree, checked against the reference |
| `/job/evaluate --profile --shape ID` | a rocprofv3 kernel trace: per-kernel times and the call's span beside them (kernel time only, not a speed measurement), registers, LDS, scratch, occupancy, ISA |
| `/job/evaluate --time [--shape ID ...] [--pairs N]` | the evaluator's own timing of the diff against the bar (a diagnostic, not a score); a bar that cannot run here is named and the candidate's per-shape time is still printed, with the run unscorable |
| `/job/evaluate --wait` | attach to the last `--time` run |
| `/job/evaluate --history` | the `--time` runs so far |
| `/job/evaluate --diff` | the submission (only the entries that can apply; binary and out-of-subtree changes are dropped and named on stderr) |

`--quick`, `--diff` and `--history` print a warning when the current tree differs from the patch the last completed
`--time` run measured: `last --time measured patch <sha8> (geomean <x>); current tree <sha8> is not timed`. The
warning is a diagnostic, not a gate. It says the timing belongs to an earlier tree, so re-run `--time` on the final
tree before quoting a number.

There is no separate `--correctness` mode: `--quick` is the correctness pass (every timed shape on the tree, checked
against the reference), and the scoring run checks every warm-up and timed call again.

One GPU command runs at a time. The lock is an advisory `flock` that the kernel releases when its process exits; a
pid left in `/job/.flybench/gpu.lock` by a killed command is diagnostic text, not a lock, and must not be removed by
hand (deleting the file lets a second command in). `/job/evaluate --wait` says when the last `--time` run's process
exited without a summary; start a new run instead of waiting on it. A worker and the oracle exit when the client that
started them exits (Linux `PR_SET_PDEATHSIG`), so killing a `/job/evaluate` command does not leave a worker holding
the GPU for the next run.

## Scoring

The submission is `git diff` of `/job/repo` against its first commit when the harness ends the run. The harness scores
it with `flybench evaluate TASK --patch FILE --out DIR` in a fresh container. Per shape the speedup is the bar's time
over the candidate's (each call runs right behind a cache flush, and its time is its span on the GPU, so the host time
between an eager call's kernels counts; see RULES, Timing). The task score is the geometric mean over every shape, or
1.0 when any check fails. The brief states the task's noise (the worst per-shape distance between the bar and its
fresh-process replica); a result within it is no win or regression.
`DIR/result.json` holds the verdict, the score, the per-shape table and the advisories (`compile_s`, the visible
self-test's counts and any patch entries the evaluator dropped among them; neither the self-test nor a dropped
entry changes the verdict). A worker that stops answering within its
call timeout makes the run `unscorable` (out of N, not `incorrect`): `result.json` names the call in
`failed_checks` and keeps the child's log tail, so a hang is neither silent nor a wrong-output failure.
A bar side that stops answering or dies while preparing is retried once on a fresh worker; if that fails too, the run
is `unscorable` with reason `bar_unavailable` (never the candidate's build failure) and `result.json` keeps both
attempts' prepare command and the child's log tail. A launch bar whose trace fails attribution is `bar_unavailable`
too (with the side, shapes and offending call): it is a bar failure, not the candidate's result. An evaluator failure
that escapes the per-call handling is `unscorable` and `result.json` names it under `evaluator_failure` (side,
command, child exit and log tail). `DIR/logs.tar.gz` holds the evaluator's child logs (every worker's and the
oracle's stderr, with the stacks a no-reply deadline asks them to dump, and the visible self-test's pytest log), kept
beside the result because the scratch tree they live in is removed when the evaluation ends.
