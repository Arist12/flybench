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
| `/job/repo/` | FlyDSL's source tree at the pinned release with the starting code, one git commit; the agent edits it |
| `/job/bench/` | read-only copies of `task.py` (input generator, PyTorch reference, bound), `task.json` (shapes, tolerance) and `interface.md` |
| `/job/docs/` | this contract and the rules |
| `/job/evaluate` | the tool |
| `/job/artifacts/` | what the tool writes |

FlyDSL 0.5.5 is installed (`PYTHONPATH=/job/repo python` imports `kernels.*`). Production's code (aiter, vLLM, SGLang,
sgl-amd-mono at their pins) is under `/opt/flybench/repositories` and `/opt/flybench/externals`, read-only: the
evaluator runs it as the bar.

## What the agent may do

- Change, add, delete or rename files under the task's kernel subtree (named in the brief); changes elsewhere are
  dropped, as are binary files, symlinks and any file whose diff is over 1 MiB.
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
- Work carried from one call to the next (each call has fresh inputs and outputs), and a host sync or value-dependent
  host decision inside a decode call (decode calls are replayed from a HIP graph).
- Work of a call that runs before its timed window opens, for example on a second stream that waits for nothing while
  the flush runs (`foreign_kernels`).
- A patch that is refused (over 16 MiB, or not a diff git applies) or does not build (`refused_patch`,
  `compile_failed`, `compile_timeout`).

## The tool

| command | what it does |
|---|---|
| `/job/evaluate` | the visible tests (a self-test; they are not scored), then `--quick` |
| `/job/evaluate --quick [--shape ID ...] [--repeat N]` | every shape (or the named ones) on the tree, checked against the reference |
| `/job/evaluate --profile --shape ID` | a rocprofv3 kernel trace: per-kernel times, registers, LDS, scratch, occupancy, ISA |
| `/job/evaluate --time [--shape ID ...] [--pairs N]` | the evaluator's own timing of the diff against the bar (a diagnostic, not a score) |
| `/job/evaluate --wait` | attach to the last `--time` run |
| `/job/evaluate --history` | the `--time` runs so far |
| `/job/evaluate --diff` | the submission |

One GPU command runs at a time.

## Scoring

The submission is `git diff` of `/job/repo` against its first commit when the harness ends the run. The harness scores
it with `flybench evaluate TASK --patch FILE --out DIR` in a fresh container. Per shape the speedup is the bar's time
over the candidate's (each call runs right behind a cache flush, and its time is its span on the GPU, so the host time
between an eager call's kernels counts; see RULES, Timing). The task score is the geometric mean over every shape, or
1.0 when any check fails. The brief states the task's noise (the bar against itself); a score within it is no gain.
`DIR/result.json` holds the verdict, the score and the per-shape table.
