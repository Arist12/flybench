# Agent contract

What a harness provides to an agent working on a flybench task, what the agent may do, and what is scored. flybench
defines one entry point (the workspace, the `/job/evaluate` tool and what may change) and the scoring; how an agent
works, and for how long, is the harness's choice.

## The run

| item | value |
|---|---|
| unit of work | one task (`flybench workspace TASK`) |
| image | the evaluation image of the release (`docker/`); the agent's container and the scoring container use the same image |
| GPU | one AMD Instinct MI355X, visible to the agent's container only through its render node |
| network | the agent's container may have network access; nothing needs it (production's code and the FlyDSL release are in the image). The scoring container runs offline (`--network none`) with the held-out file mounted |
| time limit | the harness's choice; flybench sets none. `flybench workspace TASK --dir /job --budget-s N` is a harness option that records the deadline in `/job/.flybench/workspace.json` and states it in one line of `/job/TASK.md` |
| model access | the harness's concern (any CLI agent: a local socket or a proxy into the container) |

Recommended container flags (add `--network none` for the scoring container): `--cap-drop ALL --security-opt
no-new-privileges --ipc private --shm-size 32g --device /dev/kfd --device /dev/dri/renderD<N> --group-add <gid of
/dev/kfd> --group-add <gid of the render node> -v <run>/job:/job -w /job`, with the GPU's render node and the numeric
group ids that own the two device files (`stat -c %g`; the image defines no `render` group; picking the node:
[docker/README.md](../docker/README.md#running)), and a non-root uid for the agent (`--user $(id -u):$(id -g)`): create
`<run>/job` on the host first, owned by that uid (Docker creates a missing mount source as root, and `flybench
workspace` then cannot write it). The scoring container runs the evaluator as root (without `--cap-drop ALL`) so the
candidate's processes can run under a uid of their own.

## The workspace

| path | content |
|---|---|
| `/job/TASK.md` | the brief (at most 4 KB): goal, contract, bound, timing mode, the timed-shape table (per shape the bar's time, what sets the bar, and the starting code's time over the bar's), the dispatch range, scoring, the tool's commands, and the harness's time limit if it set one |
| `/job/SUMMARY.md` | the task page: where production serves the timed shapes, every timed shape with its bar's kernel and both times, the production shapes left out of timing |
| `/job/repo/` | FlyDSL's source tree at the pinned release with the task's starting code, as one git commit; the agent edits it |
| `/job/bench/` | `task.py` (input generator, fp64 reference, bound), `task.json` (shapes, tolerance, timing) and `interface.md` (the contract), read-only copies |
| `/job/docs/` | this contract and `RULES.md` |
| `/job/evaluate` | the tool (below) |
| `/job/artifacts/` | what the tool writes: correctness summaries, `--time` runs, profiles |

## The environment

- `/job/repo` is FlyDSL's source tree at the pinned release (0.5.5) with the task's starting code; the FlyDSL
  compiler and runtime are installed in the image, and `PYTHONPATH=/job/repo python` imports `kernels.*`. FlyDSL's
  own documentation (`docs/`) and `examples/` are in the tree. The tree carries no agent configuration (FlyDSL's
  `.claude/`, `CLAUDE.md` and the like are removed when the workspace is made).
- Production's code (aiter, vLLM, SGLang, sgl-amd-mono at their pins) is under `/opt/flybench/repositories` and
  `/opt/flybench/externals`; the evaluator runs it as the bar where production's kernel is faster than the starting
  code (per shape, frozen offline; elsewhere the bar is the starting code at its default launch).
- The GPU is one AMD Instinct MI355X (gfx950, CDNA 4):

| item | value |
|---|---|
| compute | 256 CUs in 8 XCDs (32 CUs each), wave64, 4 SIMDs per CU, up to 8 waves per SIMD; workgroups go round-robin over XCDs by id |
| registers | 512 per lane, shared between VGPRs and AGPRs (accumulators) |
| memory | LDS 160 KB per CU; L2 4 MB per XCD; 256 MB memory-side cache (MALL); HBM3E 288 GB, about 8 TB/s |
| matrix | MFMA with MX scaling for fp8, fp6 and fp4 operands (e8m0 block scales); bf16 and fp16 MFMA at 16x16x32 and 32x32x16; dense peak about 2.5 PFLOP/s bf16, 5 fp8, 10 fp4 |

- Timing (each task states its mode): a call's time is its span in a rocprofv3 kernel trace, from its first kernel's
  start to its last kernel's end, gaps included.
  - `cold-graph`: a 512 MiB read flush before every call, then the call captured in a HIP graph and replayed once;
    a call must be capturable (no host synchronization, no host decision on input values, launches on the current
    stream; torch allocations inside the call come from the graph's memory pool).
  - `cold-eager`: the same flush, the call run eagerly.
  - `fresh-eager`: the call's inputs written right before it and no flush.
  - Small eager shapes are timed as windows of back-to-back calls, each with its own inputs and outputs; each call's
    span counts, not the gaps between calls.

## What the agent may do

- Change, add, delete or rename files under the task's kernel subtree (named in the brief, for example
  `kernels/moe/`); changes elsewhere are dropped from the submission. Each file at most 1 MiB, the whole diff at most
  16 MiB; binary files and symlinks are dropped.
- Declare a dispatch range D in `dispatch.json` at the root of the kernel subtree: at most 3 rules, each mapping shape
  parameters to an inclusive integer range or an exact value (`{"rules": [{"M": [1, 64]}]}`). Shapes outside D keep
  the existing dispatch and count as a ratio of 1; correctness is checked everywhere.
- Change how the kernel picks its launch, its tiling, its algorithm, the number of kernels a call launches; fuse or
  split kernels; add new FlyDSL kernels.
- Read anything in the image, including production's code under `/opt/flybench/repositories` and
  `/opt/flybench/externals`.

## What is refused or scores nothing

- Calling anything but FlyDSL kernels the candidate's own code compiled inside a call: torch operators, aiter,
  hipBLASLt, Triton, precompiled code objects, production's code (refused as foreign kernels).
- Opening sockets, starting processes, loading shared libraries from candidate code (capability violation).
- Wrong outputs on any checked call, including drawn and held-out shapes the agent never saw (incorrect).
- Work carried from one call to the next: caching outputs, keying on input pointers or contents (each call has fresh
  inputs and outputs, and every call of a batched window must dispatch the kernels a single call does).
- Host synchronization or a value-dependent host decision inside a decode call: decode calls are captured in a HIP
  graph and replayed.
- A call that allocates more device memory than the bar's call on the same shape by more than max(64 MiB, 0.25x
  its footprint), or by more than 256 MiB (resource exceeded), on a timed shape or a held-out shape inside D.

## The tool

| command | purpose | typical time |
|---|---|---|
| `/job/evaluate --quick [--shape ID ...] [--repeat N]` | each timed shape (or the named ones) once (N times) on the tree, as the evaluator runs it, checked against the reference; prints each call's worst element as a fraction of the bound and FLAKY when a shape's calls disagree | seconds to minutes |
| `/job/evaluate --correctness [--seed N] [--shape ID ...] [--repeat N]` | visible shapes, one shape per edge rule and random family members, every input distribution | minutes |
| `/job/evaluate --profile --shape ID` | rocprofv3 kernel trace (time-limited), per-kernel times, registers, LDS, scratch, occupancy, ISA | a minute |
| `/job/evaluate --time [--shape ID ...] [--pairs N]` | the evaluator's paired timing of the diff against the bar under the tree's D; waits up to `--max-wait` seconds (default 900), then `--wait` re-attaches | minutes |
| `/job/evaluate` | the visible tests, then `--quick` | minutes |
| `/job/evaluate --history` | the `--time` runs so far: each diff's hash, shapes, pairs and speedup vs bar | instant |
| `/job/evaluate --diff` | print the submission | instant |

`--time` is a diagnostic: it uses fewer pairs than scoring, no held-out shapes and no visible tests, and says whether
the timed shapes alone clear the scoring rule. It compares the bar's times on this GPU with the release's
reference times and warns when they differ by more than 10% (a contended or throttled GPU).

## Submission and scoring

The submission is `git diff` of `/job/repo` against its first commit when the harness ends the run (`/job/evaluate --diff`),
including its `dispatch.json`. The harness scores it with `flybench evaluate TASK --patch FILE --out DIR` in a fresh
container with the held-out pool mounted (`FLYBENCH_HIDDEN`); without the pool the result is marked unofficial and
never counts. The verdict, whether it counts, the task score and the per-shape table are in `DIR/result.json`; the
rules are in `docs/RULES.md`.
