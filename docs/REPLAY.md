# Local GEMM replay

Compare an editable FlyDSL kernel with the pinned image's AITER implementation on one
MI355X. All operands are generated. The task describes the interface, shapes, scale
layout, kernel choice and software versions. A run measures those calls in isolation.
The package includes no production request data, traffic weights or precomputed replay scores.

| Task | Interface | M × N × K |
|---|---|---|
| deepseek | FP8, E8M0 scales on 1×32 and 32×32 blocks | 8192 × 5120 × 1152 and 2420 × 16384 × 1280 |
| qwen | FP8, FP32 per-token and per-channel scales | 16384 × 640 × 2560 and 14912 × 640 × 2560 |
| kimi | BF16, row-major weights | 8 × 6288 × 7168 and 1 × 6288 × 7168 |
| minimax | FP8, E8M0 scales on 1×32 blocks | 8 × 2560 × 6144 |

## First use

With Python 3.10 or later, run the following from the source root. An installed wheel also
includes these four tasks. The frozen suite still needs its source tree. Leave
`FLYBENCH_ROOT` unset for replay.

```sh
python3 -m flybench replay list
python3 -m flybench replay check --json
python3 -m flybench replay show deepseek
python3 -m flybench replay export deepseek --out ../deepseek
cd ../deepseek
python3 -I -S replay.py check --json
python3 -I -S replay.py start --out ../candidate
```

The commands use only the standard library. The package check covers the inventory,
adapter hashes and task contracts. A successful check reports `scope=package`,
`gpu_runs_verified=0` and an empty set of results. A destination ending in `.tar.gz`
produces a standalone archive. Extract it into a clean directory before use.
Keep output and edits outside an export.

For optional CPU diagnostics install PyTorch with FP8 support and NumPy, then run
`python3 -I replay.py cpu` in an export. This exercises generators, sparse probes, operand
layouts, the flush and the verifier with artificial examples. The CPU checks require
several GiB of memory.

## What passes

From the standalone export, inspect the starter and the image in
`python3 -I replay.py show`. Use Docker on Linux with that image and an allocated
MI355X. Replace renderD128 with the leased render node. Only run trusted code.

```sh
python3 -I replay.py run --render renderD128 --candidate ../candidate --out ../run
python3 -I -S replay.py verify --out ../run --json
```

The launcher runs six steps in separate containers with networking disabled. A CPU check
precedes the first bar. The candidate is timed on a fixed generated input. A separate process
checks the numerical result against a PyTorch reference. An independent trace checks
20 calls per point against the kernels compiled from the candidate. A second bar must
agree with the first within 3% at each point.

The device event timer covers just the kernel entry. Each loop makes 3 to 1,000 calls
and aims for a relative standard error below 0.1%, subject to limits on kernel and
wall time. The point ratio is the average of the two bar times divided by the candidate
time. Their geometric mean is a local kernel score, separate from the frozen suite.
No end-to-end model performance follows from it.

## Reading a verified point

In `verify --json`, identify a point by the task and point `id`. Its `shape`
comes from the task contract. `deployment_kernel` is the configured selection
label, also available as `kernel` for compatibility.

`candidate_trace.symbols` lists the raw GPU symbols for one call, in order,
including repeated dispatches and numeric suffixes. The trace report records
this sequence across `calls` in the point's named `window`. The verifier matches
each symbol against the candidate compilation records from both tracing and
timing (`matched_against=trace_and_timing_compiles`), ignoring a trailing
`_<number>` for that comparison. The trace runs separately from timing.
Two shapes can share the same symbol. The window links the trace to the generated
input for that point. This check cannot infer shapes from a serving graph.

`verify` requires a complete supplied run. It checks the request, recomputes a digest over
the nine evidence files, checks the numerical, trace and timing records and reproduces
the summary. Treat file hashes as local consistency checks. They cannot authenticate
a host or defend against someone controlling the verifier.
