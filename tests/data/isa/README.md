# Real gfx950 / gfx942 code objects and their `llvm-objdump -d` listings

Fixtures for the concurrency gate's ISA scan (`flybench/concurrency.py::scan_asm`, `scan_code_dir`).

Compiled on 2026-12-17 on an MI355X (gfx950, 256 CUs) in the release image
`ghcr.io/arist12/flybench-release@sha256:1176d17c3583c850e2fc4269fa80be1630b5c4b065bcadbedce2796e6d96db90`
(ROCm 7.2.4, LLVM `llvm-objdump` at `/opt/rocm/llvm/bin/llvm-objdump`, PyTorch 2.10.0+rocm7.2.4, FlyDSL 0.5.5)
with `flyc.compile(..., compile_only=True)` and `compiled.binaries()`, the same call the worker's compile hook
records (`flybench/worker.py::_record_flydsl_code_objects`):

- `probe-gfx950.o` / `probe-gfx942.o`: `probe.py` — a 256-thread kernel whose back-edge holds
  `fx.generic_load(..., volatile=True, memory_order=Acquire)` and `fx.rocdl.s_sleep(1)` (the cross-CTA spin wait).
  Compiled once with no arch override (gfx950) and once with `FLYDSL_GPU_ARCH=gfx942`.
- `at-gfx950.o` / `at-gfx942.o`: `at.py` — `fx.atomic_add(..., syncscope=Agent)` in a back-edge and a volatile
  `generic_load` in a back-edge.
- `plain-gfx950.o` / `plain-gfx942.o`: `plain.py` — a plain copy kernel (global loads and stores, no atomics, no
  `s_sleep`, no coherent modifiers): the scan must return no findings.
- `*.txt`: the objects' `llvm-objdump -d --no-show-raw-insn` output, verbatim (the AMDGPU layout: tab-indented
  instructions with the address, raw encoding and resolved branch target in a trailing `// 000000001644: BF87000E
  <spin_kernel_0+0x80>` comment; relative dword branch immediates printed as 16-bit two's-complement decimals;
  `sc0 sc1` on a volatile/coherent load and `sc0` on a global atomic).

The probe sources are below (they need no task layer; run them inside the release image with the card's
`/dev/kfd` and render node).

```python
# probe.py
@flyc.kernel(known_block_size=[256, 1, 1])
def spin_kernel(Out, Flag, cycles, block_dim):
    idx = fx.block_idx.x * block_dim + fx.thread_idx.x
    i = fx.Int32(0)
    flag = fx.generic_load(Flag, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire)
    while (flag == 0) & (i < cycles):
        fx.rocdl.s_sleep(1)
        i = i + fx.Int32(1)
        flag = fx.generic_load(Flag, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire)
    (Out + idx).store(i.to(fx.Float32))

# at.py
@flyc.kernel(known_block_size=[256, 1, 1])
def at_kernel(A, C, n, block_dim):
    idx = fx.block_idx.x * block_dim + fx.thread_idx.x
    cur = fx.atomic_add(A, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
    while cur < n:
        cur = fx.atomic_add(A, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent)
    v = fx.generic_load(A, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire)
    while v < n:
        v = fx.generic_load(A, dtype=fx.Int32, volatile=True, memory_order=fx.AtomicOrdering.Acquire)
    if idx < n:
        (C + idx).store(v.to(fx.Float32))

# plain.py
@flyc.kernel(known_block_size=[256, 1, 1])
def copy_kernel(A, C, n, block_dim):
    idx = fx.block_idx.x * block_dim + fx.thread_idx.x
    acc = fx.Float32(0.0)
    for i in range(4):
        if idx < n:
            acc = acc + (A + idx + i).load()
    if idx < n:
        (C + idx).store(acc)
```
