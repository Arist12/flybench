---
name: flydsl-055-idioms
description: >
  FlyDSL 0.5.5 idioms and the runtime/AST traps that cost compile-debug cycles on gfx950: kernel and launch
  structure, native fx types, buffer tensors and tiled copies, register and LDS allocation, control flow under the
  AST rewriter, waits and barriers, and a legacy-to-0.5.5 API table. Use when writing or editing FlyDSL kernels.
---

# FlyDSL 0.5.5 idioms

## 1. Kernel and launch
- One entry point: a `@flyc.kernel` function launched from a `@flyc.jit` host function with
  `kernel(...).launch(grid=..., block=..., stream=stream)`. Runtime `fx.Int32` / `fx.Stream` arguments do not
  re-specialize; `fx.Constexpr[int]` does.
- More than 256 threads per block needs `@flyc.kernel(known_block_size=[512, 1, 1])` (or the actual size); without
  it the backend assumes 256 and the launch aborts.
- Per-kernel attributes go in `value_attrs={"rocdl.waves_per_eu": 2, ...}` on the kernel call.
- Do not call `flyc.compile(...)` per call (it recompiles and re-marshals); cache the compiled handle.
- Under HIP-graph capture: allocate scratch outside the launch path, no host syncs, no value-dependent host branches.

## 2. Types
- Use native `fx.Int32` / `fx.Int64` / `fx.Float32` / `fx.BFloat16` / `fx.Vector`; they overload operators and keep
  signedness (MLIR integers are signless). `fx.thread_idx.x` is already `fx.Int32`; do not re-wrap it.
- Widen before multiplying index by stride: `fx.Int64(row) * fx.Int64(stride)`; 32-bit products overflow silently.
- Use `fx.max` / `fx.min` / `fx.maxnumf` / `fx.minnumf` / `fx.ceildiv`, and method-style select `(c).select(a, b)`.
- `fx.Vector(v)[i]`, `.bitcast(...)`, `.to(dtype)`, `.filled(...)`, `fx.Vector.from_elements([...], dtype)` replace
  raw `vector.*` ops. Call `.ir_value()` only at a raw-MLIR boundary.

## 3. Buffers and tiled copies
- `fx.rocdl.make_buffer_tensor(t, max_size=False, num_records_bytes=fx.Int64(m) * fx.Int64(K) * elem_bytes)` for
  tensors with a runtime-ragged extent (tokens, M): the default `max_size=True` sets 0xFFFFFFFF records and disables
  the hardware's out-of-bounds suppression.
- Tile with layout algebra (`fx.zipped_divide`, `fx.slice`), copy with `fx.make_copy_atom(fx.rocdl.BufferCopy(bits),
  dtype)` + `fx.make_tiled_copy_tv(...)` (or `make_tiled_copy_{A,B,C}(atom, tiled_mma)`), then
  `thr = tiled_copy.get_slice(tid)`, `thr.partition_S(src)`, `thr.partition_D(dst)`, `fx.make_fragment_like(...)`,
  `fx.copy(atom, src, dst)`. Prefer `fx.copy` / `fx.gemm` even for a single atom.
- `BufferCopy(bits)` must equal the fragment's element count x element width, or LLVM aborts on an invalid cast.
- Raw `buffer_ops` (now `kernels/common/buffer_ops.py`) take offsets in elements, not bytes; keep them for truly
  scattered addresses only.

## 4. Registers and LDS
- Registers: `fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)` (not `memref_alloca` with address space 3).
- LDS: declare an `@fx.struct` of `fx.Array[dtype, count, align]` fields, then at the top of the kernel
  `lds = fx.SharedAllocator().allocate(Storage).peek()` and build every `fx.make_view(lds.x.ptr, layout)` there, so
  the views dominate all loops and the epilogue. Leave `launch(smem=...)` unset; there is no `finalize()`.
- gfx950 has 160 KB LDS per CU (64 KB on gfx942); `flydsl.runtime.device.check_smem_capacity(nbytes, arch)` checks.
- `SmemAllocator` / `SmemPtr` are deprecated, `BufferCopyLDS64b()` raises, `fx.tdm_ops` moved to `fx.rocdl.tdm_ops`.

## 5. Control flow under the AST rewriter
- `if const_expr(cond):` only for Python / `Constexpr` values; a plain `if` on a runtime value becomes `scf.if`.
- `for i in range_constexpr(n):` unrolls at compile time; `for iv, state in range(lo, hi, 1, init=[...]):` with
  `results = yield [...]` is a runtime loop with carried state.
- Bind every variable assigned inside a runtime `if` to a typed value before it (`x = fx.Int32(0)`), never `None`.
- One exit path: no `return` under a runtime condition; pass and return state instead of mutating closure variables.
- A runtime `if` in a helper outside the rewriter needs a local `@flyc.jit` wrapper. `_if_then` is gone in 0.5.5.

## 6. Waits, barriers, scheduling
- `rocdl.s_waitcnt(vmcnt=n)` / `rocdl.s_waitcnt(lgkmcnt=0)` by keyword: it packs the arch-correct bitfield and leaves
  unnamed counters unwaited. A positional or magic bitfield (`s_waitcnt(0xC07F)`, `s_waitcnt(n)`) also zeroes the
  other counters or breaks across architectures.
- `rocdl.s_barrier()` or `fx.gpu.barrier()`; `rocdl.sched_barrier(0)` fences reordering, paired with
  `rocdl.sched_{mfma,dsrd,dswr,vmem}(n)` groups.
- Never `inline_asm("s_waitcnt ...; s_barrier", has_side_effects=True)`: it hides dependencies from LLVM.
- Check producer-to-consumer `vmcnt` / `lgkmcnt` ordering across staggered wave groups and persistent row loops.

## Legacy to 0.5.5

| legacy | 0.5.5 |
|---|---|
| `ArithValue`, `arith.unwrap`, `arith.index_cast` | `fx.Int32` / `fx.Int64` / `fx.Float32`, `.ir_value()` at raw boundaries |
| `arith.{maximumf,minimumf,maxsi,ceildivsi}`, `.maximumf()` | `fx.max`, `fx.min`, `fx.maxnumf`, `fx.minnumf`, `fx.ceildiv` |
| `vector.{extract,bitcast,splat,from_elements}` | `fx.Vector(v)[i]`, `.bitcast`, `.filled`, `.from_elements` |
| `buffer_ops.create_buffer_resource` + manual offsets | `fx.rocdl.make_buffer_tensor(..., max_size=False, num_records_bytes=...)` + `fx.copy` |
| `copy_atom_call` / `mma_atom_call` / `BufferCopyLDS64b` | `fx.copy` / `fx.gemm` + `partition_S` / `partition_D`; `BufferCopyLDS{32,128}b` |
| `memref_alloca(..., 3)`; `SmemAllocator` | `fx.make_rmem_tensor`; `@fx.struct` + `fx.SharedAllocator().allocate(...).peek()` |
| `_scf.IfOp`, `_if_then`, `inline_asm("s_waitcnt ...")` | `if` / `if const_expr(...)`, `rocdl.s_waitcnt(vmcnt=..., lgkmcnt=...)` |

ISA check: `FLYDSL_DEBUG_DUMP_ASM=1 FLYDSL_RUNTIME_ENABLE_CACHE=0` writes `*_final_isa.s` per kernel (VGPRs, LDS,
spills). gfx950 notes (hardware, dumps, environment variables): `references/gfx950-notes.md`.
