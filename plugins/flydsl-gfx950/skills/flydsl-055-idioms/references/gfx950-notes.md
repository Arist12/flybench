# FlyDSL on gfx950: notes

## FlyDSL's own documentation (in the source tree)

`docs/kernel_authoring_guide.md` (kernels, launches, buffers), `docs/layout_system_guide.md` and
`docs/cute_layout_algebra_guide.md` (layouts, tiled copy and MMA), `docs/kernel_tuning_guide.md`,
`docs/architecture_guide.md` (per-arch facts), `docs/ktrace_guide.md` (in-kernel wave timelines), and `examples/`
(vector add, tiled copy, tiled MMA, preshuffle GEMM, gather/scatter).

## The pieces a kernel touches

- A kernel is a Python function decorated `@flyc.kernel`; a host launcher decorated `@flyc.jit` launches it with
  `kernel(...).launch(grid=..., block=..., stream=...)`. The first call compiles (MLIR to AMDGPU ISA) and caches.
- Values are built with `flydsl.expr` (`fx`): typed scalars (`fx.Float32`, `fx.BFloat16`, `fx.Int32`, ...),
  `fx.thread_idx`, `fx.block_idx`, compile-time loops `fx.range_constexpr`, and buffer tensors
  (`fx.rocdl.make_buffer_tensor`) for bounds-checked global loads and stores.
- Layouts (`fx.make_layout`, `fx.make_tile`) and tiled copies / MMAs (`fx.make_tiled_copy`, `make_tiled_mma` helpers
  in the kernels) describe how threads map onto tiles; LDS buffers are declared as `fx.Array` fields of a
  `@fx.struct`.
- Many kernels take launch knobs (tile sizes, waves per EU, k-split, non-temporal loads, XCD swizzle) and pick them
  per shape in a small Python heuristic.

## MI355X (gfx950, CDNA 4)

- 256 CUs in 8 XCDs (32 CUs each); wave64; 4 SIMDs per CU; up to 8 waves per SIMD.
- 512 vector registers per lane split between VGPRs and AGPRs (accumulators); register use sets occupancy.
- LDS: 160 KB per CU (64 KB on gfx942). L2: 4 MB per XCD. A 256 MB memory-side cache (MALL) sits in front of
  HBM3E (288 GB, about 8 TB/s).
- MFMA with MX scaling (`v_mfma_scale_f32_*_f8f6f4`) runs fp8, fp6 and fp4 operands with e8m0 block scales; bf16 and
  fp16 MFMAs at 16x16x32 and 32x32x16. Dense peak is roughly 2.5 PFLOP/s bf16, 5 PFLOP/s fp8 and 10 PFLOP/s fp4.
- Workgroups are spread round-robin over XCDs by id; neighbouring tiles land on different XCDs unless the kernel
  swizzles its ids, which matters for L2 reuse.

## Dumps and counters

- ISA: `FLYDSL_DEBUG_DUMP_ASM=1 FLYDSL_DUMP_DIR=<dir> FLYDSL_RUNTIME_ENABLE_CACHE=0` writes `NN_final_isa.s` per
  kernel; `FLYDSL_DUMP_IR=1` also writes every MLIR stage. LLVM tools are in `/opt/rocm/llvm/bin` (`llvm-objdump`,
  `llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx950`).
- Counters: `rocprofv3 --pmc SQ_WAVES GRBM_COUNT ...` works, but it serializes dispatches and flushes L2 between
  them, so its per-dispatch times are not kernel-trace times. Use it for counters, and wrap long runs in `timeout`.

## Environment variables

| variable | effect |
|---|---|
| `FLYDSL_RUNTIME_CACHE_DIR` | where compiled kernels are cached (`~/.flydsl/cache` by default) |
| `FLYDSL_RUNTIME_ENABLE_CACHE=0` | compile every time (needed to dump ISA for a kernel already cached) |
| `FLYDSL_DEBUG_DUMP_ASM`, `FLYDSL_DUMP_IR`, `FLYDSL_DUMP_DIR` | ISA / IR dumps |

FlyDSL 0.5.5 compiles at `O = 2`, fixed in its ROCDL target; `FLYDSL_COMPILE_OPT_LEVEL` is validated and only
changes the cache key. Per-kernel LLVM options go through `compile_hints` / `llvm_options` (the `llvm` skill).
