# FlyDSL live-kernel CI

Run FlyDSL's **own kernel sources** at the **ref under test** (a release tag or main), and aiter main's FlyDSL
kernels, at **flybench production shapes**, with flybench's checks. The design, results and the proposed use are in
[`docs/flydsl-ci/README.md`](../../docs/flydsl-ci/README.md).

No agents run. One container per (ref, kernel, shape) on one MI355X card; no network.

## What it runs

`versions.json` lists the refs (tag, commit, wheel); `kernels.json` lists the jobs (50): each names an adapter
under `live/`, the FlyDSL source file it calls, a production shape from flybench's task inventory, the number of
calls and the contention mode. Every job takes the FlyDSL source tree at the ref (baked into a derived image by
`build_images.sh`), the FlyDSL wheel of that ref, and for `aiter_main_*` jobs aiter main's `aiter/ops/flydsl`
kernels at the commit pinned in `build_images.sh`. Adapters and their jobs:

- `aiter_gemm_a16w16`: `aiter_main_gemm_a16w16`
- `aiter_gemm_a8w8_blockscale`: `aiter_main_gemm_a8w8_blockscale`, `aiter_main_gemm_a8w8_blockscale_smallm`
- `aiter_main_gemm_bpreshuffle8w`: `aiter_main_gemm_bpreshuffle8w`
- `aiter_main_mqa_logits`: `aiter_main_mqa_logits_kimi`
- `aiter_main_qsa`: `aiter_main_qsa_s1`, `aiter_main_qsa_s4`
- `aiter_main_topk_radix`: `aiter_main_topk_prefill`, `aiter_main_topk_decode`
- `attn_rope_cache`: `attn_rope_kimi`, `attn_rope_d128`
- `attn_swa`: `attn_swa_dsv41_w128`
- `compiler_ag_gemm_mlir`: `compiler_ag_gemm_mlir`
- `flash_attn_fp8`: `attn_muse_pf0`, `attn_gqa16_d128`, `attn_qwen38_prefill`, `attn_repro_1503`
- `gemm_a16w16_hti`: `bf16_hti64_hy4m8192`, `bf16_default_c1m1536`, `bf16_splitk5_dsv41`, `bf16_edge_m1`
- `gemm_fp4_4w`: `fp4_4w_2048`
- `gemm_fp8_4w`: `fp8_4w_512x2112x7168`
- `gemm_fp8_8w`: `fp8_8w_c1m16384`, `fp8_8w_k7168`, `fp8_8w_edge_m1`
- `gemm_mxfp8_8w`: `mxfp8_c1m1536`, `mxfp8_c3m1536`, `mxfp8_edge_m1`
- `moe_gemm2_e2e`: `moe_gemm2_e2e_muse`, `moe_gemm2_e2e_minimax`, `moe_gemm2_e2e_muse_a8w4`, `moe_gemm2_e2e_muse_bm32`
- `moe_mxfp_moe_gemm1`: `moe_s1_muse_c1m16384`, `moe_s1_glm_c1m120`, `moe_s1_qwen38_c1m16384`
- `moe_reduce`: `moe_reduce_dsv41`
- `moe_sorting`: `moe_sorting_kimi`, `moe_sorting_qwen38`, `moe_sorting_kimi_fix1466`, `moe_sorting_qwen_fix1466`
- `moe_topk_gating`: `topk_gating_e1024`, `topk_gating_e513_unsupported`
- `norm_layernorm`: `layernorm_bf16`
- `norm_rmsnorm`: `rmsnorm_kimi`, `rmsnorm_dsv41`, `add_rmsnorm_kimi`, `rmsnorm_dynquant_mimo`, `rmsnorm_smoothquant_mimo`
- `norm_softmax`: `softmax_prefill`

## Checks (per job)

| check | source in `result.json` | gate |
|---|---|---|
| strict whole-output correctness | `calls_checked`, `calls_failed`, `worst` (max err/bound), `first_failure` | `calls_failed == 0`; every element of every call checked on fresh inputs (one input set per `reps` calls, deterministic seeds) |
| ISA statistics | `isa[]`: `.vgpr_count`, `.agpr_count`, `.vgpr_spill_count`, `.sgpr_spill_count`, `.private_segment_fixed_size`, `.group_segment_fixed_size`, instruction count, `v_mfma`, `ds_read_b128`, `s_waitcnt` | `vgpr_spill > 0`, `|dVPR| >= 8`, `|dinstr| >= 5%`, LDS/private change |
| compiler warnings | `warnings[]` (process log) | any `Unknown LLVM option` (#1431/#1579) |
| compile time | `compile_s` | `> 1.5x` previous release |
| host time | `host_us.median` (launch wall time, no sync) | `> max(2x previous release, 1 ms)` (#1338) |
| GPU time with A/A | `kernel_us` (profiler kernel duration per round + A/A delta), `gpu_us` (event span) | `|ratio-1| > max(5%, 3x A/A delta)` |
| dispatch symbols | `dispatch_symbols` (ISA `.amdhsa_kernel` names) + `dispatch_symbols_profiler` (torch profiler) | any change |

Correctness bounds are flybench's task-layer bounds: `rtol*|ref| + atol*S` with the task's
`tolerance.values` for the gemm/mxfp8/bf16 tasks, `atol + rtol*|ref|` (0.1) for attention, and the
exact fp4-code/e8m0-scale comparison of FlyDSL#1513's reproducer for `mxfp_moe`. There is no
tolerance relaxation for the races: a stale LDS tile is a large error, not rounding.

Contention is disabled by default and enabled where the upstream reproducers need it to make a race
likely: an LDS-bound Triton kernel on a side stream for the HTI/mxfp_moe jobs, HBM copy loops for the
attention jobs, and a 768 MiB cache-read flush before every call where `flush_mb > 0`. The
correctness loop reports how many calls were checked and how many failed.

## Layout

```
versions.json        FlyDSL refs under test (tag, commit, wheel, date, what)
kernels.json         the live kernel matrix (job key -> adapter, source file, shape/task, calls, reps)
build_images.sh      node-side: flybench release image + pip flydsl==<wheel> + the ref's source tree + aiter main -> flydsl-ci:<ref>
setup_tree.py        container-side: stage the ref's FlyDSL tree (+ aiter main's kernels for aiter_main_* jobs, + --fix patches)
run_job.sh           node-side: one detached container on one card for one (ref, job)
run_live.py          container-side runner (compile, correctness loop, host/GPU timing, ISA, warnings, dispatch)
live/                per-kernel adapters (FlyDSL entries, inputs, references, checks, contention)
probes/              FlyDSL#1617 MLIR reproducer (compile-only probe)
fixes/               candidate fixes applied with --fix (1466.patch = FlyDSL#1478, 1430.patch = FlyDSL#1430)
vendor_aiter_main.py copies aiter main's aiter/ops/flydsl kernels into the tree as kernels/aiter_main
orchestrate.py       host-side scheduler: pushes the harness, builds images, runs the matrix, fetches results
analyze.py           aggregates out/<version>/<key>/result.json into tables + regression flags
targets.example.json example transport/card map (real targets are a local, unpublished file)
```

## Running

Requirements: MI355X (gfx950) cards, Docker on the GPU host(s), the flybench 0.1.0 release image
(`ghcr.io/arist12/flybench-release@sha256:1176d17c…`), network on the build step (pip + git clone) and
no network inside the evaluation containers.

```bash
# 1. targets: one entry per held card (node, renderD device, transport command, optional env)
cp targets.example.json ../local/targets.json    # fill in nodes/cards

# 2. run the matrix (every job x every ref in versions.json, or --versions/--keys); results in out/<ref>/<key>/
python3 orchestrate.py --targets ../local/targets.json --out ../out

# 3. tables + flags
python3 analyze.py --out ../out
```

Single job by hand:

```bash
# node-side (the harness is under /var/tmp/fbci/harness, images built by build_images.sh)
bash /var/tmp/fbci/harness/run_job.sh v0.5.5 v0.5.5 <commit> gemm_fp8_8w /var/tmp/fbci/specs/job.json 0 \
     /dev/dri/renderD160 /var/tmp/fbci/out/v0.5.5/job /var/tmp/fbci
```

The transport command (`nx` in the targets file) is any executable invoked as `<nx> <node> <command>`;
nothing in this directory names an internal host, path or credential.

## Notes / limitations

- Event-timed `gpu_us` includes host-side launch time when the call re-traces a JIT function (FlyDSL#1338);
  `kernel_us` (torch-profiler kernel duration per round) is the clean GPU-time signal.
- The attention jobs run the dense entry at production geometries; the paged and sliding-window (W=2047)
  variants of the production tasks are not exercised.
- `fp8_gemm_8wave.py` has a pre-existing intermittent K-loop tail race (open FlyDSL#1430, not in any
  tested release): the live jobs for that kernel fail a few calls at every release. That is a finding,
  not a version regression.
- FlyDSL's own `kernels/gemm/fp8_gemm_8wave.py` at K=7168 compiles with 0 VGPR spills at v0.5.5/v0.6.0;
  FlyDSL#1617's +11 VGPR spills are in mori's `ag_gemm` kernel, reproduced by the compile-only
  `compiler_ag_gemm_mlir` probe (the issue's own MLIR reproducer), not by FlyDSL's source file.
