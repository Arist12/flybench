# flybench as FlyDSL's release CI

An external suite that runs FlyDSL's kernels, and aiter's FlyDSL kernels, at production shapes on MI355X for each
FlyDSL release candidate and nightly on main. It checks the output of every call, the compiled code, compiler warnings,
host time and compile time, and reports before aiter takes the release.

<img src="img/releases.png" width="1000" alt="What each FlyDSL ref shows for eight known problems">

Each row is a problem FlyDSL fixed or reported between October and December 2026. The first five columns are a
backtest over five releases; the last two are a rerun of v0.6.0 and main with the full 50-job matrix, where the MoE
sorting job was first added. Orange: flagged. Green: clean. "–": not run. Races read as calls with wrong output out of
calls checked.

## What the runs found

**Five releases.** The three regressions in this window show up at the release that introduced them:

- #1338 (v0.5.0) made every call of a `@flyc.jit` function trace it; only a `CompiledFunction` from `flyc.compile`
  skips the trace. Code that launches through the jit function pays that on each call, as the mxfp8 GEMM row shows.
  FlyDSL's own bf16/f16 flash-attention entry launches this way and pays 37 to 121 ms per call (our open #1581).
- #1431 (v0.5.5) bumped LLVM and silently dropped compile options that FlyDSL's fp8 flash attention passes; the only
  trace is an `Unknown LLVM option` warning per option. #1579 restored them in v0.6.0.
- #1617 (v0.5.5): the issue's own MLIR reproducer, compiled by each release, spills 11 VGPRs from v0.5.5 on.

The three LDS races fixed by #1502, #1503 and #1513 fail in every release before their fix and never after it. The
same LLVM bump also changed the code of every kernel (for example 4,776 to 4,445 instructions on the fp8 8-wave GEMM);
the gate flags such changes for a look rather than failing them.

Several backtest jobs reuse the geometry or contention of the upstream reproducers (#1503, #1513, #1617), so the
backtest shows that each check sees its class of problem, not that the suite would have found these bugs first.

**FlyDSL main and v0.6.0, Dec 17.** 48 kernel jobs plus two that rerun MoE sorting with #1478's fix, on main
(6432469b) and v0.6.0, with aiter main at b21a42344. Seven jobs fail on main and six on v0.6.0:

| failing job | main | v0.6.0 | status |
|---|---|---|---|
| MoE sorting, Kimi routing (896 experts, top-16, 64 tokens) | 72/100 | 73/100 | issue #1466; 0/100 with the open fix #1478; aiter fixed its own copy on Dec 2 (aiter#7349) |
| MoE sorting, Qwen3.8 routing (513 experts, top-11, 320 tokens) | 50/100 | 44/100 | same; 0/100 with #1478 |
| fp8 8-wave GEMM, 16384×3712×4096 | 101/150 | 113/150 | open PR #1430: 0/450 with it on each ref, at the cost of one `s_waitcnt` and no measurable GPU time |
| the same kernel at M=1 | 1/100 | 0/100 | same; 0/300 with #1430 |
| MXFP4 MoE with fp8 activations (a8w4), stage 1 and 2 | 20/20 | 20/20 | FlyDSL's test skips it (`xfail(run=False)` in `tests/kernels/test_moe_gemm.py`); no issue filed |
| top-k gating at 513 and 896 experts | no compile | no compile | the kernel needs `num_experts // VPT` to be a power of two up to 64 |
| #1617 reproducer | 11 spills | 11 spills | issue #1617 |

At 16384×3712×4096 the #1430 rate depends on the card and its neighbours: 1 to 6 of 150 calls in the backtest and 88
to 113 of 150 in eight later runs on other cards, above zero in every run.

Six more jobs are flagged for host time above 1 ms per call: the mxfp8 GEMM (0.26 to 0.95 s), the fused RoPE with
KV-cache write (9 ms) and top-k gating (45 ms). They point at FlyDSL's own public entries that re-trace on every call:
`flydsl_flash_attn_func` for bf16/f16 (116 ms, our open #1581), the fused RoPE + KV-cache builder (9 ms), the top-k
gating builder (24 ms) and `moe_softmax_sort_flydsl` above 16 tokens (24 ms). aiter's copies launch cached
`CompiledFunction`s, and no engine calls these FlyDSL entries today.

**FlyDSL's kernels against aiter's copies.** Fixes land in one copy and not the other:

| fix | aiter's copy | FlyDSL main | on main |
|---|---|---|---|
| MoE sorting `p23` barrier | aiter#7349, Dec 2 | open #1478 (since Nov 22) | 72/100 calls wrong (Kimi routing) |
| HTI epilogue: each wave group stores its own C rows | aiter#9543, Dec 11 | open #1498 (since Nov 24) | 150/150 wrong at 64x256x128 2x2 (bf16) and 128x128 2x2 (fp32) |
| skip invalid expert ids in MoE sorting | aiter#5295, Sep 16 | #1627 (ours, Dec 17) | memory access fault with `-1` routes above 2048 tokens |

We measured #1478 and #1498 on main and posted the numbers on both PRs. #1498 also costs 2.5% and 5.8% kernel time on
two 2x4-wave tiles; aiter's change, ported to FlyDSL, gives the same outputs within 1%. In the other direction, aiter's copy has the races fixed by #1503 and
#1513 covered, and lacks two waits from #1502 that 900 calls did not trip.

**No wrong-output false alarms.** In the backtest and the Dec 17 rerun together, 126 runs of jobs without a known bug
checked 12,060 calls, and none failed. Race errors exceed the tolerance 20 to 600 times.

The per-job data is in [`data/live-backtest-2026-12.csv`](data/live-backtest-2026-12.csv) and
[`data/main-sweep-2026-12-17.csv`](data/main-sweep-2026-12-17.csv). In both, `worst` is the largest error over the
tolerance bound, except for MoE sorting, where it counts the mismatched entries of the worst call.

## Why FlyDSL's tests miss these: two trade-offs and two gaps

Trade-offs a PR gate has to make:

1. **One checked call per case, no contention.** FlyDSL's kernel tests compare one call per case with the reference;
   their benchmark loops run hundreds of calls without checking them. The races here fail anywhere from 1 in 150 calls
   to nearly every call, and some only with a second kernel competing for LDS: MoE sorting fails 0 of 8 calls alone and
   8 of 8 with an LDS-heavy kernel on another stream. Hundreds of checked calls under contention are too slow for every
   PR.
2. **No cross-release measurements.** Host time, dropped compiler options, spills and compile time are not wrong
   outputs; they need a number compared with the previous release on fixed hardware.

Gaps:

3. **aiter's copies are not tested or compared.** Production runs aiter's copies of FlyDSL kernels, and three fixes
   made there are still missing from FlyDSL's kernels (table above).
4. **Production shapes move.** The jobs take their shapes from the served configurations of DeepSeek-V4.1-Flash,
   Kimi-K3.1-Pro, MiniMax-M3.1-Flash, Qwen3.8-Flash-Next and Muse Spark Open, plus edge shapes the kernels admit
   (M=1, odd K, the largest split-k), and follow them as they change.

## Checks and gate

| check | how | fails | flags for a look | found so far |
|---|---|---|---|---|
| output of every call | 20 to 400 calls per job on fresh inputs; every element against an fp32 reference at the flybench task's tolerance; an LDS-heavy kernel or HBM copies on a second stream where a race needs it | any wrong call | | #1430, #1466, #1502, #1503, #1513, the a8w4 MoE |
| production shapes compile | every job compiles at its served shape | compile error | | top-k gating at 513 and 896 experts |
| compiled code | VGPRs, AGPRs, SGPRs, spills, scratch, LDS and instruction counts from the dumped ISA | any spill | VGPRs change by 8 or more, or instructions by 5% or more | #1617; the v0.5.5 codegen change |
| compiler warnings | the process log | any `Unknown LLVM option` | | #1431 |
| host time per call | median over 20 launches | | above 1 ms, or above twice the previous ref | #1338 |
| compile time | `flyc.compile` wall time | | above 1.5 times the previous ref | nothing yet |
| GPU time | profiler kernel time in two rounds of the same calls | | reported only | |

The previous ref is the last release for a release candidate and the previous night's run for a nightly. GPU time is
not gated yet: two rounds of the same calls differ by up to 9.7% on GEMMs and more on short attention calls, so a perf
gate needs more rounds first.

The jobs cover GEMM (fp8 4- and 8-wave, mxfp8, bf16 with the HTI and split-k paths, fp4), attention (fp8 prefill,
sliding window, RoPE with KV-cache write), MoE (mxfp stage 1, stage 1 and 2 end to end, reduce, sorting, top-k
gating), norms (RMSNorm with fused add and quant variants, LayerNorm, softmax) and aiter main's FlyDSL kernels (a16w16,
fp8 blockscale, bpreshuffle 8-wave, QSA sparse decode, fp8 MQA logits, radix top-k). The full list is
[`ci/flydsl-live/kernels.json`](../../ci/flydsl-live/kernels.json).

## Proposal

1. **Advisory first, in three tiers.** On our MI355X cards, without changes to FlyDSL's repo:

   | tier | when | jobs | cost |
   |---|---|---|---|
   | minimum | every PR, if the team wants it | 12: one production shape per kernel family | about 6 card-minutes |
   | full | every release candidate and nightly on main | all 48 | about 22 card-minutes |
   | deep | weekly | the race-prone jobs with 10 times the calls and every contention mode, all production shapes | 2 to 3 card-hours |

   The report goes where the FlyDSL team prefers: an issue per release, a discussion thread or a static page.
2. **We triage.** Each new failure comes with a standalone repro, the root cause where we find it, and a fix PR when
   the fix is small. A failure in one of aiter's FlyDSL kernels goes to aiter, and to FlyDSL as well when a FlyDSL
   change caused it.
3. **Known failures stay visible but separate.** Each is listed with its issue (today #1430, #1466, #1617, a8w4, top-k
   gating), so a release is judged on new failures.
4. **Tests back to FlyDSL.** Cases FlyDSL's own tests should carry, such as MoE sorting under LDS contention, go to
   FlyDSL as tests.
5. **A workflow later.** After it has caught two or three new problems, we propose a workflow on FlyDSL's MI355X
   runners, blocking only if the team wants that. The CODEOWNERS of `/.github` and `/scripts` are coderfeli and
   jhinpan.

From the FlyDSL team we need:

- where to post the report, and one contact for triage;
- where release-candidate wheels appear before a release (nightlies use the newest PyPI dev wheel and the source at
  the same commit, and skip a night with no new wheel);
- reviews of the two open fixes, #1478 and #1430;
- whether the a8w4 MoE path and top-k gating at non-power-of-two expert counts (513, 896) are meant to work; if not,
  those jobs come out of the matrix.

## How to run it

Requirements: MI355X cards with Docker, and the public flybench release image. The harness is
[`ci/flydsl-live/`](../../ci/flydsl-live/); the only local file is the list of cards.

```bash
cd ci/flydsl-live
cp targets.example.json ../local/targets.json        # one entry per card: node, renderD device, transport command
python3 orchestrate.py --targets ../local/targets.json --versions main,v0.6.0 --out ../out
python3 analyze.py --out ../out                      # tables and flags
```

- A ref is one entry in `versions.json`: the source commit and the wheel. FlyDSL publishes dev wheels on PyPI numbered
  by commit count; the main run used `0.6.0.dev1126`, built from the commit before 6432469b (the one commit in
  between renames MLIR library files).
- A kernel is one adapter under `live/` (inputs, reference, check, contention) and one job in `kernels.json`
  (adapter, production shape, calls).
- Each job runs in its own container on one card, without network, and writes `out/<ref>/<job>/result.json` next to
  its logs and ISA. One ref takes about 22 card-minutes; on three cards, about 8 minutes.
- `--fix` applies a patch from `fixes/` to the tree, so a fix is checked with the same job, seeds and contention that
  showed the bug (`fixes/1466.patch` is #1478's barrier, `fixes/1430.patch` is #1430's diff).

## Questions the FlyDSL team may ask

**What is new, beyond known bugs?** The three fixes that exist in aiter's copies but not in FlyDSL's kernels, with
#1478 and #1498 measured and #1627 sent; the a8w4 path failing at production dimensions with no issue tracking it;
#1430 still failing on main, with its fix verified the same way; and four public entries that re-trace on every call.

**Is the #1338 slowdown a bug?** It follows #1338's design: callers are meant to hold a `CompiledFunction`. The
host-time check shows which entry points are slow when called the other way; FlyDSL's bf16/f16 flash-attention wrapper
is one of them (our open #1581).

**Why not move all of this into FlyDSL's tests?** Some of it should go there, and we will send those cases. The full
matrix takes about 22 card-minutes per ref and its shapes follow five models' configurations; keeping it outside keeps
FlyDSL's CI fast.

**Who keeps the adapters working when a kernel's API changes?** We do. A changed API shows up as a job that no longer
compiles, and we update its adapter.

**How is this different from aiter's CI?** aiter's CI tests aiter's copies at aiter's test shapes when aiter changes.
This runs FlyDSL's kernels and aiter main's FlyDSL kernels when FlyDSL changes.

**Can FlyDSL engineers run it themselves?** Yes. The harness, the image and the shapes are public; any single job runs
with `run_job.sh` on one MI355X card.

## Limits

- Not covered yet: paged attention, MLA decode, unified attention, the communication kernels, and gfx942.
- Three jobs are left out until their reference checks are validated: two stage-1-only checks of the end-to-end MXFP4
  MoE path, and aiter main's mxfp4 stage 1, whose scale layout differs from our adapter's.
- No job yet calls FlyDSL's bf16/f16 flash-attention wrapper; its per-call host time comes from #1581's own
  measurement.
- The a8w4 failure is reproduced; its root cause is not isolated.
- GPU time is reported but not gated.
