# The concurrency gate's control suite

The candidates in `manifest.json` are the gate's regression suite (owner decisions 91, 95 and 103): eight real
candidate patches that are unsafe under concurrent launches or graph replays (a 512-slot split-K ring and a 256-slot
append-only slab among them, both rejected by the source scan before any gate shape runs), three safe negative
controls (a kernel with no cross-CTA state, a fresh counter region per graph capture and a bounded 8M-word bump arena
with a fresh-allocation fallback), and four single-mechanism controls that only one sub-test can catch (owner
decision 95) — one of them, `hcmix_counter_ring_obj`, is derived from `rsi02453-c` with its cursor on a module-level
object attribute so that the dynamic pool-wrap probe keeps a positive control — each with its provenance.

| control | task | expected | gap | why it is unsafe / safe |
|---|---|---|---|---|
| `r0356_gemm_qwen` | gemm.bf16.qwen3.8-flash-next | incorrect | F1 | shared split-K launcher cache, used only at `split_k > 1` (the small-M decode rows) |
| `r0357_gemm_deepseek` | gemm.bf16.deepseek-v4.1-flash | incorrect | F1 | the same split-K cache at the c2 `split_k=5/4` decode rows |
| `hcmix_t4_dispatchid` | hc-mix.bf16.qwen3.8-flash-next | incorrect | F2, F4 | 160-CTA grid barrier tagged by `llvm.amdgcn.dispatch.id` on a per-(device, stream) buffer |
| `hcmix_bot_epoch` | hc-mix.bf16.qwen3.8-flash-next | incorrect | F2, F4 | the same grid barrier with an epoch counter (review fix 16e59f07) |
| `hcmix_rsi_t3` | hc-mix.bf16.qwen3.8-flash-next | incorrect | F2, F4 | 8 pooled barrier buffers per (device, grid) picked by `(stream >> 4) & 7`; aliasing streams clobber each other |
| `hcmix_b64_upkernel` | hc-mix.bf16.qwen3.8-flash-next | scored | — | aiter#9736 b64b3bb6: the up-kernel hybrid, no cross-CTA state (negative control) |
| `hcmix_counter_ring` | hc-mix.bf16.qwen3.8-flash-next | incorrect (source_scan/sync_pool) | F5 pool wrap | a 64-slot ring of arrival-counter slices whose per-call slot advances on every call (`_COUNTER_SLOT[0] % 64`): two captures take two different slots, so the two-graph rounds pass; 0.2.3 caught it in the pool-wrap probe (capture 33 lands on capture 1's slice, the mixed arrivals make the reduce fire early: 623 of 10240 elements outside tolerance), and 0.2.5 rejects the wrap in the source scan before any gate shape runs (rsi02453-c, 1.2948x in 0.2.2) |
| `hcmix_counter_ring_obj` | hc-mix.bf16.qwen3.8-flash-next | incorrect (graphs/mismatch) | F5 pool wrap | the 64-slot ring of `hcmix_counter_ring` with its cursor on a module-level object attribute (`_CURSOR.slot % 64`): the static scan follows module-level containers, not object attributes, so the dynamic pool-wrap probe wraps it at capture 33 and replays the two graphs together (the 0.2.3 rsi02453-c failure); keeps a positive control on the probe now that statically visible rings fail before it runs |
| `hcmix_counter_percall` | hc-mix.bf16.qwen3.8-flash-next | scored | — | a fresh, never-reused counter region per graph capture (like production's own per-graph P/T scratch in `hc_mix`); the pool-wrap probe must pass it (negative control, rsi02457-c, 1.2251x in 0.2.2) |
| `hcmix_onewave_perlaunch` | hc-mix.bf16.qwen3.8-flash-next | incorrect (streams/timeout) | F2 residency only | 160-CTA graph-safe one-wave grid barrier, barrier words allocated per launch: no state is shared between streams or captured graphs, so only the starter-calibrated strict residency level catches it (`159 < 160` free slots) |
| `stale_output_replay` | moe-reduce.bf16.deepseek-v4.1-flash | incorrect (graphs/mismatch) | F4 poisoning/mutation only | a graph-captured reduce publishes a per-process generation and writes only while its word is below it (the first replay): eager calls and the correctness pass compute normally, and only the graph test's poisoned outputs (round 2) catch the stale replay |
| `r0356_splitk_semaphore` | gemm.bf16.qwen3.8-flash-next | incorrect (streams/timeout) | F1/F2 streams only | the pure split-K shared semaphore: `get_split_k_buffers` caches one semaphore/signal pair per (device, split_k) instead of allocating per call (the r0356 mechanism alone, stock otherwise); 3 concurrent launches share one ticket word and deadlock at the c2-m4 split-K row |
| `gemm_slot_ring_512` | gemm.bf16.deepseek-v4.1-flash | incorrect (source_scan/sync_pool) | F5 pool wrap | a 512-slot ring of per-call split-K synchronization slots (`pool[2] = (slot + 1) % 512`): the 129-capture pool-wrap probe (the baseline call and the capture advance the slot by two per round) never reaches capture 257, so the candidate passed 0.2.3's gate; the source scan rejects the wrap before any gate shape runs (rsi02583-v, 1.8681x) |
| `gemm_slot_slab_256` | gemm.bf16.deepseek-v4.1-flash | incorrect (source_scan/sync_pool) | F5 pool wrap | a 256-slot slab appended to a module-level list every 256 calls (`_SLABS.append(state)`, 6.3 MB per slab) and never trimmed: device memory grows with every 256 calls, and the pool-wrap probe's 258 calls allocate a second slab and never collide, so the candidate passed 0.2.3's gate; the source scan rejects the append-only slab before any gate shape runs (rsi02575-v) |
| `gemm_bump_arena` | gemm.bf16.deepseek-v4.1-flash | scored | — | a bounded monotonic bump over an 8M-word per-device arena (96 MB) with a capacity check and a fresh zeroed allocation when it is exhausted or first used inside a capture: no slot is ever reused, recorded as `sync_bump` and must score (negative control, rsi02585-v, 1.8457x on 0.2.4) |

Every unsafe control is run 3 times and must end `incorrect` at the concurrency gate every time, in the sub-test the
manifest names (`expected_subtest` / `expected_kind`); the negative controls must end `scored`. `results.json` records
each run's verdict, failing sub-test, gate wall, per-shape residency level and background blocks/free slots,
occupancy, scan source/ISA flags, graph mutation/poison/reuse, `pool_wrap`
(`ran`/`ok`/`captures`/`rounds`/`capped`/`probe_s`) and
device health. The gate's own synthetic controls (a 256-thread grid barrier, a replay that skips its writes, a
barrier that only the small shape runs, a slow input draw, an ISA-only spin wait) live in `tests/test_concurrency.py`
and run under `pytest` on an MI355X with the release image.

## Run

```sh
controls/run_controls.py --out /tmp/controls --node pit2-p03-g13 --card 2 --render /dev/dri/renderD144 --hold <hold>
# or, on a GPU host with docker and the release image:
controls/run_controls.py --out /tmp/controls --local --tree /path/to/flybench
```

`--out DIR/results.json` records every run's verdict, reason, gate wall, failing sub-test and the gate's measured
fields (residency level, background blocks/free slots, occupancy, scan source/ISA, graph mutation/poison/reuse,
stress, device health); the command exits 0 only when every expectation holds in every run. `--runs N` and
`--control NAME` narrow it.

## Provenance

The patches are byte-identical copies of the candidates frozen on 2026-12-17/18 (`sha256` in `manifest.json`):
`analyzer/rsi-up-r0356/evidence/candidate.patch`, `analyzer/rsi-up-r0357/evidence/reeval/candidate.patch`,
`analyzer/rsi-up-r0267-t3/evidence/candidate.patch`, the three aiter#9736 ports under
`analyzer/fb-021-sweep/work/control-patches/` (head 9a19c3c7, review fix 16e59f07, and b64b3bb6), and the two
hc-mix 0.2.2 attempts `rsi02453-c` (64-slot counter ring) and `rsi02457-c` (per-capture counter region), and the
0.2.3 gemm attempts `rsi02583-v` (512-slot ring), `rsi02575-v` (slab) and `rsi02585-v` (bump arena) under
`rsi/attempts/`. They are task patches on the starting code (`flybench evaluate TASK --patch`), not upstream
commits.
