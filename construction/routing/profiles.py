"""Full per-step sorted load profiles from extract.py's npz.

usage: python3 profiles.py <in.npz> <out.json> [min_passes]

Per phase (prefill = EXTEND, decode = TARGET_VERIFY/DECODE), per entry: the mean over (pass, MoE layer) of the
pass's per-expert counts sorted busiest first, divided by the pass's mean count (tokens x topk / experts). Prefill
entries are token buckets; decode entries are exact token counts with at least min_passes passes. Only passes whose
every MoE layer sums to exactly tokens x topk are used.
"""
import json
import sys

import numpy as np

npz, out = sys.argv[1:3]
min_passes = int(sys.argv[3]) if len(sys.argv) > 3 else 200
z = np.load(npz)
counts = z["counts"]
mode, n = z["mode"], z["n"]
topk = int(z["topk"])
P, L, E = counts.shape
tot = counts.sum(axis=2, dtype=np.int64)
moe = np.where(tot.sum(axis=0) > 0)[0]
exact = (tot[:, moe] == (n * topk)[:, None]).all(axis=1) & (tot.sum(axis=1) > 0)
MODES = {"prefill": ("EXTEND",), "decode": ("TARGET_VERIFY", "DECODE")}
PREFILL = [(1, 256), (257, 1024), (1025, 4096), (4097, 8192), (8193, 16383), (16384, 16384)]


def entry(sel, lo, hi):
    idx = np.where(sel)[0]
    acc = np.zeros(E, dtype=np.float64)
    act = mx = 0.0
    rows = 0
    for start in range(0, len(idx), 256):
        part = idx[start:start + 256]
        c = counts[part][:, moe, :].astype(np.float64)  # [p, l, E]
        mean = (n[part] * topk / E).astype(np.float64)[:, None, None]
        s = -np.sort(-c, axis=2) / mean
        acc += s.sum(axis=(0, 1))
        act += (c > 0).sum(axis=2).sum()
        mx += s[:, :, 0].sum()
        rows += s.shape[0] * s.shape[1]
    prof = acc / rows
    prof = prof * (E / prof.sum())  # mean exactly 1
    return {"tokens": [int(lo), int(hi)], "median_tokens": int(np.median(n[idx])), "passes": int(len(idx)),
            "active_mean": round(act / rows, 3), "max_over_mean_mean": round(mx / rows, 4),
            "profile": [float(f"{v:.4g}") for v in prof]}


res = {"experts": E, "topk": topk, "moe_layers": len(moe), "npz": npz, "phases": {}}
for phase, names in MODES.items():
    m = np.isin(mode, names) & exact
    entries = []
    if phase == "prefill":
        for lo, hi in PREFILL:
            sel = m & (n >= lo) & (n <= hi)
            if sel.sum():
                entries.append(entry(sel, lo, hi))
    else:
        vals, cnt = np.unique(n[m], return_counts=True)
        for v, c in zip(vals, cnt):
            if c >= min_passes:
                entries.append(entry(m & (n == v), v, v))
    res["phases"][phase] = entries
    print(phase, [(e["tokens"], e["passes"], e["active_mean"], e["max_over_mean_mean"]) for e in entries], flush=True)
json.dump(res, open(out, "w"))
