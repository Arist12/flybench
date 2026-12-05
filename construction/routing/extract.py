"""Turns SGLang expert-distribution dumps (per_pass mode, tagged by the routing shim) into one npz.

usage: python3 extract.py <out.npz> <topk> <dump dir> <epochs.tsv> [<epochs.tsv> ...]

Keeps world rank 0's full [layers, experts] counts per pass (int16 when they fit) and the
pass metadata (forward mode, batch size, real tokens, prefix and KV tokens, time, phase from
drive.py's epoch log). Other ranks' per-layer sums and checksums are compared with rank 0's.
Prints a JSON report: passes per mode, rank agreement, and passes whose per-layer routed
count is not tokens x topk.
"""

import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import torch

out, topk, d = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ep_files = sys.argv[4:]

epochs = []
for f in ep_files:
    for line in open(f):
        t, lab = line.rstrip("\n").split("\t")
        epochs.append((float(t), lab))
epochs.sort()
ep_t = np.array([e[0] for e in epochs])


def phase_of(t):
    i = np.searchsorted(ep_t, t, side="right") - 1
    return epochs[i][1] if i >= 0 else "before"


files = sorted(glob.glob(os.path.join(d, "expert_distribution_recorder_*.pt")))
by_rank = {}
for f in files:
    obj = torch.load(f, weights_only=False, map_location="cpu")
    recs = obj["records"]
    if not recs:
        continue
    wr = recs[0].get("routing", {}).get("world_rank", 0)
    by_rank.setdefault(wr, []).append((f, recs))

rank0 = sorted(by_rank.get(0, []), key=lambda x: x[0])
recs0 = [r for _, rs in rank0 for r in rs]
P = len(recs0)
L, E = recs0[0]["global_physical_count"].shape
mx = max(int(r["global_physical_count"].max()) for r in recs0)
dt = np.int16 if mx < 32767 else np.int32
counts = np.zeros((P, L, E), dtype=dt)
meta = {k: [] for k in ("fpid", "t", "mode", "bs", "n", "ext", "prefix", "kv", "phase")}
for i, r in enumerate(recs0):
    counts[i] = r["global_physical_count"].numpy().astype(dt)
    y = r.get("routing", {})
    meta["fpid"].append(r["forward_pass_id"])
    for k in ("t", "bs", "n", "ext", "prefix", "kv"):
        v = y.get(k)
        meta[k].append(-1 if v is None else v)
    meta["mode"].append(y.get("mode", "?"))
    meta["phase"].append(phase_of(y.get("t", 0.0)))

layer_tot = counts.sum(axis=2, dtype=np.int64)  # [P, L]
moe_layers = np.where(layer_tot.sum(axis=0) > 0)[0]
n = np.array(meta["n"])
zero = layer_tot.sum(axis=1) == 0
want = n * topk
ok_layers = (layer_tot[:, moe_layers] == want[:, None]).all(axis=1)
report = {
    "files": len(files),
    "ranks": sorted(by_rank),
    "passes": P,
    "layers": int(L),
    "experts": int(E),
    "moe_layers": [int(moe_layers[0]), int(moe_layers[-1]), len(moe_layers)],
    "dtype": str(dt.__name__),
    "max_count": mx,
    "modes": dict(Counter(meta["mode"])),
    "zero_passes_by_mode": dict(Counter(m for m, z in zip(meta["mode"], zero) if z)),
    "nonzero_passes_with_sum_eq_tokens_x_topk": int((ok_layers & ~zero).sum()),
    "nonzero_passes_with_other_sum": int((~ok_layers & ~zero).sum()),
}
bad = np.where(~ok_layers & ~zero)[0]
report["other_sum_examples"] = [
    {"mode": meta["mode"][i], "n": int(n[i]), "bs": meta["bs"][i],
     "layer_sums": sorted(set(int(x) for x in layer_tot[i, moe_layers]))[:5]}
    for i in bad[:10]
]
report["phases"] = dict(Counter(meta["phase"]))

# rank agreement: other ranks keep per-layer sums and checksums
ids = np.arange(1, E + 1, dtype=np.int64)
check0 = (counts.astype(np.int64) * ids).sum(axis=2)
agree = {}
dkinds = Counter()
for wr, lst in sorted(by_rank.items()):
    if wr == 0:
        continue
    recs = [r for _, rs in sorted(lst, key=lambda x: x[0]) for r in rs]
    same = diff = 0
    m = min(len(recs), P)
    for i in range(m):
        r = recs[i]
        if r["forward_pass_id"] != meta["fpid"][i]:
            diff += 1
            continue
        if "layer_check" in r:
            s = r["layer_sum"].numpy()
            c = r["layer_check"].numpy()
        else:
            g = r["global_physical_count"].numpy().astype(np.int64)
            s, c = g.sum(axis=1), (g * ids).sum(axis=1)
        if np.array_equal(s, layer_tot[i]) and np.array_equal(c, check0[i]):
            same += 1
        else:
            diff += 1
            dkinds[(meta["mode"][i], "exact" if ok_layers[i] else "padded")] += 1
    agree[str(wr)] = {"records": len(recs), "compared": m, "same": same, "different": diff}
report["rank_agreement"] = agree
report["rank_differences_by_kind"] = {f"{a}/{b}": v for (a, b), v in sorted(dkinds.items())}

np.savez_compressed(
    out,
    counts=counts,
    fpid=np.array(meta["fpid"]),
    t=np.array(meta["t"], dtype=np.float64),
    mode=np.array(meta["mode"]),
    bs=np.array(meta["bs"]),
    n=n,
    ext=np.array(meta["ext"]),
    prefix=np.array(meta["prefix"]),
    kv=np.array(meta["kv"]),
    phase=np.array(meta["phase"]),
    topk=np.array(topk),
)
print(json.dumps(report, indent=1))
