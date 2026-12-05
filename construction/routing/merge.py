"""merge.py <out.npz> <in.npz>:<MODE[,MODE]> [<in.npz>:<MODE> ...]: keeps the passes of the given forward
modes from each extract.py npz (non-zero passes only) and writes one npz in the same layout.

Kimi: prefill (EXTEND) from the run with the exact production argv, where the AMD monokernel serves every verify
step and the recorder sees none of them; decode (TARGET_VERIFY) from the run without --enable-amd-monokernel.
"""

import sys

import numpy as np

out = sys.argv[1]
parts = []
for spec in sys.argv[2:]:
    path, modes = spec.rsplit(":", 1)
    z = np.load(path)
    keep = np.isin(z["mode"], modes.split(",")) & (z["counts"].reshape(len(z["mode"]), -1).sum(axis=1) > 0)
    parts.append({k: z[k][keep] for k in z.files if k != "topk"})
    topk = int(z["topk"])
    print(path, modes, int(keep.sum()), "passes")
merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
merged["topk"] = np.array(topk)
np.savez_compressed(out, **merged)
print("merged", len(merged["mode"]))
