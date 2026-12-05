#!/usr/bin/env python3
"""Write the repository files from one aggregated + summarized document.

    package.py <full.json> <out-dir> <name>

<name>.json         metadata, traffic, CUDA graphs, steps, MoE load, the per-family summary (all
                    views), and every quant-method, attention-backend, dispatcher-op, monokernel,
                    FlyDSL-launch, TileLang, vLLM custom-op, Inductor-kernel and leaf-module entry
                    with compact value rows
<name>.ops.json.gz  the complete `ops` (kernel-library calls and Triton launches included) and the
                    module profiles
"""

import gzip
import json
import os
import re
import sys

KERNEL_VIEWS = {"op", "attn", "qm", "mono", "tilelang", "cop", "inductor", "flydsl"}
MOD_KEEP = re.compile(r"Norm|Linear|MoE|Experts|TopK|Gate|Attention|Rotary|Embedding|Logits|Sampler|Indexer|Compressor", re.I)


def compact_entry(e, gk_index):
    out = {k: v for k, v in e.items() if k not in ("values", "shapes")}
    if "values" in e:
        vars_ = sorted({k for v in e["values"] for k in v if k.startswith("$")}, key=lambda s: int(s[1:]))
        cap = any("graph_key" in v for v in e["values"])
        fields = vars_ + ["calls"] + (["graph_key", "calls_per_forward"] if cap else [])
        rows = []
        for v in e["values"]:
            row = [v.get(x) for x in vars_] + [v["calls"]]
            if cap:
                g = v.get("graph_key")
                row += [gk_index.setdefault(g, len(gk_index)) if g else None, v.get("calls_per_forward")]
            rows.append(row)
        out["row_fields"] = fields
        out["rows"] = rows
    if "shapes" in e:
        out["shapes"] = [
            {"sig": x["sig"], "calls": x["calls"],
             **({"graph_key": gk_index.setdefault(x["graph_key"], len(gk_index)), "calls_per_forward": x["calls_per_forward"]} if "graph_key" in x else {})}
            for x in e["shapes"]
        ]
    if "graph_key" in out:
        out["graph_key"] = gk_index.setdefault(out["graph_key"], len(gk_index))
    return out


def main():
    src, out_dir, name = sys.argv[1:4]
    doc = json.load(open(src))
    gk_index = {}
    kernels = {}
    for fam, entries in doc["ops"].items():
        keep = []
        for e in entries:
            if e["calls"] <= 0:
                continue
            if e["view"] in KERNEL_VIEWS or (e["view"] == "mod" and MOD_KEEP.search(e["name"])):
                keep.append(compact_entry(e, gk_index))
        kernels[fam] = keep
    small = {k: v for k, v in doc.items() if k not in ("ops", "profiles")}
    small["graph_keys"] = [k for k, _ in sorted(gk_index.items(), key=lambda kv: kv[1])]
    small["kernels"] = kernels
    small["full_ops_file"] = f"{name}.ops.json.gz"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(small, f, separators=(",", ":"))
        f.write("\n")
    body = json.dumps({"model": doc.get("model"), "ops": doc["ops"], "profiles": doc.get("profiles")}, separators=(",", ":"))
    with open(os.path.join(out_dir, f"{name}.ops.json.gz"), "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as f:
            f.write(body.encode())
    for fn in (f"{name}.json", f"{name}.ops.json.gz"):
        print(fn, os.path.getsize(os.path.join(out_dir, fn)))


if __name__ == "__main__":
    main()
