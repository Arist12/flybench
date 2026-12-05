#!/usr/bin/env python3
"""Add a readable `summary` to an aggregated serving-shapes JSON and print Markdown tables.

    summarize.py <model>.json [--top 12] [--markdown out.md]

The summary keeps, per op family, the kernel-level entries (dispatcher ops, Triton
launches, kernel-library calls, quant-method and attention-backend calls) ranked by
calls during the traffic, each with its argument shapes rendered compactly and its
most frequent values of the dimensions that vary ($0, $1, ...: usually tokens).
"""

import argparse
import json
import re

KERNEL_VIEWS = ("op", "triton", "fn", "attn", "qm", "mono", "tilelang", "cop", "inductor", "flydsl", "mod")
MOD_KEEP = re.compile(r"Norm|Linear|MoE|Experts|TopK|Gate|Attention|Rotary|Embedding|Logits|Sampler|Indexer|Compressor", re.I)


def render(a):
    if isinstance(a, list):
        if len(a) == 4 and a[0] == "T" and isinstance(a[1], list):
            lay = a[3]
            mark = "" if lay == "c" else ("^T" if lay == "t" else ("~" if isinstance(lay, str) and lay.startswith("s") else f"<{lay}>"))
            return f"[{','.join(str(d) for d in a[1])}]{a[2]}{mark}"
        if a and a[0] == "M" and len(a) == 4:
            ps = " ".join(f"{p[0]}[{','.join(str(d) for d in p[1])}]{p[2]}" for p in a[3][:4])
            return f"<{a[1]} {ps}>" if ps else f"<{a[1]}>"
        if a and a[0] == "FB" and len(a) >= 3:
            return f"FB({a[1]},bs={a[2]})"
        if a and a[0] == "O" and len(a) == 2:
            return str(a[1])
        if len(a) == 2 and isinstance(a[0], str) and a[0] not in ("T", "M", "O", "FB", "L", "D") and re.match(r"^[a-z_][a-z0-9_]*$", a[0]):
            return f"{a[0]}={render(a[1])}"
        if a and isinstance(a[0], str) and a[0][:1].isupper() and len(a) > 1 and a[0] not in ("T", "M", "O", "FB", "L", "D"):
            return f"{a[0]}(" + ", ".join(render(x) for x in a[1:]) + ")"
        return "(" + ", ".join(render(x) for x in a) + ")"
    return json.dumps(a) if not isinstance(a, str) else a


def render_sig(sig):
    if not isinstance(sig, list):
        return render(sig)
    return ", ".join(render(x) for x in sig)


def top_values(e, k=8):
    vals = e.get("values") or []
    out = []
    for v in vals[:k]:
        dims = ",".join(f"{kk}={vv}" for kk, vv in v.items() if kk.startswith("$"))
        out.append({"dims": dims, "calls": v["calls"], **({"graph_key": v["graph_key"]} if "graph_key" in v else {})})
    return out


def summarize(doc, top):
    summary = {}
    for fam, entries in doc["ops"].items():
        rows = []
        for e in entries:
            if e["view"] not in KERNEL_VIEWS:
                continue
            if e["view"] == "mod" and not MOD_KEEP.search(e["name"]):
                continue
            if e["calls"] <= 0:
                continue
            if "sig" in e:
                shape = render_sig(e["sig"])
                tv = top_values(e)
            else:
                shape = " | ".join(render_sig(x["sig"]) for x in e["shapes"][:3]) + (" | ..." if len(e["shapes"]) > 3 else "")
                tv = []
            rows.append({
                "kernel": e["name"], "view": e["view"], "site": e["site"], "phase": e["phase"], "calls": e["calls"],
                "layers": (e.get("layers") or {}).get("count") or len((e.get("layers") or {}).get("ids") or []) or None,
                "shape": shape[:600], "top_values": tv,
            })
        rows.sort(key=lambda r: -r["calls"])
        summary[fam] = rows[:top]
    return summary


def markdown(doc, summary, per_family=8):
    lines = []
    for fam, rows in summary.items():
        if not rows or fam in ("other", "comm", "embed_logits"):
            continue
        lines.append(f"\n### {fam}\n")
        lines.append("| calls | phase | kernel | site | shapes | most frequent $-values |")
        lines.append("|---:|---|---|---|---|---|")
        for r in rows[:per_family]:
            tv = "; ".join(f"{v['dims']} ({v['calls']})" for v in r["top_values"][:3])
            kern = r["kernel"].split(".")[-2] + "." + r["kernel"].split(".")[-1] if r["kernel"].count(".") >= 2 else r["kernel"]
            site = r["site"].replace("target:", "").replace("draft:", "draft:")
            lines.append(f"| {r['calls']:,} | {r['phase']} | `{kern}` ({r['view']}) | `{site[-48:]}` | `{r['shape'][:160]}` | {tv[:160]} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("doc")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--markdown")
    a = ap.parse_args()
    doc = json.load(open(a.doc))
    summary = summarize(doc, a.top)
    doc["summary"] = summary
    order = [k for k in doc if k not in ("summary", "ops", "profiles", "moe_load")] + ["summary", "moe_load", "ops", "profiles"]
    doc = {k: doc[k] for k in order if k in doc}
    with open(a.doc, "w") as f:
        json.dump(doc, f, indent=1)
    md = markdown(doc, summary)
    if a.markdown:
        open(a.markdown, "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
