"""tables.py <routing.json> ...: the README's markdown tables from the final routing JSONs."""

import json
import sys

docs = [json.load(open(p)) for p in sys.argv[1:]]


def bucket(d, mode, lo):
    for b in d["modes"][mode]["per_step"]["by_tokens"]:
        if b["tokens"][0] == lo:
            return b
    return None


def f(x, n=2):
    return f"{x:.{n}f}"


print("Per step (one pass, one MoE layer: what one MoE kernel launch sees), real vs flybench's uniform routing():\n")
print("| model | phase | tokens per step (median) | passes | busiest expert / mean | top-10% experts' share | experts with a token | CV |")
print("|---|---|---|---|---|---|---|---|")
for d in docs:
    name = d["model"]
    for mode, los in (("prefill", (1, 1025, 16384)), ("decode", (1, 9, 17, 129))):
        for lo in los:
            b = bucket(d, mode, lo)
            if not b:
                continue
            r, u = b["real"], b["uniform_baseline"]
            print(f"| {name} | {mode} | {b['tokens'][0]}-{b['tokens'][1]} ({b['median_tokens']}) | {b['passes']} | "
                  f"{f(r['max_over_mean'],1)} vs {f(u['max_over_mean'],1)} | {f(r['top10pct_share'])} vs {f(u['top10pct_share'])} | "
                  f"{f(100*r['active_frac'],0)}% vs {f(100*u['active_frac'],0)}% | {f(r['cv'])} vs {f(u['cv'])} |")
print()
print("Over the whole traffic (counts summed per layer, mean over MoE layers; range over layers):\n")
print("| model | phase | tokens | busiest expert / mean | CV | top-1% share | top-10% share |")
print("|---|---|---|---|---|---|---|")
for d in docs:
    for mode in ("prefill", "decode"):
        m = d["modes"][mode]
        s = m["aggregate"]["all"]["stats_mean_over_layers"]
        pl = m["aggregate"]["all"]["per_layer"]
        print(f"| {d['model']} | {mode} | {m['tokens']:,} | {f(s['max_over_mean'],1)} ({f(min(pl['max_over_mean']),1)}-{f(max(pl['max_over_mean']),1)}) | "
              f"{f(s['cv'])} | {f(s['top1pct_share'],3)} | {f(s['top10pct_share'])} ({f(min(pl['top10pct_share']))}-{f(max(pl['top10pct_share']))}) |")
print()
print("Hot sets (10% busiest experts of a layer; Jaccard overlap, chance level in brackets; Spearman of the counts):\n")
print("| model | phase | across layers | consecutive time windows | each phase vs all | prefill vs decode | replicate run |")
print("|---|---|---|---|---|---|---|")
for d in docs:
    for mode in ("prefill", "decode"):
        m = d["modes"][mode]
        a, t = m["hot_set_across_layers"], m["hot_set_over_time"]
        ph = [v["jaccard_vs_all_mean"] for k, v in m["hot_set_by_phase"].items() if v["passes"] >= 50]
        pd = d.get("prefill_vs_decode", {})
        reps = d.get("replicates", {})
        rep = "; ".join(f"{k}: {v['modes'][mode]['jaccard_hot_set_vs_final_mean']:.2f} / {v['modes'][mode]['spearman_vs_final_mean']:.3f}"
                        for k, v in reps.items() if mode in v["modes"])
        print(f"| {d['model']} | {mode} | {a['jaccard_any_two_layers_mean']:.3f} [{a['chance_jaccard']:.3f}] / {a['spearman_any_two_layers_mean']:.3f} | "
              f"{t['jaccard_consecutive_windows_mean']:.2f} / {t['spearman_consecutive_windows_mean']:.2f} | "
              f"{min(ph):.2f}-{max(ph):.2f} | {pd.get('jaccard_hot_set_mean', 0):.2f} / {pd.get('spearman_mean', 0):.2f} | {rep} |")
print()
print("What-if EP (contiguous expert ids per rank, no EPLB): busiest rank / mean rank, per step (aggregate over the traffic):\n")
print("| model | phase | EP2 | EP4 | EP8 |")
print("|---|---|---|---|---|")
for d in docs:
    for mode in ("prefill", "decode"):
        w = d["modes"][mode]["what_if_ep"]
        print(f"| {d['model']} | {mode} | " + " | ".join(
            f"{w[k]['rank_max_over_mean_per_step']:.2f} ({w[k]['aggregate_rank_max_over_mean']:.2f})" for k in ("ep2", "ep4", "ep8") if k in w) + " |")
