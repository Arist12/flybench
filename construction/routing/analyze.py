"""Summarises per-pass expert counts (extract.py's npz) into the compact routing JSON.

usage: python3 analyze.py <in.npz> <out.json> <spec.json>

spec.json: {"model", "low": [phases], "high": [phases], "layout": {...}, "ep": [2, 4, 8],
            "samples_per_bucket": int, "sample_layers": int, "keep_group_counts": bool}

Prefill = target EXTEND passes (prefill chunks, extends of a cached prefix); decode = target
TARGET_VERIFY passes (with speculative decoding every decode step is a verify step).
"""

import json
import math
import sys

import numpy as np

npz, out, spec_path = sys.argv[1:4]
spec = json.load(open(spec_path))
z = np.load(npz)
counts = z["counts"]
mode, n, phase, t = z["mode"], z["n"], z["phase"], z["t"]
topk = int(z["topk"])
P, L, E = counts.shape
layer_tot = counts.sum(axis=2, dtype=np.int64)
moe_layers = np.where(layer_tot.sum(axis=0) > 0)[0]
nonzero = layer_tot.sum(axis=1) > 0
# A pass whose CUDA graph was padded (batch size between two captured sizes) also routes the
# padded rows; SGLang does not mask them on these paths, so the recorder counts them. Such passes
# show a per-layer sum above tokens x topk and are left out (counted in traffic.excluded_padded).
exact = (layer_tot[:, moe_layers] == (n * topk)[:, None]).all(axis=1)
padded = nonzero & ~exact
nonzero = nonzero & exact
rng = np.random.default_rng(11)

MODES = {"prefill": ("EXTEND",), "decode": ("TARGET_VERIFY", "DECODE")}
BUCKETS = {
    "prefill": [(1, 256), (257, 1024), (1025, 4096), (4097, 8192), (8193, 16383), (16384, 16384)],
    "decode": [(1, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 512)],
}
k1 = max(1, math.ceil(0.01 * E))
k10 = max(1, math.ceil(0.10 * E))


def stats_rows(c):
    """c: [..., E] counts -> dict of arrays over the leading dims."""
    c = c.astype(np.float64)
    s = c.sum(axis=-1)
    mean = s / E
    srt = -np.sort(-c, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = c / s[..., None]
        ent = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=-1)
        return {
            "max_over_mean": srt[..., 0] / mean,
            "cv": c.std(axis=-1) / mean,
            "top1pct_share": srt[..., :k1].sum(axis=-1) / s,
            "top10pct_share": srt[..., :k10].sum(axis=-1) / s,
            "active_frac": (c > 0).sum(axis=-1) / E,
            "eff_experts_frac": np.exp(ent) / E,
        }


def stats_chunked(C, step=1000):
    parts = [stats_rows(C[i:i + step]) for i in range(0, C.shape[0], step)]
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


def profile_chunked(C, step=1000):
    tot, cnt = np.zeros(E), 0
    for i in range(0, C.shape[0], step):
        Cb = C[i:i + step].astype(np.float64).reshape(-1, E)
        s = Cb.sum(axis=-1, keepdims=True)
        Cb, s = Cb[s[:, 0] > 0], s[s[:, 0] > 0]
        tot += (-np.sort(-Cb, axis=-1) / (s / E)).sum(axis=0)
        cnt += Cb.shape[0]
    return tot / max(cnt, 1)


def summ(d, digits=4):
    return {k: round(float(np.nanmean(v)), digits) for k, v in d.items()}


def pct(x, q):
    return round(float(np.percentile(x, q)), 4)


def uniform_baseline(T, trials=64):
    """flybench's routing(): per token, top-k of torch.rand scores = k distinct uniform experts."""
    acc = []
    for _ in range(trials):
        sc = rng.random((T, E))
        ids = np.argpartition(-sc, topk - 1, axis=1)[:, :topk]
        acc.append(np.bincount(ids.ravel(), minlength=E))
    return summ(stats_rows(np.stack(acc)))


def jaccard(a, b):
    return len(a & b) / len(a | b)


def topset(c, k):
    return set(np.argsort(-c, kind="stable")[:k].tolist())


def spearman(a, b):
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


chance_j10 = (k10 / E) / (2 - k10 / E)

res = {
    "model": spec["model"],
    "source": spec.get("source", {}),
    "layout": spec.get("layout", {}),
    "experts": E,
    "topk": topk,
    "layers": int(L),
    "moe_layers": [int(x) for x in moe_layers],
    "definitions": {
        "prefill": "target EXTEND passes: prefill chunks (up to --chunked-prefill-size tokens) and extends of a cached prefix",
        "decode": "target TARGET_VERIFY passes: with speculative decoding every decode step verifies the draft tokens of each running request",
        "counts": "tokens routed to each routed expert (shared experts excluded); one token adds 1 to each of its top-k experts, so a layer's counts sum to tokens x topk",
        "max_over_mean": "busiest expert's count / mean count per expert (uniform -> close to 1 for large batches)",
        "cv": "coefficient of variation of the per-expert counts (population std / mean)",
        "top1pct_share": f"share of routed tokens on the {k1} busiest experts (top 1% of {E})",
        "top10pct_share": f"share of routed tokens on the {k10} busiest experts (top 10% of {E})",
        "active_frac": "fraction of experts with at least one token",
        "eff_experts_frac": "exp(entropy of the count distribution) / experts",
        "per_step": "statistics of one pass and one layer (what one MoE kernel launch sees), averaged over passes and MoE layers",
        "aggregate": "statistics of the counts summed over all passes of the traffic, per layer",
        "uniform_baseline": "the same statistics for flybench's current routing() (torch.rand scores, top-k) at the same token count, 64 draws",
        "hot_set": f"top-10% experts ({k10}) of a layer; Jaccard overlap of two hot sets; chance level for random sets {chance_j10:.4f}",
    },
    "traffic": {},
    "modes": {},
}

phases_all = sorted(set(phase.tolist()))
res["traffic"]["phases"] = {
    ph: {
        m: {"passes": int(((phase == ph) & np.isin(mode, MODES[m]) & nonzero).sum()),
            "tokens": int(n[(phase == ph) & np.isin(mode, MODES[m]) & nonzero].sum())}
        for m in MODES
    }
    for ph in phases_all
}
res["traffic"]["groups"] = {"low": spec["low"], "high": spec["high"]}
res["traffic"]["zero_passes"] = {m: int(((mode == m) & (layer_tot.sum(axis=1) == 0)).sum()) for m in sorted(set(mode.tolist()))}
res["traffic"]["excluded_padded"] = {
    m: {"passes": int(((mode == m) & padded).sum()), "of": int(((mode == m) & (layer_tot.sum(axis=1) > 0)).sum()),
        "real_tokens": int(n[(mode == m) & padded].sum()),
        "padded_rows": int((layer_tot[(mode == m) & padded][:, moe_layers[0]] // topk - n[(mode == m) & padded]).sum())}
    for m in sorted(set(mode.tolist()))}

for m, names in MODES.items():
    sel = np.isin(mode, names) & nonzero
    idx = np.where(sel)[0]
    if len(idx) == 0:
        continue
    C = counts[idx][:, moe_layers, :]  # [p, l, E]
    nn = n[idx]
    mres = {"passes": int(len(idx)), "tokens": int(nn.sum()),
            "tokens_per_pass": {"p10": pct(nn, 10), "p50": pct(nn, 50), "p90": pct(nn, 90), "max": int(nn.max())}}

    # aggregate counts per layer: all traffic, and the low/high concurrency groups
    agg = C.sum(axis=0, dtype=np.int64)  # [l, E]
    mres["aggregate"] = {"all": {"stats_mean_over_layers": summ(stats_rows(agg))}}
    st = stats_rows(agg)
    mres["aggregate"]["all"]["per_layer"] = {k: [round(float(x), 4) for x in v] for k, v in st.items()}
    mres["aggregate"]["all"]["counts"] = agg.tolist()
    for g in ("low", "high"):
        gs = np.isin(phase[idx], spec[g])
        if gs.sum() == 0:
            continue
        ag = C[gs].sum(axis=0, dtype=np.int64)
        e = {"phases": spec[g], "passes": int(gs.sum()), "tokens": int(nn[gs].sum()),
             "stats_mean_over_layers": summ(stats_rows(ag))}
        if spec.get("keep_group_counts", True):
            e["counts"] = ag.tolist()
        mres["aggregate"][g] = e

    # per-step statistics by token bucket, with the uniform baseline
    per = stats_chunked(C)  # each [p, l]
    mres["per_step"] = {"all": summ(per)}
    buckets = []
    for lo, hi in BUCKETS[m]:
        bs = (nn >= lo) & (nn <= hi)
        if bs.sum() == 0:
            continue
        Tm = int(np.median(nn[bs]))
        b = {"tokens": [lo, hi], "passes": int(bs.sum()), "median_tokens": Tm,
             "real": summ({k: v[bs] for k, v in per.items()}),
             "real_p90_max_over_mean": pct(per["max_over_mean"][bs], 90),
             "uniform_baseline": uniform_baseline(Tm)}
        # mean sorted load profile (count / mean count) at 64 expert-rank points
        mp = profile_chunked(C[bs])
        pts = np.unique(np.linspace(0, E - 1, 64).round().astype(int))
        b["sorted_load_profile"] = {"expert_rank": pts.tolist(), "load_over_mean": [round(float(mp[i]), 3) for i in pts]}
        # sample passes: full counts of a few layers
        ns = spec.get("samples_per_bucket", 0)
        if ns:
            pick = rng.choice(np.where(bs)[0], size=min(ns, int(bs.sum())), replace=False)
            lay = np.unique(np.linspace(0, len(moe_layers) - 1, spec.get("sample_layers", 3)).round().astype(int))
            b["samples"] = [{"tokens": int(nn[i]), "phase": str(phase[idx][i]), "layer": int(moe_layers[j]),
                             "counts": C[i, j].tolist()} for i in pick for j in lay]
        buckets.append(b)
    mres["per_step"]["by_tokens"] = buckets

    # hot-set stability across layers (aggregate counts)
    tops = [topset(agg[i], k10) for i in range(agg.shape[0])]
    adj = [jaccard(tops[i], tops[i + 1]) for i in range(len(tops) - 1)]
    pairs = [(i, j) for i in range(len(tops)) for j in range(i + 1, len(tops))]
    if len(pairs) > 2000:
        pairs = [pairs[i] for i in rng.choice(len(pairs), 2000, replace=False)]
    allp = [jaccard(tops[i], tops[j]) for i, j in pairs]
    sp = [spearman(agg[i], agg[j]) for i, j in pairs[:500]]
    mres["hot_set_across_layers"] = {
        "jaccard_adjacent_layers_mean": round(float(np.mean(adj)), 4) if adj else None,
        "jaccard_any_two_layers_mean": round(float(np.mean(allp)), 4) if allp else None,
        "spearman_any_two_layers_mean": round(float(np.mean(sp)), 4) if sp else None,
        "chance_jaccard": round(chance_j10, 4),
    }

    # hot-set stability over time: 8 consecutive windows with equal pass counts
    W = 8
    edges = np.linspace(0, len(idx), W + 1).astype(int)
    wins = [C[edges[i]:edges[i + 1]].sum(axis=0, dtype=np.int64) for i in range(W) if edges[i + 1] > edges[i]]
    jw, jall, sw = [], [], []
    for li in range(agg.shape[0]):
        ta = topset(agg[li], k10)
        tw = [topset(w[li], k10) for w in wins]
        jw += [jaccard(tw[i], tw[i + 1]) for i in range(len(tw) - 1)]
        jall += [jaccard(x, ta) for x in tw]
        sw += [spearman(wins[i][li], wins[i + 1][li]) for i in range(len(wins) - 1)]
    mres["hot_set_over_time"] = {
        "windows": len(wins),
        "window_tokens": [int(nn[edges[i]:edges[i + 1]].sum()) for i in range(len(wins))],
        "jaccard_consecutive_windows_mean": round(float(np.mean(jw)), 4),
        "jaccard_window_vs_all_mean": round(float(np.mean(jall)), 4),
        "spearman_consecutive_windows_mean": round(float(np.mean(sw)), 4),
        "chance_jaccard": round(chance_j10, 4),
    }
    # per phase: each phase's hot set vs the whole traffic's
    ph_j = {}
    for ph in sorted(set(phase[idx].tolist())):
        ps = phase[idx] == ph
        if ps.sum() < 5:
            continue
        a = C[ps].sum(axis=0, dtype=np.int64)
        ph_j[ph] = {"passes": int(ps.sum()), "tokens": int(nn[ps].sum()),
                    "jaccard_vs_all_mean": round(float(np.mean([jaccard(topset(a[i], k10), topset(agg[i], k10)) for i in range(agg.shape[0])])), 4),
                    "aggregate_stats": summ(stats_rows(a))}
    mres["hot_set_by_phase"] = ph_j
    # per step: one pass's hot set vs the whole traffic's (does a step hit the globally hot experts?)
    smp = rng.choice(len(idx), size=min(400, len(idx)), replace=False)
    js = []
    for i in smp:
        for li in range(0, agg.shape[0], max(1, agg.shape[0] // 8)):
            if C[i, li].sum() >= topk * 32:
                js.append(jaccard(topset(C[i, li], k10), topset(agg[li], k10)))
    mres["hot_set_step_vs_all"] = {"jaccard_mean": round(float(np.mean(js)), 4) if js else None, "samples": len(js),
                                   "note": "only steps with at least 32 tokens"}

    # per-rank views
    pr = {}
    for ep in spec.get("ep", []):
        if E % ep:
            continue
        R = C.reshape(C.shape[0], C.shape[1], ep, E // ep).sum(axis=-1, dtype=np.int64)  # [p, l, ep]
        meanr = R.sum(axis=-1) / ep
        with np.errstate(divide="ignore", invalid="ignore"):
            imb = R.max(axis=-1) / meanr
        e = {"experts_per_rank": E // ep, "placement": "contiguous expert ids per rank, no EPLB, no redundant experts",
             "rank_max_over_mean_per_step": round(float(np.nanmean(imb)), 4),
             "rank_max_over_mean_per_step_p90": pct(imb[np.isfinite(imb)], 90)}
        bk = []
        for lo, hi in BUCKETS[m]:
            bs = (nn >= lo) & (nn <= hi)
            if bs.sum():
                bk.append({"tokens": [lo, hi], "rank_max_over_mean": round(float(np.nanmean(imb[bs])), 4)})
        e["by_tokens"] = bk
        aggR = agg.reshape(agg.shape[0], ep, E // ep).sum(axis=-1)
        e["aggregate_rank_max_over_mean"] = round(float(np.mean(aggR.max(axis=-1) / (aggR.sum(axis=-1) / ep))), 4)
        pr[f"ep{ep}"] = e
    mres["what_if_ep"] = pr
    res["modes"][m] = mres

# prefill vs decode hot sets in the same layer
if "prefill" in res["modes"] and "decode" in res["modes"]:
    a = np.array(res["modes"]["prefill"]["aggregate"]["all"]["counts"])
    b = np.array(res["modes"]["decode"]["aggregate"]["all"]["counts"])
    res["prefill_vs_decode"] = {
        "jaccard_hot_set_mean": round(float(np.mean([jaccard(topset(a[i], k10), topset(b[i], k10)) for i in range(a.shape[0])])), 4),
        "spearman_mean": round(float(np.mean([spearman(a[i], b[i]) for i in range(a.shape[0])])), 4),
        "chance_jaccard": round(chance_j10, 4),
    }
json.dump(res, open(out, "w"), separators=(",", ":"))
short = {m: {"passes": v["passes"], "tokens": v["tokens"], "per_step": v["per_step"]["all"],
             "aggregate": v["aggregate"]["all"]["stats_mean_over_layers"]} for m, v in res["modes"].items()}
print(json.dumps(short, indent=1))
