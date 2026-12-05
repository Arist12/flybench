#!/usr/bin/env python3
"""Fold shapecap records into one aggregate JSON per model.

    aggregate.py --records <dir with rec-*.json and traffic.json> --meta <meta.json> --out <model>.json

The records are per process and per rank; rank 0 is the one reported (every TP rank
runs the same shapes; the others are compared and the agreement is stated). A record
key is (epoch, tag, graph, gkey, fmode, view, name, site, sig). What the counts mean:

- eager records in a traffic epoch are real calls;
- capture records are one captured forward of one CUDA graph; every replay of that
  graph during traffic runs the same kernels, so calls = calls_per_forward x replays;
- eager records in the startup epoch (memory profiling, graph warmups, the server's
  warmup request) are dropped.

`extend_steps.by_phase` repeats the step counts and target tokens per extend step for each traffic
phase: in a merged capture each phase is one server's (`merge_runs.py`).
"""

import argparse
import collections
import glob
import json
import os
import re

FAMILIES = ("moe", "attention", "rope_kv", "norm", "gemm", "quant", "softmax_topk", "comm", "embed_logits", "other")

NOISE = re.compile(
    r"(torch_to_aiter|is_weak_contiguous|maybe_contiguous|_use_hip_common|wrapper_custom|_validate|"
    r"_is_fused|check_route|_return_output|get_dtype|dtypes\.|_take_presorted|_small_sort_supported|"
    r"\.get_|_dispatch_mode|try_small_copy|_small_copy_kernel|logger|_check_|\.is_|\.has_|\.should_|"
    r"supported\b|\bsupports_|_supported$|_enabled$|get_config|get_padded|_get_|_ensure|_alloc|alloc_|"
    r"_empty|_meta$|tuned_config)",
    re.I,
)
CONTAINER_MODS = re.compile(
    r"(DecoderLayer|ForCausalLM|ForConditionalGeneration|Model$|MLP$|Block$|Attention$|AttentionBase$|Layer$|MoE$|Sequential|ModuleList|ModuleDict|"
    r"PPMissingLayer|Identity|NextN|Eagle|DSpark|Dflash|DFlash|Draft)",
)


NEXT_LAYER = re.compile(r"(\._next_layer)+")
KERNELISH = re.compile(r"gemm|moe|norm|attn|attention|quant|rope|fwd|kernel|launch|sort|topk|softmax|sparse|decode|prefill|mla|indexer|cache|mm$|bmm|matmul|linear|reduce|gate|mhc|sinkhorn|combine|swiglu|silu|act", re.I)
FN_NOISE = re.compile(r"(^ptr$|covered$|ptr_arg|tensor_arg|_as_int32|contiguous|workspace|strides?$|_shape$|_numel|_dtype$|row_major|use_prefill|_args?$|_config$|_meta$|_cfg$|_key$|cache_key|_lookup|_resolve|_select_|_pick|_choose|_wants|_can_|_need|_use_|_maybe)", re.I)


def norm_site(site):
    return NEXT_LAYER.sub("", site or "")


def norm_sig(x):
    """Module paths inside a signature lose the `_next_layer` chain too."""
    if isinstance(x, str):
        return NEXT_LAYER.sub("", x) if "._next_layer" in x else x
    if isinstance(x, list):
        return [norm_sig(e) for e in x]
    return x


def norm_profiles(profiles):
    """Fold `_next_layer` chains out of profile keys; a chain of h hops is layer + h."""
    out = {}
    for key, prof in profiles.items():
        hops = key.count("._next_layer")
        nk = NEXT_LAYER.sub("", key)
        layers = [l + hops for l in prof.get("layers") or []]
        if nk in out:
            out[nk]["layers"] = sorted(set(out[nk]["layers"]) | set(layers))
        else:
            out[nk] = dict(prof, layers=sorted(set(layers)))
    return out


def keep_fn(name):
    leaf = leaf_name(name)
    if FN_NOISE.search(leaf):
        return False
    if leaf.startswith("_") and not KERNELISH.search(leaf):
        return False
    return True


def leaf_name(name):
    parts = name.split(".")
    while parts and parts[-1] in ("default", "out", "Tensor", "int", "dim", "values"):
        parts.pop()
    return (parts[-1] if parts else name)


def classify(view, name, site):
    fam = _classify(view, leaf_name(name), site)
    if fam == "other":
        fam = _classify(view, name, site)
    return fam


INDUCTOR_FAMILIES = (
    (r"rsqrt|rms_norm|rmsnorm|layer_norm|layernorm", "norm"),
    (r"_cos_|_sin_|rope|rotary", "rope_kv"),
    (r"exp_.*sum|sum_.*exp|softmax|topk|sort", "softmax_topk"),
    (r"embedding", "embed_logits"),
)


def _classify(view, name, site):
    n = name.lower()
    s = (site or "").lower()
    if view == "moe_load":
        return "moe"
    if view == "inductor":
        # Inductor names a fused kernel after the aten ops it fuses (triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0)
        for pat, fam in INDUCTOR_FAMILIES:
            if re.search(pat, n):
                return fam
        return "other"
    if re.search(r"all_reduce|allreduce|all_gather|reduce_scatter|all_to_all|broadcast|custom_ar|quick_reduce|mori", n):
        return "comm"
    if re.search(r"moe|expert|topk_softmax|topk_gating|grouped_topk|biased_grouped|fused_topk|routing|router|select_experts|hash_topk|topk_sigmoid", n) or (
        re.search(r"\.experts\b|\.experts$|\.experts\.", s) and view in ("fn", "op", "triton", "qm")
    ):
        return "moe"
    if re.search(r"rope|rotary|kv_cache|set_kv|reshape_and_cache|kv_buffer|save_kv|cache_kv|store_kv|write_kv|kv_write|_kv_|indexer_k_cache|concat_and_cache", n):
        return "rope_kv"
    if re.search(r"l2norm|rmsnorm_gated|norm_gated|gated_rms|fused_gdn_gating", n):
        return "norm" if "norm" in n else "attention"
    if re.search(r"gated_delta|delta_rule|gdn|linear_attn|linear_attention|causal_conv|conv1d|mamba|selective_state|chunk_scaled_dot|solve_tril|chunk_local_cumsum|recurrent", n):
        return "attention"
    if view == "attn" or re.search(
        r"attention|attn|mha|flash|paged|\bmla\b|_mla|mla_|decode_attention|sparse_fwd|sparse_prefill|indexer|unified_kv|swa|"
        r"pa_|mqa|_fwd_kernel|lightning|sdpa|scaled_dot|tilelang|compress|topk_index|index_topk|fp8_paged|logits_head",
        n,
    ) and not re.search(r"norm|gemm", n):
        return "attention"
    if re.search(r"rmsnorm|rms_norm|layernorm|layer_norm|norm2d|qk_norm|qknorm|fused_add_rms|\bnorm\b|groupnorm", n) or (
        view == "mod" and re.search(r"norm", n)
    ):
        return "norm"
    if re.search(r"gemm|matmul|\bmm\b|\.mm$|bmm|linear|scaled_mm|hipb|tuned|a8w8|a16w|a4w4|afp4|fp4gemm|mxfp8_gemm|__matmul__|einsum|addmm|wvsplitk|llmm1", n) or (
        view == "qm" and re.search(r"linearmethod|linear|scheme|w8a8|fp8|mxfp4|quark|compressed", n)
    ):
        return "gemm"
    if re.search(r"quant|fp8|mxfp|fp4|e8m0|scale|dequant", n):
        return "quant"
    if re.search(r"softmax|topk|top_k|sort|argsort|sampl|top_p|min_p|multinomial|gumbel", n):
        return "softmax_topk"
    if re.search(r"embed|logits|lm_head|vocab", n) or re.search(r"embed_tokens|lm_head|logits", s):
        return "embed_logits"
    return "other"


def load_ranks(rec_dir):
    by_pid = {}
    for f in glob.glob(os.path.join(rec_dir, "rec-*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        pid = (d["meta"].get("host"), d["meta"]["pid"])
        if pid not in by_pid or d["meta"].get("flushed", 0) > by_pid[pid]["meta"].get("flushed", 0):
            by_pid[pid] = d
    ranks = {}
    for d in by_pid.values():
        r = d["meta"].get("tp_rank")
        if r is None:
            continue
        if r not in ranks or len(d["records"]) > len(ranks[r]["records"]):
            ranks[r] = d
    return ranks


def tkey(rec):
    return json.dumps(rec["k"], separators=(",", ":"))


def phase_of(k, traffic_epochs):
    epoch, tag, graph, gkey, fmode, view = k[0], k[1], k[2], k[3], k[4], k[5]
    if graph == "capture":
        return f"{tag}:{fmode}:graph"
    if epoch not in traffic_epochs:
        return None
    if tag is None and fmode is None:
        return "scheduler"
    return f"{tag}:{fmode}"


def variables(sigs):
    """Positions (paths into the nested sig) whose integer value differs across sigs."""
    def leaves(x, path=()):
        if isinstance(x, list):
            for i, e in enumerate(x):
                yield from leaves(e, path + (i,))
        else:
            yield path, x

    vals = collections.defaultdict(set)
    shapes = set()
    for s in sigs:
        lv = list(leaves(s))
        shapes.add(tuple(p for p, _ in lv))
        for p, v in lv:
            vals[p].add(json.dumps(v))
    if len(shapes) != 1:
        return None
    return [p for p, vs in vals.items() if len(vs) > 1]


def get_path(x, p):
    for i in p:
        x = x[i]
    return x


def set_path(x, p, v):
    for i in p[:-1]:
        x = x[i]
    x[p[-1]] = v


def tensors(sig):
    out = []

    def walk(x):
        if isinstance(x, list):
            if len(x) == 4 and x[0] == "T" and isinstance(x[1], list):
                out.append(x)
                return
            for e in x:
                walk(e)

    walk(sig)
    return out


def layer_span(ls):
    if not ls:
        return None
    ls = sorted(set(ls))
    return {"count": len(ls), "min": ls[0], "max": ls[-1]} if len(ls) > 3 else {"ids": ls}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-out", default=None, help="also write the rank-0 records, merged, here")
    a = ap.parse_args()

    meta = json.load(open(a.meta))
    traffic = json.load(open(os.path.join(a.records, "traffic.json")))
    traffic_epochs = {p["label"] for p in traffic["plan"]["phases"]} | {"idle-after"}
    ranks = load_ranks(a.records)
    if 0 not in ranks:
        raise SystemExit("no rank 0 records")
    r0 = ranks[0]
    recs = r0["records"]

    # rank agreement: unique (graph, gkey, view, name, site, sig) of traffic/capture records
    def opset(d):
        s = set()
        for r in d["records"]:
            k = r["k"]
            if phase_of(k, traffic_epochs) and k[5] in ("fn", "op", "triton", "qm", "attn"):
                s.add(json.dumps([k[2], k[3], k[5], k[6], k[7], k[8]]))
        return s

    base = opset(r0)
    agreement = {}
    for rk, d in sorted(ranks.items()):
        if rk == 0:
            continue
        o = opset(d)
        agreement[f"rank{rk}"] = {
            "same": len(base & o),
            "only_rank0": len(base - o),
            "only_this_rank": len(o - base),
        }

    # replays per (tag, gkey) during traffic; captured graph inventory
    replays = collections.Counter()
    merged = {}
    captured = collections.defaultdict(set)
    for r in recs:
        k = r["k"]
        if k[5] == "replay" and k[0] in traffic_epochs:
            replays[(k[1], k[3])] += r["n"]
            gk, mode, bs, ntok = k[8]
            x = r.get("x") or {}
            row = merged.setdefault((k[1], k[3], mode, bs, ntok), {
                "tag": k[1], "graph_key": k[3], "mode": mode, "raw_batch": bs, "raw_tokens": ntok,
                "replays": 0, "kv_len_hist": {}, "max_kv_len": None,
            })
            row["replays"] += r["n"]
            for hk, hv in (x.get("kv_len_hist") or {}).items():
                row["kv_len_hist"][hk] = row["kv_len_hist"].get(hk, 0) + hv
            if x.get("max_kv_len") is not None:
                row["max_kv_len"] = max(row["max_kv_len"] or 0, x["max_kv_len"])
        if k[5] == "graph" and k[6] == "capture_one":
            captured[(k[1], k[4], k[8][0])].add(k[3] or k[8][1])
    replay_rows = list(merged.values())
    for row in replay_rows:
        row["kv_len_hist"] = dict(sorted(row["kv_len_hist"].items(), key=lambda kv: int(kv[0]))) or None

    # group the op records
    groups = collections.defaultdict(list)
    dropped = collections.Counter()
    for r in recs:
        k = r["k"]
        epoch, tag, graph, gkey, fmode, view, name, site, sig = k
        hops = (site or "").count("._next_layer")
        site = norm_site(site)
        sig = norm_sig(sig)
        if view in ("batch", "replay", "graph", "moe_load"):
            continue
        ph = phase_of(k, traffic_epochs)
        if ph is None:
            dropped["startup-eager"] += r["n"]
            continue
        if view == "fn" and (NOISE.search(name) or not keep_fn(name)):
            dropped["helper-fn"] += r["n"]
            continue
        if view == "mod" and CONTAINER_MODS.search(name):
            dropped["container-module"] += r["n"]
            continue
        fam = classify(view, name, site)
        cap = graph == "capture"
        calls = r["n"] * replays.get((tag, gkey), 0) if cap else r["n"]
        groups[(fam, ph, view, name, site)].append({
            "sig": sig, "n": r["n"], "calls": calls, "gkey": gkey if cap else None,
            "layers": [l + hops for l in (r.get("layers") or [])],
        })

    families = {f: [] for f in FAMILIES}

    def structure(sig):
        def leaves(x, path=()):
            if isinstance(x, list):
                if not x:
                    yield path + ("[]",)
                for i, e in enumerate(x):
                    yield from leaves(e, path + (i,))
            else:
                yield path
        return tuple(leaves(sig))

    for (fam, ph, view, name, site), rows_all in groups.items():
        parts = collections.defaultdict(list)
        for x in rows_all:
            parts[structure(x["sig"])].append(x)
        ordered = sorted(parts.values(), key=lambda rs: -sum(x["calls"] for x in rs))
        for vi, rows in enumerate(ordered):
            sigs = [x["sig"] for x in rows]
            var = variables(sigs) if len(rows) > 1 else []
            if var is None:
                var = []
                rows = sorted(rows, key=lambda x: -x["calls"])
            layers = sorted({l for x in rows for l in x["layers"]})
            entry = {"view": view, "name": name, "site": site, "phase": ph}
            if len(ordered) > 1:
                entry["variant"] = vi
            if layers:
                entry["layers"] = layer_span(layers)
            tmpl = json.loads(json.dumps(sigs[0]))
            for i, p in enumerate(var):
                set_path(tmpl, p, f"${i}")
            entry["sig"] = tmpl
            entry["calls"] = sum(x["calls"] for x in rows)
            if var:
                vals = []
                for x in sorted(rows, key=lambda x: -x["calls"]):
                    v = {f"${i}": get_path(x["sig"], p) for i, p in enumerate(var)}
                    v["calls"] = x["calls"]
                    if x["gkey"]:
                        v["graph_key"] = x["gkey"]
                        v["calls_per_forward"] = x["n"]
                    vals.append(v)
                entry["values"] = vals
            elif rows[0]["gkey"]:
                entry["graph_key"] = rows[0]["gkey"]
                entry["calls_per_forward"] = rows[0]["n"]
            families[fam].append(entry)
    for f in families:
        families[f].sort(key=lambda e: -e["calls"])

    # MoE token load per expert (eager calls during traffic)
    moe_load = []
    for r in recs:
        k = r["k"]
        if k[5] == "moe_load" and k[0] in traffic_epochs:
            x = r.get("x") or {}
            M, kk, E = k[8]
            calls = x.get("calls", r["n"])
            moe_load.append({
                "tag": k[1], "phase": f"{k[1]}:{k[4]}", "site": norm_site(k[7]), "tokens": M, "topk": kk, "experts": E, "calls": calls,
                "mean_active_experts": round(x.get("active_experts", 0) / max(calls, 1), 2),
                "max_tokens_per_expert": x.get("max_tokens_per_expert"),
                "tokens_per_expert_hist": x.get("tokens_per_expert_hist"),
            })
    moe_load.sort(key=lambda e: -e["calls"])

    # real steps: eager extends and graph replays
    batches = collections.defaultdict(lambda: {"steps": 0})
    ext_tokens = collections.Counter()
    # per traffic phase (one server per phase in a merged capture): steps by tag|mode|graph, target tokens per
    # extend/mixed step, and requests per step
    by_epoch = collections.defaultdict(lambda: {"steps": collections.Counter(), "tokens": collections.Counter(),
                                                "requests": collections.Counter()})
    pairs = collections.Counter()
    kv_hist = collections.Counter()
    for r in recs:
        k = r["k"]
        if k[5] != "batch" or k[0] not in traffic_epochs:
            continue
        bs, ntok, graph = k[8]
        x = r.get("x") or {}
        key = f"{k[1]}|{k[6]}|{'graph' if str(graph).startswith('replay') else 'eager'}"
        b = batches[key]
        b["steps"] += x.get("steps", r["n"])
        ep = by_epoch[k[0]]
        ep["steps"][key] += x.get("steps", r["n"])
        if bs is not None and k[1] == "target":
            ep["requests"][f"{k[6]}|{bs}"] += r["n"]
        if k[6] in ("EXTEND", "MIXED", "DRAFT_EXTEND", "DRAFT_EXTEND_V2", "PREBUILT") and ntok is not None and k[1] == "target":
            ext_tokens[ntok] += r["n"]
            ep["tokens"][ntok] += r["n"]
        for pk, pv in (x.get("extend_prefix_pairs") or {}).items():
            if k[1] == "target":
                pairs[pk] += pv
        for hk, hv in (x.get("kv_len_hist") or {}).items():
            kv_hist[f"{k[1]}|{k[6]}|{hk}"] += hv
    steps = {}
    for key, b in sorted(batches.items()):
        steps[key] = b["steps"]

    def bucket(v):
        return 0 if v <= 0 else 1 << (int(v) - 1).bit_length()

    ext_hist = collections.Counter()
    for t, c in ext_tokens.items():
        ext_hist[bucket(t)] += c

    doc = {
        "schema": "shapecap.aggregate/1",
        **meta,
        "traffic": {
            "phases": traffic["phases"],
            "requests": len(traffic["requests"]),
            "failed": sum(1 for x in traffic["requests"] if not x["ok"]),
            "prompt_tokens": _stats([x.get("prompt_tokens") for x in traffic["requests"] if x.get("ok")]),
            "completion_tokens": _stats([x.get("completion_tokens") for x in traffic["requests"] if x.get("ok")]),
            "cached_tokens": _stats([x.get("cached_tokens") for x in traffic["requests"] if x.get("ok")]),
            "plan": traffic["plan"],
        },
        "capture": {
            "ranks": sorted(ranks),
            "reported_rank": 0,
            "rank_agreement": agreement,
            "records_rank0": len(recs),
            "dropped_calls": dict(dropped),
            "shim_errors": r0["meta"].get("errors"),
            "overflow": r0["meta"].get("overflow"),
        },
        "cuda_graphs": {
            "captured": [
                {"tag": t, "mode": m, "backend": b, "keys": sorted(v, key=lambda s: (len(s), s))}
                for (t, m, b), v in sorted(captured.items(), key=lambda kv: tuple(str(x) for x in kv[0]))
            ],
            "replays": sorted(replay_rows, key=lambda x: (str(x["tag"]), -x["replays"])),
        },
        "steps": steps,
        "extend_steps": {
            "target_tokens_per_step_hist_pow2": dict(sorted(ext_hist.items())),
            "target_tokens_per_step_exact": dict(sorted(ext_tokens.items())),
            "extend_len_prefix_len_pairs_pow2": dict(sorted(pairs.items(), key=lambda kv: -kv[1])),
            "kv_len_hist_pow2": dict(sorted(kv_hist.items())),
            "by_phase": {
                e: {"steps": dict(sorted(v["steps"].items())),
                    "target_tokens_per_step_exact": dict(sorted(v["tokens"].items())),
                    "target_requests_per_step": dict(sorted(v["requests"].items()))}
                for e, v in sorted(by_epoch.items())
            },
        },
        "moe_load": moe_load,
        "ops": families,
        "profiles": norm_profiles(r0.get("profiles") or {}),
    }
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=False, default=str)
    if a.raw_out:
        with open(a.raw_out, "w") as f:
            json.dump({"meta": r0["meta"], "key_fields": r0["key_fields"], "records": recs}, f, separators=(",", ":"))
    tot = {f: sum(e["calls"] for e in v) for f, v in families.items()}
    print(json.dumps({"entries": {f: len(v) for f, v in families.items()}, "calls": tot, "dropped": dict(dropped)}, indent=1))


def _stats(vals):
    vals = sorted(v for v in vals if isinstance(v, (int, float)))
    if not vals:
        return None
    def q(p):
        return vals[min(len(vals) - 1, int(p * len(vals)))]
    return {"n": len(vals), "min": vals[0], "p50": q(0.5), "p90": q(0.9), "max": vals[-1], "sum": sum(vals)}


if __name__ == "__main__":
    main()
