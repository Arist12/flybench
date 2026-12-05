#!/usr/bin/env python3
"""Fold the records of several servers of one model into one records directory for aggregate.py.

    merge_runs.py --out <dir> <label>=<records dir> [<label>=<records dir> ...]

Each server is one traffic point of a recipe (its own running limit and decode graph batches), so a graph key of one
server is not the same graph as that key of another: every graph key gets its server's label as a prefix
(`c10/FullCudaGraphBackend/...`). Eager records already differ by their epoch (the plan phase), and a key both servers
share (the idle epoch after the traffic) adds up. Per rank, each server's process that `aggregate.load_ranks` would
report becomes part of one `rec-merged-r<rank>.json`; the servers' traffic files become one `traffic.json`, whose plan
holds the phases the servers ran.
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate import load_ranks  # noqa: E402


def merge_extra(cur, extra):
    """shapecap_core._merge on finished records: dicts and counts add up, max_/min_ keys keep the extreme."""
    if extra is None:
        return cur
    if cur is None:
        return json.loads(json.dumps(extra))
    for k, v in extra.items():
        if isinstance(v, dict):
            d = cur.setdefault(k, {})
            for kk, vv in v.items():
                d[kk] = d.get(kk, 0) + vv
        elif k.startswith("max_"):
            cur[k] = max(cur.get(k, v), v)
        elif k.startswith("min_"):
            cur[k] = min(cur.get(k, v), v)
        else:
            cur[k] = cur.get(k, 0) + v
    return cur


def relabel(k, label):
    k = list(k)
    if k[3] is not None:
        k[3] = f"{label}/{k[3]}"
    if k[5] == "graph" and k[6] == "capture_one" and k[3] is None and isinstance(k[8], list) and len(k[8]) > 1:
        k[8] = [k[8][0], f"{label}/{k[8][1]}"]
    return k


def traffic_file(records):
    path = os.path.join(records, "traffic.json")
    if os.path.isfile(path):
        return path
    found = sorted(glob.glob(os.path.join(records, "traffic-*.json")), key=os.path.getmtime)
    if not found:
        raise SystemExit(f"{records}: no traffic file")
    return found[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+", help="<label>=<records dir>")
    a = ap.parse_args()
    runs = [r.split("=", 1) for r in a.runs]
    os.makedirs(a.out, exist_ok=True)

    loaded = {label: load_ranks(path) for label, path in runs}
    ranks = sorted(set.intersection(*(set(r) for r in loaded.values())))
    if 0 not in ranks:
        raise SystemExit("rank 0 is missing from a run")
    for rank in ranks:
        merged, profiles, errors, overflow, sources = {}, {}, {}, 0, {}
        for label, _ in runs:
            d = loaded[label][rank]
            sources[label] = {k: d["meta"].get(k) for k in ("host", "pid", "role", "started", "flushed", "keys")}
            for where, n in (d["meta"].get("errors") or {}).items():
                errors[where] = errors.get(where, 0) + n
            overflow += d["meta"].get("overflow") or 0
            for rec in d["records"]:
                k = relabel(rec["k"], label)
                key = json.dumps(k, separators=(",", ":"))
                cur = merged.get(key)
                if cur is None:
                    merged[key] = {"k": k, "n": rec["n"], "x": merge_extra(None, rec.get("x")),
                                   "layers": sorted(set(rec.get("layers") or [])) or None}
                else:
                    cur["n"] += rec["n"]
                    cur["x"] = merge_extra(cur["x"], rec.get("x"))
                    layers = set(cur["layers"] or []) | set(rec.get("layers") or [])
                    cur["layers"] = sorted(layers) or None
            for name, prof in (d.get("profiles") or {}).items():
                if name in profiles:
                    profiles[name]["layers"] = sorted(set(profiles[name].get("layers") or []) | set(prof.get("layers") or []))
                else:
                    profiles[name] = prof
        first = loaded[runs[0][0]][rank]
        meta = dict(first["meta"], pid=f"merged-r{rank}", errors=errors, overflow=overflow, keys=len(merged),
                    merged_from=sources)
        with open(os.path.join(a.out, f"rec-merged-r{rank}.json"), "w") as f:
            json.dump({"meta": meta, "key_fields": first["key_fields"], "records": list(merged.values()),
                       "profiles": profiles}, f, separators=(",", ":"))

    plan_phases, phases, requests, spans, engines = [], [], [], {}, set()
    note = None
    for label, path in runs:
        t = json.load(open(traffic_file(path)))
        ran = {p["label"] for p in t["phases"]}
        plan_phases += [p for p in t["plan"]["phases"] if p["label"] in ran]
        phases += t["phases"]
        requests += t["requests"]
        note = note or t["plan"].get("note")
        engines.add(t.get("engine") or "sglang")
        spans[label] = {"started": t.get("started"), "finished": t.get("finished"), "phases": sorted(ran)}
    traffic = {"plan": {"note": note, "phases": plan_phases}, "phases": phases, "requests": requests,
               "engine": "/".join(sorted(engines)), "prompts": "token ids", "runs": spans}
    with open(os.path.join(a.out, "traffic.json"), "w") as f:
        json.dump(traffic, f, indent=1)
    print(json.dumps({"ranks": ranks, "runs": [label for label, _ in runs], "requests": len(requests)}))


if __name__ == "__main__":
    main()
