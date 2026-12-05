"""The served-routing table the MoE records draw from, from profiles.py's output.

usage: python3 served_table.py <out.json> <model>=<profiles.json>:<rows per request> ...

Per model: experts, top-k, and per phase the entries of profiles.py (prefill by token bucket, decode by exact
token count, here also as requests = tokens / rows per request), each profile (a step's per-expert rows over the
mean expert's, busiest first, averaged over passes and MoE layers) with its trailing zeros dropped.
"""

import json
import sys

out, *models = sys.argv[1:]
table = {"schema": "shapecap.served-routing/1",
         "source": "profiles/*.json from tools/profiles.py on each run's npz",
         "models": {}}
for item in models:
    name, rest = item.split("=", 1)
    path, rows = rest.rsplit(":", 1)
    data = json.load(open(path))
    entry = {"experts": data["experts"], "topk": data["topk"], "moe_layers": data["moe_layers"],
             "rows_per_request": int(rows)}
    for phase, entries in data["phases"].items():
        kept = []
        for e in entries:
            profile = list(e["profile"])
            while profile and profile[-1] == 0:
                profile.pop()
            row = {"tokens": e["tokens"], "median_tokens": e["median_tokens"], "passes": e["passes"],
                   "active_mean": e["active_mean"],
                   "max_over_mean": e["max_over_mean_mean"], "profile": profile}
            if phase == "decode":
                row["requests"] = e["tokens"][0] // int(rows)
            kept.append(row)
        entry[phase] = kept
    table["models"][name] = entry
with open(out, "w") as f:
    json.dump(table, f, separators=(",", ":"))
    f.write("\n")
