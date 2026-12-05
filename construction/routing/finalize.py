"""finalize.py <routing.json> <run>=<extract report.json> ... [--set key.path=value ...] [--zerocheck <run>=<file>]:
adds per-run recorder checks (extract.py's reports: passes, rank agreement, tokens x top-k check) as `recorder_checks`,
the monokernel visibility table (zerocheck.py) and fills placeholders in `source`."""

import json
import sys

path = sys.argv[1]
d = json.load(open(path))
checks, sets, zc = {}, [], {}
args = sys.argv[2:]
i = 0
while i < len(args):
    a = args[i]
    if a == "--set":
        sets.append(args[i + 1]); i += 2; continue
    if a == "--zerocheck":
        k, f = args[i + 1].split("=", 1); zc[k] = open(f).read().strip().splitlines(); i += 2; continue
    k, f = a.split("=", 1)
    r = json.load(open(f))
    ra = r.get("rank_agreement", {})
    checks[k] = {
        "records_rank0": r["passes"], "files": r["files"], "modes": r["modes"],
        "zero_count_passes": r["zero_passes_by_mode"],
        "passes_with_sum_tokens_x_topk": r["nonzero_passes_with_sum_eq_tokens_x_topk"],
        "passes_with_other_sum": r["nonzero_passes_with_other_sum"],
        "rank_agreement": {"ranks_compared": sorted(int(x) for x in ra),
                           "records_compared": sum(v["compared"] for v in ra.values()),
                           "identical": sum(v["same"] for v in ra.values()),
                           "different": sum(v["different"] for v in ra.values()),
                           "different_by_kind": r.get("rank_differences_by_kind", {})},
    }
    i += 1
if checks:
    d["recorder_checks"] = checks
if zc:
    d["monokernel_visibility"] = zc
for s in sets:
    key, val = s.split("=", 1)
    t = d
    parts = key.split(".")
    for p in parts[:-1]:
        t = t[p]
    t[parts[-1]] = val
json.dump(d, open(path, "w"), separators=(",", ":"))
print(json.dumps(checks, indent=1)[:2500])
