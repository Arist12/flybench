"""Read trace_path.py's rocprofv3 kernel traces: per side and point, what each timed call dispatched.

usage: trace_path_read.py [--report <json>] <side>=<doc.json>:<kernel_trace.csv> ...
Windows lie between two spin_kernel markers; the first holds one flush alone, which defines the flush (it must be one
reduction kernel, behind at most one fill of its 0-d sink: flush.py's torch.sum is a fill and a reduce on the GPU). Inside each point's window the dispatches must be, --calls times over, one flush followed by
one call, nothing after the last call; a call is the run of non-flush dispatches between two flushes, and every call
must dispatch the same kernel sequence. The bar must be one dispatch of one kernel per call. The candidate's calls may
be several dispatches, but every kernel they dispatch must be one its process compiled from a module under /cand (the
document's compile records; a trailing `_<n>` of a symbol is ignored), and no kernel may have been compiled from a
module outside /cand. A call's span is its first dispatch's start to its last dispatch's end (FlyBench's span).
Exits 1 if any window or side fails.
"""
import argparse
import csv
import json
import re
import statistics
import sys

CAND = "/cand"


def norm(name):
    return re.sub(r"_\d+$", "", name)


def windows(rows):
    marks = [i for i, r in enumerate(rows) if "spin_kernel" in r["Kernel_Name"]]
    return [rows[marks[j] + 1:marks[j + 1]] for j in range(0, len(marks) - 1, 2)], len(marks)


def read_side(side, doc, rows):
    """Returns (report for this side, failures)."""
    fails = []
    wins, n_marks = windows(rows)
    labels = doc.get("windows") or []
    if labels[:1] != ["flush"] or [w for w in labels[1:]] != [p["id"] for p in doc["points"]] \
            or len(wins) != len(labels) or n_marks != 2 * len(labels):
        return {}, [f"{side}: {n_marks} markers for the windows {labels}"]
    fence = tuple(r["Kernel_Name"] for r in wins[0])
    # flush.py's torch.sum into a 0-d sink: one reduction kernel, behind one fill of the sink (a memset that writes
    # bytes and hides no kernel)
    flush_ok = (len(fence) == 2 and "fillBuffer" in fence[0] and "reduce_kernel" in fence[1]) or (
        len(fence) == 1 and "reduce_kernel" in fence[0])
    if not flush_ok:
        fails.append(f"{side}: the flush window holds {len(fence)} dispatches {[f[:60] for f in fence]}, "
                     "not a reduction (behind at most one fill)")
    allowed, outside = set(), []
    if side == "candidate":
        for c in doc.get("compiled") or []:
            inside = str(c.get("module_file") or "").startswith(CAND + "/")
            (allowed.update(norm(k) for k in c.get("kernels") or []) if inside else outside.append(c))
        if outside:
            fails.append(f"{side}: kernels compiled from outside {CAND}: "
                         f"{[(c.get('module'), c.get('kernels')) for c in outside][:4]}")
        if not allowed:
            fails.append(f"{side}: no kernel compiled from {CAND}")
    report = {"flush_dispatches": len(fence), "flush": list(fence), "flush_ok": flush_ok, "points": {}}
    for win, p in zip(wins[1:], doc["points"]):
        calls, cur, pre, ok = [], None, [], True
        seq = []  # alternating ("flush", n) / ("call", dispatches)
        for r in win:
            name = r["Kernel_Name"]
            if name in fence:
                if cur is not None:
                    calls.append(cur)
                    cur = None
                pre.append(name)
            else:
                if cur is None:
                    seq.append(tuple(pre))
                    pre = []
                    cur = []
                cur.append(r)
        if cur is not None:
            calls.append(cur)
        trailing = pre  # flush dispatches after the last call
        names = [tuple(r["Kernel_Name"] for r in c) for c in calls]
        why = []
        if len(calls) != doc["calls"]:
            why.append(f"{len(calls)} calls, want {doc['calls']}")
        if any(s != fence for s in seq):
            why.append("a call not behind exactly one flush")
        if trailing:
            why.append(f"{len(trailing)} dispatches after the last call")
        if len(set(names)) != 1:
            why.append(f"{len(set(names))} different call sequences")
        if side == "bar" and any(len(n) != 1 for n in names):
            why.append("a bar call is not one dispatch")
        if side == "candidate":
            foreign = sorted({k for n in names for k in n if norm(k) not in allowed})
            if foreign:
                why.append(f"kernels not compiled from {CAND}: {[k[:80] for k in foreign[:4]]}")
        spans = [(int(c[-1]["End_Timestamp"]) - int(c[0]["Start_Timestamp"])) / 1000 for c in calls]
        ok = not why
        report["points"][p["id"]] = {"ok": ok, "why": why, "calls": len(calls),
                                     "call_kernels": list(names[0]) if names else [],
                                     "dispatches_per_call": sorted({len(n) for n in names}),
                                     "span_us_mean": round(statistics.fmean(spans), 3) if spans else None,
                                     "span_us_median": round(statistics.median(spans), 3) if spans else None}
        if not ok:
            fails.append(f"{side} {p['id']}: {'; '.join(why)}")
    report["entry_file"] = doc.get("entry_file")
    report["candidate"] = doc.get("candidate")
    report["compiled_from_candidate"] = sorted(allowed)
    return report, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="trace_path_report.json")
    ap.add_argument("traces", nargs="+")
    args = ap.parse_args()
    fails, report = [], {}
    for arg in args.traces:
        side, rest = arg.split("=", 1)
        doc_path, csv_path = rest.split(":", 1)
        try:
            doc = json.loads([line for line in open(doc_path) if line.startswith("{")][-1])
            rows = sorted(csv.DictReader(open(csv_path)), key=lambda r: int(r["Start_Timestamp"]))
        except Exception as e:  # noqa: BLE001
            fails.append(f"{side}: unreadable ({type(e).__name__}: {e})"[:200])
            continue
        if doc.get("side") != side:
            fails.append(f"{side}: the document's side is {doc.get('side')!r}")
            continue
        report[side], f = read_side(side, doc, rows)
        fails += f
    for side, r in report.items():
        for pid, pr in r.get("points", {}).items():
            print(f"{side:9s} {pid}: ok={pr['ok']} calls={pr['calls']} dispatches/call={pr['dispatches_per_call']} "
                  f"kernels={[k[:60] for k in pr['call_kernels']]} span mean {pr['span_us_mean']} median "
                  f"{pr['span_us_median']} {pr['why']}")
        print(f"{side:9s} flush: {r.get('flush_dispatches')} dispatch(es) {[k[:60] for k in r.get('flush', [])]}")
    report["fails"] = fails
    json.dump(report, open(args.report, "w"), indent=1)
    for f in fails:
        print("FAIL", f)
    print("RESULT:", "PASS" if not fails else f"FAIL ({len(fails)})")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
