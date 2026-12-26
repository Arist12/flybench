"""Path check of the 0.3.0 task with torch.profiler (one side per process).

This variant of trace_path.py records the windows with torch.profiler (Kineto, in process)
and writes their kernel dispatches as <--out>/kernel_trace.csv with rocprofv3's column names (Kernel_Name,
Start_Timestamp, End_Timestamp in ns), which trace_path_read.py reads unchanged. Run inside the deployment image with
the replay launcher's isolation, as
    python3 /rc/trace_path_torch.py --side bar|candidate --out <dir>
The candidate side imports `rc_aiter_flydsl` from /cand behind side.py's FlyDSL compile hook and reports every kernel
this process compiled and the module that compiled it. Per point: 3 untimed warmup calls, then --calls calls on
side.py's timing inputs, each right behind the same flush as side.py's timed loop (flush.py); a spin_kernel marker
opens and closes each point's window. Before the points, one window holds one flush alone (as FlyBench's first fence
does), so the trace shows what a flush is. trace_path_read.py reads the trace afterwards. Prints one JSON document.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=("bar", "candidate"), required=True)
    ap.add_argument("--task", default=os.path.join(HERE, "task.json"))
    ap.add_argument("--calls", type=int, default=20)
    ap.add_argument("--time-seed", type=int, default=11)
    ap.add_argument("--out", required=True, help="directory for kernel_trace.csv")
    args = ap.parse_args()
    sys.path.insert(0, HERE)
    import torch

    import side
    import task_base as tb
    from flush import make_flush

    import importlib

    if args.side == "bar":
        if os.path.exists(side.CAND) or any(m.startswith(tb.CAND_PACKAGE) for m in sys.modules):
            raise SystemExit("the bar process must not see a candidate")
        entry = importlib.import_module(tb.DEPLOYED_ENTRY)
    else:
        side.install_compile_hook()
        sys.path.insert(0, side.CAND)
        entry = importlib.import_module(tb.CAND_ENTRY)
        if not os.path.realpath(entry.__file__).startswith(side.CAND + os.sep):
            raise SystemExit(f"the candidate entry {entry.__file__} is not under {side.CAND}")

    task = json.load(open(args.task))
    dev = torch.device("cuda", 0)
    flush, _buffer, _sink = make_flush(torch, dev)
    doc = {"side": args.side, "entry_file": entry.__file__, "calls": args.calls, "windows": ["flush"], "points": []}
    if args.side == "candidate":
        doc["candidate"] = {"root": side.CAND, **side.tree_digest(side.CAND)}
    from torch.profiler import ProfilerActivity, profile

    # Warm both shapes outside the profiler. Keep each point's inputs live
    # so its traced calls reuse exactly the operands passed to its warmups.
    prepared = []
    for p in task["points"]:
        shape = {"M": p["M"], "N": p["N"], "K": p["K"], "dtype": task["dtype"]}
        op = tb.production_operands(tb.make_inputs(shape, args.time_seed, dev), shape)
        out = torch.empty(p["M"], p["N"], dtype=torch.bfloat16, device=dev)
        for _ in range(3):
            tb.call(entry, op, out, p["kernel"])
        torch.cuda.synchronize()
        prepared.append((p, op, out))

    def marker():
        torch.cuda.synchronize()
        torch.cuda._sleep(1000)
        torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        marker()
        flush()
        marker()
        for p, op, out in prepared:
            marker()
            for _ in range(args.calls):
                flush()
                tb.call(entry, op, out, p["kernel"])
                torch.cuda.synchronize()
            marker()
            doc["points"].append({"id": p["id"], "kernel": p["kernel"]})
            doc["windows"].append(p["id"])
    doc["warmups_before_profile"] = 3
    doc["sync_after_each_call"] = True
    import csv

    rows = []
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CUDA or e.name.startswith(("Memcpy", "Memset")):
            continue
        rows.append((int(round(e.time_range.start * 1000)), int(round(e.time_range.end * 1000)), e.name))
    rows.sort()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "kernel_trace.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kernel_Name", "Start_Timestamp", "End_Timestamp"])
        for start, end, name in rows:
            w.writerow([name, start, end])
    doc["tracer"] = "torch.profiler"
    if args.side == "candidate":
        doc["compiled"] = side.COMPILED
    print(json.dumps(doc), flush=True)


if __name__ == "__main__":
    main()
