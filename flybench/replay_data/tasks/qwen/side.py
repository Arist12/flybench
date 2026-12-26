"""One process of the 0.3.0 task FP8 per-token x per-channel bpreshuffle GEMM (Qwen3.8-Flash-Next SGLang TP1 EP1),
run inside the deployment image, one clean container each.

--side bar        the deployed aiter 581579ab5 (the image's); /cand is not mounted and nothing from it is imported
--side candidate  the candidate package `rc_aiter_flydsl` from /cand (mounted read-only; the default is the kit's
                  starter, the deployed source unchanged). A FlyDSL compile hook, installed before the candidate is
                  imported, records which module compiled each kernel. The process saves every output it produced for
                  a check (--save, the only writable mount) so check.py can judge them without it.
Both sides run the same entry, `run_gemm_a8w8_bpreshuffle_8wave(XQ, WQ_16x16, x_scale, w_scale, Out, kernel_name)`
(task_base.call), with the kernel name the deployment's tuned table gives each point (looked up in this process and
recorded), on the same inputs: the task generator (`task_base.make_inputs`), production's operands
(`task_base.production_operands`, the weight preshuffled 16x16), the task reference and its bound at
rtol = atol = 0.01.
Correctness here: every seed in --check-seeds, the untimed sparse layout probe, and every timed call (see `timed`).
Timing boundary (both sides): per call, the output is filled with NaN, then FlyBench's flush (`flush.py`), then CUDA
events bracket the entry call only; calls repeat on one input set until the standard error over the mean is below 0.1%
(at least 3, at most 1000 calls, 50 s of kernel time, 120 s of wall time). Prints one JSON document (schema 3).
"""
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CAND = "/cand"
TOL = {"rtol": 0.01, "atol": 0.01}
SCHEMA = 3


def check(out, ref, bnd):
    """The task check: every element finite and within the bound."""
    got = out.float()
    diff = (got - ref.float()).abs()
    finite = got.isfinite()
    ratio = diff / bnd.clamp_min(1e-30)
    ratio = ratio.masked_fill(~finite, float("inf"))
    return {"ok": bool(((diff <= bnd) & finite).all()), "worst": float(ratio.max()),
            "n_bad": int(((diff > bnd) | ~finite).sum())}


def timed(call, out, flush, ref, bnd, timer, sync, monotonic=time.monotonic, equal=None, max_calls=1000):
    """Time `call()` into `out`. Before every timed call the output is filled with NaN (outside the bracket, before the
    flush), so a call that writes nothing, or only part of it, leaves NaN behind. The first timed result is checked
    against the reference and kept; every later result must equal it bit for bit, or it is checked again (a result
    may legitimately vary within the tolerance). Returns (record, first validated output, failure or None); a failed
    check ends the loop at once. `timer()` returns a pair (start, stop) whose stop() gives the bracketed microseconds;
    the parameters are injected so cpu_check.py can run this loop on the CPU."""
    equal = equal or (lambda a, b: bool((a == b).all()))
    for _ in range(3):
        call()
    sync()
    samples, kernel_s, t0, stop = [], 0.0, monotonic(), "max_calls"
    validated, first, rechecks, check_s, failure = None, None, 0, 0.0, None
    while len(samples) < max_calls:
        out.fill_(float("nan"))
        flush()
        start, stop_fn = timer()
        start()
        call()
        us = stop_fn()
        samples.append(us)
        kernel_s += us * 1e-6
        c0 = monotonic()
        if validated is None:
            first = check(out, ref, bnd)
            if not first["ok"]:
                failure = {"call": len(samples), "check": first}
                break
            validated = out.clone()
        elif not equal(out, validated):
            rechecks += 1
            c = check(out, ref, bnd)
            if not c["ok"]:
                failure = {"call": len(samples), "check": c}
                break
        check_s += monotonic() - c0
        if len(samples) >= 3:
            mean = statistics.fmean(samples)
            se = statistics.stdev(samples) / math.sqrt(len(samples))
            stop = ("se" if se / mean < 1e-3 else "kernel_s" if kernel_s > 50
                    else "wall_s" if monotonic() - t0 > 120 else None)
            if stop:
                break
            stop = "max_calls"
    n = len(samples)
    mean = statistics.fmean(samples)
    rec = {"n": n, "mean_us": round(mean, 3), "median_us": round(statistics.median(samples), 3),
           "rel_se": round(statistics.stdev(samples) / math.sqrt(n) / mean, 5) if n > 1 else None,
           "stop_reason": None if failure else stop, "kernel_s": kernel_s, "wall_s": monotonic() - t0,
           "validation": {"first": first, "rechecks": rechecks, "check_wall_s": check_s, "failure": failure}}
    return rec, validated, failure


def tree_digest(root):
    """sha256 of every file under root (sorted paths, bytecode caches skipped) and of the list."""
    files = {}
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for name in sorted(names):
            if name.endswith(".pyc"):
                continue
            path = os.path.join(d, name)
            files[os.path.relpath(path, root)] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    listing = "".join(f"{k} {v}\n" for k, v in sorted(files.items()))
    return {"files": len(files), "tree_sha256": hashlib.sha256(listing.encode()).hexdigest()}


COMPILED = []


def install_compile_hook():
    """Record every FlyDSL compile in this process: the jit function's module and file and the kernel names its IR
    defines (gpu.func symbols). FlyDSL's disk cache is off (the replay launcher), so every kernel this process runs is compiled
    here and shows up."""
    import flydsl.compiler.jit_function as jf

    state = threading.local()
    orig_call = jf.JitFunction._compile_or_execute
    orig_compile = jf.MlirCompiler.compile

    def compile_or_execute(self, *a, **k):
        prev = getattr(state, "jit", None)
        func = getattr(self, "func", None)
        code = getattr(func, "__code__", None)
        state.jit = (getattr(func, "__module__", None), getattr(code, "co_filename", None),
                     getattr(func, "__name__", None))
        try:
            return orig_call(self, *a, **k)
        finally:
            state.jit = prev

    def compile_(source_ir, *a, **k):
        module, filename, name = getattr(state, "jit", None) or (None, None, None)
        mod = sys.modules.get(module) if module else None
        # FlyDSL 0.4.2 hands the compiler an ir.Module, later versions its text.
        text = source_ir if isinstance(source_ir, str) else source_ir.operation.get_asm()
        COMPILED.append({"module": module, "module_file": getattr(mod, "__file__", None), "code_file": filename,
                         "jit": name, "kernels": sorted(set(re.findall(r'gpu\.func @"?([A-Za-z0-9_.$]+)', text)))})
        return orig_compile(source_ir, *a, **k)

    jf.JitFunction._compile_or_execute = compile_or_execute
    jf.MlirCompiler.compile = compile_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=("bar", "candidate"), required=True)
    ap.add_argument("--task", default=os.path.join(HERE, "task.json"))
    ap.add_argument("--check-seeds", default="1,2,3")
    ap.add_argument("--time-seed", type=int, default=11)
    ap.add_argument("--run-name", required=True, help="bar-1, candidate-1 or bar-2 (the replay launcher passes it)")
    ap.add_argument("--save", default=None, help="candidate: directory for the outputs check.py judges")
    args = ap.parse_args()
    started = time.time()

    sys.path.insert(0, HERE)
    import torch

    import task_base as tb
    from flush import SPEC as FLUSH_SPEC, make_flush

    import importlib

    if args.side == "bar":
        if os.path.exists(CAND) or any(m.startswith(tb.CAND_PACKAGE) for m in sys.modules):
            raise SystemExit("the bar process must not see a candidate")
        entry = importlib.import_module(tb.DEPLOYED_ENTRY)
    else:
        install_compile_hook()
        sys.path.insert(0, CAND)
        entry = importlib.import_module(tb.CAND_ENTRY)
        if not os.path.realpath(entry.__file__).startswith(CAND + os.sep):
            raise SystemExit(f"the candidate entry {entry.__file__} is not under {CAND}")
        if not args.save:
            raise SystemExit("--save is required for the candidate")

    task = json.load(open(args.task))
    dev = torch.device("cuda", 0)
    seeds = [int(s) for s in args.check_seeds.split(",")]

    def operands(shape, seed):
        inputs = tb.make_inputs(shape, seed, dev)
        ref = tb.reference(inputs, shape)["c"]
        bnd = tb.bound("c", ref, TOL, inputs, shape)
        return dict(**tb.production_operands(inputs, shape), ref=ref, bound=bnd)

    def call(op, out, name):
        tb.call(entry, op, out, name)

    def tuned_kernel(M, N, K):
        """The kernel name the image's tuned table gives this call (what production's dispatch would run)."""
        from aiter.ops.gemm_op_a8w8 import get_GEMM_config_with_quant_type
        from aiter.utility import dtypes
        row = get_GEMM_config_with_quant_type(M, N, K, dtypes.fp8)
        return None if row is None else str(row.get("kernelName"))

    def save(t, rel):
        if args.side == "candidate":
            path = os.path.join(args.save, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(t.detach().cpu(), path)

    def sparse(M, N, K, name, pid):
        """Untimed layout probe (task_base.sparse_operands): expected out[M-1, 31:33] = SPARSE_EXPECT, zero elsewhere."""
        op = tb.sparse_operands(M, N, K, dev)
        out = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device=dev)
        call(op, out, name)
        torch.cuda.synchronize()
        save(out, f"{pid}/sparse.pt")
        got = [float(out[M - 1, 31]), float(out[M - 1, 32])]
        rest = out.float().clone()
        rest[M - 1, 31] = 0
        rest[M - 1, 32] = 0
        return {"got": got, "nonzero_elsewhere": int((rest != 0).sum()), "nan": int(torch.isnan(rest).sum()),
                "ok": got == tb.SPARSE_EXPECT and int((rest != 0).sum()) == 0}

    def cuda_timer():
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        def stop():
            e1.record()
            torch.cuda.synchronize()
            return e0.elapsed_time(e1) * 1000.0
        return e0.record, stop

    import importlib.metadata as md
    flush, _buffer, _sink = make_flush(torch, dev)
    doc = {"schema": SCHEMA, "run_name": args.run_name, "started_unix": started, "side": args.side,
           "check_seeds": seeds, "time_seed": args.time_seed, "flush": FLUSH_SPEC, "entry_file": entry.__file__,
           "flydsl": md.version("flydsl"), "aiter": md.version("amd-aiter"), "torch": torch.__version__,
           "arch": torch.cuda.get_device_properties(0).gcnArchName,
           "env": {k: os.environ.get(k) for k in ("AITER_FLYDSL_AOT_CACHE", "FLYDSL_RUNTIME_ENABLE_CACHE", "HOME")},
           "points": []}
    if args.side == "candidate":
        doc["candidate"] = {"root": CAND, **tree_digest(CAND)}
    failed = False
    for p in task["points"]:
        shape = {"M": p["M"], "N": p["N"], "K": p["K"], "dtype": task["dtype"]}
        name, pid = p["kernel"], p["id"]
        rec = {"id": pid, "kernel": name, "tuned_kernel": tuned_kernel(p["M"], p["N"], p["K"])}
        t0 = time.time()
        first = operands(shape, seeds[0])
        out = torch.empty(p["M"], p["N"], dtype=torch.bfloat16, device=dev)
        call(first, out, name)
        torch.cuda.synchronize()
        rec["first_call_s"] = round(time.time() - t0, 2)
        rec["checks"] = {}
        for seed in seeds:
            op = operands(shape, seed)
            out = torch.full((p["M"], p["N"]), float("nan"), dtype=torch.bfloat16, device=dev)
            call(op, out, name)
            torch.cuda.synchronize()
            save(out, f"{pid}/seed{seed}.pt")
            rec["checks"][str(seed)] = check(out, op["ref"], op["bound"])
        rec["sparse"] = sparse(p["M"], p["N"], p["K"], name, pid)
        op = operands(shape, args.time_seed)
        out = torch.empty(p["M"], p["N"], dtype=torch.bfloat16, device=dev)
        rec["timing"], validated, failure = timed(
            lambda: call(op, out, name), out, flush, op["ref"], op["bound"], cuda_timer, torch.cuda.synchronize,
            equal=torch.equal)
        if validated is not None:
            save(validated, f"{pid}/timed_first.pt")
        save(out, f"{pid}/timed_last.pt")
        rec["timed_output_check"] = check(out, op["ref"], op["bound"])
        doc["points"].append(rec)
        if failure:
            failed = True
            break
    if args.side == "candidate":
        doc["compiled"] = COMPILED
    print(json.dumps(doc), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
