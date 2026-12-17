#!/usr/bin/env python3
"""Container-side live-kernel CI runner (one FlyDSL release x one kernel x one production shape).

Runs the FlyDSL kernel source at the version under test, at a flybench production shape, and records:
strict whole-output correctness over many calls on fresh inputs, compile time, host time, GPU time with
an A/A repeat, ISA statistics (VGPR/spills/LDS/instrs) from FLYDSL_DEBUG_DUMP_ASM dumps, compiler
warnings from the process log, and the dispatched kernel symbols.

Exit 0 when the runner itself completed (correctness failures are data, in result.json).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True, help="adapter module name (live/<kernel>.py)")
    ap.add_argument("--spec", required=True, help="JSON file with one kernel/shape spec")
    ap.add_argument("--src", default="/opt/flybench/src", help="flybench source tree (task inventory)")
    ap.add_argument("--tree", default="/out/tree", help="FlyDSL source tree at the version under test")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--version", default=os.environ.get("FLYBENCH_FLYDSL_VERSION", "unknown"))
    ap.add_argument("--commit", default=os.environ.get("FLYBENCH_FLYDSL_COMMIT", "unknown"))
    ap.add_argument("--calls", type=int, default=0, help="override correctness calls")
    ap.add_argument("--timed", type=int, default=30, help="GPU-timed calls per A/A round")
    ap.add_argument("--host-n", type=int, default=20, help="host-time calls")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--no-contention", action="store_true")
    ap.add_argument("--probe-only", action="store_true", help="compile + one call only (for a profiler probe)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(a.spec).read_text())
    spec = {**spec, **{k: v for k, v in spec.items() if k not in ("calls",)}}
    dump_dir = out / "isa"
    dump_dir.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
    os.environ["FLYDSL_DUMP_DIR"] = str(dump_dir)
    os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
    os.environ.pop("FLYDSL_RUNTIME_RUN_ONLY", None)

    sys.path.insert(0, str(HERE))
    sys.path.insert(0, a.tree)

    result = {
        "kernel": spec.get("kernel", a.kernel),
        "adapter": a.kernel,
        "version": a.version,
        "commit": a.commit,
        "shape_id": spec.get("id"),
        "spec": spec,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "error": None,
    }
    t_start = time.time()
    try:
        import torch
        from live import common

        adapter = importlib.import_module(f"live.{a.kernel}")
        case = adapter.build(a.src, a.tree, spec)
        result["meta"] = getattr(case, "meta", {})

        # ---- compile --------------------------------------------------------
        t0 = time.perf_counter()
        try:
            compile_s = case.compile()
            result["compile_s"] = float(compile_s)
            result["compile_ok"] = True
        except Exception as exc:  # noqa: BLE001
            result["compile_s"] = time.perf_counter() - t0
            result["compile_ok"] = False
            result["error"] = f"compile failed: {type(exc).__name__}: {exc}"
            result["traceback"] = traceback.format_exc()[-4000:]
            raise SystemExit(0) if a.probe_only else RuntimeError(result["error"])

        if getattr(case, "probe", False):
            # compile-only probe (no GPU): record the compiled ISA and the process log
            result["isa"] = getattr(case, "isa_rows", [])
            result["dispatch_symbols"] = sorted({x.get("kernel") for x in result["isa"] if x.get("kernel")})
            log_path = out / "run.log"
            result["warnings"] = common.scan_warnings(log_path.read_text(errors="replace")) if log_path.exists() else []
            result["wall_s"] = time.time() - t_start
            (out / "result.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
            print(json.dumps({k: result.get(k) for k in ("kernel", "version", "compile_s", "isa", "warnings")},
                             default=str))
            return 0

        if a.probe_only:
            case.new_inputs(a.seed)
            case.call()
            torch.cuda.synchronize()
            result["probe_only"] = True
            (out / "probe.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
            return 0

        # ---- contention -----------------------------------------------------
        hog = None
        ctype = getattr(case, "contention", None)
        if a.no_contention:
            ctype = None
        if ctype == "lds":
            try:
                hog = common.make_lds_hog()
            except Exception as exc:  # noqa: BLE001
                result["contention_error"] = f"lds hog unavailable: {type(exc).__name__}: {exc}"
                ctype = None
        hbm = None
        if ctype == "hbm":
            try:
                hbm = common.HbmTraffic(gib=2.0, streams=2)
                hbm.start()
            except Exception as exc:  # noqa: BLE001
                result["contention_error"] = f"hbm traffic unavailable: {type(exc).__name__}: {exc}"
                ctype = None
        result["contention"] = ctype

        flush = None
        flush_out = None
        flush_mb = int(getattr(case, "flush_mb", 0) or 0)
        if flush_mb > 0:
            flush = torch.ones(int(flush_mb) << 18, dtype=torch.float32, device="cuda")
            flush_out = torch.empty((), dtype=torch.float32, device="cuda")

        def do_flush():
            if flush is not None:
                torch.sum(flush, dim=0, dtype=torch.float32, out=flush_out)

        # ---- correctness: fresh inputs, whole output, many calls -------------
        reps = max(1, int(getattr(case, "reps", 1) or 1))
        calls = int(a.calls) if a.calls else int(spec.get("calls", 100))
        base_seed = int(a.seed)
        checked = failed = input_sets = 0
        worst = 0.0
        max_abs = 0.0
        first_failure = None
        for i in range(calls):
            if i % reps == 0:
                case.new_inputs(base_seed + (i // reps) * 7919)
                input_sets += 1
            if hog is not None:
                hog()
            do_flush()
            case.call()
            torch.cuda.synchronize()
            nb, w, ma = case.check()
            checked += 1
            worst = max(worst, float(w))
            max_abs = max(max_abs, float(ma))
            if nb:
                failed += 1
                if first_failure is None:
                    first_failure = {"call": i, "bad_elements": int(nb), "worst": float(w), "max_abs": float(ma)}
        result.update({
            "calls_checked": checked,
            "calls_failed": failed,
            "input_sets": input_sets,
            "reps": reps,
            "worst": worst,
            "max_abs": max_abs,
            "first_failure": first_failure,
        })

        # ---- host time ------------------------------------------------------
        case.new_inputs(base_seed)
        host = common.measure_host_us(case.call, int(a.host_n))
        result["host_us"] = {
            "median": common.median(host),
            "min": min(host),
            "max": max(host),
            "n": len(host),
        }

        # ---- GPU time, A/A (event span + profiler kernel duration) ----------
        timed = int(a.timed)
        round_a = common.measure_gpu_us(case.call, timed, flush, flush_out)
        round_b = common.measure_gpu_us(case.call, timed, flush, flush_out)
        ma_, mb_ = common.median(round_a), common.median(round_b)
        result["gpu_us"] = {
            "round_a_median": ma_,
            "round_b_median": mb_,
            "round_a_mean": sum(round_a) / len(round_a),
            "round_b_mean": sum(round_b) / len(round_b),
            "aa_delta_pct": (abs(mb_ - ma_) / max(ma_, 1e-9) * 100.0) if ma_ and mb_ else None,
            "aa_ratio": (mb_ / ma_) if ma_ else None,
            "n_per_round": timed,
            "flush_mb": flush_mb,
            "note": "event span around the host call; includes host-side launch/trace time when the call is not cached",
        }

        # ---- profiler: clean kernel duration + dispatched symbols, A/A ------
        def prof_round(n):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(n):
                    do_flush()
                    case.call()
                torch.cuda.synchronize()
            out = {}
            for evt in prof.key_averages():
                dt = getattr(evt, "self_device_time_total", 0) or getattr(evt, "device_time_total", 0)
                if dt and getattr(evt, "count", 0):
                    out[evt.key] = {"us": dt / evt.count, "count": evt.count, "total_us": dt}
            return out

        try:
            pa = prof_round(max(3, timed // 2))
            pb = prof_round(max(3, timed // 2))
            result["kernel_profiler_us"] = {"round_a": pa, "round_b": pb}
            result["dispatch_symbols_profiler"] = sorted(pa)
        except Exception as exc:  # noqa: BLE001
            result["dispatch_probe_error"] = f"{type(exc).__name__}: {exc}"

        if hbm is not None:
            hbm.stop.set()
            hbm.join(timeout=30)

        # ---- ISA + warnings --------------------------------------------------
        result["isa"] = common.collect_isa(dump_dir)
        # per-call FlyDSL kernel duration from the profiler rounds, restricted to the ISA kernel symbols
        isa_syms = {x.get("kernel") for x in result["isa"] if x.get("kernel")}
        kp = result.get("kernel_profiler_us") or {}
        def _kround(rnd):
            return sum(float(v.get("total_us") or 0.0) for name, v in (rnd or {}).items()
                       if any(s == name or s in name or name in s for s in isa_syms)) or None
        ka, kb = _kround(kp.get("round_a")), _kround(kp.get("round_b"))
        if ka and kb:
            result["kernel_us"] = {
                "round_a": ka, "round_b": kb,
                "aa_delta_pct": abs(kb - ka) / max(ka, 1e-9) * 100.0,
                "aa_ratio": kb / ka,
                "calls_per_round": max(3, int(a.timed) // 2),
            }
        log_path = out / "run.log"
        if log_path.exists():
            result["warnings"] = common.scan_warnings(log_path.read_text(errors="replace"))
        else:
            result["warnings"] = []
        result["dispatch_symbols"] = sorted({row["kernel"] for row in result["isa"] if row.get("kernel")})
        result["wall_s"] = time.time() - t_start
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-4000:]
        result["wall_s"] = time.time() - t_start
        try:
            out.mkdir(parents=True, exist_ok=True)
            (out / "result.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
        except Exception:
            pass
        print("ERROR", result["error"], file=sys.stderr)
        return 0
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(json.dumps({k: result.get(k) for k in ("kernel", "version", "shape_id", "compile_s", "calls_checked",
                                                 "calls_failed", "worst", "host_us", "gpu_us", "kernel_us", "warnings")},
                     default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
