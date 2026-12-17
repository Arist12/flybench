#!/usr/bin/env python3
"""Aggregate out/<version>/<key>/result.json into per-version tables and regression flags.

Writes out/summary.json and prints the tables. Thresholds are printed at the bottom so the same
signals can be wired into a release gate (see README.md).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSIONS = ["v0.4.2", "v0.5.0", "v0.5.4", "v0.5.5", "v0.6.0"]
BASE = "v0.4.2"

# Known FlyDSL regressions and the release that fixes each (None = not fixed in any tested release).
REGRESSIONS = [
    {"id": "#1338", "what": "host overhead: every @flyc.jit call traced", "fixed_in": None, "introduced_in": "v0.5.0"},
    {"id": "#1431/#1579", "what": "LLVM bump drops compile options (Unknown LLVM option)", "fixed_in": "v0.6.0", "introduced_in": "v0.5.5"},
    {"id": "#1617", "what": "8-wave FP8 GEMM spills VGPRs under the v0.5.5 LLVM", "fixed_in": None, "introduced_in": "v0.5.5"},
    {"id": "#1513", "what": "mxfp_moe stage-1 BM=128 A-tile LDS race", "fixed_in": "v0.5.5", "introduced_in": "v0.4.2"},
    {"id": "#1503", "what": "flash_attn_fp8_gfx950 stagger K/V LDS race", "fixed_in": "v0.5.5", "introduced_in": "v0.4.2"},
    {"id": "#1502", "what": "gemm_a16w16 gfx950 HTI main-loop LDS race", "fixed_in": "v0.6.0", "introduced_in": "v0.4.2"},
    {"id": "#1430", "what": "fp8_gemm_8wave K-loop tail LDS race (open PR, never fixed)", "fixed_in": None, "introduced_in": "v0.4.2"},
]


def load(out: Path, version: str, key: str):
    p = out / version / key / "result.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def flydsl_kernel_us(r: dict):
    """Per-call kernel duration from the profiler rounds, restricted to the FlyDSL kernel symbol(s)."""
    kp = r.get("kernel_profiler_us") or {}
    isa = {x.get("kernel") for x in (r.get("isa") or []) if x.get("kernel")}

    def pick(round_d):
        tot = 0.0
        hit = False
        for name, v in (round_d or {}).items():
            if any(s and (s == name or s in name or name in s) for s in isa):
                tot += float(v.get("total_us") or 0.0)
                hit = True
        return tot if hit else None

    a = pick(kp.get("round_a"))
    b = pick(kp.get("round_b"))
    return a, b


def summarize(r: dict):
    isa = r.get("isa") or []
    ka, kb = flydsl_kernel_us(r)
    gpu = r.get("gpu_us") or {}
    host = r.get("host_us") or {}
    warn = r.get("warnings") or []
    return {
        "version": r.get("version"),
        "kernel": r.get("kernel"),
        "shape_id": r.get("shape_id"),
        "compile_ok": r.get("compile_ok"),
        "compile_s": r.get("compile_s"),
        "calls_checked": r.get("calls_checked"),
        "calls_failed": r.get("calls_failed"),
        "input_sets": r.get("input_sets"),
        "reps": r.get("reps"),
        "worst": r.get("worst"),
        "max_abs": r.get("max_abs"),
        "first_failure": r.get("first_failure"),
        "host_us_median": host.get("median"),
        "gpu_us_event": gpu.get("round_a_median"),
        "gpu_us_event_aa_pct": gpu.get("aa_delta_pct"),
        "kernel_us_a": ka,
        "kernel_us_b": kb,
        "kernel_us_aa_pct": (abs(kb - ka) / ka * 100.0) if (ka and kb) else None,
        "spills": max([x.get("vgpr_spill") or 0 for x in isa], default=None),
        "vgprs": sorted({x.get("vgpr") for x in isa if x.get("vgpr") is not None}),
        "lds": sorted({x.get("lds_bytes") for x in isa if x.get("lds_bytes") is not None}),
        "instrs": sorted({x.get("instrs") for x in isa if x.get("instrs") is not None}),
        "isa": [{k: x.get(k) for k in ("kernel", "vgpr", "agpr", "sgpr", "vgpr_spill", "sgpr_spill",
                                       "private_bytes", "lds_bytes", "instrs", "v_mfma", "ds_read_b128", "s_waitcnt")}
                for x in isa],
        "llvm_option_warnings": [w for w in warn if "Unknown LLVM option" in w],
        "warnings": warn,
        "dispatch_symbols": r.get("dispatch_symbols") or [],
        "contention": r.get("contention"),
        "error": r.get("error"),
        "wall_s": r.get("wall_s"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "out"), help="results root (out/<version>/<key>/result.json)")
    ap.add_argument("--versions", default=",".join(VERSIONS))
    ap.add_argument("--kernels", default=str(HERE / "kernels.json"))
    ap.add_argument("--json", default=None, help="write summary JSON here (default <out>/summary.json)")
    a = ap.parse_args()
    out = Path(a.out)
    versions = a.versions.split(",")
    jobs = json.loads(Path(a.kernels).read_text())["jobs"]
    keys = [j["key"] for j in jobs]

    table = {}
    for v in versions:
        for k in keys:
            r = load(out, v, k)
            if r is not None:
                table.setdefault(k, {})[v] = summarize(r)

    (Path(a.json) if a.json else out / "summary.json").write_text(json.dumps(table, indent=1, default=str) + "\n")

    hdr = f"{'version':7s} {'ok':3s} {'compile_s':>9s} {'calls':>6s} {'fail':>5s} {'worst':>9s} {'host_us':>10s} {'gpu_event':>10s} {'kern_us':>9s} {'AA%':>6s} {'vgpr':>8s} {'spill':>5s} {'instrs':>8s} {'llvm':>5s}"
    for k in keys:
        rows = table.get(k) or {}
        if not rows:
            continue
        meta = next(j for j in jobs if j["key"] == k)
        print(f"\n=== {k}  ({meta['flydsl_file']})  shape={meta['spec']['id']}  task={meta['spec'].get('task','')}")
        print(hdr)
        for v in versions:
            s = rows.get(v)
            if not s:
                print(f"{v:7s} (no run)")
                continue
            f = lambda x, fmt: (fmt.format(x) if isinstance(x, (int, float)) else "-")
            print(f"{v:7s} {str(s['compile_ok'])[:3]:3s} {f(s['compile_s'],'{:9.2f}')} {f(s['calls_checked'],'{:6d}')} "
                  f"{f(s['calls_failed'],'{:5d}')} {f(s['worst'],'{:9.3g}')} {f(s['host_us_median'],'{:10.1f}')} "
                  f"{f(s['gpu_us_event'],'{:10.1f}')} {f(s['kernel_us_a'],'{:9.1f}')} {f(s['kernel_us_aa_pct'],'{:6.2f}')} "
                  f"{str(s['vgprs']):>8s} {str(s['spills']):>5s} {str(s['instrs']):>8s} {len(s['llvm_option_warnings']):>5d}"
                  + (f"  ERROR {s['error'][:60]}" if s.get("error") else ""))

    # ---- regression flags ----------------------------------------------------
    flags = []

    def add(reg, version, signal, hit, evidence):
        flags.append({"regression": reg, "version": version, "signal": signal, "flagged": bool(hit),
                      "evidence": evidence})

    # #1338 host overhead (any kernel, vs previous release in the matrix)
    for k in keys:
        rows = table.get(k) or {}
        prev = None
        for v in versions:
            s = rows.get(v)
            if not s or s.get("host_us_median") is None:
                continue
            h = s["host_us_median"]
            if prev is not None and h > max(2.0 * prev[1], 1000.0):
                add("#1338", v, "host_us_median", True, f"{k}: {prev[1]:.1f} -> {h:.1f} us/call ({v})")
            prev = (v, h)
    # #1431/#1579 LLVM option warnings
    for k in keys:
        for v, s in (table.get(k) or {}).items():
            if s.get("llvm_option_warnings"):
                add("#1431/#1579", v, "Unknown LLVM option", True,
                    f"{k}: {len(s['llvm_option_warnings'])} option warning(s), e.g. {s['llvm_option_warnings'][0][:160]}")
    # #1617 spills
    for k in keys:
        for v, s in (table.get(k) or {}).items():
            if s.get("spills"):
                add("#1617", v, "vgpr_spill>0", True, f"{k}: vgpr_spill={s['spills']} vgprs={s['vgprs']} instrs={s['instrs']}")
    # races: any correctness failure per (kernel, version)
    race_map = {"bf16_hti64_hy4m8192": "#1502", "attn_muse_pf0": "#1503", "attn_repro_1503": "#1503",
                "moe_s1_muse_c1m16384": "#1513", "moe_s1_glm_c1m120": "#1513",
                "fp8_8w_c1m16384": "#1430", "fp8_8w_k7168": "#1430"}
    for k, reg in race_map.items():
        for v, s in (table.get(k) or {}).items():
            if s.get("calls_failed"):
                add(reg, v, "strict whole-output correctness", True,
                    f"{k}: {s['calls_failed']}/{s['calls_checked']} calls wrong (worst {s['worst']:.2f}, "
                    f"{s.get('first_failure')})")
    # GPU-time deltas vs base (per key)
    for k in keys:
        rows = table.get(k) or {}
        base = rows.get(BASE)
        bu = base.get("kernel_us_a") if base else None
        for v in versions:
            s = rows.get(v)
            if not s or v == BASE or not bu or not s.get("kernel_us_a"):
                continue
            ratio = s["kernel_us_a"] / bu
            add("perf", v, "kernel_us ratio vs base", abs(math.log(ratio)) > 0.05,
                f"{k}: {ratio:.3f}x vs {BASE} (AA {s.get('kernel_us_aa_pct')})")

    summary = {"table": table, "flags": flags, "regressions": REGRESSIONS,
               "thresholds": {
                   "correctness": "calls_failed == 0 (strict whole-output, all elements)",
                   "host_us": "> max(2x previous release, 1 ms/call)",
                   "llvm_options": "any 'Unknown LLVM option' in the process log",
                   "isa": "vgpr_spill > 0, |dVPR| >= 8, |dinstr| >= 5%, LDS/private change",
                   "compile_s": "> 1.5x previous release",
                   "gpu_time": "|ratio-1| > max(5%, 3x measured A/A delta)",
                   "dispatch_symbols": "any change in the dispatched kernel symbol set",
               }}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")

    print("\n=== FLAGS")
    for f in flags:
        if f["flagged"]:
            print(f"  [{f['regression']:10s}] {f['version']:7s} {f['signal']:30s} {f['evidence']}")
    print(f"\nwrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
