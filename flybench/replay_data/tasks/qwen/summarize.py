"""Strict summary of a local run (schema 3, the candidate kit): validates every step's record, prints the table and the
score, exits 1 on any failure (fail closed).

usage: summarize.py <out dir> [--task task.json] [--diagnostic]
run.log must be exactly `cpu_check rc=0`, `bar-1 rc=0`, `candidate-1 rc=0`, `check-1 rc=0`, `trace-1 rc=0`,
`bar-2 rc=0` (formal: `replay run`); --diagnostic (`GPU stages only`) takes the same lines without cpu_check, and a run that
passes is a "DIAGNOSTIC PASS", never a formal PASS. Required as well, or the run fails:
- bar-1/candidate-1/bar-2 (side.py): the image's tuned table gives every point the task's kernel (looked up in the
  process); schema 3, their own run name, side, HOME and start time (in run order); FlyDSL's
  disk cache off; aiter, FlyDSL and torch as task.json's deployment, a gfx950 arch; the bar's entry is the image's
  aiter, the candidate's lies under /cand and its record names the candidate tree and only kernels compiled from /cand;
  check seeds [1, 2, 3], time seed 11, flush.py's flush. Both points in task order with task.json's id and kernel; every
  check seed, the sparse probe and the timed output correct; a timing record whose arithmetic holds (kernel_s = n *
  mean, wall_s >= kernel_s, the median near the mean), whose stop reason it bears out, and whose timed calls all passed
  validation (the first checked, every later one equal to it or checked again).
- check-1 (check.py): it judged candidate-1 (the same tree digest and seeds), and every saved output passed.
- trace-1 (trace_path_read.py's report): no failure, the flush is one reduction (behind one fill), both points' calls ran only kernels
  compiled from /cand, and the traced tree is candidate-1's.
- A/A: bar-2 / bar-1 within 3% at each point.
Score: the geometric mean over the points of bar / candidate, the bar being the mean of bar-1's and bar-2's mean times.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from flush import SPEC as FLUSH_SPEC  # noqa: E402

SIDES = ("bar-1", "candidate-1", "bar-2")
STEPS = ("bar-1", "candidate-1", "check-1", "trace-1", "bar-2")
CHECK_SEEDS = [1, 2, 3]
TIME_SEED = 11
BAR_ENTRY = "/sgl-workspace/aiter/aiter/ops/flydsl/gemm_a8w8_bpreshuffle_8wave.py"
CAND = "/cand"
SPARSE = [2.0, -16.0]
AA_TOL = 0.03


def finite(x, lo=None, hi=None):
    ok = isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    return ok and (lo is None or x >= lo) and (hi is None or x <= hi)


def is_int(x, lo=None):
    return isinstance(x, int) and not isinstance(x, bool) and (lo is None or x >= lo)


def clean(c, what, bad):
    if not isinstance(c, dict) or c.get("ok") is not True or c.get("n_bad") != 0 or not finite(c.get("worst"), 0, 1):
        bad.append(f"{what}: not a clean pass ({c})"[:300])


def load_last(path):
    lines = [ln for ln in open(path).read().splitlines() if ln.strip()]
    doc = json.loads(lines[-1])
    if not isinstance(doc, dict):
        raise ValueError("not a JSON object")
    return doc


def validate_timing(t, where, bad):
    n = t.get("n")
    if not (is_int(n) and 3 <= n <= 1000):
        bad.append(f"{where}: n = {n}")
        return
    for k in ("mean_us", "median_us"):
        if not finite(t.get(k)) or t.get(k) <= 0:
            bad.append(f"{where}: {k} = {t.get(k)}")
            return
    ks, ws, rse = t.get("kernel_s"), t.get("wall_s"), t.get("rel_se")
    if not (finite(rse, 0) and finite(ks, 0) and finite(ws, 0)):
        bad.append(f"{where}: rel_se/kernel_s/wall_s {rse}/{ks}/{ws}")
        return
    if abs(ks - n * t["mean_us"] * 1e-6) > 0.0005 + n * 0.0005e-6 + 1e-12:
        bad.append(f"{where}: kernel_s {ks} != n * mean ({n} * {t['mean_us']} us)")
    if ws + 0.001 < ks:
        bad.append(f"{where}: wall_s {ws} < kernel_s {ks}")
    if abs(t["mean_us"] - t["median_us"]) > 0.001 + (t["mean_us"] + 0.0005) * (rse + 0.000005) * math.sqrt(n - 1):
        bad.append(f"{where}: median {t['median_us']} too far from mean {t['mean_us']} for rel_se {rse}, n {n}")
    stop = t.get("stop_reason")
    proven = {"se": rse <= 1e-3, "max_calls": n == 1000, "kernel_s": ks > 50, "wall_s": ws > 120}
    if stop not in proven or not proven[stop]:
        bad.append(f"{where}: stop reason {stop!r} not borne out by the record")
    v = t.get("validation")
    if not isinstance(v, dict) or v.get("failure") is not None or not is_int(v.get("rechecks"), 0) \
            or not finite(v.get("check_wall_s"), 0):
        bad.append(f"{where}: timed-call validation {v}"[:300])
    else:
        clean(v.get("first"), f"{where} first timed output", bad)


def validate_side(name, doc, task, want, bad):
    side = name.split("-")[0]
    if doc.get("schema") != 3:
        bad.append(f"{name}: schema {doc.get('schema')!r}, want 3")
        return
    if doc.get("run_name") != name or doc.get("side") != side:
        bad.append(f"{name}: run_name/side {doc.get('run_name')!r}/{doc.get('side')!r}")
    env = doc.get("env") or {}
    if env.get("HOME") != f"/tmp/home-{name}":
        bad.append(f"{name}: HOME {env.get('HOME')!r} is not this run's")
    if env.get("FLYDSL_RUNTIME_ENABLE_CACHE") != "0" or env.get("AITER_FLYDSL_AOT_CACHE") != "0":
        bad.append(f"{name}: cache env {env}")
    for k, v in want.items():
        if doc.get(k) != v:
            bad.append(f"{name}: {k} {doc.get(k)!r} != {v!r}")
    if not str(doc.get("arch", "")).startswith("gfx950"):
        bad.append(f"{name}: arch {doc.get('arch')!r}")
    entry = str(doc.get("entry_file"))
    if side == "bar" and entry != BAR_ENTRY:
        bad.append(f"{name}: entry {entry!r} != {BAR_ENTRY!r}")
    if side == "candidate":
        if not entry.startswith(CAND + "/"):
            bad.append(f"{name}: entry {entry!r} is not under {CAND}")
        c = doc.get("candidate") or {}
        if c.get("root") != CAND or not is_int(c.get("files"), 1) or len(str(c.get("tree_sha256", ""))) != 64:
            bad.append(f"{name}: candidate tree {c}")
        compiled = doc.get("compiled")
        if not isinstance(compiled, list) or not compiled:
            bad.append(f"{name}: no FlyDSL compile recorded")
        else:
            outside = [c.get("module") for c in compiled if not str(c.get("module_file")).startswith(CAND + "/")]
            if outside:
                bad.append(f"{name}: kernels compiled from outside {CAND}: {outside[:4]}")
            if not any(c.get("kernels") for c in compiled):
                bad.append(f"{name}: the compiles name no kernel")
    if doc.get("check_seeds") != CHECK_SEEDS or doc.get("time_seed") != TIME_SEED:
        bad.append(f"{name}: seeds {doc.get('check_seeds')}/{doc.get('time_seed')}")
    if doc.get("flush") != FLUSH_SPEC:
        bad.append(f"{name}: flush {doc.get('flush')} != flush.py's")
    if not finite(doc.get("started_unix"), 0):
        bad.append(f"{name}: started_unix {doc.get('started_unix')!r}")
    pts = doc.get("points")
    if not isinstance(pts, list) or len(pts) != len(task["points"]):
        bad.append(f"{name}: {len(pts) if isinstance(pts, list) else pts} points, want {len(task['points'])}")
        return
    for r, tp in zip(pts, task["points"]):
        where = f"{name} {tp['id']}"
        if not isinstance(r, dict) or r.get("id") != tp["id"] or r.get("kernel") != tp["kernel"]:
            bad.append(f"{where}: id/kernel {r.get('id') if isinstance(r, dict) else r}")
            continue
        if r.get("tuned_kernel") != tp["kernel"]:
            bad.append(f"{where}: the image's tuned table gives {r.get('tuned_kernel')!r}, not the task's {tp['kernel']!r}")
        checks = r.get("checks")
        if not isinstance(checks, dict) or sorted(checks) != [str(s) for s in CHECK_SEEDS]:
            bad.append(f"{where}: check seeds {checks if not isinstance(checks, dict) else sorted(checks)}")
        else:
            for seed, c in checks.items():
                clean(c, f"{where} seed {seed}", bad)
        clean(r.get("timed_output_check"), f"{where} timed output", bad)
        sp = r.get("sparse") or {}
        if not (sp.get("ok") is True and sp.get("got") == SPARSE and sp.get("nonzero_elsewhere") == 0 and sp.get("nan") == 0):
            bad.append(f"{where}: sparse probe {sp}")
        if not finite(r.get("first_call_s"), 0):
            bad.append(f"{where}: first_call_s {r.get('first_call_s')}")
        validate_timing(r.get("timing") or {}, where, bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--task", default=os.path.join(HERE, "task.json"))
    ap.add_argument("--diagnostic", action="store_true", help="a `GPU stages only` run: never a formal PASS")
    args = ap.parse_args()
    bad = []
    task = json.load(open(args.task))
    dep = task["deployment"]
    want = {"aiter": dep["aiter"].split()[0], "flydsl": dep["flydsl"].split()[0], "torch": dep["torch"].split()[0]}
    want_log = [f"{s} rc=0" for s in STEPS] if args.diagnostic else ["cpu_check rc=0"] + [f"{s} rc=0" for s in STEPS]
    try:
        log = [" ".join(ln.split()) for ln in open(os.path.join(args.out, "run.log")).read().splitlines() if ln.strip()]
        if log != want_log:
            bad.append(f"run.log {log} is not exactly {want_log}")
    except Exception as e:  # noqa: BLE001
        bad.append(f"run.log: unreadable ({type(e).__name__})")
    docs = {}
    for name in SIDES + ("check-1",):
        try:
            docs[name] = load_last(os.path.join(args.out, name + ".json"))
        except Exception as e:  # noqa: BLE001
            bad.append(f"{name}: no valid document ({type(e).__name__}: {e})"[:200])
    for name in SIDES:
        if name in docs:
            validate_side(name, docs[name], task, want, bad)
    starts = [docs.get(n, {}).get("started_unix") for n in ("bar-1", "candidate-1", "check-1", "bar-2")]
    if not all(finite(s) for s in starts) or not starts == sorted(starts) or len(set(starts)) != 4:
        bad.append(f"start times {starts} not in run order")
    cand = docs.get("candidate-1", {}).get("candidate") or {}
    # the independent check
    ch = docs.get("check-1")
    if ch is not None:
        if ch.get("side") != "check" or ch.get("run_name") != "check-1" or ch.get("candidate_run") != "candidate-1":
            bad.append(f"check-1: side/run {ch.get('side')}/{ch.get('run_name')}/{ch.get('candidate_run')}")
        if ch.get("candidate") != cand or not cand:
            bad.append("check-1: it judged another candidate tree")
        if ch.get("check_seeds") != CHECK_SEEDS or ch.get("time_seed") != TIME_SEED:
            bad.append(f"check-1: seeds {ch.get('check_seeds')}/{ch.get('time_seed')}")
        pts = ch.get("points")
        if not isinstance(pts, list) or [p.get("id") for p in pts] != [p["id"] for p in task["points"]]:
            bad.append("check-1: points")
        else:
            for p in pts:
                checks = p.get("checks") or {}
                if sorted(checks) != [str(s) for s in CHECK_SEEDS]:
                    bad.append(f"check-1 {p['id']}: seeds {sorted(checks)}")
                for seed, c in checks.items():
                    clean(c, f"check-1 {p['id']} seed {seed}", bad)
                clean(p.get("timed_first"), f"check-1 {p['id']} first timed output", bad)
                clean(p.get("timed_last"), f"check-1 {p['id']} last timed output", bad)
                sp = p.get("sparse") or {}
                if not (sp.get("ok") is True and sp.get("got") == SPARSE and sp.get("nonzero_elsewhere") == 0
                        and sp.get("nan") == 0):
                    bad.append(f"check-1 {p['id']}: sparse probe {sp}")
                if p.get("ok") is not True:
                    bad.append(f"check-1 {p['id']}: not ok")
    # the path
    try:
        rep = json.load(open(os.path.join(args.out, "trace-1", "report.json")))
        tr = rep.get("candidate") or {}
        if rep.get("fails"):
            bad.append(f"trace-1: {rep['fails'][:3]}")
        if tr.get("flush_ok") is not True:
            bad.append(f"trace-1: the flush is {tr.get('flush_dispatches')} dispatches {tr.get('flush')}")
        if (tr.get("candidate") or {}) != cand or not cand:
            bad.append("trace-1: it traced another candidate tree")
        tp = tr.get("points") or {}
        for p in task["points"]:
            if (tp.get(p["id"]) or {}).get("ok") is not True:
                bad.append(f"trace-1 {p['id']}: {(tp.get(p['id']) or {}).get('why', 'missing')}")
        if not tr.get("compiled_from_candidate"):
            bad.append("trace-1: no kernel compiled from the candidate")
    except Exception as e:  # noqa: BLE001
        bad.append(f"trace-1: no valid report ({type(e).__name__}: {e})"[:200])
    # table, A/A, score
    print("candidate:", cand.get("tree_sha256"), f"({cand.get('files')} files)", "| versions:",
          {k: docs.get("bar-1", {}).get(k) for k in ("aiter", "flydsl", "torch", "arch")})
    ratios = []
    for pi, tp in enumerate(task["points"]):
        print(f"\n== {tp['id']}")
        means = {}
        for name in SIDES:
            try:
                t = docs[name]["points"][pi]["timing"]
                means[name] = t["mean_us"]
                print(f"{name:12s} n={t['n']} mean={t['mean_us']} median={t['median_us']} rel_se={t['rel_se']} "
                      f"stop={t['stop_reason']} kernel_s={t['kernel_s']:.3f} wall_s={t['wall_s']:.3f} "
                      f"rechecks={t['validation']['rechecks']} check_wall_s={t['validation']['check_wall_s']:.3f}")
            except Exception:  # noqa: BLE001
                print(f"{name:12s} (missing or malformed)")
        if len(means) == 3 and all(finite(v) and v > 0 for v in means.values()):
            aa = means["bar-2"] / means["bar-1"]
            bar = (means["bar-1"] + means["bar-2"]) / 2
            ratios.append(bar / means["candidate-1"])
            print(f"A/A bar-2/bar-1 = {aa:.4f}; bar / candidate = {ratios[-1]:.4f}")
            if abs(aa - 1) > AA_TOL:
                bad.append(f"{tp['id']}: A/A {aa:.4f} outside {AA_TOL:.0%}")
    score = math.exp(sum(map(math.log, ratios)) / len(ratios)) if len(ratios) == len(task["points"]) else None
    try:
        steps = [ln.split("\t") for ln in open(os.path.join(args.out, "steps.tsv")).read().splitlines()[1:]]
        print("\nsteps (wall s):", {s[0]: round(float(s[3]) - float(s[2]), 1) for s in steps})
    except Exception:  # noqa: BLE001
        pass
    for b in bad:
        print("FAIL", b)
    if bad:
        print(f"\nRESULT: FAIL ({len(bad)}) (no score)")
    elif args.diagnostic:
        print(f"\nRESULT: DIAGNOSTIC PASS (score {score:.4f}; not a scored result)")
    else:
        print(f"\nRESULT: PASS (score {score:.4f})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
