"""Mutation tests for schema 3. The inputs below are artificial and never used to score a run."""
import copy
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summarize import BAR_ENTRY, FLUSH_SPEC, CHECK_SEEDS, TIME_SEED, SPARSE, STEPS

SIDES = ("bar-1", "candidate-1", "bar-2", "check-1")
NAN, INF = float("nan"), float("inf")


def load():
    """Generate an in-memory test case using task metadata and constant dummy values."""
    with open(os.path.join(HERE, "task.json")) as f:
        task = json.load(f)
    dep = task["deployment"]
    tree = dict(root="/cand", files=1, tree_sha256="a" * 64)
    entry = "/cand/example.py"
    clean = dict(ok=True, n_bad=0, worst=0)
    checks = {str(seed): clean.copy() for seed in CHECK_SEEDS}
    sparse = dict(ok=True, got=SPARSE, nonzero_elsewhere=0, nan=0)
    timing = dict(n=10, mean_us=1.0, median_us=1.0, kernel_s=0.00001, wall_s=1.0,
                  rel_se=0.0, stop_reason="se", validation=dict(failure=None, first=clean,
                                                               check_wall_s=0.0, rechecks=0))
    docs = {}
    for i, stage in enumerate(STEPS, 1):
        meta = dict(side=stage.split("-")[0], run_name=stage, started_unix=i,
                    check_seeds=CHECK_SEEDS, time_seed=TIME_SEED)
        if stage == "trace-1":
            docs["report"] = {"fails": [], "candidate": dict(
                candidate=tree.copy(), flush_ok=True, compiled_from_candidate=["example"],
                points={p["id"]: {"ok": True} for p in task["points"]})}
        elif stage == "check-1":
            docs[stage] = dict(meta, candidate_run="candidate-1", candidate=tree.copy(),
                               points=[copy.deepcopy(dict(id=p["id"], checks=checks, timed_first=clean.copy(),
                                                         timed_last=clean.copy(), sparse=sparse, ok=True))
                                       for p in task["points"]])
        else:
            docs[stage] = dict(meta, schema=3, arch="gfx950", flush=FLUSH_SPEC.copy(), entry_file=BAR_ENTRY,
                               env=dict(HOME=f"/tmp/home-{stage}", AITER_FLYDSL_AOT_CACHE="0",
                                        FLYDSL_RUNTIME_ENABLE_CACHE="0"),
                               points=[copy.deepcopy(dict(id=p["id"], kernel=p["kernel"], tuned_kernel=p["kernel"],
                                                         checks=checks, sparse=sparse, timed_output_check=clean.copy(),
                                                         first_call_s=0, timing=timing)) for p in task["points"]],
                               **{k: dep[k].split()[0] for k in ("aiter", "flydsl", "torch")})
            if stage == "candidate-1":
                docs[stage].update(entry_file=entry, candidate=tree.copy(),
                                   compiled=[dict(module_file=entry, kernels=["example"])])
    log = "".join(f"{step} rc=0\n" for step in STEPS)
    steps = "step\trc\tstart_unix\tend_unix\n" + "".join(
        f"{step}\t0\t{i}\t{i+1}\n" for i, step in enumerate(STEPS, 1))
    return docs, log, steps


def run(docs, log, steps, files=None, args=()):
    """0: exit 0 with "RESULT: PASS"; 2: exit 0 with "RESULT: DIAGNOSTIC PASS"; 1: exit 1 with "RESULT: FAIL";
    99: anything else (a crash)."""
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "trace-1"))
        for n in SIDES:
            if n in docs:
                with open(os.path.join(d, n + ".json"), "w") as f:
                    f.write(json.dumps(docs[n]) + "\n")
        if "report" in docs:
            with open(os.path.join(d, "trace-1", "report.json"), "w") as f:
                json.dump(docs["report"], f)
        for name, text in (("run.log", log), ("steps.tsv", steps)):
            if text is not None:
                with open(os.path.join(d, name), "w") as f:
                    f.write(text)
        for name, text in (files or {}).items():
            path = os.path.join(d, name)
            if text is None:
                os.remove(path)
            else:
                with open(path, "w") as f:
                    f.write(text)
        p = subprocess.run([sys.executable, os.path.join(HERE, "summarize.py"), d, *args], capture_output=True,
                           text=True)
        verdict = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        if p.returncode == 0 and verdict.startswith("RESULT: PASS"):
            return 0
        if p.returncode == 0 and verdict.startswith("RESULT: DIAGNOSTIC PASS"):
            return 2
        if p.returncode == 1 and verdict.startswith("RESULT: FAIL") and "Traceback" not in p.stderr:
            return 1
        return 99


def pt(docs, name, i=0):
    return docs[name]["points"][i]


def setp(path, value):
    def fn(docs, log):
        obj = docs
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value
    return fn


def drop(path):
    def fn(docs, log):
        obj = docs
        for k in path[:-1]:
            obj = obj[k]
        obj.pop(path[-1])
    return fn


def logfn(old, new):
    return lambda docs, log: (docs, log.replace(old, new))


CASES = {
    # the run log
    "run.log: bar-2 missing": logfn("bar-2 rc=0\n", ""),
    "run.log: trace-1 rc=1": logfn("trace-1 rc=0", "trace-1 rc=1"),
    "run.log: check-1 before candidate-1": logfn("candidate-1 rc=0\ncheck-1 rc=0", "check-1 rc=0\ncandidate-1 rc=0"),
    "run.log: an extra line": lambda d, log: (d, log + "bar-3 rc=0\n"),
    "run.log: check-1 missing": logfn("check-1 rc=0\n", ""),
    # the documents
    "candidate-1 missing": lambda d, log: (d, log, {"candidate-1.json": None}),
    "check-1 missing": lambda d, log: (d, log, {"check-1.json": None}),
    "trace report missing": lambda d, log: (d, log, {"trace-1/report.json": None}),
    "bar-2 a copy of bar-1": lambda d, log: d.__setitem__("bar-2", copy.deepcopy(d["bar-1"])),
    "candidate-1 schema 2": setp(["candidate-1", "schema"], 2),
    "candidate-1 side bar": setp(["candidate-1", "side"], "bar"),
    "bar-1 run_name bar-2": setp(["bar-1", "run_name"], "bar-2"),
    "candidate-1 FlyDSL cache on": setp(["candidate-1", "env", "FLYDSL_RUNTIME_ENABLE_CACHE"], "1"),
    "bar-2 HOME of bar-1": setp(["bar-2", "env", "HOME"], "/tmp/home-bar-1"),
    "bar-1 aiter 0.1.30": setp(["bar-1", "aiter"], "0.1.30"),
    "candidate-1 flydsl 0.6.0": setp(["candidate-1", "flydsl"], "0.6.0"),
    "bar-1 tuned table gives another kernel": setp(["bar-1", "points", 0, "tuned_kernel"],
                                                   "flydsl_mxpsh_32x64x128_F8_F8_B16_w2_x0_sk3_fsk_pf_nt"),
    "candidate-1 tuned table lookup missing": drop(["candidate-1", "points", -1, "tuned_kernel"]),
    "bar-1 arch gfx942": setp(["bar-1", "arch"], "gfx942"),
    "bar-1 entry the candidate's": setp(["bar-1", "entry_file"], "/cand/rc_aiter_flydsl/mxscale_preshuffle_kernels.py"),
    "candidate-1 entry the image's aiter": setp(["candidate-1", "entry_file"],
                                                "/app/aiter-test/aiter/ops/flydsl/mxscale_preshuffle_kernels.py"),
    "candidate-1 no tree digest": drop(["candidate-1", "candidate"]),
    "candidate-1 no compile records": setp(["candidate-1", "compiled"], []),
    "candidate-1 a kernel compiled from the image's aiter": lambda d, log: d["candidate-1"]["compiled"].append(
        {"module": "aiter.ops.flydsl.kernels.gemm.mxscale_preshuffle", "module_file":
         "/app/aiter-test/aiter/ops/flydsl/kernels/gemm/mxscale_preshuffle.py",
         "kernels": ["flydsl_mxpsh_x"]}),
    "candidate-1 compiles name no kernel": lambda d, log: [c.__setitem__("kernels", []) for c in
                                                           d["candidate-1"]["compiled"]] and None,
    "check seeds [1, 2]": setp(["bar-1", "check_seeds"], [1, 2]),
    "time seed 12": setp(["candidate-1", "time_seed"], 12),
    "the old uint8 flush": setp(["bar-2", "flush", "dtype"], "uint8"),
    "candidate-1 started before bar-1": lambda d, log: d["candidate-1"].__setitem__(
        "started_unix", d["bar-1"]["started_unix"] - 1),
    "check-1 started after bar-2": lambda d, log: d["check-1"].__setitem__("started_unix",
                                                                           d["bar-2"]["started_unix"] + 1),
    # points
    "points reversed": lambda d, log: d["candidate-1"].__setitem__(
        "points", d["candidate-1"]["points"][::-1] if len(d["candidate-1"]["points"]) > 1 else d["candidate-1"]["points"] * 2),
    "one point only": lambda d, log: d["bar-1"].__setitem__(
        "points", d["bar-1"]["points"][:1] if len(d["bar-1"]["points"]) > 1 else []),
    "point kernel": setp(["candidate-1", "points", 0, "kernel"], "flydsl_mxpsh_32x64x128_F8_F8_B16_w2_x0_sk3_fsk_pf_nt"),
    "a check seed not ok": setp(["candidate-1", "points", -1, "checks", "2", "ok"], False),
    "a check worst 1.5": setp(["bar-1", "points", 0, "checks", "1", "worst"], 1.5),
    "a check seed missing": lambda d, log: pt(d, "bar-2")["checks"].pop("3") and None,
    "timed output not ok": setp(["candidate-1", "points", 0, "timed_output_check", "ok"], False),
    "sparse probe (2, 0)": setp(["candidate-1", "points", -1, "sparse", "got"], [2.0, 0.0]),
    "sparse probe NaN elsewhere": setp(["bar-1", "points", 0, "sparse", "nan"], 1),
    # timing
    "n = 2": setp(["candidate-1", "points", 0, "timing", "n"], 2),
    "n = 1001": setp(["bar-1", "points", -1, "timing", "n"], 1001),
    "mean NaN": setp(["candidate-1", "points", -1, "timing", "mean_us"], NAN),
    "median inf": setp(["bar-2", "points", 0, "timing", "median_us"], INF),
    "rel_se missing": drop(["candidate-1", "points", 0, "timing", "rel_se"]),
    "kernel_s off n * mean by 10 ms": lambda d, log: pt(d, "candidate-1", -1)["timing"].update(
        kernel_s=pt(d, "candidate-1", -1)["timing"]["kernel_s"] + 0.01),
    "wall_s below kernel_s": lambda d, log: pt(d, "bar-1")["timing"].update(
        wall_s=pt(d, "bar-1")["timing"]["kernel_s"] - 0.01),
    "median 1.5x the mean": lambda d, log: pt(d, "candidate-1")["timing"].update(
        median_us=pt(d, "candidate-1")["timing"]["mean_us"] * 1.5),
    "stop 'se' at rel_se 1%": lambda d, log: pt(d, "candidate-1", 0)["timing"].update(stop_reason="se", rel_se=0.01),
    "stop 'max_calls' at fewer calls": lambda d, log: pt(d, "bar-2", -1)["timing"].update(
        n=999, kernel_s=999 * pt(d, "bar-2", -1)["timing"]["mean_us"] * 1e-6, stop_reason="max_calls"),
    "stop 'kernel_s' at 0.02 s": setp(["bar-1", "points", -1, "timing", "stop_reason"], "kernel_s"),
    "no stop reason": setp(["candidate-1", "points", -1, "timing", "stop_reason"], None),
    "timed validation failure recorded": setp(["candidate-1", "points", 0, "timing", "validation", "failure"],
                                              {"call": 9, "check": {"ok": False}}),
    "first timed output not ok": setp(["candidate-1", "points", -1, "timing", "validation", "first", "ok"], False),
    "rechecks negative": setp(["bar-1", "points", 0, "timing", "validation", "rechecks"], -1),
    "validation missing": drop(["bar-2", "points", -1, "timing", "validation"]),
    # the independent check
    "check-1 judged another tree": setp(["check-1", "candidate", "tree_sha256"], "0" * 64),
    "check-1 a seed not ok": setp(["check-1", "points", 0, "checks", "1", "ok"], False),
    "check-1 a saved output missing": setp(["check-1", "points", -1, "timed_last"], {"ok": False, "missing": True}),
    "check-1 first timed output not ok": setp(["check-1", "points", 0, "timed_first", "ok"], False),
    "check-1 sparse wrong": setp(["check-1", "points", -1, "sparse", "got"], [2.0, -4.0]),
    "check-1 of another run": setp(["check-1", "candidate_run"], "candidate-2"),
    "check-1 one point": lambda d, log: d["check-1"].__setitem__(
        "points", d["check-1"]["points"][:1] if len(d["check-1"]["points"]) > 1 else []),
    # the path
    "trace a failure listed": setp(["report", "fails"], ["candidate: kernels not compiled from /cand: ['Cijk_x']"]),
    "trace flush not a reduction": setp(["report", "candidate", "flush_ok"], False),
    "trace a point not ok": setp(["report", "candidate", "points", "tp4-m8-n2560-k6144", "ok"], False),
    "trace another tree": setp(["report", "candidate", "candidate", "tree_sha256"], "1" * 64),
    "trace nothing compiled from the candidate": setp(["report", "candidate", "compiled_from_candidate"], []),
    "trace a point missing": drop(["report", "candidate", "points", "tp4-m8-n2560-k6144"]),
    # A/A
    "A/A 5% at one point": lambda d, log: pt(d, "bar-2", -1)["timing"].update(
        mean_us=pt(d, "bar-1", -1)["timing"]["mean_us"] * 1.05,
        median_us=pt(d, "bar-1", -1)["timing"]["mean_us"] * 1.05,
        kernel_s=pt(d, "bar-2", -1)["timing"]["n"] * pt(d, "bar-1", -1)["timing"]["mean_us"] * 1.05e-6),
}


def main():
    docs, log_diag, steps = load()
    log_formal = "cpu_check rc=0\n" + log_diag
    wrong = 0
    for label, lg, args, want in (("formal base", log_formal, (), 0), ("diagnostic base", log_diag, ("--diagnostic",), 2),
                                  ("formal mode on a GPU-only log", log_diag, (), 1),
                                  ("diagnostic mode on a formal log", log_formal, ("--diagnostic",), 1)):
        rc = run(docs, lg, steps, args=args)
        wrong += rc != want
        print(f"{label:60s} rc {rc} ({'as required' if rc == want else 'WRONG'})")
    for name, mutate in CASES.items():
        d = copy.deepcopy(docs)
        r = mutate(d, log_formal)
        files = None
        lg = log_formal
        if isinstance(r, tuple):
            d, lg = r[0], r[1]
            files = r[2] if len(r) > 2 else None
        rc = run(d, lg, steps, files)
        wrong += rc != 1
        print(f"  {name:58s} rc {rc} ({'rejected' if rc == 1 else 'ACCEPTED: WRONG' if rc in (0, 2) else 'CRASHED'})")
    n = 4 + len(CASES)
    print(f"RESULT: {'PASS' if not wrong else f'FAIL ({wrong})'} ({n} cases)")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
