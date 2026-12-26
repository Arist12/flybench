"""Local GEMM comparisons on generated inputs. A fresh run is required for a result."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VERSION = "0.3.0"
PROFILE = "fresh"
SCHEMA = "flybench.replay-fresh/1"
RUN_SCHEMA = "flybench.replay-run/1"
CATALOG_SHA256 = "081288457c543d0b3521dd2f1d7145ee5e232368477051d2442ba5732a5e7037"
BUNDLE = None
STAGES = ("cpu_check", "bar-1", "candidate-1", "check-1", "trace-1", "bar-2")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_fields(pairs):
    record = dict(pairs)
    require(len(record) == len(pairs), "Duplicate JSON field")
    return record


def read(path):
    record = json.loads(path.read_text(), object_pairs_hook=unique_fields)
    json.dumps(record, allow_nan=False)
    return record


def last(path, *, formal=False):
    # Library initialization can write lines before the final JSON record.
    lines = path.read_text().strip().splitlines()
    require(lines, f"Empty record {path.name}")
    record = json.loads(lines[-1], object_pairs_hook=unique_fields)
    if formal:
        # Failed numerical control records can contain Infinity. Never score such a record.
        json.dumps(record, allow_nan=False)
    return record


def digest(root):
    """Same content identity as the in-container candidate compiler."""
    require(root.is_dir(), f"Missing directory {root}")
    parts = {}
    for path in root.rglob("*"):
        require(not path.is_symlink(), f"Symlink in input tree {path}")
        name = path.relative_to(root)
        if "__pycache__" in name.parts or path.suffix == ".pyc":
            require((path.is_dir() and path.name == "__pycache__") or
                    (path.parent.name == "__pycache__" and path.suffix == ".pyc" and path.is_file()
                     and (path.parent.parent / (path.name.split(".")[0] + ".py")).is_file()), "Unexpected cache file")
            continue
        if path.is_dir():
            continue
        require(path.is_file() and "\n" not in str(name), f"Invalid input file {name}")
        parts[name.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    require(parts, f"Empty input tree {root}")
    listing = "".join(f"{name} {sha}\n" for name, sha in sorted(parts.items()))
    return hashlib.sha256(listing.encode()).hexdigest()


def catalog(root):
    """The source and wheel have four fixed tasks. An export pins just one."""
    require(root.is_dir() and not root.is_symlink(), "Missing replay data")
    require(digest(root) == CATALOG_SHA256, "Replay inventory differs from the pinned package")
    data = read(root / "catalog.json")
    require(data["schema"] == SCHEMA and data["version"] == VERSION and data["profile"] == PROFILE,
            "Wrong replay catalog or version")
    entries = data["tasks"]
    expected = {"deepseek", "qwen", "kimi", "minimax"} if BUNDLE is None else {BUNDLE}
    require(set(entries) == expected, "Wrong replay task inventory")
    return entries


def adapter(root, key, row):
    kit = root / "tasks" / key
    require(digest(kit) == row["adapter_sha256"] and digest(kit / "starter") == row["starter_sha256"],
            f"Changed adapter for {key}. Use start to edit a separate candidate.")
    task = read(kit / "task.json")
    dep = task["deployment"]
    require(task["version"] == VERSION and task["schema"] == "flybench.gemm/1"
            and task["model"] == row["model"] and dep["label"] == row["deployment"]
            and task["dtype"] == row["op"] and task["coverage"] == "generated", "Wrong task contract")
    require(re.fullmatch(r"[a-z0-9./_-]+@sha256:[0-9a-f]{64}", dep["image"]), "Missing image digest")
    points = task["points"]
    require(points and len({p["id"] for p in points}) == len(points)
            and [p["shape"] for p in points] == row["shapes"], "Incorrect shape inventory")
    for p in points:
        require(p["kernel"] and p["shape"] == {d: p[d] for d in "MNK"}
                and all(type(p[d]) is int and p[d] > 0 for d in "MNK"), "Invalid point")
        if key != "deepseek":
            require(p["starter_symbol"], "Missing starter dispatch")
    require(task["reference"] and task["interface"] and task["bar"] and task["trace_calls"] == 20
            and len(task["controls"]) == 5, "Missing execution contract")
    for name, expected in task["starter"]["deployed_sha256"].items():
        require(hashlib.sha256((kit / "deployed" / name).read_bytes()).hexdigest() == expected,
                "Changed deployment source")
    files = ["side.py", "cpu_check.py", "check.py", "trace_path.py", "trace_path_read.py",
             "summarize.py", "controls.py", *task["starter"]["editable"]]
    if task.get("tracer", {}).get("tool") == "torch.profiler":
        files.append("trace_path_torch.py")
    for name in files:
        require((kit / name).is_file(), f"Missing component {name}")
    return kit, task


def validate_steps(out, failure=None):
    """Check ordered process boundaries, including a recorded terminal failure when specified."""
    expected = STAGES if failure is None else STAGES[:STAGES.index(failure) + 1]
    require((out / "cpu_check.txt").read_text().strip().splitlines()[-1] == "RESULT: PASS", "CPU checks failed")
    with (out / "steps.tsv").open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        require(reader.fieldnames == ["step", "rc", "start_unix", "end_unix"], "Wrong step header")
        rows = list(reader)
    require(tuple(r["step"] for r in rows) == expected and all(None not in r for r in rows), "Wrong step order")
    previous = 0.0
    for r in rows:
        start, end = float(r["start_unix"]), float(r["end_unix"])
        failed = r["step"] == failure
        require(r["rc"] == ("1" if failed else "0") and previous <= start <= end and math.isfinite(end),
                f"Invalid step {r['step']}")
        if r["step"] not in {"cpu_check", "trace-1"}:
            started = last(out / (r["step"] + ".json"), formal=not failed)["started_unix"]
            require(start <= started <= end, f"Wrong process time for {r['step']}")
        previous = end


def validate_timing_mean(timing, stage):
    """Cross-check the reported mean against side.py's unrounded kernel time."""
    n, mean_us, total_s = timing["n"], timing["mean_us"], timing["kernel_s"]
    require(type(n) is int and 3 <= n <= 1000 and
            all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (mean_us, total_s)),
            f"Invalid timing for {stage}")
    # side.py rounds the mean to 0.001 us and sums durations in floating-point seconds.
    require(mean_us == round(mean_us, 3), f"Unexpected timing precision for {stage}")
    tolerance_s = n * 0.0005e-6 + (n + 4) * math.ulp(total_s)
    require(abs(total_s - n * mean_us * 1e-6) <= tolerance_s,
            f"Timing total and mean disagree for {stage}")


def validate_relative_error(timing, stage):
    """Check the relative standard error recorded by side.py."""
    rse = timing["rel_se"]
    # For nonnegative times the sample standard error cannot exceed the mean.
    require(type(rse) in (int, float) and 0 <= rse <= 1 and rse == round(rse, 5),
            f"Invalid rel_se for {stage}")
    # The precision check wins even on call 1000. Both sides can round to 0.001.
    require(rse <= 0.001 if timing["stop_reason"] == "se" else rse >= 0.001,
            f"rel_se and stop reason disagree for {stage}")


def validate_records(out, task, candidate_sha):
    """Tie the formal run to the CPU verdict, exact stage times, candidate tree and observed dispatches."""
    validate_steps(out)
    candidate = last(out / "candidate-1.json")
    require(candidate["candidate"]["tree_sha256"] == candidate_sha, "Wrong candidate tree")
    doc = last(out / "trace-1/doc.json", formal=True)
    require(doc.get("tracer", "rocprofv3") == task.get("tracer", {}).get("tool", "rocprofv3"),
            "Trace came from a different profiler")
    for field in ("warmups_before_profile", "sync_after_each_call"):
        if field in task.get("tracer", {}):
            wanted = task["tracer"][field]
            require(type(doc.get(field)) is type(wanted) and doc[field] == wanted, "Wrong trace protocol")
    report = read(out / "trace-1/report.json")
    trace = report["candidate"]
    require(doc["side"] == "candidate" and doc["candidate"] == candidate["candidate"] == trace["candidate"],
            "Trace refers to a different candidate")
    expected = [{"id": p["id"], "kernel": p["kernel"]} for p in task["points"]]
    require(doc["points"] == expected and doc["windows"] == ["flush"] + [p["id"] for p in expected],
            "Trace covers different launches")
    require(type(doc["calls"]) is int and doc["calls"] == task["trace_calls"] and
            set(trace["points"]) == {p["id"] for p in expected}, "Trace count mismatch")

    def in_candidate(path):
        return path.startswith("/cand/") and ".." not in Path(path).parts

    require(doc["entry_file"] == trace["entry_file"] == candidate["entry_file"] and in_candidate(doc["entry_file"]),
            "Trace entry mismatch")
    flush = trace["flush"]
    require(trace["flush_dispatches"] == len(flush) in {1, 2} and "reduce_kernel" in flush[-1] and
            (len(flush) == 1 or "fillBuffer" in flush[0]), "Wrong flush")
    require(re.fullmatch("[0-9a-f]{64}", candidate_sha), "Invalid candidate digest")
    for side in ("bar-1", "candidate-1", "bar-2"):
        for point in last(out / (side + ".json"))["points"]:
            timing = point["timing"]
            validate_timing_mean(timing, side)
            validate_relative_error(timing, side)
            require(timing["validation"]["rechecks"] < timing["n"] and
                    timing["validation"]["check_wall_s"] <= timing["wall_s"], "Invalid timed-call evidence")

    def symbols(records):
        require(all(in_candidate(r["module_file"]) and in_candidate(r["code_file"]) for r in records),
                "Foreign compiler input")
        return {re.sub(r"_\d+$", "", k) for r in records for k in r["kernels"]}

    traced = symbols(doc["compiled"])
    allowed = traced & symbols(candidate["compiled"])
    require(report["fails"] == [] and allowed and set(trace["compiled_from_candidate"]) == traced,
            "Unverified compilation or trace failures")
    for key, point in trace["points"].items():
        names = point["call_kernels"]
        require(isinstance(names, list) and names and all(isinstance(n, str) and n for n in names)
                and point["why"] == [] and type(point["calls"]) is int and point["calls"] == doc["calls"]
                and all(type(n) is int for n in point["dispatches_per_call"])
                and point["dispatches_per_call"] == [len(names)]
                and all(re.sub(r"_\d+$", "", k) in allowed for k in names), f"Wrong dispatch at {key}")
    return trace["points"]


def check_request(kit, task, out, candidate_sha):
    req = read(out / "request.json")
    require(req["adapter"] == digest(kit) and req["task"] == task["id"] and req["candidate"] == candidate_sha
            and req["image"] == task["deployment"]["image"] and re.fullmatch(r"renderD[0-9]+", req["render"]),
            "Run belongs to a different adapter or candidate")
    return req


def verify(kit, task, out, candidate_sha):
    trace = validate_records(out, task, candidate_sha)
    check_request(kit, task, out, candidate_sha)
    if "starter_symbol" in task["points"][0] and candidate_sha == digest(kit / "starter"):
        for p in task["points"]:
            observed = [re.sub(r"_\d+$", "", k) for k in trace[p["id"]]["call_kernels"]]
            require(observed == [p["starter_symbol"]], "Unexpected starter dispatch")
    result = subprocess.run([sys.executable, "-IBS", str(kit / "summarize.py"), str(out)],
                            capture_output=True, text=True)
    lines = result.stdout.strip().splitlines()
    require(result.returncode == 0 and lines and re.fullmatch(r"RESULT: PASS \(score [0-9]+\.[0-9]{4}\)", lines[-1]),
            result.stdout or result.stderr or "No summary")
    return result.stdout, trace


def launch(kit, task, out, candidate, render):
    """Six fresh processes, in order. Never delete a previous output directory."""
    require(re.fullmatch(r"renderD[0-9]+", render), "Use the leased render node name, e.g. renderD128")
    require(all(":" not in str(d) for d in (out, candidate, kit)), "Invalid mount path")
    require(not any(p.suffix == ".pyc" or p.name == "__pycache__" for p in candidate.rglob("*")),
            "Candidate bytecode can shadow source. Export a clean starter or remove __pycache__ first.")
    require(not (out.is_relative_to(kit) or out.is_relative_to(candidate)), "Keep outputs outside the kit and candidate")
    require(candidate == kit / "starter" or not (candidate.is_relative_to(kit) or kit.is_relative_to(candidate)),
            "Candidate must be separate from the adapter")
    sha = digest(candidate)
    for path in task["starter"]["editable"]:
        entry = Path(path).relative_to("starter")
        require((candidate / entry).is_file(), f"Missing candidate file {entry}")
    out.mkdir(parents=True, exist_ok=False)
    trace = out / "trace-1"
    trace.mkdir()
    (out / "candidate-1").mkdir()
    image = task["deployment"]["image"]
    request = {"schema": RUN_SCHEMA, "task": task["id"], "adapter": digest(kit), "candidate": sha, "image": image, "render": render}
    (out / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    base = ["docker", "run", "--rm", "--network", "none", "-e", "PYTHONDONTWRITEBYTECODE=1", "-v", f"{kit}:/rc:ro"]
    gpu = ["--device=/dev/kfd", f"--device=/dev/dri/{render}", "--group-add", "video",
           "--security-opt", "seccomp=unconfined", "-e", "HIP_VISIBLE_DEVICES=0",
           "-e", "AITER_FLYDSL_AOT_CACHE=0", "-e", "FLYDSL_RUNTIME_ENABLE_CACHE=0"]
    cand = ["-v", f"{candidate}:/cand:ro"]

    def container(options, command, dst, err, executable="python3"):
        with (out / dst).open("wb") as stdout, (out / err).open("wb") as stderr:
            subprocess.run([*base, *options, "--entrypoint", executable, image, *command],
                           stdout=stdout, stderr=stderr, check=True)

    def run(step):
        options = [*gpu, "-e", f"HOME=/tmp/home-{step}"]
        if step == "cpu_check":
            container(["-e", "HOME=/tmp"], ["/rc/cpu_check.py"], "cpu_check.txt", "cpu_check.err")
        elif step == "check-1":
            container([*options, "-v", f"{out}:/o:ro"],
                      ["/rc/check.py", "--outputs", "/o/candidate-1", "--candidate-doc", "/o/candidate-1.json",
                       "--run-name", step], "check-1.json", "check-1.err")
        elif step == "trace-1":
            trace_opts = [*options, *cand, "-v", f"{trace}:/tr"]
            calls = ["--side", "candidate", "--calls", str(task["trace_calls"])]
            if task.get("tracer", {}).get("tool") == "torch.profiler":
                container(trace_opts, ["-k", "10", "600", "python3", "/rc/trace_path_torch.py", *calls, "--out", "/tr"],
                          "trace-1/doc.json", "trace-1/err.txt", "timeout")
                relative = "kernel_trace.csv"
                require((trace / relative).stat().st_size, "Empty profiler trace")
            else:
                container(trace_opts, ["--kernel-trace", "--output-format", "csv", "-d", "/tr/prof", "-o", "tr",
                          "--", "python3", "/rc/trace_path.py", *calls], "trace-1/doc.json", "trace-1/err.txt", "rocprofv3")
                traces = list((trace / "prof").rglob("*kernel_trace.csv"))
                require(len(traces) == 1, f"Expected one rocprof trace, got {len(traces)}")
                relative = traces[0].relative_to(trace).as_posix()
            container(["-v", f"{trace}:/tr"], ["/rc/trace_path_read.py", "--report", "/tr/report.json",
                      f"candidate=/tr/doc.json:/tr/{relative}"], "trace-1/read.txt", "trace-1/read.err")
        else:
            side = step.split("-")[0]
            command = ["/rc/side.py", "--side", side, "--run-name", step]
            if side == "candidate":
                options += [*cand, "-v", f"{out / step}:/save"]
                command += ["--save", "/save"]
            container(options, command, f"{step}.json", f"{step}.err")

    with (out / "steps.tsv").open("w") as steps, (out / "run.log").open("w") as log:
        print("step\trc\tstart_unix\tend_unix", file=steps)
        for step in STAGES:
            start, rc = time.time(), 1
            try:
                run(step)
                rc = 0
            except subprocess.CalledProcessError as exc:
                raise ValueError(f"{step} failed (exit {exc.returncode}). See {out}") from exc
            finally:
                print(f"{step} rc={rc}", file=log, flush=True)
                print(step, rc, start, time.time(), sep="\t", file=steps, flush=True)
    require(digest(kit) == request["adapter"] and digest(candidate) == sha, "Input changed during run")
    summary, trace_points = verify(kit, task, out, sha)
    request["records_sha256"] = record_digest(out)
    (out / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    (out / "summary.txt").write_text(summary)
    result_record(task["id"], {"adapter_sha256": request["adapter"]}, task, out, "supplied", summary, trace_points)
    print(summary, end="")


def record_digest(out):
    """Bind the two trace records to the exact numerical checks, timer data and stage times."""
    files = ("cpu_check.txt", "steps.tsv", "run.log", "bar-1.json", "candidate-1.json",
             "check-1.json", "trace-1/doc.json", "trace-1/report.json", "bar-2.json")
    hashes = {}
    for name in files:
        path = out / name
        require(path.is_file() and not path.is_symlink(), "Missing run evidence")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if (out / "request.json").is_file():
        req = read(out / "request.json")
        req.pop("records_sha256", None)
        hashes["request.json"] = req
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def verify_run(kit, task, row, out, key):
    require(not (out / "request.json").is_symlink() and not (out / "trace-1").is_symlink()
            and not (out / "summary.txt").is_symlink(),
            "Unexpected link in supplied run")
    req = read(out / "request.json")
    require(set(req) == {"schema", "adapter", "task", "candidate", "image", "render", "records_sha256"},
            "Incomplete or unexpected request fields")
    require(req.get("schema") == RUN_SCHEMA and req["adapter"] == row["adapter_sha256"],
            "Expected a fresh run of this adapter")
    signature = record_digest(out)
    require(req.get("records_sha256") == signature, "Missing or changed run evidence")
    summary, trace = verify(kit, task, out, req["candidate"])
    require((out / "summary.txt").read_text() == summary, "Recomputed summary differs")
    result = result_record(key, row, task, out, "supplied", summary, trace)
    require(record_digest(out) == signature, "Run changed during verification")
    return summary, result


def emit(action, **fields):
    print(json.dumps({"schema": "flybench.replay-fresh-output/1", "version": VERSION,
                     "profile": PROFILE, "action": action, **fields}, allow_nan=False, sort_keys=True))


def result_record(key, row, task, out, source, summary, trace):
    """Construct a machine-readable receipt from verified records, independently checking the printed score."""
    stages = ("bar-1", "candidate-1", "bar-2")
    docs = {stage: last(out / f"{stage}.json", formal=True) for stage in stages}
    points, ratios = [], []
    for i, point in enumerate(task["points"]):
        samples, notices = {}, []
        for stage, doc in docs.items():
            timing = doc["points"][i]["timing"]
            samples[stage] = {k: timing[k] for k in ("n", "mean_us", "median_us", "rel_se", "stop_reason")}
            if timing["n"] == 3:
                notices.append(f"{stage}: minimum sample count")
            if timing["stop_reason"] != "se":
                notices.append(f"{stage}: stopped at {timing['stop_reason']}")
        first, candidate, second = (samples[stage]["mean_us"] for stage in stages)
        ratios.append((first + second) / (2 * candidate))
        # One symbol may serve several shapes. Preserve the raw sequence for this point's window.
        observed = trace[point["id"]]
        points.append({"id": point["id"], "shape": point["shape"], "kernel": point["kernel"],
                       "deployment_kernel": point["kernel"],
                       "candidate_trace": {"window": point["id"], "calls": observed["calls"],
                                           "symbols": observed["call_kernels"],
                                           "matched_against": "trace_and_timing_compiles"},
                       "aa": second / first, "bar_over_candidate": ratios[-1], "samples": samples, "notes": notices})
    score = math.exp(sum(map(math.log, ratios)) / len(ratios))
    require(summary.strip().splitlines()[-1] == f"RESULT: PASS (score {score:.4f})", "Score and timing records differ")
    return {"key": key, "task": task["id"], "source": source, "coverage": task["coverage"],
            "image": task["deployment"]["image"], "adapter_sha256": row["adapter_sha256"],
            "candidate_sha256": docs["candidate-1"]["candidate"]["tree_sha256"],
            "tracer": task.get("tracer", {}).get("tool", "rocprofv3"), "trace_calls": task["trace_calls"],
            "points": points, "score": round(score, 4)}


def execute(args):
    here = Path(__file__).resolve().parent
    if BUNDLE is None:
        require(__package__, "Use python3 -m flybench replay")
        if os.environ.get("FLYBENCH_ROOT"):
            require(Path(os.environ["FLYBENCH_ROOT"]).resolve() == here.parent,
                    "Unset FLYBENCH_ROOT to use the installed replay catalog")
        root = here / "replay_data"
    else:
        verify_export(here)
        root = here / "replay"
    entries = catalog(root)
    machine = getattr(args, "json", False)
    if args.action in {"list", "check"}:
        for key, row in entries.items():
            adapter(root, key, row)
        if args.action == "list":
            if machine:
                emit("list", ok=True, tasks=entries)
            else:
                for key, row in entries.items():
                    print(f"{key:10} {row['model']:24} {row['deployment']:20} {row['op']} ({len(row['shapes'])})")
        else:
            count = sum(len(row["shapes"]) for row in entries.values())
            if machine:
                emit("check", ok=True, scope="package", tasks=sorted(entries), shapes=count,
                     gpu_runs_verified=0, results=[])
            else:
                print(f"Package OK | {len(entries)} task(s), {count} shape(s). No GPU results checked.")
        return
    key = BUNDLE or args.task
    require(key in entries, f"Unknown replay task {key}")
    row = entries[key]
    kit, task = adapter(root, key, row)
    out = getattr(args, "out", None)
    if args.action == "verify":
        require(out, "Use verify --out DIR with a completed run")
    elif out is not None:
        require(not (out.exists() or out.is_symlink()), "Choose a new output path")
        require(not out.resolve().is_relative_to(here), "Choose a destination outside this package")
    if args.action == "show":
        print(json.dumps(task, indent=2))
        return
    if args.action == "export":
        from .replay_export import export

        info = export(root, key, row, kit, task, out)
        if machine:
            emit("export", ok=True, key=key, **info)
        else:
            print(f"Exported {key} to {out} | SHA256 {info['sha256']}")
        return
    # Installation tools may compile .py files. Only verified source is executed or mounted.
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp).resolve() / "kit"
        shutil.copytree(kit, clean, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        require(digest(clean) == row["adapter_sha256"], "Changed task during copy")
        if args.action == "cpu":
            subprocess.run([sys.executable, "-IB", str(clean / "cpu_check.py")], check=True,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        elif args.action == "start":
            shutil.copytree(clean / "starter", out)
        elif args.action == "controls":
            subprocess.run([sys.executable, "-IBS", str(clean / "controls.py"), str(out.resolve())], check=True)
        elif args.action == "run":
            launch(clean, task, out.resolve(), (args.candidate or clean / "starter").resolve(), args.render)
        elif args.action == "verify":
            summary, result = verify_run(clean, task, row, out, key)
            if machine:
                emit("verify", ok=True, results=[result])
            else:
                print(summary, end="")


def main(args):
    try:
        execute(args)
        return 0
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError,
            subprocess.CalledProcessError) as exc:
        if getattr(args, "json", False):
            emit(args.action, ok=False, error=str(exc))
        else:
            print(f"replay: {exc}", file=sys.stderr)
        return 1


def register(sub):
    parser = sub.add_parser("replay", help=f"local {VERSION} production replay, separate from the frozen suite")
    parser.set_defaults(run=main)
    register_actions(parser)


def register_actions(parser, *, standalone=False):
    actions = parser.add_subparsers(dest="action", required=True)
    for name, help_text in (
        ("list", "list replay tasks"),
        ("show", "print the execution contract"),
        ("check", "check the package offline without scoring"),
        ("start", "copy the editable starter"),
        ("export", "export a standalone task to a new directory or .tar.gz"),
        ("cpu", "run generator, layout and verifier diagnostics with PyTorch"),
        ("controls", "create five diagnostic candidates"),
        ("run", "compare a trusted candidate on one MI355X"),
        ("verify", "verify a completed run supplied with --out DIR"),
    ):
        if standalone and name in {"list", "export"}:
            continue
        p = actions.add_parser(name, help=help_text)
        if name in {"list", "check", "verify", "export"}:
            p.add_argument("--json", action="store_true", help="emit one JSON document")
        if not standalone and name not in {"list", "check"}:
            p.add_argument("task")
        if name in {"start", "controls", "run", "verify", "export"}:
            p.add_argument("--out", type=Path, required=name != "verify")
        if name == "run":
            p.add_argument("--render", required=True, help="leased render node, e.g. renderD128")
            p.add_argument("--candidate", type=Path, help="candidate from start (default starter)")


def verify_export(directory):
    """Check the full standalone inventory before running a task."""
    inventory = directory / "SHA256SUMS"
    require(inventory.is_file() and not inventory.is_symlink(), "Missing SHA256SUMS")
    actual = []
    for path in sorted(directory.rglob("*"), key=lambda p: p.relative_to(directory).as_posix()):
        require(not path.is_symlink(), "Unexpected symlink in export")
        if path.is_dir() or path == inventory:
            continue
        require(path.is_file(), "Unexpected file type in export")
        relative = path.relative_to(directory).as_posix()
        require("\n" not in relative, "Invalid export path")
        actual.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {relative}\n")
    require(inventory.read_bytes() == "".join(actual).encode(), "Export inventory mismatch")


if __name__ == "__main__":
    import argparse

    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=f"FlyBench {VERSION} single-task replay")
    register_actions(parser, standalone=True)
    raise SystemExit(main(parser.parse_args()))
