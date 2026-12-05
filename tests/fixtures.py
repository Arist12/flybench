"""A small synthetic task, and fake workers and oracle that stand in for the GPU processes."""

import json
from pathlib import Path

from flybench import attribution as at
from flybench import catalog, evaluate

FLY = at.CodeObject(1, "memory://7#offset=0x1000&size=64", "memory", sha256="f" * 64)
TORCH = at.CodeObject(2, "file:///opt/venv/lib/libtorch_hip.so#offset=0&size=9", "file")
BLAS = at.CodeObject(3, "file:///opt/rocm/lib/hipblaslt/library/TensileLibrary.co#offset=0&size=9", "file")
SPIN = "_ZN2at4cuda12_GLOBAL__N_111spin_kernelEl"


TOY = "toynorm.bf16.prefill"


def task_json(**changes):
    raw = {
        "schema": "flybench.task/1", "id": TOY, "title": "toy RMSNorm", "family": "norm", "starter_origin": "upstream",
        "models": ["M1"], "entry": {"module": "kernels.norm.toy", "symbols": ["build"]},
        "editable": ["kernels/norm/toy.py"], "subtree": ["kernels/norm/"], "source_files": ["kernels/norm/toy.py"],
        "stock_patches": [], "requires": {},
        "tests": {"visible": ["tests/kernels/test_toy.py"], "expect": {"passed": 1, "skipped": 0}},
        "dtypes": ["bf16"], "distributions": ["normal"],
        "tolerance": {"metric": "allclose", "values": {"bf16": {"atol": 0.02, "rtol": 0.004}}},
        "determinism": "bitwise", "exec_mode": "fresh-eager",
        "timing": {"pairs": 3, "calls_per_block": 5, "warmup_calls": 1, "compile_budget_s": 600,
                   "trial_timeout_s": 120},
        "attribution": {"allowed_foreign": []},
        "shapes": {"visible": [{"id": "v0", "M": 64, "N": 256, "dtype": "bf16"},
                               {"id": "v1", "M": 128, "N": 512, "dtype": "bf16"},
                               {"id": "v2", "M": 3, "N": 33, "dtype": "bf16"}],
                   "timed": ["v0", "v1"],
                   "family": {"M": [1, 4096], "N": [1, 8192], "dtypes": ["bf16"]},
                   "edges": [{"M": 1, "N": 1}], "provenance": {}},
    }
    raw.update(changes)
    return raw


#: A bars entry where production runs the task's FlyDSL code at its own launch (the `production` side).
LAUNCH = {"bar": {"side": "launch", "set_by": "production launch"}, "launch": {}, "launch_from": "production"}


def write_task(root: Path, raw=None, bars=None, suite_protocol=None) -> catalog.Task:
    """The toy task; its bars default to production's launch on every timed shape (`bars=False`: no bars file)."""
    raw = raw or task_json()
    (root / "tasks" / raw["id"]).mkdir(parents=True, exist_ok=True)
    (root / "tasks" / raw["id"] / "task.json").write_text(json.dumps(raw))
    (root / "tasks" / raw["id"] / "task.py").write_text("# toy task layer\n")
    if bars is None:
        bars = {shape: dict(LAUNCH) for shape in raw["shapes"]["timed"]}
    if bars is not False:
        (root / "tasks" / raw["id"] / "bars.json").write_text(json.dumps(
            {"schema": "flybench.bars/1", "task": raw["id"], "shapes": bars}))
    (root / "suite.json").write_text(json.dumps({
        "schema": "flybench.suite/1", "name": "flybench", "version": "test",
        "flydsl": {"version": "0.0", "commit": "0" * 40}, "hardware": {}, "image": None,
        "protocol": suite_protocol or {"timing": {"batch_target_us": 0.0, "hidden_timed": 2}}}))
    suite = catalog.load_suite(root / "suite.json")
    return catalog.load_task(raw["id"], root=root / "tasks", suite=suite)


def _marker(at_ns):
    return at.Dispatch("kernel", SPIN, at_ns, at_ns + 1, code_object_id=2)


class FakeWorker:
    """Answers the evaluator like a worker process; each call's duration is `ns` (per shape where `per_shape` says)."""

    def __init__(self, side, log, *, ns=1000, per_shape=None, extra=None, compile_error=None, digest_flip=False,
                 workspace=1.0, workspace_by_shape=None, host_us=None):
        self.side, self.log, self.ns, self.per_shape = side, log, ns, dict(per_shape or {})
        self.workspace, self.workspace_by_shape = workspace, dict(workspace_by_shape or {})
        #: The host-side time a call reports (None: not reported, as a graph replay).
        self.host_us = host_us
        self.extra, self.compile_error = extra, compile_error
        self.calls: list[tuple[str, str]] = []
        self.produced: set[str] = set()

    def prepare(self, shapes, distributions):
        if self.compile_error:
            raise RuntimeError(self.compile_error)
        return {"bytes": {shape: 1024 for shape in shapes}, "compile_s": {shape: 0.5 for shape in shapes}}

    def call(self, request):
        self.calls.append((request.request_id, request.shape))
        self.produced.add(request.request_id)
        self.log.append(("call", self.side, request.request_id))
        return {"calls": 1, "workspace_mib": self.workspace_by_shape.get(request.shape, self.workspace),
                **({"host_us": self.host_us} if self.host_us is not None else {})}

    def window(self, requests, *, flush, checked):
        raise AssertionError("no batching in these tests")

    def stop(self):
        pass

    def trace(self):
        dispatches = [at.Dispatch("kernel", "FillFunctor", 0, 1, code_object_id=2), *map(_marker, (2, 4, 6, 8))]
        now = 10
        for request_id, shape in self.calls:
            dispatches.append(_marker(now))
            duration = self.per_shape.get(shape, self.ns)
            code = {"external": 3}.get(self.side, 1)
            dispatches.append(at.Dispatch("kernel", f"{self.side}_kernel", now + 2, now + 2 + duration,
                                          code_object_id=code))
            if self.extra and not request_id.startswith("warmup"):
                dispatches.append(self.extra(now + 3 + duration))
            now += duration + 10
            dispatches.append(_marker(now))
            now += 5
        ordered = tuple(sorted(dispatches, key=lambda item: (item.start_ns, item.end_ns)))
        return at.Trace(ordered, {1: FLY, 2: TORCH, 3: BLAS}, frozenset({FLY.sha256}))


class FakeOracle:
    def __init__(self, log, workers, *, wrong=lambda side, request: False):
        self.log, self.workers, self.wrong = log, workers, wrong

    def check(self, requests, sides):
        for side in sides:
            missing = {request.request_id for request in requests} - self.workers[side].produced
            assert not missing, f"checked before {side} produced {sorted(missing)[:2]}"
        return [evaluate.Check(request.request_id, side, not self.wrong(side, request), 0.001, 0.02, "",
                               0.05, digest="d")
                for request in requests for side in sides]


def gates(**changes):
    out = evaluate.Gates(stage=lambda task, patch: (True, "", []),
                         visible_tests=lambda task: {"passed": 1, "skipped": 0, "failed": 0},
                         baselines=lambda: {"stock/kernels/k.py": "0" * 64})
    for key, value in changes.items():
        setattr(out, key, value)
    return out


def run(task, *, workers=None, wrong=None, patch=b"patch", bars=None, hidden_in=None,
        hidden_info=None, unavailable=None, gate_changes=None, dispatch=None, twins=False, calibrate=False):
    log: list = []
    specs = {"candidate": {}, "production": {}, "external": {}}
    for side, change in (workers or {}).items():
        specs[side] = {**specs.get(side, {}), **change}
    made: dict = {}

    def worker(side, lane=0):
        made[side] = FakeWorker(side, log, **specs.get(side, {}))
        return made[side]

    oracle = FakeOracle(log, made, **({"wrong": wrong} if wrong else {}))
    if bars is None:
        from flybench import bars as bars_module

        bars = bars_module.load(task)
        if bars is not None and hidden_in:
            bars = bars.with_hidden({shape: dict(LAUNCH) for shape in hidden_in if shape not in bars.entries})
    evaluation = evaluate.Evaluation(
        task, gates=gates(**(gate_changes or {})), workers=worker, oracle=lambda: oracle,
        secrets=evaluate.Secrets(b"k" * 32), drawn_shapes=["e0"], patch_sha256="f" * 64, rules=at.Rules(),
        bars=bars, unavailable=unavailable, hidden_in=hidden_in,
        hidden_info=hidden_info or ({"evaluated": True} if hidden_in else {"evaluated": False, "why": "no pool"}),
        dispatch=dispatch, twins=twins, calibrate=calibrate)
    return evaluation.run(patch), log, evaluation
