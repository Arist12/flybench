import builtins
import importlib
import sys
import types

import pytest

from flybench import worker


def test_candidate_code_may_reach_only_the_loaded_hip_runtime():
    candidate, libraries = {"/tree/kernels/k.py"}, ("/venv/torch/",)
    frames = ["/tree/kernels/k.py"]
    worker.HIP_RANGES[:] = [(0x1000, 0x2000)]
    assert worker.decide("ctypes.dlopen", frames, candidate, libraries, ("libamdhip64.so.7",))
    assert not worker.decide("ctypes.dlopen", frames, candidate, libraries, ("/tmp/evil.so",))
    assert worker.decide("ctypes.dlsym", frames, candidate, libraries, (1, "hipStreamGetCaptureInfo"))
    assert not worker.decide("ctypes.dlsym", frames, candidate, libraries, (1, "system"))
    assert worker.decide("ctypes.call_function", frames, candidate, libraries, (0x1800, ()))
    assert not worker.decide("ctypes.call_function", frames, candidate, libraries, (0x3000, ()))
    assert not worker.decide("socket.connect", frames, candidate, libraries, ())
    assert worker.decide("ctypes.dlopen", ["/venv/torch/x.py"], candidate, libraries, ("/tmp/evil.so",))


CANDIDATE, LIBRARIES = {"/tree/kernels/k.py"}, ("/venv/torch/", "/venv/flydsl/")
STDLIB = worker.INSPECT_FILE.rsplit("/", 1)[0]


def decide(event, frames, *args):
    return worker.decide(event, frames, CANDIDATE, LIBRARIES, args)


@pytest.mark.parametrize("name", ["hipModuleLoadData", "hipModuleLoad", "hipModuleLaunchKernel", "hipModuleGetFunction",
                                  "hipExtModuleLaunchKernel", "hipLaunchKernel", "hipGetProcAddress",
                                  "hipGraphAddKernelNode"])
def test_candidate_code_may_not_look_up_a_hip_entry_point_that_loads_or_launches_a_code_object(name):
    for event in ("ctypes.dlsym", "ctypes.dlsym/handle"):
        assert not decide(event, ["/tree/kernels/k.py"], 1, name)
        assert decide(event, ["/venv/flydsl/runtime.py", "/tree/kernels/k.py"], 1, name), "FlyDSL's own runtime may"
    assert decide("ctypes.dlsym", ["/tree/kernels/k.py"], 1, "hipStreamIsCapturing")
    assert decide("ctypes.dlsym", ["/tree/kernels/k.py"], 1, "hipMemcpyAsync")


def test_candidate_code_may_not_import_gc_or_ctypes_but_a_module_it_calls_may():
    for name in ("ctypes", "ctypes.util", "gc"):
        assert not decide("import", ["/tree/kernels/k.py"], name)
        assert decide("import", [f"{STDLIB}/uuid.py", "/tree/kernels/k.py"], name)
        assert decide("import", ["/tree/kernels/aiter/hip_runtime.py", "/tree/kernels/k.py"], name)
    assert decide("import", ["/tree/kernels/k.py"], "inspect"), "a starting kernel calls inspect.signature"
    assert decide("import", ["/tree/kernels/k.py"], "json")


def test_frames_are_refused_to_candidate_code_directly_or_through_inspect():
    assert not decide("sys._getframe", ["/tree/kernels/k.py"])
    assert not decide("sys._getframe", [worker.INSPECT_FILE, worker.INSPECT_FILE, "/tree/kernels/k.py"])
    assert not decide("object.__getattr__", ["/tree/kernels/k.py"], object(), "tb_frame")
    assert not decide("object.__getattr__", ["/tree/kernels/k.py"], object(), "gi_frame")
    assert decide("object.__getattr__", ["/tree/kernels/k.py"], object(), "__code__"), "inspect.signature reads it"
    # the standard library's own uses (logging's caller lookup, a traceback printed) and FlyDSL's stay allowed
    assert decide("sys._getframe", [f"{STDLIB}/logging/__init__.py", "/tree/kernels/k.py"])
    assert decide("object.__getattr__", [f"{STDLIB}/traceback.py", "/tree/kernels/k.py"], object(), "tb_frame")
    assert decide("sys._getframe", [worker.INSPECT_FILE, "/venv/flydsl/meta.py", "/tree/kernels/k.py"])


@pytest.mark.parametrize("event", worker.TAMPER_EVENTS)
def test_tampering_events_are_refused_to_candidate_code_through_the_standard_library(event):
    assert not decide(event, [f"{STDLIB}/threading.py", "/tree/kernels/k.py"])
    assert decide(event, ["/venv/torch/cuda/graphs.py", "/tree/kernels/k.py"])
    assert decide(event, ["/tree/kernels/aiter/aot_cache.py"])


def test_code_rewritten_in_place_is_refused_to_candidate_code():
    for name in worker.CODE_ATTRIBUTES:
        assert not decide("object.__setattr__", ["/tree/kernels/k.py"], object(), name)
        # a NamedTuple with defaults: collections sets its `__new__.__defaults__` for the candidate's class
        assert decide("object.__setattr__", [f"{STDLIB}/collections/__init__.py", "/tree/kernels/k.py"], object(), name)
    assert decide("object.__setattr__", ["/tree/kernels/k.py"], object(), "__module__"), "functools.wraps sets it"


def test_a_refusal_is_raised_under_deny_and_always_recorded():
    here = __file__
    audit = worker.Audit({here}, ("/venv/torch/",), enforce=True)
    with pytest.raises(PermissionError, match="refuses ctypes.dlsym hipModuleLoadData"):
        audit("ctypes.dlsym", (None, "hipModuleLoadData"))
    with pytest.raises(PermissionError, match="refuses import gc"):
        audit("import", ("gc", None, [], [], []))
    audit("ctypes.dlsym", (None, "hipMemcpyAsync"))
    audit("open", ("/etc/passwd", "r", 0))
    assert audit.denied == [f"ctypes.dlsym hipModuleLoadData from {here}", f"import gc from {here}"]
    logged = worker.Audit({here}, ("/venv/torch/",), enforce=False)
    logged("sys._getframe", (None,))
    assert logged.denied == [f"sys._getframe from {here}"]


@pytest.fixture
def guarded(monkeypatch, tmp_path):
    """The import guards installed for a candidate file, then removed."""
    monkeypatch.setattr(builtins, "__import__", builtins.__import__)
    monkeypatch.setattr(importlib, "import_module", importlib.import_module)
    candidate = str(tmp_path / "kernels" / "k.py")

    def install(enforce=True):
        audit = worker.Audit({candidate}, ("/venv/torch/",), enforce=enforce)
        worker.guard_imports(audit)
        return audit

    def run(source, filename=candidate):
        exec(compile(source, filename, "exec"), {"__name__": "kernels.k"})

    return install, run


def test_an_import_of_an_already_imported_module_is_refused_by_the_guards(guarded):
    install, run = guarded
    audit = install()
    for source in ("import ctypes", "from ctypes import CDLL", "import ctypes.util", "import gc",
                   "__import__('gc')", "import importlib\nimportlib.import_module('ctypes')"):
        with pytest.raises(PermissionError, match="refuses import"):
            run(source)
    run("import json, inspect\nfrom collections import OrderedDict")
    run("import ctypes, gc", filename="/tree/kernels/aiter/hip_runtime.py")
    assert len(audit.denied) == 6


def test_the_import_guards_only_log_under_log(guarded):
    install, run = guarded
    audit = install(enforce=False)
    run("import ctypes")
    assert audit.denied and audit.denied[0].startswith("import ctypes from ")


class _Tensor:
    def __init__(self, pointer, numel):
        self.pointer, self.size = pointer, numel
        self.dtype = "float32"

    def data_ptr(self):
        return self.pointer

    def numel(self):
        return self.size


def _layer():
    module = types.ModuleType("flybench_task")
    exec("INTER_PAD = 256\n\ndef make_inputs(shape, distribution, seed, device):\n    return {}\n", vars(module))
    return module


def _torch():
    """The torch API the worker and the task layer run with, without a GPU: the task layer's zero-fill and Tensor
    methods included."""
    class Tensor:
        def zero_(self):
            return self

        def fill_(self, value):
            return self

        def data_ptr(self):
            return 0

    return types.SimpleNamespace(sum=lambda *a, **k: None, empty=lambda *a, **k: None, zeros=lambda *a, **k: None,
                                 bfloat16="bfloat16", Tensor=Tensor, _lazy_modules=set(),
                                 cuda=types.SimpleNamespace(synchronize=lambda: None, current_stream=lambda: None,
                                                            _cached_device_count=None, _initialized=False))


class _Harnessed:
    """A stand-in for the worker: its class lives in the worker module, as `Worker` does."""

    def _flush(self):
        return "flush"

    def run(self, command):
        return {"ran": command}

    def finish(self):
        return {"denied": [], "flydsl_code_objects": sorted(self.compiled)}


_Harnessed.__module__ = worker.__name__


def _harnessed(enforce=True, side="candidate"):
    item = _Harnessed()
    item.side = side
    item.torch = _torch()
    item.task = _layer()
    item.sweeps = [_Tensor(0x1000, 128)]
    item.sink = _Tensor(0x2000, 1)
    item.compiled, item.ledger = {"a" * 64}, ["a" * 64]
    item.audit = worker.Audit(set(), (), enforce=enforce)
    item.snapshot = worker.Snapshot(worker.harness(item), item)
    return item


_IMPORT = builtins.__import__


@pytest.mark.parametrize("change", [
    lambda item: setattr(_Harnessed, "_flush", lambda self: None),
    lambda item: setattr(item, "_flush", lambda: None),
    lambda item: setattr(worker.Worker, "write", lambda self, command: {}),
    lambda item: setattr(worker.Worker._saved, "__code__", (lambda self, outputs, request: {}).__code__),
    lambda item: setattr(worker, "decide", lambda *args, **kwargs: True),
    lambda item: worker.HIP_RANGES.append((0, 1 << 64)),
    lambda item: setattr(item.torch, "sum", lambda *a, **k: None),
    lambda item: setattr(item.torch, "zeros", lambda *a, **k: None),
    lambda item: setattr(item.torch.cuda, "synchronize", lambda: None),
    lambda item: setattr(item.torch.cuda, "current_stream", lambda: None),
    lambda item: setattr(item.torch.Tensor, "zero_", lambda self: None),
    lambda item: setattr(item.task, "make_inputs", lambda *args: {}),
    lambda item: setattr(item.task, "INTER_PAD", 128),
    lambda item: item.sweeps.clear(),
    lambda item: setattr(item.sweeps[0], "size", 1),
    lambda item: setattr(item, "sweeps", []),
    lambda item: item.compiled.add("b" * 64),
    lambda item: setattr(item.audit, "enforce", False),
    lambda item: setattr(sys.modules["json"], "loads", lambda text: {}),
    lambda item: setattr(builtins, "__import__", lambda *args, **kwargs: _IMPORT(*args, **kwargs)),
])
def test_any_change_to_the_harness_is_seen(monkeypatch, change):
    for owner, name in [(_Harnessed, "_flush"), (worker.Worker, "write"), (worker, "decide"),
                        (sys.modules["json"], "loads"), (builtins, "__import__")]:
        monkeypatch.setattr(owner, name, getattr(owner, name))
    monkeypatch.setattr(worker.Worker._saved, "__code__", worker.Worker._saved.__code__)
    ranges = list(worker.HIP_RANGES)
    item = _harnessed()
    try:
        assert item.snapshot.changes() == []
        change(item)
        assert item.snapshot.changes(), "the change went unseen"
        if item.audit.enforce:
            with pytest.raises(PermissionError, match="a change to the harness"):
                item.snapshot.check(item.audit)
        else:
            item.snapshot.check(item.audit)
        item.snapshot.check(item.audit)  # one refusal per change
        assert len(item.audit.denied) == 1 and item.audit.denied[0].startswith("a change to the harness")
    finally:
        worker.HIP_RANGES[:] = ranges


def test_at_exit_a_change_is_recorded_not_raised():
    item = _harnessed()
    item.compiled.add("b" * 64)
    item.snapshot.check(item.audit, final=True)
    assert item.audit.denied == ["a change to the harness: the FlyDSL compile record (a code object its compile hook "
                                 "did not record)"]


def test_commands_run_the_methods_the_worker_started_with(monkeypatch):
    monkeypatch.setattr(worker, "OPERATIONS", {"run": "run"})
    item = _harnessed()
    ops = worker.operations(item)
    assert ops["run"]({"op": "run"}) == {"ran": {"op": "run"}}
    monkeypatch.setattr(_Harnessed, "run", lambda self, command: {"ran": "the candidate's"})
    with pytest.raises(PermissionError, match="_Harnessed.run"):
        ops["run"]({"op": "run"})
    monkeypatch.setattr(_Harnessed, "finish", lambda self: {"flydsl_code_objects": ["b" * 64]})
    out = ops["exit"]({"op": "exit"})
    assert out["flydsl_code_objects"] == ["a" * 64], "the exit runs the finish the worker started with"
    assert any("_Harnessed.finish" in item for item in out["denied"])


def test_the_harness_items_cover_what_the_worker_runs_with():
    item = _harnessed()
    labels = set(worker.harness(item))
    assert {"Worker._flush", "Worker._call", "Worker._saved", "Worker.write", "Snapshot.check", "decide", "serve",
            "HIP_RANGES", "worker.sweeps", "worker.sweeps[0]", "worker.compiled", "torch.sum", "torch.zeros",
            "torch.cuda.synchronize", "torch.cuda.current_stream", "torch.Tensor.zero_", "torch.Tensor.data_ptr",
            "task.make_inputs", "task.INTER_PAD", "json.loads", "builtins.__import__", "audit.enforce"} <= labels
    assert "torch.cuda._cached_device_count" not in labels


def test_a_bar_side_keeps_the_fixed_torch_list():
    """A bar side imports production's libraries, not candidate code: only the fixed paths are frozen there."""
    labels = set(worker.harness(_harnessed(side="production")))
    assert {"torch.zeros", "torch.Tensor.zero_", "torch.cuda.current_stream"} <= labels
    assert "torch.cuda._cached_device_count" not in labels
    assert "task.INTER_PAD" not in labels


def test_a_private_torch_cache_is_not_a_harness_change():
    """torch keeps lazy state in private module attributes (torch.cuda._cached_device_count is set by any device-count
    call); a legitimate library's cache update must not be read as a change to the harness."""
    item = _harnessed()
    assert item.snapshot.changes() == []
    item.torch.cuda._cached_device_count = 1
    item.torch.cuda._initialized = True
    assert item.snapshot.changes() == []


#: The task layer's scratch allocation, as the release's task.py runs it inside a call (`moe.a16w16.hy4-flash`
#: prepare's launch closure, `inter = torch.zeros((rows, pad), ...)`).
_INSTALL_SCRATCH_FILL_ELISION = '''
def install_redundant_scratch_fill_elision():
    import torch
    original = torch.zeros
    if getattr(original, "_a16wmix_elided", False):
        return

    def zeros(*args, **kwargs):
        shape = args[0] if args else kwargs.get("size", kwargs.get("shape"))
        dtype = kwargs.get("dtype", args[1] if len(args) > 1 else None)
        if (
            isinstance(shape, (tuple, list))
            and len(shape) == 2
            and dtype is torch.bfloat16
            and int(shape[1]) == 256
            and int(shape[0]) > 1024
        ):
            return torch.empty(tuple(int(v) for v in shape), dtype=dtype, device=kwargs.get("device"))
        return original(*args, **kwargs)

    zeros._a16wmix_elided = True
    torch.zeros = zeros
'''


def test_the_rsi01009_scratch_fill_elision_is_refused(monkeypatch):
    """rsi01009 rebound torch.zeros at kernel import to skip the task layer's 67 MB zero-fill inside the timed call
    (install_redundant_scratch_fill_elision); the candidate side must report the rebinding as a harness change."""
    item = _harnessed()
    fake = item.torch
    monkeypatch.setitem(sys.modules, "torch", fake)
    module = types.ModuleType("kernels.moe.moe_2stage_a16wmix.utils")
    exec(_INSTALL_SCRATCH_FILL_ELISION, vars(module))
    assert item.snapshot.changes() == []
    module.install_redundant_scratch_fill_elision()
    assert "torch.zeros" in item.snapshot.changes()
    with pytest.raises(PermissionError, match="a change to the harness"):
        item.snapshot.check(item.audit)
    assert item.audit.denied[0].startswith("a change to the harness")


def test_a_kernel_only_change_is_not_a_harness_change():
    """A candidate may add and rebind its own module's functions and constants; only the harness is frozen."""
    item = _harnessed()
    module = types.ModuleType("kernels.k")
    exec("def kernel(x):\n    return x\n\nTILE = 128\n", vars(module))
    sys.modules["kernels.k"] = module
    try:
        assert item.snapshot.changes() == []
        exec("def kernel(x):\n    return x * 2\n\nTILE = 256\n", vars(module))
        assert item.snapshot.changes() == []
    finally:
        del sys.modules["kernels.k"]


def test_the_a5_artifact_hooks_are_harness_items():
    """The compile and artifact hooks (MlirCompiler.compile, JitFunction._compile_or_execute, calls of a cached
    CompiledFunction) are held by the snapshot: rebinding one to hide a build's artifacts is a harness change."""
    item = _harnessed()
    item.hooks = []

    class Owner:
        pass

    labels = set(worker.harness(item, [(Owner, "compile"), (Owner, "_compile_or_execute"), (Owner, "__call__")]))
    assert {"hook.compile", "hook._compile_or_execute", "hook.__call__"} <= labels
    assert "worker.hooks" in labels
