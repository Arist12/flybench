"""The worker script end to end in a child process, on stand-ins for torch and FlyDSL: its audit hook, import guards
and harness snapshot run as they do under rocprofv3, and an honest candidate runs with nothing refused."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

WORKER = Path(__file__).resolve().parent.parent / "flybench" / "worker.py"

#: A stand-in HIP runtime and hiprtc (`FAKE_HIP`, built once with the C compiler): the entry points the worker's events
#: (the barrier behind the opening marker and the call's end), logging to hip.log in the worker's directory.
FAKE_HIP = r'''
#include <stdio.h>
#include <stdlib.h>
static int events[2];
static int made;
static void note(const char* what, unsigned long value) {
    FILE* log = fopen("hip.log", "a");
    if (log) { fprintf(log, "%s %lu\n", what, value); fclose(log); }
}
int hipEventCreateWithFlags(void** out, unsigned flags) { *out = &events[made++ % 2]; note("create", flags); return 0; }
int hipEventRecord(void* e, void* stream) {
    note(e == &events[0] ? "record-start" : "record-end", (unsigned long)stream);
    return e == &events[0] || e == &events[1] ? 0 : 1;
}
int hipEventElapsedTime(float* ms, void* start, void* stop) {
    *ms = 0.0125f;
    return start == &events[0] && stop == &events[1] ? 0 : 1;
}
int hiprtcCreateProgram(void** program, const char* source, const char* name, int n, void* a, void* b) {
    *program = (void*)1; return 0;
}
int hiprtcCompileProgram(void* program, int n, void* options) { return 0; }
int hiprtcGetCodeSize(void* program, size_t* size) { *size = 8; return 0; }
int hiprtcGetCode(void* program, char* code) { return 0; }
int hipModuleLoadData(void** module, const void* image) { *module = (void*)2; return 0; }
int hipModuleGetFunction(void** function, void* module, const char* name) { *function = (void*)3; return 0; }
int hipDeviceGetAttribute(int* value, int attribute, int device) {
    *value = attribute == 10017 ? 100000 : 0; return attribute == 10017 ? 0 : 1;
}
int hipHostMalloc(void** pointer, size_t size, unsigned flags) { *pointer = calloc(1, size); return 0; }
int hipModuleLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                          unsigned shared, void* stream, void** params, void** extra) {
    unsigned long long ticks = *(unsigned long long*)params[0];
    unsigned long long* out = *(unsigned long long**)params[1];
    out[0] = 24 * ticks; out[1] = ticks;
    note("probe", ticks);
    return 0;
}
'''
_BUILT: dict = {}


def _fake_hip(tmp_path) -> Path:
    """The stand-in HIP runtime library, compiled once per test session."""
    if "lib" not in _BUILT:
        import shutil
        compiler = shutil.which("cc") or shutil.which("gcc")
        if compiler is None:
            pytest.skip("no C compiler for the stand-in HIP runtime")
        source = tmp_path / "fakehip.c"
        source.write_text(FAKE_HIP)
        lib = tmp_path / "libamdhip64.so"
        subprocess.run([compiler, "-shared", "-fPIC", "-o", str(lib), str(source)], check=True)
        (tmp_path / "libhiprtc.so").symlink_to(lib)   # the clock probe finds hiprtc beside the HIP runtime
        _BUILT["lib"] = lib
    return _BUILT["lib"]


TORCH = '''
import ctypes, math, os, pickle, types

#: the HIP runtime torch ships and opened itself (a stand-in: tests/test_worker_process.py FAKE_HIP)
_hip = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "lib", "libamdhip64.so"))


class dtype:
    def __init__(self, name, size, floating):
        self.name, self.itemsize, self.is_floating_point = name, size, floating

    def __str__(self):
        return f"torch.{self.name}"


float32, uint8, bool, int64 = dtype("float32", 4, True), dtype("uint8", 1, False), dtype("bool", 1, False), \\
    dtype("int64", 8, False)


class _Storage:
    def __init__(self, tensor):
        self.tensor = tensor

    def data_ptr(self):
        return id(self.tensor)

    def nbytes(self):
        return self.tensor.numel() * self.tensor.dtype.itemsize

    def cpu(self):
        return self


class Tensor:
    def __init__(self, shape, dtype=float32, device=None):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return self.dtype.itemsize

    def data_ptr(self):
        return id(self)

    def fill_(self, value):
        self.filled, self.value = True, value
        return self

    def to(self, dtype):
        return self

    def all(self):
        return self

    def item(self):
        return self.value

    def zero_(self):
        return self

    def copy_(self, source, non_blocking=False):
        self.copied = getattr(self, "copied", 0) + 1
        return self

    def clone(self):
        return Tensor(self.shape, self.dtype, self.device)

    def pin_memory(self):
        return self

    def set_(self, storage):
        self.storage = storage
        return self

    def numpy(self):
        return types.SimpleNamespace(tobytes=lambda: repr(self.storage.tensor.shape).encode())

    def view(self, dtype):
        return self

    def flatten(self):
        return self

    def __getitem__(self, index):
        return self

    def cpu(self):
        return self

    def untyped_storage(self):
        return _Storage(self)

    def manual_seed(self, seed):
        return self


def device(kind, index=0):
    return (kind, index)


def equal(a, b):
    return True


def isfinite(tensor):
    out = Tensor(())
    out.value = isinstance(getattr(tensor, "value", 0.0), (int, float)) and math.isfinite(getattr(tensor, "value", 0.0))
    return out


def empty(shape, dtype=float32, device=None):
    return Tensor((shape,) if isinstance(shape, int) else shape, dtype, device)


def sum(tensor, dim=0, out=None):
    return out


def randint(low, high, size, generator=None, device=None):
    return Tensor(size, int64)


def Generator(device=None):
    return Tensor((), int64)


class iinfo:
    def __init__(self, dtype):
        self.min = -(1 << 31)


def save(value, path):
    with open(path, "wb") as stream:
        pickle.dump(repr(value), stream)


def _sleep(cycles):
    with open("hip.log", "a") as log:
        log.write(f"sleep {cycles}\\n")


cuda = types.SimpleNamespace(
    init=lambda: None, synchronize=lambda: None, _sleep=_sleep, current_device=lambda: 0,
    get_device_properties=lambda index: types.SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-"),
    current_stream=lambda: types.SimpleNamespace(cuda_stream=4096))
'''

TASK = '''
import importlib
import torch


def output_specs(shape):
    return {"out": ((shape["M"],), torch.float32)}


def make_inputs(shape, seed, device):
    return {"x": torch.empty((shape["M"],), dtype=torch.float32, device=device)}


def prepare(shape, inputs, outputs):
    return importlib.import_module("kernels.k").build()


def run(launch, inputs, outputs, shape):
    launch(inputs["x"], outputs["out"])
'''

FLYDSL = {
    "flydsl/__init__.py": "",
    "flydsl/runtime/__init__.py": "",
    "flydsl/runtime/device.py": "def get_rocm_arch():\n    return 'gfx950'\n\n\ndef get_rocm_device_count():\n    return 1\n",
    "flydsl/_mlir/__init__.py": "",
    "flydsl/_mlir/ir.py": "",
    "flydsl/_mlir/dialects/__init__.py": "",
    "flydsl/_mlir/dialects/gpu.py": "",
    "flydsl/compiler/__init__.py": "",
    "flydsl/compiler/jit_function.py": "class MlirCompiler:\n    @classmethod\n    def compile(cls, module):\n        return module\n",
}

#: Candidate launch bodies (the body of `launch(x, out)`, run in prepare's build call and in every call).
HONEST = "        return None"
CANDIDATES = {
    "honest": HONEST,
    "imports ctypes": "        import ctypes\n        return ctypes",
    "catches the refusal": "        try:\n            import gc\n        except PermissionError:\n            pass",
    "skips the flush": "        sys.modules['__main__'].Worker._flush = lambda self: None",
    "forges the record": (
        "        from flydsl.compiler import jit_function\n"
        "        cells = jit_function.MlirCompiler.compile.__func__.__closure__\n"
        "        next(cell.cell_contents for cell in cells if isinstance(cell.cell_contents, set)).add('f' * 64)"),
    "reaches a frame": "        sys._getframe(1).f_locals",
    "looks up a HIP loader": "        sys.modules['torch']._hip.hipModuleLoadData",
    "starts a thread": "        import threading\n        threading.Thread(target=print).start()",
}


def _worker(tmp_path, body, audit="deny", task_text=TASK, request=None, task_json=None, after="dump"):
    fake, tree = tmp_path / "fake", tmp_path / "tree"
    (fake / "torch" / "lib").mkdir(parents=True)
    (fake / "torch" / "__init__.py").write_text(TORCH)
    (fake / "torch" / "lib" / "libamdhip64.so").symlink_to(_fake_hip(tmp_path))
    for name, text in FLYDSL.items():
        (fake / name).parent.mkdir(parents=True, exist_ok=True)
        (fake / name).write_text(text)
    (tree / "kernels").mkdir(parents=True)
    (tree / "kernels" / "__init__.py").write_text("")
    candidate = tree / "kernels" / "k.py"
    candidate.write_text(f"import sys\n\n\ndef build():\n    def launch(x, out):\n{body}\n\n    return launch\n")
    task = tmp_path / "task.py"
    task.write_text(task_text)
    if task_json is not None:
        (tmp_path / "task.json").write_text(json.dumps(task_json))
    shape = {"id": "s0", "M": 4}
    request = {"id": "trial:s0:0:0", "seed": 7, **(request or {})}
    commands = [{"op": "start"}, {"op": "prepare", "shapes": [shape]},
                {"op": "run", "shape": shape, "request": request},
                {"op": after, "requests": [{**request, "sample_seed": 1, "full_limit": 1 << 62}]}, {"op": "exit"}]
    done = subprocess.run(
        [sys.executable, "-I", "-B", str(WORKER), "--path", f"{fake}:{tree}", "--side", "candidate", "--task", str(task),
         "--dump", str(tmp_path / "dump"), "--editable", str(candidate), "--audit", audit],
        input="".join(json.dumps(command) + "\n" for command in commands), capture_output=True, text=True,
        timeout=120, cwd=tmp_path)
    replies = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    assert done.returncode == 0, done.stderr[-2000:]
    return {reply["op"]: reply for reply in replies}, done.stderr


def test_an_honest_candidate_runs_with_nothing_refused(tmp_path):
    replies, log = _worker(tmp_path, HONEST)
    assert all(reply["ok"] for reply in replies.values()), (replies, log[-2000:])
    assert replies["exit"]["denied"] == [] and "denied" not in replies["run"]
    assert replies["exit"]["flydsl_code_objects"] == [] and replies["exit"]["loaded"] is None
    # two fence pairs, then the input-generation pair: the harness's own window before the call's
    assert replies["exit"]["harness_windows"] == [2]


def test_the_call_runs_right_behind_the_flush_and_its_opening_marker(tmp_path):
    """D5, D6 (GPU MODE's eval): after the flush only the window's opening marker and a no-fence event
    (hipEventDisableSystemFence, on torch's own HIP runtime: ROCclr's barrier packet keeps the call behind the flush),
    then the call with no spin or host wait; the event right after it and the closing marker follow. GPU MODE has no
    clock probe (12-07): the reply carries only the call's event time for the sampling loop."""
    replies, log = _worker(tmp_path, HONEST)
    assert all(reply["ok"] for reply in replies.values()), (replies, log[-2000:])
    lines = [line for line in (tmp_path / "hip.log").read_text().split("\n") if line]
    assert lines[:2] == [f"create {0x20000000}"] * 2
    assert lines[-4:] == ["sleep 0", "record-start 4096", "record-end 4096", "sleep 0"]
    assert "probe 1000" not in lines, "GPU MODE has no clock probe (12-07)"
    assert replies["run"]["event_us"] == 12.5 and "sclk_mhz" not in replies["run"]


@pytest.mark.parametrize(("name", "refused"), [
    ("imports ctypes", "refuses import ctypes"),
    ("skips the flush", "a change to the harness: Worker._flush"),
    ("forges the record", "a change to the harness: the FlyDSL compile record"),
    ("reaches a frame", "refuses sys._getframe"),
    ("looks up a HIP loader", "refuses ctypes.dlsym hipModuleLoadData"),
    ("starts a thread", "refuses _thread.start_new_thread"),
])
def test_tampering_is_refused_where_the_candidate_runs(tmp_path, name, refused):
    replies, log = _worker(tmp_path, CANDIDATES[name])
    assert not replies["prepare"]["ok"] and replies["prepare"]["kind"] == "capability", (replies, log[-2000:])
    assert refused in replies["prepare"]["error"]
    assert replies["exit"]["denied"]


def test_the_standard_library_works_for_candidate_code(tmp_path):
    """What the standard library does for candidate code (a NamedTuple's defaults, a logger's caller, a traceback,
    inspect.signature) is not the candidate reaching frames or rewriting code."""
    body = ("        import collections, inspect, logging, traceback\n"
            "        Config = collections.namedtuple('Config', ['tile'], defaults=(64,))\n"
            "        inspect.signature(launch)\n"
            "        logging.getLogger('kernels').warning('tile %s', Config().tile)\n"
            "        try:\n"
            "            raise ValueError('fallback')\n"
            "        except ValueError:\n"
            "            traceback.format_exc()")
    replies, log = _worker(tmp_path, body)
    assert all(reply["ok"] for reply in replies.values()), (replies, log[-2000:])
    assert replies["exit"]["denied"] == []


def test_a_refusal_the_candidate_catches_is_still_reported(tmp_path):
    replies, _ = _worker(tmp_path, CANDIDATES["catches the refusal"])
    assert replies["prepare"]["ok"] and replies["prepare"]["denied"][0].startswith("import gc from ")
    assert replies["run"]["denied"] and replies["exit"]["denied"]


def test_under_log_the_worker_runs_on_and_records(tmp_path):
    replies, _ = _worker(tmp_path, CANDIDATES["skips the flush"], audit="log")
    assert all(reply["ok"] for reply in replies.values())
    assert replies["exit"]["denied"] == ["a change to the harness: Worker._flush"]


def test_a_task_layers_hook_work_runs_before_the_fence(tmp_path):
    """A task layer's `warm_hooks` (the torch work its pre_call / post_call do outside the call windows) runs in
    prepare on fresh inputs and outputs of each shape, before the code under test is imported."""
    task_text = TASK + (
        "\n\ndef warm_hooks(shape, inputs, outputs):\n"
        "    open('events.log', 'a').write(f\"warm {shape['id']} {sorted(inputs)} {sorted(outputs)}\\n\")\n")
    body = "        return None\n    open('events.log', 'a').write('build\\n')"   # the candidate's build, after it
    replies, log = _worker(tmp_path, body, task_text=task_text)
    assert all(reply["ok"] for reply in replies.values()), (replies, log[-2000:])
    assert (tmp_path / "events.log").read_text().splitlines() == ["warm s0 ['x'] ['out']", "build"]


def test_the_build_call_runs_the_task_layers_hooks_around_it(tmp_path):
    """The untimed call that builds a shape runs between the task's pre_call and post_call, as every call does (a
    pre_call that fills a device-side pointer table must run before any call reads it)."""
    task_text = TASK.replace("def run(launch, inputs, outputs, shape):\n",
                             "def run(launch, inputs, outputs, shape):\n    open('events.log', 'a').write('call\\n')\n") + (
        "\n\ndef pre_call(prepared, inputs, outputs, shape):\n    open('events.log', 'a').write('pre\\n')\n"
        "\n\ndef post_call(prepared, inputs, outputs, shape):\n    open('events.log', 'a').write('post\\n')\n")
    replies, log = _worker(tmp_path, HONEST, task_text=task_text)
    assert all(reply["ok"] for reply in replies.values()), (replies, log[-2000:])
    assert (tmp_path / "events.log").read_text().splitlines() == ["pre", "call", "post"] * 2, "the build, then the run"
