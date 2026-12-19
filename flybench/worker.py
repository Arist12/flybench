"""The worker process: runs one side (candidate, production, external or torch; a bar side's replica) of one task.

Started by the driver under rocprofv3 with an environment built from
nothing. It is the only process that imports code under test. It speaks JSON
lines on the original stdout; everything else written to stdout, including
by the code under test, goes to stderr. It reports no GPU time: that is read
from the profiler trace after it exits. Under eager calls it reports each
call's host-side time (`host_us`: the wall time of the launch, measured before
the GPU is synchronized), an advisory the evaluator never scores, and, for the
sampling loop only, each call's event-timed GPU time (`event_us`): the scored
time is still read from the trace.

It runs one call per command. Before the code under test is imported it runs
the evaluator's own GPU work once per shape and marks a
fence holding one flush, so the trace shows which code objects and kernels
are the evaluator's and what its flush looks like; a second, empty fence
follows the compile. FlyDSL's compile path is hooked to record the content
hash of every code object it emits, and the code objects loaded in the
process are hashed before it exits: attribution reads content, never kernel
names.

The code under test runs in this process beside the harness, so the harness
guards itself, as far as one Python process can (the driver's checks of the
trace, `attribution.outside`, do not depend on it): an audit hook refuses
candidate code a socket, a process, a binary, any HIP entry point that loads
or launches a code object, gc and ctypes, the evaluator's frames, threads,
tracing and in-place code rewrites (`decide`); and everything the harness runs
with is snapshotted before any candidate code runs and checked at the edges
of every call window and after every command (`Snapshot`). A refusal the
candidate's code catches is still reported: every reply carries `denied`.

Every call starts from a clean-cold cache (RULES D6): a read of the whole
768 MiB flush buffer, written once when the worker starts, evicts what the
caches held (its write-back runs in the read, outside the call) and leaves them
holding clean lines. A flush that wrote the buffer instead would leave them
dirty, and a kernel that allocates in the cache would pay that write-back inside
its own timed window while one that streams past the cache would not.

The call is enqueued right behind the flush on the same stream, as GPU MODE's
eval enqueues its timed call right behind its flush (D5, D6): between them
only the window's opening marker and an AQL barrier, and no host sync. Nothing
holds the GPU while the host enqueues the call: its time is its span in the
trace, from its first GPU op's start to its last op's end, so the gaps the call
itself makes (host time between its kernels, a host sync inside it) count.

A call whose request says `graph` (a decode shape; the worker runs under
`--graph`) is captured in a HIP graph on its own inputs and outputs, outside
the marked window, and the graph is replayed once inside it: the call runs as a
serving engine's decode step runs it, and a call that syncs with the host or
cannot be captured fails. Any other call runs eagerly.

Every call is a single call: no call shares its window with another.

The worker runs under `python -I -B`: its import path comes in `--path`, so
nothing in the candidate's tree runs at interpreter start.

Runs as a script under the FlyDSL runtime interpreter, so it imports nothing
from `flybench`.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
import types
import zlib
from pathlib import Path

#: The flush (RULES D6): 768 MiB, the smallest read that times a call within 1% of a fully cold one on MI355X (design
#: log E1; 256 MiB, Triton's and SOL-ExecBench's, leaves a 64 MiB input 29% faster).
FLUSH_BYTES = 768 << 20
SAMPLES = 1 << 20
#: A prepared call's float outputs are read for non-finite values in pieces of this many elements (`_finite`).
FINITE_ELEMENTS = 1 << 28
NETWORK_EVENTS = ("socket.",)
PROCESS_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "pty.spawn")
BINARY_EVENTS = ("ctypes.dlopen", "ctypes.dlsym", "ctypes.dlsym/handle", "ctypes.call_function")
NAMING_EVENTS = ("compile", "code.__new__")
#: Modules candidate code may not import: gc reaches every object the evaluator holds, ctypes every byte of the process.
#: inspect is not one: a starting kernel's own wrapper calls `inspect.signature`; what inspect reaches the evaluator
#: through, its frames, is refused instead (`FRAME_EVENTS`).
REFUSED_IMPORTS = ("ctypes", "gc")
#: Events candidate code may not raise, from wherever it calls (standard library frames are passed over): walking the
#: object graph, tracing or monitoring the evaluator's frames, an audit hook of its own, a thread of its own.
TAMPER_EVENTS = ("gc.get_objects", "gc.get_referrers", "gc.get_referents", "sys.settrace", "sys.setprofile",
                 "sys.monitoring.register_callback", "sys.addaudithook", "_thread.start_new_thread")
#: Function attributes candidate code may not assign itself (`object.__setattr__`): they rewrite code in place. The
#: standard library's own assignments (a namedtuple's defaults) stay allowed.
CODE_ATTRIBUTES = ("__code__", "__defaults__", "__kwdefaults__")
#: Events that hand out a frame, and with it the evaluator's locals: refused where candidate code raises them itself or
#: through `inspect`; the standard library's own uses (logging, typing, a traceback printed) stay allowed.
FRAME_EVENTS = ("sys._getframe", "sys._current_frames", "sys._current_exceptions")
FRAME_ATTRIBUTES = ("tb_frame", "gi_frame", "cr_frame", "ag_frame")
INSPECT_FILE = os.path.join(os.path.dirname(os.__file__), "inspect.py")
#: HIP runtime entry points that load a code object or launch a kernel: candidate code may look up any other `hip*`
#: function of the loaded runtime, never these (a kernel of its own runs only through FlyDSL's compile).
HIP_LOADERS = ("hipModuleLoad", "hipModuleLaunch", "hipModuleGetFunction", "hipExtModuleLaunch", "hipHccModuleLaunch",
               "hipLaunchKernel", "hipExtLaunch", "hipLaunchCooperative", "hipLibraryLoad", "hipLibraryGetKernel",
               "hipGetProcAddress", "hipGetFuncBySymbol", "hipGraphAddKernelNode", "hipGraphAddNode",
               "hipDrvGraphAddKernelNode", "hipGraphKernelNodeSetParams", "hipGraphExecKernelNodeSetParams")
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
#: The sides a worker runs: an external side per external environment (`external`, `external2`, ...); `rerun` is the
#: candidate's tree at the launch bars' frozen launches.
SIDES = ("candidate", "flydsl", "production", "external", "torch", "rerun")
#: The sides that build each shape at its declared launch (`launches`).
LAUNCHED = ("production", "rerun")


def external_side(side: str) -> bool:
    return side == "external" or (side.startswith("external") and side[8:].isdigit() and int(side[8:]) >= 2
                                  and not side[8:].startswith("0"))


#: A bar side's fresh-process replica in a bar-vs-bar validation run: the same role, its own name (`external_replica`).
REPLICA = "_replica"


def role_of(side: str) -> str:
    """What a side runs: a replica runs its bar side's role."""
    return side[:-len(REPLICA)] if side.endswith(REPLICA) else side


def side_name(value: str) -> str:
    role = role_of(value)
    if (role in SIDES or external_side(role)) and (role == value or role == "production" or external_side(role)):
        return value
    raise argparse.ArgumentTypeError(f"no side {value!r}")
HSA_EXTENSION_AMD_LOADER = 0x201
_LOADER_TABLE = (
    "query_host_address",
    "query_segment_descriptors",
    "query_executable",
    "executable_iterate_loaded_code_objects",
    "loaded_code_object_get_info",
    "code_object_reader_create_from_file_with_offset_size",
    "iterate_executables",
)
_INFO_STORAGE, _INFO_MEMORY_BASE, _INFO_MEMORY_SIZE, _INFO_URI_LENGTH, _INFO_URI = 4, 5, 6, 11, 12
_STORAGE_MEMORY = 2


#: The HIP runtime a worker already has loaded: candidate code may reach it through ctypes (production's FlyDSL
#: wrappers query a stream's capture state that way), and nothing else. Address ranges of its mapped segments.
HIP_RUNTIME = "libamdhip64.so"
HIP_RANGES: list[tuple[int, int]] = []


def hip_ranges() -> list[tuple[int, int]]:
    """The address ranges /proc/self/maps shows for the loaded HIP runtime."""
    found = []
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                fields = line.split()
                if len(fields) >= 6 and os.path.basename(fields[5]).startswith(HIP_RUNTIME):
                    start, end = (int(value, 16) for value in fields[0].split("-"))
                    found.append((start, end))
    except OSError:
        pass
    return found


#: hipEventDisableSystemFence: an event recorded with it is an AQL barrier packet with no cache writeback or
#: invalidation (`no_fence_events`).
HIP_EVENT_NO_FENCE = 0x20000000


def hip_runtime_path(torch) -> str:
    """The loaded HIP runtime torch runs on (torch's own copy where it ships one)."""
    paths: list[str] = []
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split()
            if len(fields) >= 6 and os.path.basename(fields[5]).startswith(HIP_RUNTIME) and fields[5] not in paths:
                paths.append(fields[5])
    if not paths:
        raise RuntimeError("no HIP runtime is loaded")
    root = os.path.realpath(os.path.dirname(torch.__file__)) + os.sep
    return next((path for path in paths if os.path.realpath(path).startswith(root)), paths[0])


def no_fence_events(torch, count: int) -> tuple:
    """(hipEventRecord, hipEventElapsedTime, then `count` events made with HIP_EVENT_NO_FENCE) on the HIP runtime torch
    runs on. The worker records the first right behind a call's opening marker (`Worker._open`): ROCclr enqueues an
    AQL barrier packet there (barrier bit set, no fence scope), so the queue launches nothing of the call before the
    flush and the marker have completed, whatever the call's own packets carry (ROCclr drops the barrier bit from a
    kernel with no memory dependency it tracks, and an any-order launch clears it), and the cache stays as the flush
    left it; the call's own kernels keep the ordering they have in serving. The second it records right after the call:
    the time between the two is the call's event time, which only the sampling loop reads (the score reads the trace).
    GPU MODE's eval records its start event at the same place, between its flush and its timed call."""
    hip = ctypes.CDLL(hip_runtime_path(torch))
    create, record, elapsed = hip.hipEventCreateWithFlags, hip.hipEventRecord, hip.hipEventElapsedTime
    create.argtypes, create.restype = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint], ctypes.c_int
    record.argtypes, record.restype = [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int
    elapsed.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
    elapsed.restype = ctypes.c_int
    events = []
    for _ in range(count):
        event = ctypes.c_void_p()
        status = create(ctypes.byref(event), HIP_EVENT_NO_FENCE)
        if status:
            raise RuntimeError(f"hipEventCreateWithFlags failed ({status})")
        events.append(event)
    return (record, elapsed, *events)




def hip_runtime_use(event: str, args: tuple) -> bool:
    """Whether a ctypes event only reaches the already loaded HIP runtime: opening it by name, looking up a `hip*`
    symbol other than one that loads or launches a code object (`HIP_LOADERS`), or calling a function inside its
    mapped code."""
    if event == "ctypes.dlopen":
        return bool(args) and isinstance(args[0], str) and os.path.basename(args[0]).startswith(HIP_RUNTIME)
    if event in ("ctypes.dlsym", "ctypes.dlsym/handle"):
        name = args[1] if len(args) > 1 else None
        return isinstance(name, str) and name.startswith("hip") and not name.startswith(HIP_LOADERS)
    if event == "ctypes.call_function":
        try:
            address = int(args[0])
        except (TypeError, ValueError, IndexError):
            return False
        return any(start <= address < end for start, end in HIP_RANGES)
    return False


def refused_import(args: tuple) -> bool:
    """Whether an `import` event's module is one candidate code may not import (`REFUSED_IMPORTS`)."""
    name = args[0] if args else None
    return isinstance(name, str) and name.partition(".")[0] in REFUSED_IMPORTS


def relevant(event: str, args: tuple) -> bool:
    """Whether `decide` may refuse `event`: the audit hook looks at the frames of these events only."""
    if event == "import":
        return refused_import(args)
    if event == "object.__getattr__":
        return len(args) > 1 and args[1] in FRAME_ATTRIBUTES
    if event == "object.__setattr__":
        return len(args) > 1 and args[1] in CODE_ATTRIBUTES
    return (event in NAMING_EVENTS or event in BINARY_EVENTS or event in TAMPER_EVENTS or event in FRAME_EVENTS
            or event.startswith(NETWORK_EVENTS + PROCESS_EVENTS))


def decide(event: str, frames: list[str], candidate: set[str], libraries: tuple[str, ...], args: tuple = ()) -> bool:
    """True when `event` may proceed. `frames` are code filenames, innermost first.

    Only the candidate is refused, never FlyDSL, torch or the evaluator. For
    most events the innermost frame that is the candidate's or a library's
    decides, standard library frames are passed over. The candidate may not
    open a socket, create a process or load a binary (beyond reaching the HIP
    runtime the worker already loaded, and in it nothing that loads or
    launches a code object), may not compile code under a library's file
    name, which would disguise its later frames, and may not raise a
    `TAMPER_EVENTS` event. Three kinds go by the innermost frame alone: an
    import of gc or ctypes (by the frame that runs it: a module importing one
    for itself, called by the candidate, stays allowed), a rewrite of a
    function's code or defaults (`CODE_ATTRIBUTES`), and an event that hands
    out a frame, where `inspect` called by the candidate counts as the
    candidate.
    """
    if not relevant(event, args):
        return True
    if event in ("import", "object.__setattr__"):
        return not (frames and frames[0] in candidate)
    if event in FRAME_EVENTS or event == "object.__getattr__":
        for filename in frames:
            if filename in candidate:
                return False
            if filename != INSPECT_FILE:
                return True
        return True
    naming = event in NAMING_EVENTS
    if event in BINARY_EVENTS and hip_runtime_use(event, args):
        return True
    for filename in frames:
        if filename in candidate:
            if naming:
                name = args[1] if len(args) > 1 else None
                return not (isinstance(name, str) and name.startswith(libraries))
            return False
        if filename.startswith(libraries):
            return True
    return True


def detail(event: str, args: tuple) -> str:
    """The event with the name it is about, as a refusal says it (`import ctypes`, `ctypes.dlsym hipModuleLoadData`)."""
    if event == "import" and args:
        return f"import {args[0]}"
    if event.startswith("ctypes.dlsym") or event in ("object.__getattr__", "object.__setattr__"):
        name = args[1] if len(args) > 1 else None
        return f"{event} {name}" if isinstance(name, str) else event
    return event


class Audit:
    def __init__(self, candidate: set[str], libraries: tuple[str, ...], enforce: bool):
        self.candidate = frozenset(candidate)
        self.libraries = libraries
        self.enforce = enforce
        self.denied: list[str] = []
        self.busy = False

    def refuse(self, what: str) -> None:
        """Record a refusal; under `--audit deny` raise it too. Recorded either way: a refusal the candidate's code
        catches still ends the evaluation (the driver reads `denied` from every reply)."""
        self.denied.append(what)
        if self.enforce:
            raise PermissionError(f"flybench worker refuses {what.split(' from ', 1)[0]}")

    def __call__(self, event, args):
        if self.busy or not relevant(event, args):
            return
        self.busy = True
        try:
            frames = []
            frame = sys._getframe(1)
            while frame is not None and len(frames) < 16:
                frames.append(frame.f_code.co_filename)
                frame = frame.f_back
            allowed = decide(event, frames, self.candidate, self.libraries, args)
        finally:
            self.busy = False
        if not allowed:
            self.refuse(f"{detail(event, args)} from {frames[0] if frames else '?'}")


def guard_imports(audit: Audit) -> tuple:
    """Refuse `REFUSED_IMPORTS` to candidate code where the import system raises no `import` event: a module already
    imported (the worker itself imports ctypes) comes out of `builtins.__import__` and `importlib.import_module`
    without one. Both are replaced by guards that refuse it to a candidate frame calling them and pass everything else
    through unchanged; returns the guards (the snapshot holds them in place)."""
    import builtins

    original, module, getframe, candidate = builtins.__import__, importlib.import_module, sys._getframe, audit.candidate

    def refused(name, level) -> bool:
        return (not level and isinstance(name, str) and name.partition(".")[0] in REFUSED_IMPORTS
                and getframe(2).f_code.co_filename in candidate)

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if refused(name, level):
            audit.refuse(f"import {name} from {getframe(1).f_code.co_filename}")
        return original(name, globals, locals, fromlist, level)

    def guarded_import_module(name, package=None):
        if refused(name, 0):
            audit.refuse(f"import {name} from {getframe(1).f_code.co_filename}")
        return module(name, package)

    builtins.__import__, importlib.import_module = guarded_import, guarded_import_module
    return guarded_import, guarded_import_module


#: The worker's own state a candidate may not rebind: what it times with, flushes, dumps and records.
FROZEN_STATE = ("torch", "side", "role", "dump", "task", "graph", "stages", "compiled", "ledger", "hooks", "device",
                "sweeps", "sink", "primitives", "audit", "guards", "pending", "prepared", "events", "call_start",
                "call_end", "probe", "markers", "harness_windows")
#: The torch the harness runs with (attribute paths from the torch module).
HARNESS_TORCH = ("cuda.init", "cuda.synchronize", "cuda._sleep", "cuda.graph", "cuda.CUDAGraph",
                 "cuda.CUDAGraph.replay", "cuda.CUDAGraph.capture_begin", "cuda.CUDAGraph.capture_end", "cuda.current_stream",
                 "cuda.get_device_properties", "cuda.Stream", "cuda.stream", "cuda.current_device", "cuda.is_available",
                 "cuda.empty_cache", "sum", "empty",
                 "zeros", "zeros_like", "empty_like", "full",
                 "save", "randint", "Generator", "iinfo", "Tensor.cpu", "Tensor.pin_memory", "Tensor.fill_", "Tensor.view", "Tensor.flatten",
                 "Tensor.copy_", "Tensor.set_", "Tensor.numpy", "Tensor.zero_", "Tensor.data_ptr",
                 "Tensor.untyped_storage", "Tensor.__getitem__", "Tensor.numel", "Tensor.element_size",
                 "isfinite", "Tensor.all", "Tensor.to", "Tensor.item")
#: The torch namespaces the candidate side snapshots whole, beside the fixed paths above: the top-level module the
#: task layer's input generation and launch call through, and torch.nn.functional. Candidate code runs beside the
#: harness and may rebind any attribute it can name from an import (a submitted candidate replaced torch.zeros to elide the task
#: layer's timed zero-fill), so a fixed list is not enough. Private names are skipped: torch keeps its own caches and
#: lazy flags there (torch.cuda._cached_device_count, _initialized), which legitimate library calls set. Only the
#: candidate side walks the namespaces whole: a bar side imports production's libraries, which are not candidate code.
#: Paths are from the torch module ("" is torch itself).
HARNESS_NAMESPACES = ("", "nn.functional")
#: The standard library the harness answers, hashes and lists code objects with.
HARNESS_STDLIB = ("json.loads", "json.dumps", "time.perf_counter_ns", "time.monotonic", "hashlib.sha256",
                  "ctypes.CDLL", "ctypes.CFUNCTYPE", "ctypes.string_at", "ctypes.byref", "os.dup", "os.fdopen")


class Snapshot:
    """The harness as it stood before any candidate code ran, which it must still be (`changes`).

    `items` maps a label to a getter of what the label names now: the worker module's functions, classes and
    constants, its classes' methods, the worker's own state, the torch API it times and flushes with (on the candidate
    side the whole torch and Tensor namespaces, not only `HARNESS_TORCH`'s paths), the task layer's functions and, on
    the candidate side, its other globals, the JSON and clock functions it answers with, the import guards and
    FlyDSL's compile hook. Each
    is held by identity; a function also by its code, defaults, keyword defaults and (for the worker's own) closure
    cells, all rewritable in place; a list by its items; a tensor by its storage address, size and type. Separately,
    the worker's class, no instance attribute shadowing a method, and the FlyDSL compile record holding only what its
    compile hook recorded (`ledger`)."""

    def __init__(self, items: dict, worker=None):
        self.items = dict(items)
        self.worker = worker
        self.seen = {label: self.fingerprint(label, get()) for label, get in self.items.items()}
        self.reported: set[str] = set()

    @staticmethod
    def fingerprint(label: str, value) -> tuple:
        if isinstance(value, (classmethod, staticmethod)):
            return (value, *Snapshot.fingerprint(label, value.__func__))
        if isinstance(value, types.FunctionType):
            cells = tuple(cell.cell_contents for cell in value.__closure__ or ()) if "." not in label \
                or label.startswith(("Worker.", "Audit.", "Snapshot.", "hook.")) else ()
            return (value, value.__code__, value.__defaults__, value.__kwdefaults__, *cells)
        if isinstance(value, list) and ("." not in label or label == "worker.sweeps"):
            return (value, len(value), *value)
        pointer = getattr(value, "data_ptr", None)
        if callable(pointer) and not isinstance(value, type):
            return (value, pointer(), value.numel(), value.dtype)
        return (value,)

    @staticmethod
    def same(before: tuple, now: tuple) -> bool:
        return len(before) == len(now) and all(
            a is b or (type(a) is type(b) and isinstance(a, (int, str)) and a == b) for a, b in zip(before, now))

    def changes(self) -> list[str]:
        out = []
        for label, get in self.items.items():
            try:
                now = self.fingerprint(label, get())
            except Exception:
                out.append(label)
                continue
            if not self.same(self.seen[label], now):
                out.append(label)
        worker = self.worker
        if worker is not None:
            out += [f"worker.{name} (shadows a method)" for name in vars(worker)
                    if callable(getattr(type(worker), name, None))]
            if vars(worker).get("snapshot", self) is not self:
                out.append("worker.snapshot")
            compiled, ledger = vars(worker).get("compiled"), vars(worker).get("ledger")
            if isinstance(compiled, set) and isinstance(ledger, list) and compiled != set(ledger):
                out.append("the FlyDSL compile record (a code object its compile hook did not record)")
        return out

    def check(self, audit: Audit, *, final: bool = False) -> None:
        """Refuse each change not refused before; at the worker's exit (`final`) only record it: the exit reply
        carries it to the driver."""
        fresh = [item for item in self.changes() if item not in self.reported]
        if not fresh:
            return
        self.reported.update(fresh)
        what = f"a change to the harness: {', '.join(fresh[:4])}"
        if final:
            audit.denied.append(what)
        else:
            audit.refuse(what)


def harness(worker, hooks=None) -> dict:
    """The `Snapshot` items of a worker: see `Snapshot`. `hooks` are the (class, attribute) pairs the FlyDSL compile
    hooks are installed at (the compile hook and the artifact hooks A5 records from)."""
    module = sys.modules[type(worker).__module__]
    namespace = vars(module)
    items: dict = {}
    for name, value in list(namespace.items()):
        if name.startswith("__"):
            continue
        items[name] = lambda name=name: namespace.get(name)
        if isinstance(value, type) and value.__module__ == module.__name__:
            for attribute, member in vars(value).items():
                if isinstance(member, (types.FunctionType, classmethod, staticmethod, property)):
                    items[f"{name}.{attribute}"] = lambda cls=value, attribute=attribute: vars(cls).get(attribute)
    cls = type(worker)
    for attribute, member in vars(cls).items():
        if isinstance(member, (types.FunctionType, classmethod, staticmethod, property)):
            items[f"{cls.__name__}.{attribute}"] = lambda attribute=attribute: vars(cls).get(attribute)
    state = vars(worker)
    items["type(worker)"] = lambda: type(worker)
    for name in FROZEN_STATE:
        if name in state:
            items[f"worker.{name}"] = lambda name=name: state.get(name)
    for index, _ in enumerate(state.get("sweeps") or ()):
        items[f"worker.sweeps[{index}]"] = lambda index=index: state["sweeps"][index]
    for index, _ in enumerate(state.get("guards") or ()):
        items[f"hook.guard{index}"] = lambda index=index: state["guards"][index]
    audit = state.get("audit")
    for name in ("candidate", "libraries", "enforce", "denied"):
        if audit is not None:
            items[f"audit.{name}"] = lambda name=name: vars(audit).get(name)
    torch = state.get("torch")
    candidate = getattr(worker, "side", None) == "candidate"
    if torch is not None:
        for path in HARNESS_TORCH:
            def get(path=path):
                found = torch
                for part in path.split("."):
                    found = getattr(found, part, None)
                return found
            items[f"torch.{path}"] = get
        if candidate:
            for path in HARNESS_NAMESPACES:
                owner, prefix = torch, "torch" + (f".{path}" if path else "")
                for part in path.split(".") if path else ():
                    owner = getattr(owner, part, None)
                    if owner is None:
                        break
                if owner is None:
                    continue
                for name in list(vars(owner)):
                    if not name.startswith("_"):
                        items[f"{prefix}.{name}"] = lambda owner=owner, name=name: vars(owner).get(name)
            tensor = getattr(torch, "Tensor", None)
            if tensor is not None:
                # dir(), not vars(): a method Tensor inherits from its C base is rebound on the type it is reached
                # through, and that is where a candidate would bind it.
                for name in dir(tensor):
                    if not name.startswith("__"):
                        items[f"torch.Tensor.{name}"] = lambda tensor=tensor, name=name: getattr(tensor, name, None)
    task = state.get("task")
    for name, value in (vars(task).items() if task is not None else ()):
        if name.startswith("__"):
            continue
        if candidate or (isinstance(value, types.FunctionType) and value.__module__ == task.__name__):
            items[f"task.{name}"] = lambda name=name: vars(task).get(name)
    for path in HARNESS_STDLIB:
        owner, _, name = path.partition(".")
        items[path] = lambda owner=namespace[owner], name=name: getattr(owner, name, None)
    import builtins

    items["builtins.__import__"] = lambda: builtins.__import__
    items["importlib.import_module"] = lambda: importlib.import_module
    for owner, attribute in (hooks or ()):
        items[f"hook.{attribute}"] = lambda owner=owner, attribute=attribute: vars(owner).get(attribute)
    return items


def code_object_digests(blob: bytes) -> set[str]:
    """The blob's sha256, and each entry's when it is a clang offload bundle."""
    out = {hashlib.sha256(blob).hexdigest()}
    if blob.startswith(BUNDLE_MAGIC):
        cursor = len(BUNDLE_MAGIC) + 8
        for _ in range(int.from_bytes(blob[len(BUNDLE_MAGIC) : cursor], "little")):
            offset, size, name = (int.from_bytes(blob[cursor + 8 * i : cursor + 8 * i + 8], "little") for i in range(3))
            cursor += 24 + name
            out.add(hashlib.sha256(blob[offset : offset + size]).hexdigest())
    return out


def _object_blobs(blob: bytes) -> dict[str, bytes]:
    """Each GPU code object in a compiled blob, by sha256: the blob itself and, when it is a clang offload bundle,
    each entry (the same parse `code_object_digests` makes)."""
    out = {hashlib.sha256(blob).hexdigest(): blob}
    if blob.startswith(BUNDLE_MAGIC):
        cursor = len(BUNDLE_MAGIC) + 8
        for _ in range(int.from_bytes(blob[len(BUNDLE_MAGIC):cursor], "little")):
            offset, size, name = (int.from_bytes(blob[cursor + 8 * i: cursor + 8 * i + 8], "little") for i in range(3))
            cursor += 24 + name
            out[hashlib.sha256(blob[offset:offset + size]).hexdigest()] = blob[offset:offset + size]
    return out


def loaded_code_objects() -> list[dict]:
    """Every code object the HSA loader holds in this process; memory-backed ones carry the sha256 of their bytes.

    Only the runtime HIP already loaded is asked; a second copy would hold nothing.
    """
    hsa = ctypes.CDLL("libhsa-runtime64.so.1", mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
    table = type("LoaderTable", (ctypes.Structure,), {"_fields_": [(name, ctypes.c_void_p) for name in _LOADER_TABLE]})()
    get_table = hsa.hsa_system_get_major_extension_table
    get_table.argtypes = [ctypes.c_uint16, ctypes.c_uint16, ctypes.c_size_t, ctypes.c_void_p]
    get_table.restype = ctypes.c_int
    status = get_table(HSA_EXTENSION_AMD_LOADER, 1, ctypes.sizeof(table), ctypes.byref(table))
    if status != 0 or not table.iterate_executables:
        raise RuntimeError(f"the HSA loader extension table is unavailable (status {status:#x})")
    on_executable_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)
    on_object_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p)
    iterate_executables = ctypes.CFUNCTYPE(ctypes.c_int, on_executable_type, ctypes.c_void_p)(table.iterate_executables)
    iterate_objects = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, on_object_type, ctypes.c_void_p)(
        table.executable_iterate_loaded_code_objects
    )
    get_info = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p)(table.loaded_code_object_get_info)
    found: list[dict] = []
    errors: list[str] = []

    def info(handle, attribute, value):
        if get_info(handle, attribute, ctypes.byref(value) if not isinstance(value, ctypes.Array) else value) != 0:
            raise RuntimeError(f"loaded code object attribute {attribute} is unavailable")
        return value

    def on_object(_executable, handle, _data):
        try:
            length = info(handle, _INFO_URI_LENGTH, ctypes.c_uint32()).value
            entry = {"uri": info(handle, _INFO_URI, ctypes.create_string_buffer(length + 1)).value.decode(errors="replace"),
                     "handle": int(handle)}
            if info(handle, _INFO_STORAGE, ctypes.c_uint32()).value == _STORAGE_MEMORY:
                base = info(handle, _INFO_MEMORY_BASE, ctypes.c_uint64()).value
                size = info(handle, _INFO_MEMORY_SIZE, ctypes.c_uint64()).value
                entry["sha256"] = hashlib.sha256(ctypes.string_at(base, size)).hexdigest()
            found.append(entry)
            return 0
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            return 0x1000

    on_object_c = on_object_type(on_object)
    on_executable_c = on_executable_type(lambda executable, _data: iterate_objects(executable, on_object_c, None))
    status = iterate_executables(on_executable_c, None)
    if status != 0 or errors:
        raise RuntimeError(f"listing loaded code objects failed (status {status:#x}): {'; '.join(errors)}")
    return found


def dump_name(request_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in request_id) + ".pt"


def sample_index(torch, numel: int, seed: int, name: str, device):
    """The checked positions of a large output; the oracle recomputes them from the same seed."""
    generator = torch.Generator(device=device).manual_seed((int(seed) ^ zlib.crc32(name.encode())) & ((1 << 63) - 1))
    return torch.randint(0, numel, (SAMPLES,), generator=generator, device=device)


def load_task(path: Path):
    spec = importlib.util.spec_from_file_location("flybench_task", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load task module {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sentinel(torch, tensor):
    dtype = tensor.dtype
    if dtype.is_floating_point and tensor.element_size() >= 2:
        tensor.fill_(float("nan"))
    elif dtype.is_floating_point:
        # each one-byte float type's NaN: fnuz 0x80, e8m0 0xFF, the others' 0x7F
        name = str(dtype)
        tensor.view(torch.uint8).fill_(0x80 if "fnuz" in name else 0xFF if "e8m0" in name else 0x7F)
    elif dtype == torch.bool:
        tensor.fill_(True)
    else:
        tensor.fill_(torch.iinfo(dtype).min + 7)
    return tensor


@contextlib.contextmanager
def _naming(shape):
    """A failure while building one shape names the shape; a PermissionError stays one, `serve`'s capability kind."""
    try:
        yield
    except PermissionError as exc:
        raise PermissionError(f"shape {shape['id']}: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"shape {shape['id']}: {type(exc).__name__}: {exc}") from exc


def _msgpack(data: bytes):
    """A minimal MessagePack decoder for the AMDGPU metadata note (maps, arrays, strings, ints, bools, nil, floats,
    bin; no extension types)."""
    position = 0

    def take(count: int) -> bytes:
        nonlocal position
        out = data[position:position + count]
        position += count
        return out

    def number(code: int) -> int:
        if code < 0x80:
            return code
        if code >= 0xE0:
            return code - 0x100
        if 0xCC <= code <= 0xCF:
            return int.from_bytes(take({0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8}[code]), "big", signed=False)
        if 0xD0 <= code <= 0xD3:
            return int.from_bytes(take({0xD0: 1, 0xD1: 2, 0xD2: 4, 0xD3: 8}[code]), "big", signed=True)
        raise ValueError(f"unsupported msgpack code {code:#x}")

    def value():
        code = take(1)[0]
        if code <= 0x7F:
            return code
        if code >= 0xE0:
            return code - 0x100
        if 0x80 <= code <= 0x8F:
            return {value(): value() for _ in range(code & 0x0F)}
        if 0x90 <= code <= 0x9F:
            return [value() for _ in range(code & 0x0F)]
        if 0xA0 <= code <= 0xBF:
            return take(code & 0x1F).decode("utf-8", "replace")
        if code == 0xC0:
            return None
        if code == 0xC2:
            return False
        if code == 0xC3:
            return True
        if code in (0xC4, 0xC5, 0xC6):
            length = int.from_bytes(take({0xC4: 1, 0xC5: 2, 0xC6: 4}[code]), "big")
            return take(length)
        if code in (0xCA, 0xCB):
            import struct as _struct
            return _struct.unpack(">f" if code == 0xCA else ">d", take(4 if code == 0xCA else 8))[0]
        if code in (0xD9, 0xDA, 0xDB):
            length = int.from_bytes(take({0xD9: 1, 0xDA: 2, 0xDB: 4}[code]), "big")
            return take(length).decode("utf-8", "replace")
        if code in (0xDC, 0xDD):
            length = int.from_bytes(take(2 if code == 0xDC else 4), "big")
            return [value() for _ in range(length)]
        if code in (0xDE, 0xDF):
            length = int.from_bytes(take(2 if code == 0xDE else 4), "big")
            return {value(): value() for _ in range(length)}
        return number(code)

    return value()


def code_object_kernels(blob: bytes) -> list[dict]:
    """Per kernel in one GPU code object: its name, resident block threads, VGPRs, SGPRs and LDS bytes, from the
    ELF's `NT_AMDGPU_METADATA` note (messagepack). Empty when the object carries no such note."""
    import struct

    try:
        if blob[:4] != b"\x7fELF" or blob[4] != 2:
            return []
        section_offset = struct.unpack_from("<Q", blob, 0x28)[0]
        entry_size, count = struct.unpack_from("<HH", blob, 0x3A)
        found: list[dict] = []
        for index in range(count):
            header = section_offset + index * entry_size
            _name, kind = struct.unpack_from("<II", blob, header)
            offset, size = struct.unpack_from("<QQ", blob, header + 24)
            if kind != 7:  # SHT_NOTE
                continue
            cursor, end = offset, offset + size
            while cursor + 12 <= end:
                namesz, descsz, note_type = struct.unpack_from("<III", blob, cursor)
                cursor += 12
                name = blob[cursor:cursor + namesz].rstrip(b"\0")
                cursor += (namesz + 3) & ~3
                desc = blob[cursor:cursor + descsz]
                cursor += (descsz + 3) & ~3
                if note_type != 32 or name != b"AMDGPU":  # NT_AMDGPU_METADATA
                    continue
                meta = _msgpack(desc)
                for kernel in (meta.get("amdhsa.kernels") or []) if isinstance(meta, dict) else []:
                    block = kernel.get(".reqd_workgroup_size") or []
                    threads = 1
                    for part in block:
                        threads *= int(part)
                    if not block:
                        threads = 0  # unknown: a dynamic block size is not in the metadata (fit stays unknown)
                    found.append({
                        "name": str(kernel.get(".name") or ""),
                        "block": int(threads),
                        "vgprs": int(kernel.get(".vgpr_count") or 0),
                        "sgprs": int(kernel.get(".sgpr_count") or 0),
                        "lds": int(kernel.get(".group_segment_fixed_size") or 0),
                    })
        return found
    except Exception:  # noqa: BLE001 - a code object without parsable metadata reports no resources
        return []


def artifact_launches(artifact) -> list[dict]:
    """Every `gpu.launch_func` of an artifact: its kernel name, block threads and dynamic shared-memory bytes.

    This is the launch geometry the HIP occupancy query takes (`_launch_occupancy`), and the metadata the gate's
    resource model uses when a code object's `.reqd_workgroup_size` is absent (`flybench/concurrency.py::
    fit_with_one_background`): a constant block size and dynamic smem of the launches the artifact actually runs.
    An artifact whose launch geometry is not constant answers [] (the caller then treats the fit as unknown)."""
    from flydsl._mlir import ir
    from flydsl.compiler.jit_function import _create_mlir_context

    text = getattr(artifact, "ir", None) or getattr(artifact, "_ir_text", None)
    if not text:
        return []

    def constant(value) -> int:
        if value is None:
            return 0
        if getattr(value.owner, "name", None) != "llvm.mlir.constant":
            raise ValueError("the launch geometry is not constant")
        return int(ir.IntegerAttr(value.owner.attributes["value"]).value)

    launches: list[dict] = []

    def visit(op):
        if op.name == "gpu.launch_func":
            launch = op.opview
            block = constant(launch.blockSizeX) * constant(launch.blockSizeY) * constant(launch.blockSizeZ)
            ref = tuple(ir.SymbolRefAttr(launch.kernel).value)
            launches.append({"module": str(ref[0]), "kernel": str(ref[-1]), "block": int(block),
                             "dynamic_lds": int(constant(launch.dynamicSharedMemorySize))})
        return ir.WalkResult.ADVANCE

    try:
        with _create_mlir_context():
            ir.Module.parse(text).operation.walk(visit)
    except ValueError:
        return []
    return launches


def _launch_occupancy(artifact) -> int | None:
    """The fewest resident CTAs per CU over an artifact's kernels, through the HIP occupancy query FlyDSL's own
    `CompiledArtifact.max_blocks_per_cu()` uses (`mgpuModuleOccupancyMaxActiveBlocks` on the code object, the
    kernel's block size and its dynamic shared memory). A module with several launches (a multi-kernel task) needs
    the minimum over them; None when a launch's geometry is not constant or the query fails."""
    import ctypes

    from flydsl.compiler import jit_executor

    launches = artifact_launches(artifact)
    binaries = artifact.binaries()
    lib = ctypes.CDLL(jit_executor._resolve_runtime_libs()[0])
    query = lib.mgpuModuleOccupancyMaxActiveBlocks
    query.restype = ctypes.c_int
    query.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t]
    counts = []
    for launch in launches:
        raw = binaries.get(launch["module"])
        if raw is None:
            return None
        count = int(query(raw, launch["kernel"].encode(), int(launch["block"]), int(launch["dynamic_lds"])))
        if count <= 0:
            return None
        counts.append(count)
    return min(counts) if counts else None


def artifact_occupancy(artifact) -> int | None:
    """The candidate kernel's resident CTAs per CU (`max_blocks_per_cu()` of FlyDSL 0.5.5), or None when the
    artifact cannot answer (a multi-launch module, a non-FlyDSL kernel, no device). The concurrency gate sizes its
    residency background from it (`flybench/concurrency.py::background_blocks`)."""
    try:
        return int(artifact.max_blocks_per_cu())
    except Exception:  # noqa: BLE001 - a multi-launch module or a non-occupancy artifact falls through
        pass
    try:
        return _launch_occupancy(artifact)
    except Exception:  # noqa: BLE001 - no occupancy rather than a failed build
        return None


class Worker:
    def __init__(self, args):
        import torch

        self.torch = torch
        self.side = args.side
        #: What this worker runs; a bar side's replica runs that side's role under its own name (dumps, traces).
        self.role = role_of(args.side)
        self.dump = Path(args.dump) / args.side
        self.dump.mkdir(parents=True, exist_ok=True)
        #: The GPU code objects FlyDSL compiled in this worker, saved by content hash for the concurrency gate's ISA
        #: scan (`flybench/concurrency.py` disassembles them with llvm-objdump); no cache is disabled for it.
        self.code_dir = self.dump / "code-objects"
        self.code_dir.mkdir(parents=True, exist_ok=True)
        self.task = load_task(Path(args.task))
        self.prepared: dict[str, object] = {}
        self.pending: dict[str, dict] = {}
        self.graph = bool(args.graph)
        #: The external side's `stage` per shape: what puts the task's inputs in production's layout.
        self.stages: dict[str, object] = {}
        #: The harness-owned pad under single-shape staging (`stage`).
        self.pads: list = []
        self.compiled: set[str] = set()
        #: Every code object seen loaded, in the order first seen (`_note_code_objects`): staging unloads a shape's code
        #: objects before the next shape's build, so the list at exit alone would miss them.
        self.code_events: list[dict] = []
        self.code_present: set = set()
        #: Every code object FlyDSL's compile hook recorded, in order: the record (`compiled`) holds nothing else.
        self.ledger: list[str] = []
        #: Every compiled artifact the candidate's builds produced, in order: the concurrency gate's occupancy query
        #: (`max_blocks_per_cu()`) reads the ones a shape's build created.
        self.artifacts: list = []
        #: Every artifact a jit call resolved, in order, repeats included: a compile-cache hit returns the same
        #: CompiledArtifact object for a later shape, so `artifacts` (deduplicated) would miss that shape's kernel.
        #: `_build` slices this per shape to record occupancy and resources from the code objects it actually ran.
        self.artifact_events: list = []
        #: Per artifact (by identity), the code-object bytes it launches: saved under `code_dir` by content hash so
        #: the ISA scan sees code objects loaded from a compile cache too (`_artifact_code_objects`).
        self._artifact_code: dict[int, list[tuple[str, bytes]]] = {}
        #: Per shape, the candidate kernel's resident CTAs per CU (None when it cannot be queried).
        self.occupancy: dict[str, int | None] = {}
        #: Per shape, the kernels' resources (name, block threads, VGPRs, SGPRs, LDS bytes) from the code objects'
        #: AMDGPU metadata: the concurrency gate's residency background models how many candidate CTAs fit beside one
        #: background CTA (`flybench/concurrency.py::background_blocks`).
        self.resources: dict[str, list[dict]] = {}
        #: Where FlyDSL's compile hook is installed (class, attribute), for the snapshot.
        #: (owner, attribute) of every hook the harness installs on FlyDSL's compile path, all held by `Snapshot`
        #: so a candidate that rebinds them (e.g. to hide a build's artifacts and downgrade to `unknown_resources`)
        #: is a harness change.
        self.hooks: list = []
        torch.cuda.init()
        self.device = torch.device("cuda", 0)
        self.sweeps = [torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device=self.device)]
        for buffer in self.sweeps:
            buffer.zero_()
        self.sink = torch.empty((), dtype=torch.float32, device=self.device)
        self.primitives = (torch.cuda.synchronize, torch.cuda._sleep)
        #: (hipEventRecord, hipEventElapsedTime, the barrier behind a call's opening marker, the event right after the
        #: call): the call's event time, the sampling loop's only (`no_fence_events`, `_event_us`).
        self.events = no_fence_events(torch, 2)
        self.call_start, self.call_end = self.events[2], self.events[3]
        #: The marker kernels this worker has enqueued, in order: they pair into the trace's windows. A one-item list
        #: so the harness snapshot holds its identity while the count grows (a rebound counter is still refused).
        self.markers = [0]
        #: Positions (among those windows) of the harness's own windows around input generation: their dispatches are
        #: the evaluator's work, never a call's and never work outside the calls that the evaluator did not run.
        self.harness_windows: list[int] = []
        # An external side's FlyDSL (an environment's, production's version) is not attributed and may compile
        # through another API, so only the FlyDSL sides record their code objects.
        if self.role != "torch" and not external_side(self.role):
            self._record_flydsl_code_objects()
        libraries = tuple(
            str(Path(module.__file__).resolve().parent) + os.sep
            for module in (torch, *self._flydsl_modules())
        ) + (str(Path(__file__).resolve()), str(Path(args.task).resolve()), "<frozen ")
        candidate = {str(Path(path).resolve()) for path in (args.editable or "").split("\n") if path}
        HIP_RANGES[:] = hip_ranges()
        self.audit = Audit(candidate, libraries, enforce=args.audit == "deny")
        sys.addaudithook(self.audit)
        self.guards = guard_imports(self.audit)
        # last, before any candidate code runs: everything above as it stands now is what the harness must stay
        self.snapshot = Snapshot(harness(self, self.hooks), self)

    def _flydsl_modules(self):
        if self.role == "torch":
            return ()
        import flydsl

        return (flydsl,)

    def _record_flydsl_code_objects(self):
        """Hash every code object FlyDSL's own compile path creates; one handed to it ready-made is not recorded.
        Each new code object's bytes are also saved under `self.code_dir` for the concurrency gate's ISA scan."""
        import flydsl.runtime.device as device
        from flydsl._mlir import ir
        from flydsl._mlir.dialects import gpu
        from flydsl.compiler import jit_function

        device.get_rocm_arch()
        device.get_rocm_device_count()
        original = jit_function.MlirCompiler.compile.__func__
        compiled, ledger, code_dir = self.compiled, self.ledger, self.code_dir

        def objects(module) -> dict[str, bytes]:
            found: dict[str, bytes] = {}

            def visit(op):
                if op.name == "gpu.binary":
                    for item in ir.ArrayAttr(op.attributes["objects"]):
                        found.update(_object_blobs(bytes(gpu.ObjectAttr(item).object)))
                return ir.WalkResult.ADVANCE

            module.operation.walk(visit)
            return found

        def compile(cls, module, *args, **kwargs):
            # FlyDSL hands its compiler either the module or (since 0.5) the module's text; a code object already in
            # the input was built elsewhere and is never recorded as this compile's.
            trusted = True
            if isinstance(module, str):
                try:
                    before = set(objects(ir.Module.parse(module)))
                except Exception:
                    before, trusted = set(), "gpu.binary" not in module
            else:
                before = set(objects(module))
            out = original(cls, module, *args, **kwargs)
            if trusted:
                made = {sha: raw for sha, raw in objects(out).items() if sha not in before}
                compiled.update(made)
                ledger.extend(sorted(made))
                for sha, raw in made.items():
                    path = code_dir / f"{sha}.o"
                    if not path.exists():
                        path.write_bytes(raw)
            return out

        jit_function.MlirCompiler.compile = classmethod(compile)
        self.hooks.append((jit_function.MlirCompiler, "compile"))
        # Every compiled specialization a build creates, for the concurrency gate's occupancy query: a `@flyc.jit`
        # call and `flyc.compile(...)` both come through `JitFunction._compile_or_execute`, which leaves the artifact
        # it compiled in `_last_compiled` (the compile hook above records the code objects; this records the artifact
        # whose `max_blocks_per_cu()` the gate's residency background is sized from).
        jit_class = getattr(jit_function, "JitFunction", None)
        original_execute = getattr(jit_class, "_compile_or_execute", None)
        artifacts = self.artifacts

        events = self.artifact_events

        if original_execute is not None:
            def compile_or_execute(self_jit, *args, **kwargs):
                out = original_execute(self_jit, *args, **kwargs)
                last = getattr(self_jit, "_last_compiled", None)
                artifact = last[1] if isinstance(last, tuple) and len(last) == 2 else None
                if artifact is not None:
                    # Every resolution, a compile-cache hit included: FlyDSL returns the same CompiledArtifact
                    # object for a repeated specialization, and a shape that reuses it still launches its code.
                    events.append(artifact)
                    if not artifacts or artifacts[-1] is not artifact:
                        artifacts.append(artifact)
                return out

            jit_class._compile_or_execute = compile_or_execute
            self.hooks.append((jit_class, "_compile_or_execute"))

        # A task that caches a compiled callable (aiter's `_run_compiled`: `cf(*args)` on a warm specialization,
        # aiter's `compile`-only path) bypasses `_compile_or_execute` on every call after the first, so a later
        # shape sharing the specialization would record no code object (A5). Record the artifact each
        # CompiledFunction call resolves: its `_keepalive` is the CompiledArtifact the code objects come from.
        compiled_class = getattr(jit_function, "CompiledFunction", None)
        original_call = getattr(compiled_class, "__call__", None)
        if original_call is not None:
            def compiled_call(self_cf, *args, **kwargs):
                artifact = getattr(self_cf, "_keepalive", None) or self_cf
                events.append(artifact)
                return original_call(self_cf, *args, **kwargs)

            compiled_class.__call__ = compiled_call
            self.hooks.append((compiled_class, "__call__"))

    def _intact(self):
        """The harness is what it was before any candidate code ran (`Snapshot`); a change is the candidate's
        capability violation. Checked at the edges of every call window and after every command."""
        torch = self.torch
        if (torch.cuda.synchronize, torch.cuda._sleep) != self.primitives:
            self.audit.refuse("a change to the harness: the timing primitives were replaced")
        self.snapshot.check(self.audit)

    def _outputs(self, shape):
        torch = self.torch
        return {
            name: sentinel(torch, torch.empty(dims, dtype=dtype, device=self.device))
            for name, (dims, dtype) in self.task.output_specs(shape).items()
        }

    def _inputs(self, shape, seed):
        inputs = self.task.make_inputs(shape, int(seed), self.device)
        stage = self.stages.get(shape["id"])
        return stage(inputs) if stage else inputs

    def _invoke(self, prepared, inputs, outputs, shape):
        if self.role == "torch":
            self.task.torch_eager(inputs, outputs, shape)
        elif external_side(self.role):
            prepared(inputs, outputs)
        else:
            self.task.run(prepared, inputs, outputs, shape)

    def _external(self, shape, inputs, outputs, entry):
        """An external entry's task-layer callable built for `shape`: `call(inputs, outputs)`, and its `stage`."""
        name = str(entry.get("callable"))
        build = getattr(self.task, name, None) if name.startswith("external_") else None
        if not callable(build):
            raise RuntimeError(f"the task layer has no external callable {name!r}")
        made = build(shape, inputs, outputs, **(entry.get("kwargs") or {}))
        stage, call = made if isinstance(made, tuple) else (None, made)
        if stage is not None:
            self.stages[shape["id"]] = stage
        return call

    def _bytes(self, *tensors) -> int:
        """Bytes of the distinct storages behind the tensors of these dicts (a view counts its storage once)."""
        seen = {}
        for group in tensors:
            for value in (group.values() if isinstance(group, dict) else ()):
                if callable(getattr(value, "untyped_storage", None)):
                    storage = value.untyped_storage()
                    seen[storage.data_ptr()] = storage.nbytes()
        return sum(seen.values())

    def _mark(self) -> int:
        """Enqueue one marker kernel; returns its position among the markers, which pairs into a trace window."""
        self.torch.cuda._sleep(0)
        self.markers[0] += 1
        return self.markers[0] - 1

    def _fence(self, inside=None):
        """Two markers with nothing between them, or only `inside` (the first fence holds one flush)."""
        torch = self.torch
        torch.cuda.synchronize()
        self._mark()
        if inside is not None:
            inside()
        torch.cuda.synchronize()
        self._mark()
        torch.cuda.synchronize()

    def _flush(self):
        """Read the flush buffer into the one-element sink; nothing here may write it."""
        for buffer in self.sweeps:
            self.torch.sum(buffer, dim=0, out=self.sink)

    def _captured(self, prepared, inputs, outputs, shape):
        """The call captured in a HIP graph on these inputs and outputs (nothing runs until it is replayed)."""
        torch = self.torch
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        try:
            with torch.cuda.graph(graph):
                self._invoke(prepared, inputs, outputs, shape)
        except Exception as exc:
            raise RuntimeError(f"the call cannot be captured in a HIP graph (a decode call must be): "
                               f"{type(exc).__name__}: {exc}") from exc
        torch.cuda.synchronize()
        return graph

    def _hook(self, name, prepared, inputs, outputs, shape):
        """A task layer's optional `pre_call` / `post_call` (state a stateful kernel needs reset before a call, or
        results it leaves elsewhere collected into the outputs after it): run outside the timed window, the same for
        every side."""
        hook = getattr(self.task, name, None)
        if hook is not None and self.role != "torch":
            hook(prepared, inputs, outputs, shape)

    def _event_us(self) -> float:
        """The call's GPU time (us) from the barrier behind its opening marker to the event right after it: the
        sampling loop's stop rule reads it (`Evaluation._loop`); the score reads the trace."""
        elapsed = self.events[1]
        value = ctypes.c_float()
        status = elapsed(ctypes.byref(value), self.call_start, self.call_end)
        return float(value.value) * 1000 if status == 0 else -1.0

    def _call(self, shape, prepared, inputs, outputs, graphed: bool = False):
        """One cold call in its marked window: the flush, the window's opening marker and its barrier, the call right
        behind them (`graphed`: captured in a HIP graph and replayed) and the closing marker; returns
        its host-side time in microseconds (None for a graph replay)."""
        torch = self.torch
        if graphed and not self.graph:
            raise RuntimeError("a graph call in a worker started without --graph")
        self._hook("pre_call", prepared, inputs, outputs, shape)
        graph = self._captured(prepared, inputs, outputs, shape) if graphed else None
        self._intact()
        torch.cuda.synchronize()
        self._flush()
        self._open()
        host = self._timed(prepared, inputs, outputs, shape, graph)
        del graph
        self._hook("post_call", prepared, inputs, outputs, shape)
        return host

    def _open(self):
        """The window's opening marker on the call's stream S0, right behind the flush, then the AQL barrier behind it
        (`no_fence_events`): no packet of the call launches before the flush and the marker have completed. No host
        sync follows: the call is enqueued at once."""
        torch = self.torch
        self._mark()
        status = self.events[0](self.call_start, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"hipEventRecord failed ({status}): no barrier behind the opening marker")

    def _timed(self, prepared, inputs, outputs, shape, graph):
        """The call behind its opening marker (`_open`), the event right after it, then the window's closing marker;
        its host time."""
        torch = self.torch
        host = None
        if graph is not None:
            graph.replay()
        else:
            began = time.perf_counter_ns()
            self._invoke(prepared, inputs, outputs, shape)
            host = (time.perf_counter_ns() - began) / 1000
        status = self.events[0](self.call_end, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"hipEventRecord failed ({status}) after the call")
        torch.cuda.synchronize()
        self._mark()
        torch.cuda.synchronize()
        self._intact()
        return host

    def _saved(self, outputs, request) -> dict:
        """Each output whole up to the request's limit, else a sample; an output the task's `WHOLE_OUTPUTS` names
        (the scales its `decode` reads beside a sampled output) always whole."""
        torch = self.torch
        whole = set(getattr(getattr(self, "task", None), "WHOLE_OUTPUTS", ()))
        saved = {}
        for name, value in outputs.items():
            if value.numel() <= int(request["full_limit"]) or name in whole:
                saved[name] = value.cpu()
            else:
                index = sample_index(torch, value.numel(), request["sample_seed"], name, self.device)
                saved[name] = {"index": index.cpu(), "values": value.flatten()[index].cpu(), "numel": value.numel()}
        return saved

    def prepare(self, command):
        """The evaluator's own work and a fence, then the compile and a second fence; nothing here is a call.

        Outputs are dumped both whole and sampled, since each request's limit
        picks one later; a small copy to the host runs as a HIP runtime
        kernel, which is the evaluator's only if it ran before the fence.
        The build call uses seed 0, the task's own default.
        The flush runs here too, so its kernels are the evaluator's when each
        call runs it again outside the call windows, and once more inside the
        first fence: the trace's reference for the flush every flushed call
        must follow (`attribution.outside`). Everything the evaluator runs on
        the GPU outside the call windows must run here first: the driver
        admits outside them only kernels (by code object and name) the trace
        shows before the first fence. With `build` off the evaluator's own work
        and both fences run and the build is left to a later command.
        """
        torch = self.torch
        launches = command.get("launches") or {}
        if (self.role in LAUNCHED or external_side(self.role)) and any(shape["id"] not in launches for shape in command["shapes"]):
            raise RuntimeError(f"the {self.role} side builds only shapes with a declared launch or kernel")
        sizes = {}
        dtypes = set()
        for shape in command["shapes"]:
            with _naming(shape):
                outputs = self._outputs(shape)
                for limit in (0, 1 << 62):
                    self._saved(outputs, {"sample_seed": 0, "full_limit": limit})
                self._finite(outputs)   # an unchecked timed call's check (`finite`), on these outputs' layout
                dtypes |= {value.dtype for value in outputs.values()}
                inputs = self._inputs(shape, 0)
                sizes.setdefault(shape["id"], self._bytes(inputs, outputs))
                # every call draws its own inputs fresh, after the fence (`run`); only seed 0 is drawn here, as part of
                # the evaluator's own layout and reference work before the first fence
                # a task layer's pre_call / post_call run torch work outside the call windows (gathers, stacks, copies
                # into the checked outputs); its `warm_hooks` runs that work here once, before the first fence
                warm = getattr(self.task, "warm_hooks", None)
                if warm is not None and self.role != "torch":
                    warm(shape, self._inputs(shape, 0), outputs)
        # a call may return outputs the harness did not allocate (a strided view of the kernel's own buffer); dumping
        # one copies it contiguous on the GPU first, so that copy runs here too, per output dtype, whole and sampled
        for dtype in sorted(dtypes, key=str):
            base = torch.empty((4, 8), dtype=dtype, device=self.device)
            strided = {"columns": base[:, ::2], "rows": base[:, :6]}   # a strided view, and rows of a padded buffer
            for limit in (0, 1 << 62):
                self._saved(strided, {"sample_seed": 0, "full_limit": limit})
            self._finite(strided)
        if self.graph:
            # capturing a call runs torch's own work outside the call window (the CUDA generator's seed and offset
            # fills, int64, at capture): one capture and replay here, so the trace has it before the fence
            scratch = torch.zeros(1, device=self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                scratch.add_(1)
            graph.replay()
            torch.cuda.synchronize()
            del graph, scratch
        torch.cuda.synchronize()
        self._flush()
        self._fence(self._flush)
        compile_s = {}
        for shape in command["shapes"] if command.get("build", True) else ():
            compile_s[shape["id"]] = self._build(shape, launches)
        self._note_code_objects()
        self._fence()
        self._intact()
        code_objects = sorted(path.name for path in self.code_dir.glob("*.o"))
        return {"calls": 0, "bytes": sizes, "compile_s": compile_s,
                "occupancy": {shape["id"]: self.occupancy.get(shape["id"]) for shape in command["shapes"]},
                "resources": {shape["id"]: self.resources.get(shape["id"]) for shape in command["shapes"]},
                "code_objects": {"dir": str(self.code_dir), "count": len(code_objects)}}

    def _artifact_code_objects(self, artifact) -> list[tuple[str, bytes]]:
        """The GPU code objects an artifact launches, as `(sha256, bytes)`, saved under `code_dir` by content hash.

        Read from the artifact's own binaries, so a code object loaded from FlyDSL's compile cache (a repeated
        specialization: the same artifact object every later shape resolves) is still recorded and scanned: the
        concurrency gate's ISA scan and its resource model must see the kernels a shape actually launches, not only
        the ones this process compiled first."""
        key = id(artifact)
        cached = self._artifact_code.get(key)
        if cached is not None:
            return cached
        found: list[tuple[str, bytes]] = []
        try:
            binaries = artifact.binaries() or {}
        except Exception:  # noqa: BLE001 - an artifact without binaries carries no code-object metadata
            binaries = {}
        for name in sorted(binaries):
            raw = binaries[name]
            if not isinstance(raw, (bytes, bytearray, memoryview)):
                continue
            blob = bytes(raw)
            sha = hashlib.sha256(blob).hexdigest()
            path = self.code_dir / f"{sha}.o"
            if not path.exists():
                try:
                    path.write_bytes(blob)
                except OSError:
                    pass
            found.append((sha, blob))
        self._artifact_code[key] = found
        return found

    def _build(self, shape, launches) -> float:
        """Build one shape and run it once on seed 0 (the compile); its seconds.

        `self.occupancy[shape]` and `self.resources[shape]` are recorded from the code objects the build actually
        launched: the artifacts its jit calls resolved (a compile or a FlyDSL compile-cache hit — the same
        CompiledArtifact object may serve several shapes) and their code objects' metadata, with the launches'
        constant block threads and dynamic shared memory when the metadata omits them (A5: every gate shape gets an
        occupancy and its resources, not only the first shape that compiled a specialization)."""
        torch = self.torch
        first_event = len(self.artifact_events)
        first_objects = {path.name for path in self.code_dir.glob("*.o")}
        with _naming(shape):
            inputs = self._inputs(shape, 0)
            outputs = self._outputs(shape)
            torch.cuda.synchronize()
            began = time.monotonic()
            if self.role == "torch":
                prepared = None
            elif self.role in LAUNCHED:
                launch = launches[shape["id"]]
                prepared = (self.task.prepare(shape, inputs, outputs, launch=launch) if launch
                            else self.task.prepare(shape, inputs, outputs))
            elif external_side(self.role):
                prepared = self._external(shape, inputs, outputs, launches[shape["id"]])
                inputs = self._inputs(shape, 0)
            else:
                prepared = self.task.prepare(shape, inputs, outputs)
            # the build's call is a call like any other: a task's pre_call (device-side pointer tables, state resets)
            # before it and its post_call after it
            self._hook("pre_call", prepared, inputs, outputs, shape)
            self._invoke(prepared, inputs, outputs, shape)
            self._hook("post_call", prepared, inputs, outputs, shape)
            torch.cuda.synchronize()
            spent = round(time.monotonic() - began, 3)
        self.prepared[shape["id"]] = prepared
        used: list = []
        seen: set[int] = set()
        for item in self.artifact_events[first_event:]:
            if id(item) not in seen:
                seen.add(id(item))
                used.append(item)
        kernels: list[dict] = []
        if used:
            for item in used:
                for _sha, blob in self._artifact_code_objects(item):
                    kernels.extend(code_object_kernels(blob))
            # A launch's constant block size and dynamic shared memory fill what a code object's metadata omits:
            # `.reqd_workgroup_size` is absent for a dynamic-block kernel, and dynamic LDS is a launch argument.
            by_name: dict[str, dict] = {}
            for item in used:
                for launch in artifact_launches(item):
                    by_name.setdefault(str(launch.get("kernel") or ""), launch)
            for kernel in kernels:
                launch = by_name.get(str(kernel.get("name") or ""))
                if not launch:
                    continue
                if not kernel.get("block") and launch.get("block"):
                    kernel["block"] = int(launch["block"])
                if launch.get("dynamic_lds"):
                    kernel["lds"] = int(kernel.get("lds") or 0) + int(launch["dynamic_lds"])
        else:
            # No jit-call artifact (a build path outside JitFunction._compile_or_execute): the code objects this
            # process newly compiled are the shape's.
            for path in sorted(self.code_dir.glob("*.o")):
                if path.name not in first_objects:
                    kernels.extend(code_object_kernels(path.read_bytes()))
        counts = [count for count in (artifact_occupancy(item) for item in used) if count]
        self.occupancy[shape["id"]] = min(counts) if counts else None
        self.resources[shape["id"]] = kernels
        return spent

    def run(self, command):
        """One call: its inputs and outputs, then the flush and the call (`_call`). The reply carries, for the sampling
        loop (`Evaluation._loop`, never the score), the call's event-timed GPU time."""
        shape, request = command["shape"], command["request"]
        prepared = self.prepared[shape["id"]]
        outputs = self._outputs(shape)
        # The task layer's input generator is the harness's own work: mark its window so a kernel it launches (a
        # randperm or sort whose rocprim path a later seed reaches first) is attributed to the harness, never charged
        # to the candidate as work outside every call window.
        opened = self.markers[0]
        self._mark()
        try:
            inputs = self._inputs(shape, request["seed"])
        finally:
            self._mark()
            self.harness_windows.append(opened // 2)
        host = self._call(shape, prepared, inputs, outputs, graphed=bool(request.get("graph")))
        self.pending[request["id"]] = outputs
        self._intact()
        return {"calls": 1, "event_us": round(self._event_us(), 3),
                **({"host_us": round(host, 3)} if host is not None else {})}

    def _sibling(self, name):
        """A module beside this script (`flybench/concurrency.py`, `flybench/oracle.py`) loaded by path: the worker
        runs under `python -I` with only the tree and FlyDSL on its import path, so it imports nothing from
        `flybench` as a package but shares the harness modules it ships with."""
        modules = getattr(self, "_sibling_modules", None)
        if modules is None:
            modules = self._sibling_modules = {}
        if name not in modules:
            spec = importlib.util.spec_from_file_location(f"flybench_worker_{name}",
                                                          Path(__file__).with_name(f"{name}.py"))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"cannot load the sibling module {name}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules[name] = module
        return modules[name]

    def concurrency(self, command):
        """One concurrency sub-test (`streams`, `graphs` or `stress`): its sequential baselines on the already-checked
        seeds, the concurrent launches or graph replays, and the element-wise comparison at the task bound. The
        comparison is `oracle.compare` (the oracle's own), with the sequential output in the reference's place."""
        return {"concurrency": self._sibling("concurrency").run(self, command, self._sibling("oracle"))}

    def write(self, command):
        """Dump the named requests' outputs; with `discard`, drop every other pending output."""
        torch = self.torch
        for request in command["requests"]:
            torch.save(self._saved(self.pending.pop(request["id"]), request), self.dump / dump_name(request["id"]))
        if command.get("discard"):
            self.pending.clear()
        return {"dumped": len(command["requests"]), "pending": len(self.pending)}

    def _finite(self, outputs) -> dict:
        """Output name -> every element finite, for each float output (`_finite`); `prepare` runs it once per shape's
        outputs before the first fence, so its kernels are the evaluator's (every piece, whole: no early exit)."""
        torch = self.torch
        verdict = {}
        for name, value in outputs.items():
            if not value.dtype.is_floating_point:
                continue
            flat, ok = value.flatten(), True
            for start in range(0, flat.numel(), FINITE_ELEMENTS):
                piece = flat[start:start + FINITE_ELEMENTS]
                if piece.element_size() < 2:
                    piece = piece.to(torch.float32)
                ok = bool(torch.isfinite(piece).all().item()) and ok
            verdict[name] = ok
        return verdict

    def _note_code_objects(self) -> None:
        """Every code object loaded now that was not at the last look (`code_events`), with its content hash."""
        if self.role == "torch":
            return
        try:
            found = loaded_code_objects()
        except Exception:
            traceback.print_exc()
            return
        keys = set()
        for entry in found:
            key = (entry.get("uri"), entry.get("sha256"), entry.get("handle"))
            keys.add(key)
            if key not in self.code_present:
                self.code_events.append(entry)
        self.code_present = keys

    def finish(self):
        out = {"denied": self.audit.denied, "harness_windows": list(self.harness_windows)}
        if self.role != "torch":
            out["flydsl_code_objects"] = sorted(self.compiled)
            try:
                out["loaded"] = loaded_code_objects()
            except Exception:
                traceback.print_exc()
                out["loaded"] = None
            self._note_code_objects()
            out["code_events"] = list(self.code_events)
        return out


#: The commands a started worker answers besides `exit`, and the method each runs.
OPERATIONS = {"prepare": "prepare", "run": "run", "dump": "write", "concurrency": "concurrency"}


def operations(worker) -> dict:
    """The worker's commands as its class defined them when it started, before any candidate code ran: a candidate
    that replaces a method of the class changes nothing a later command runs, and the snapshot check after every
    command reports the change (at `exit` it is recorded in the reply, whose `denied` the driver reads)."""
    cls, audit = type(worker), worker.audit
    check, finish = worker.snapshot.check, cls.finish

    def bound(method):
        def operation(command):
            out = method(worker, command)
            check(audit)
            return out
        return operation

    out = {op: bound(getattr(cls, name)) for op, name in OPERATIONS.items()}

    def leave(command):
        found = finish(worker)
        check(audit, final=True)
        found["denied"] = audit.denied
        return found

    out["exit"] = leave
    return out


def serve(worker_factory, channel, commands=sys.stdin) -> int:
    worker, audit, ops = None, None, {}
    loads, dumps = json.loads, json.dumps
    for line in commands:
        if not line.strip():
            continue
        command = loads(line)
        reply: dict = {"op": command.get("op")}
        try:
            if command["op"] == "start":
                worker = worker_factory()
                audit, ops = worker.audit, operations(worker)
                reply.update(ok=True)
            elif command["op"] == "exit":
                reply.update(ok=True, **(ops["exit"](command) if worker else {}))
                channel.write(dumps(reply) + "\n")
                channel.flush()
                return 0
            elif command["op"] in ops:
                reply.update(ok=True, **ops[command["op"]](command))
            else:
                reply.update(ok=False, error=f"unknown op {command['op']!r}")
        except PermissionError as exc:
            reply.update(ok=False, kind="capability", error=str(exc))
        except Exception as exc:
            traceback.print_exc()
            reply.update(ok=False, kind="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-4000:])
        if audit is not None and audit.denied:
            reply["denied"] = audit.denied
        channel.write(dumps(reply) + "\n")
        channel.flush()
    return 0


def protocol_channel():
    """Keep the original stdout for replies; point fd 1 at stderr for everyone else."""
    channel = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return channel


def environment_first() -> None:
    """Put the worker's PYTHONPATH back ahead of whatever the interpreter's site configuration put first.

    The evaluator builds a worker's environment from nothing, and an external side's PYTHONPATH leads with its
    environment's directories (production's aiter, Triton and FlyDSL; `flybench/xenv.py`). A `.pth` file in the
    interpreter's site-packages can still insert a directory at the front of `sys.path` (a development install of
    FlyDSL does), and an external side would then import that FlyDSL instead of its environment's. Where nothing put a
    directory first, the order is unchanged."""
    leading = [os.path.abspath(entry) for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    if leading:
        sys.path[:] = [*dict.fromkeys(leading), *(entry for entry in sys.path
                                                   if not entry or os.path.abspath(entry) not in leading)]


def import_path(argv) -> None:
    """Put the `--path` entries (os.pathsep-joined) at the front of `sys.path`: under `python -I` they are the only
    way in, so they lead, in their order (an external side's environment first)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--path" in argv:
        entries = [os.path.abspath(entry) for entry in argv[argv.index("--path") + 1].split(os.pathsep) if entry]
        sys.path[:] = [*dict.fromkeys(entries), *(entry for entry in sys.path
                                                   if not entry or os.path.abspath(entry) not in entries)]



#: The driver's pid (`processes.PARENT_PID_ENV`), so a process whose parent died between the fork and the
#: `prctl` below can exit instead of running alone.
PARENT_PID_ENV = "FLYBENCH_PARENT_PID"


def die_with_parent() -> None:
    """Ask Linux to SIGKILL this process when its parent exits (`PR_SET_PDEATHSIG`).

    The bash tool caps one call at 300 s and kills the `/job/evaluate` client, not necessarily the worker under it;
    an orphan then kept ~1.5 GB and the GPU busy while the next evaluation ran (one agent run). Every worker and oracle
    opts in as its first act and exits at once if the parent died between the fork and this call. Where the kernel
    has no `prctl` this is a no-op, and the driver's own reply deadlines still kill a child that stops answering."""
    import ctypes
    import signal

    expected = os.environ.get(PARENT_PID_ENV)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        # PR_SET_PDEATHSIG = 1: the signal is delivered when the parent thread exits.
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            return
    except (OSError, AttributeError):
        return
    try:
        orphaned = expected is not None and int(expected) != os.getppid()
    except ValueError:
        orphaned = False
    if orphaned:
        os._exit(1)


def stacks_on_signal() -> None:
    """On SIGUSR1 (`processes.STACK_SIGNAL`: the driver's at a missed reply deadline, before it kills this process),
    every thread's Python stack to stderr, which is this process's log."""
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)


def main(argv=None) -> int:
    die_with_parent()
    import_path(argv)
    environment_first()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", required=True, type=side_name, help=f"one of {SIDES}, or external<n> (n >= 2)")
    parser.add_argument("--task", required=True)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--editable", default="", help="the candidate's own files, one per line")
    parser.add_argument("--audit", choices=("deny", "log"), default="deny")
    parser.add_argument("--path", default="", help="the import path, os.pathsep-joined (the interpreter runs -I)")
    parser.add_argument("--graph", action="store_true",
                        help="calls whose request says graph are captured in a HIP graph and replayed once")
    args = parser.parse_args(argv)
    stacks_on_signal()
    channel = protocol_channel()
    return serve(lambda: Worker(args), channel)


if __name__ == "__main__":
    raise SystemExit(main())
