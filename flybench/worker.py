"""The worker process: runs one side (candidate, production, external or torch; a bar side's twin) of one task.

Started by the driver under rocprofv3 with an environment built from
nothing. It is the only process that imports code under test. It speaks JSON
lines on the original stdout; everything else written to stdout, including
by the code under test, goes to stderr. It reports no GPU time: that is read
from the profiler trace after it exits. Under eager calls it reports each
call's host-side time (`host_us`: the wall time of the launch, measured before
the GPU is synchronized), an advisory the evaluator never scores.

It runs one call per command. Before the code under test is imported it runs
the evaluator's own GPU work once per shape and distribution and marks an
empty fence, so the trace shows which code objects are the evaluator's; a
second fence follows the compile. FlyDSL's compile path is hooked to record
the content hash of every code object it emits, and the code objects loaded
in the process are hashed before it exits: attribution reads content, never
kernel names.

A cold call starts from a clean-cold cache: a read of the whole flush buffer,
written once when the worker starts, evicts what the caches held (its
write-back runs in the read, outside the call) and leaves them holding clean
lines. A flush that wrote the buffer instead would leave them dirty, and a
kernel that allocates in the cache would pay that write-back inside its own
timed window while one that streams past the cache would not. A call without
the flush (an activation-only task's) reads inputs written right before it,
resident where they fit, as the activation the kernel before it wrote would be.

Under `--graph` (a decode task) every call is captured in a HIP graph on its
own inputs and outputs, outside the marked window, and the graph is replayed
once inside it: the call runs as a serving engine's decode step runs it, and a
call that syncs with the host or cannot be captured fails.

A batched window holds several calls back to back, each on inputs made for it
alone and on fresh outputs, all made before the window: a cold window reads
the flush buffer after making them, so every call reads its inputs from
memory.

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
import zlib
from pathlib import Path

MARKER_CYCLES = 2000
FLUSH_BYTES = 512 << 20
#: Before a block's first call (its first warmup call), this many reads of the flush buffer (some 25 ms of memory
#: traffic) bring the GPU to its working clocks, so the side that runs first in a pair does not time its block on a
#: GPU still ramping up from idle; before a worker's first block, `SETTLE_FIRST` reads (some 2 s).
SETTLE_SWEEPS = 200
SETTLE_FIRST = 16000
SAMPLES = 1 << 20
NETWORK_EVENTS = ("socket.",)
PROCESS_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "pty.spawn")
BINARY_EVENTS = ("ctypes.dlopen", "ctypes.dlsym", "ctypes.dlsym/handle", "ctypes.call_function")
NAMING_EVENTS = ("compile", "code.__new__")
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
#: The sides a worker runs: an external side per external environment (`external`, `external2`, ...).
SIDES = ("candidate", "flydsl", "production", "external", "torch")


def external_side(side: str) -> bool:
    return side == "external" or (side.startswith("external") and side[8:].isdigit() and int(side[8:]) >= 2
                                  and not side[8:].startswith("0"))


#: A bar side's fresh-process twin in a bar-vs-bar validation run: the same role, its own name (`external_twin`).
TWIN = "_twin"


def role_of(side: str) -> str:
    """What a side runs: a twin runs its bar side's role."""
    return side[:-len(TWIN)] if side.endswith(TWIN) else side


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


def hip_runtime_use(event: str, args: tuple) -> bool:
    """Whether a ctypes event only reaches the already loaded HIP runtime: opening it by name, looking up a `hip*`
    symbol, or calling a function inside its mapped code."""
    if event == "ctypes.dlopen":
        return bool(args) and isinstance(args[0], str) and os.path.basename(args[0]).startswith(HIP_RUNTIME)
    if event == "ctypes.dlsym":
        return len(args) > 1 and isinstance(args[1], str) and args[1].startswith("hip")
    if event == "ctypes.call_function":
        try:
            address = int(args[0])
        except (TypeError, ValueError, IndexError):
            return False
        return any(start <= address < end for start, end in HIP_RANGES)
    return False


def decide(event: str, frames: list[str], candidate: set[str], libraries: tuple[str, ...], args: tuple = ()) -> bool:
    """True when `event` may proceed. `frames` are code filenames, innermost first.

    Only the candidate is refused, never FlyDSL, torch or the evaluator: the
    innermost frame that is the candidate's or a library's decides, standard
    library frames are passed over. The candidate may not open a socket,
    create a process or load a binary (beyond reaching the HIP runtime the
    worker already loaded), and may not compile code under a library's file
    name, which would disguise its later frames.
    """
    naming = event in NAMING_EVENTS
    if not (naming or event in BINARY_EVENTS or event.startswith(NETWORK_EVENTS + PROCESS_EVENTS)):
        return True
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


class Audit:
    def __init__(self, candidate: set[str], libraries: tuple[str, ...], enforce: bool):
        self.candidate = candidate
        self.libraries = libraries
        self.enforce = enforce
        self.denied: list[str] = []
        self.busy = False

    def __call__(self, event, args):
        if self.busy or not (
            event in NAMING_EVENTS or event in BINARY_EVENTS or event.startswith(NETWORK_EVENTS + PROCESS_EVENTS)
        ):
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
            self.denied.append(f"{event} from {frames[0] if frames else '?'}")
            if self.enforce:
                raise PermissionError(f"flybench worker refuses {event}")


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
            entry = {"uri": info(handle, _INFO_URI, ctypes.create_string_buffer(length + 1)).value.decode(errors="replace")}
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
        tensor.view(torch.uint8).fill_(0x80 if "fnuz" in str(dtype) else 0x7F)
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


class Worker:
    def __init__(self, args):
        import torch

        self.torch = torch
        self.side = args.side
        #: What this worker runs; a bar side's twin runs that side's role under its own name (dumps, traces).
        self.role = role_of(args.side)
        self.dump = Path(args.dump) / args.side
        self.dump.mkdir(parents=True, exist_ok=True)
        self.task = load_task(Path(args.task))
        self.prepared: dict[str, object] = {}
        self.pending: dict[str, dict] = {}
        self.graph = bool(args.graph)
        self.settled = False
        #: The external side's `stage` per shape: what puts the task's inputs in production's layout.
        self.stages: dict[str, object] = {}
        self.compiled: set[str] = set()
        torch.cuda.init()
        self.device = torch.device("cuda", 0)
        self.sweeps = [torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device=self.device)]
        if args.reference_sweep:
            self.sweeps.append(torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device=self.device))
        for buffer in self.sweeps:
            buffer.zero_()
        self.sink = torch.empty((), dtype=torch.float32, device=self.device)
        self.primitives = (torch.cuda.synchronize, torch.cuda._sleep)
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

    def _flydsl_modules(self):
        if self.role == "torch":
            return ()
        import flydsl

        return (flydsl,)

    def _record_flydsl_code_objects(self):
        """Hash every code object FlyDSL's own compile path creates; one handed to it ready-made is not recorded."""
        import flydsl.runtime.device as device
        from flydsl._mlir import ir
        from flydsl._mlir.dialects import gpu
        from flydsl.compiler import jit_function

        device.get_rocm_arch()
        device.get_rocm_device_count()
        original = jit_function.MlirCompiler.compile.__func__
        compiled = self.compiled

        def digests(module) -> set[str]:
            found: set[str] = set()

            def visit(op):
                if op.name == "gpu.binary":
                    for item in ir.ArrayAttr(op.attributes["objects"]):
                        found.update(code_object_digests(bytes(gpu.ObjectAttr(item).object)))
                return ir.WalkResult.ADVANCE

            module.operation.walk(visit)
            return found

        def compile(cls, module, *args, **kwargs):
            # FlyDSL hands its compiler either the module or (since 0.5) the module's text; a code object already in
            # the input was built elsewhere and is never recorded as this compile's.
            trusted = True
            if isinstance(module, str):
                try:
                    before = digests(ir.Module.parse(module))
                except Exception:
                    before, trusted = set(), "gpu.binary" not in module
            else:
                before = digests(module)
            out = original(cls, module, *args, **kwargs)
            if trusted:
                compiled.update(digests(out) - before)
            return out

        jit_function.MlirCompiler.compile = classmethod(compile)

    def _intact(self):
        torch = self.torch
        if (torch.cuda.synchronize, torch.cuda._sleep) != self.primitives:
            raise RuntimeError("timing primitives were replaced inside the worker")

    def _outputs(self, shape):
        torch = self.torch
        return {
            name: sentinel(torch, torch.empty(dims, dtype=dtype, device=self.device))
            for name, (dims, dtype) in self.task.output_specs(shape).items()
        }

    def _inputs(self, shape, distribution, seed):
        inputs = self.task.make_inputs(shape, distribution, int(seed), self.device)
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

    def _fence(self):
        torch = self.torch
        torch.cuda.synchronize()
        torch.cuda._sleep(MARKER_CYCLES)
        torch.cuda.synchronize()
        torch.cuda._sleep(MARKER_CYCLES)
        torch.cuda.synchronize()

    def _flush(self):
        """Read every sweep buffer into the one-element sink; nothing here may write them.

        The second buffer exists only under `--reference-sweep`: `flybench validate`'s
        flush probe times production's kernel with it (a twin) against the same kernel without.
        """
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

    def _call(self, shape, prepared, inputs, outputs, *, flush=True):
        """One marked call; returns its host-side time in microseconds (None for a graph replay)."""
        torch = self.torch
        self._hook("pre_call", prepared, inputs, outputs, shape)
        graph = self._captured(prepared, inputs, outputs, shape) if self.graph else None
        if flush:
            self._flush()
        torch.cuda.synchronize()
        torch.cuda._sleep(MARKER_CYCLES)
        torch.cuda.synchronize()
        host = None
        if graph is not None:
            graph.replay()
        else:
            began = time.perf_counter_ns()
            self._invoke(prepared, inputs, outputs, shape)
            host = (time.perf_counter_ns() - began) / 1000
        torch.cuda.synchronize()
        torch.cuda._sleep(MARKER_CYCLES)
        torch.cuda.synchronize()
        del graph
        self._hook("post_call", prepared, inputs, outputs, shape)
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
        The build call uses the first distribution, the task's own default.
        The flush runs here too, so its kernels are the evaluator's when each
        call runs it again outside the call windows.
        """
        torch = self.torch
        distributions = command["distributions"]
        launches = command.get("launches") or {}
        if (self.role == "production" or external_side(self.role)) and any(shape["id"] not in launches for shape in command["shapes"]):
            raise RuntimeError(f"the {self.role} side builds only shapes with a declared launch or kernel")
        sizes = {}
        for shape in command["shapes"]:
            with _naming(shape):
                outputs = self._outputs(shape)
                for limit in (0, 1 << 62):
                    self._saved(outputs, {"sample_seed": 0, "full_limit": limit})
                for distribution in distributions:
                    inputs = self._inputs(shape, distribution, 0)
                    sizes.setdefault(shape["id"], self._bytes(inputs, outputs))
        self._flush()
        self._fence()
        compile_s = {}
        for shape in command["shapes"]:
            with _naming(shape):
                inputs = self._inputs(shape, distributions[0], 0)
                outputs = self._outputs(shape)
                torch.cuda.synchronize()
                began = time.monotonic()
                if self.role == "torch":
                    prepared = None
                elif self.role == "production":
                    launch = launches[shape["id"]]
                    prepared = (self.task.prepare(shape, inputs, outputs, launch=launch) if launch
                                else self.task.prepare(shape, inputs, outputs))
                elif external_side(self.role):
                    prepared = self._external(shape, inputs, outputs, launches[shape["id"]])
                    inputs = self._inputs(shape, distributions[0], 0)
                else:
                    prepared = self.task.prepare(shape, inputs, outputs)
                self._invoke(prepared, inputs, outputs, shape)
                torch.cuda.synchronize()
                compile_s[shape["id"]] = round(time.monotonic() - began, 3)
            self.prepared[shape["id"]] = prepared
        self._fence()
        self._intact()
        return {"calls": 0, "bytes": sizes, "compile_s": compile_s}

    def _settle(self, request_id: str) -> None:
        """Before the first call of a timing block (`warmup:...:0`), keep the GPU busy with flush reads."""
        if request_id.startswith("warmup:") and request_id.rsplit(":", 1)[-1] in ("0", "0.0"):
            for _ in range(SETTLE_SWEEPS if self.settled else SETTLE_FIRST):
                self._flush()
            self.torch.cuda.synchronize()
            self.settled = True

    def run(self, command):
        """One call on fresh inputs and outputs; the flush before it unless the request turns it off. The reply
        says how much device memory the call allocated beyond what was allocated when it started (MiB)."""
        cuda = self.torch.cuda
        shape, request = command["shape"], command["request"]
        self._settle(request["id"])
        outputs = self._outputs(shape)
        inputs = self._inputs(shape, request["distribution"], request["seed"])
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        start = cuda.memory_allocated()
        host = self._call(shape, self.prepared[shape["id"]], inputs, outputs, flush=request.get("flush", True))
        workspace = (cuda.max_memory_allocated() - start) / 2**20
        self.pending[request["id"]] = outputs
        self._intact()
        return {"calls": 1, "workspace_mib": round(workspace, 3),
                **({"host_us": round(host, 3)} if host is not None else {})}

    def window(self, command):
        """Several calls back to back inside one marked window, each on inputs of its own and fresh outputs, made
        before the window; the flush after making them unless the command turns it off."""
        torch = self.torch
        shape, requests = command["shape"], command["requests"]
        self._settle(requests[0]["id"])
        calls = [(request, self._inputs(shape, request["distribution"], request["seed"]), self._outputs(shape))
                 for request in requests]
        if command.get("flush", True):
            self._flush()
        prepared = self.prepared[shape["id"]]
        torch.cuda.synchronize()
        torch.cuda._sleep(MARKER_CYCLES)
        torch.cuda.synchronize()
        began = time.perf_counter_ns()
        for _, inputs, outputs in calls:
            self._invoke(prepared, inputs, outputs, shape)
        host = (time.perf_counter_ns() - began) / 1000 / max(1, len(calls))
        torch.cuda.synchronize()
        torch.cuda._sleep(MARKER_CYCLES)
        torch.cuda.synchronize()
        for request, _, outputs in calls:
            self.pending[request["id"]] = outputs
        self._intact()
        # the host-side time per call of the window (an advisory): the launches back to back, before the sync
        return {"calls": len(calls), "host_us": round(host, 3)}

    def write(self, command):
        """Dump the named requests' outputs; with `discard`, drop every other pending output (a batched window's
        calls the oracle does not check)."""
        torch = self.torch
        for request in command["requests"]:
            torch.save(self._saved(self.pending.pop(request["id"]), request), self.dump / dump_name(request["id"]))
        if command.get("discard"):
            self.pending.clear()
        return {"dumped": len(command["requests"]), "pending": len(self.pending)}

    def finish(self):
        out = {"denied": self.audit.denied}
        if self.role != "torch":
            out["flydsl_code_objects"] = sorted(self.compiled)
            try:
                out["loaded"] = loaded_code_objects()
            except Exception:
                traceback.print_exc()
                out["loaded"] = None
        return out


def serve(worker_factory, channel, commands=sys.stdin) -> int:
    worker = None
    for line in commands:
        if not line.strip():
            continue
        command = json.loads(line)
        reply: dict = {"op": command.get("op")}
        try:
            if command["op"] == "start":
                worker = worker_factory()
                reply.update(ok=True)
            elif command["op"] == "prepare":
                reply.update(ok=True, **worker.prepare(command))
            elif command["op"] == "run":
                reply.update(ok=True, **worker.run(command))
            elif command["op"] == "window":
                reply.update(ok=True, **worker.window(command))
            elif command["op"] == "dump":
                reply.update(ok=True, **worker.write(command))
            elif command["op"] == "exit":
                reply.update(ok=True, **(worker.finish() if worker else {}))
                channel.write(json.dumps(reply) + "\n")
                channel.flush()
                return 0
            else:
                reply.update(ok=False, error=f"unknown op {command['op']!r}")
        except PermissionError as exc:
            reply.update(ok=False, kind="capability", error=str(exc))
        except Exception as exc:
            traceback.print_exc()
            reply.update(ok=False, kind="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-4000:])
        if worker is not None and worker.audit.denied:
            reply["denied"] = worker.audit.denied
        channel.write(json.dumps(reply) + "\n")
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


def main(argv=None) -> int:
    import_path(argv)
    environment_first()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", required=True, type=side_name, help=f"one of {SIDES}, or external<n> (n >= 2)")
    parser.add_argument("--task", required=True)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--editable", default="", help="the candidate's own files, one per line")
    parser.add_argument("--audit", choices=("deny", "log"), default="deny")
    parser.add_argument("--reference-sweep", action="store_true",
                        help="after the flush, read a second buffer too (flybench validate's flush probe only)")
    parser.add_argument("--path", default="", help="the import path, os.pathsep-joined (the interpreter runs -I)")
    parser.add_argument("--graph", action="store_true", help="capture every call in a HIP graph and replay it once")
    args = parser.parse_args(argv)
    channel = protocol_channel()
    return serve(lambda: Worker(args), channel)


if __name__ == "__main__":
    raise SystemExit(main())
