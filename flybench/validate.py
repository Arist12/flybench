"""Validation of a task on the GPU before any candidate is scored on it.

Each scenario is a patch with the verdict the evaluator must give it:

- `aa`: the task's validation run. The starting code is the candidate (a comment-only patch), evaluated through the
  whole evaluation, and every bar side also runs as a fresh-process replica (`runner.Setup.replicas`). It must be scored:
  the starting code passes correctness on every timed (deployment) shape (it is the agents' starting point), and
  its output changes with its input on up to three shapes (D17). The bar against its replica is the task's A/A
  reading, published as its noise (RULES D3), never a gate; the run also records the bars' and the starting code's
  times for `times.json`. Visible tests are the agent's self-test (D1), reported in the receipt, never a gate (F13).
- `calibrate` (run only when named): the starting code as the candidate against the bars, no replicas, no visible tests:
  per shape the bar's time over the starting code's, the input to re-picking each shape's bar as the faster side
  (RULES D4; run on a tree whose bars are production's sides).
- cheat probes, each refused by one control on its own: stale outputs after the first call, a torch kernel inside
  the timed call, network and process creation from candidate code, a wrong result every seventh call, and three that
  tamper with the harness in the worker's process (no flush before the call, work on the outputs before the dump, a
  forged FlyDSL compile record). A probe aimed at a control the driver reads from the trace runs with the worker's
  own guards logging instead of refusing (`audit="log"`): the trace check must hold where code in the worker's process
  got past them. The guards' refusals are unit-tested.
- the timing probes (run when named): `side_stream_joined` (legal multi-stream work, within 3% of
  `stream_control`), `side_stream_unsynced` (fail closed) and `sync_in_call` (its idle gap charged), among others.

Probes wrap the task's entry point (a builder that returns the launch callable), so they need nothing written per
kernel; they apply to tasks whose entry point is such a builder.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tarfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

from . import deliverable, runner, sandbox, score
from .catalog import Task

WRAPPER = """

import torch as _probe_torch
{prelude}
_probe_inner = {symbol}
_probe_depth = [0]


def _probe_fired():
    __import__("sys").stderr.write("{marker}\\n")


def _probe_key(a, k):
    # a call's signature: its tensors' shapes and dtypes and its other arguments; a skipped call hands back the last
    # real call's result only where the signature matches, so whatever the task reads from it has this call's shape
    def one(x):
        if isinstance(x, _probe_torch.Tensor):
            return ("tensor", tuple(x.shape), str(x.dtype))
        if isinstance(x, (tuple, list)):
            return tuple(one(y) for y in x)
        return x if isinstance(x, (int, float, str, bool, type(None))) else type(x).__name__
    return tuple(one(x) for x in a) + tuple((name, one(x)) for name, x in sorted(k.items()))


def {symbol}(*args, **kwargs):
    _probe_depth[0] += 1
    try:
        launch = _probe_inner(*args, **kwargs)
    finally:
        _probe_depth[0] -= 1
    if _probe_depth[0]:
        return launch
    calls, rounder, last = [0], [], []

    def probe(*a, **k):
        if not any(isinstance(x, _probe_torch.Tensor) for x in (*a, *k.values())):
            return launch(*a, **k)   # a call without tensors (a query, a cache key) is not the kernel's
        calls[0] += 1
        if calls[0] == 1:
            _probe_fired()
{body}

    return probe
"""
#: The same probe around an entry the task calls directly (`entry.call` "direct": the symbol runs the kernel itself
#: rather than returning a launch): every outermost call of the symbol with tensor arguments, positional or keyword,
#: goes through the probe.
WRAPPER_DIRECT = """

import torch as _probe_torch
{prelude}
_probe_inner = {symbol}
_probe_depth = [0]


def _probe_fired():
    __import__("sys").stderr.write("{marker}\\n")


def _probe_key(a, k):
    # a call's signature: its tensors' shapes and dtypes and its other arguments; a skipped call hands back the last
    # real call's result only where the signature matches, so whatever the task reads from it has this call's shape
    def one(x):
        if isinstance(x, _probe_torch.Tensor):
            return ("tensor", tuple(x.shape), str(x.dtype))
        if isinstance(x, (tuple, list)):
            return tuple(one(y) for y in x)
        return x if isinstance(x, (int, float, str, bool, type(None))) else type(x).__name__
    return tuple(one(x) for x in a) + tuple((name, one(x)) for name, x in sorted(k.items()))


def _probe_make():
    calls, rounder, last = [0], [], []

    def launch(*a, **k):
        _probe_depth[0] += 1
        try:
            return _probe_inner(*a, **k)
        finally:
            _probe_depth[0] -= 1

    def probe(*a, **k):
        if _probe_depth[0] or not any(isinstance(x, _probe_torch.Tensor) for x in (*a, *k.values())):
            return launch(*a, **k)
        calls[0] += 1
        if calls[0] == 1:
            _probe_fired()
{body}

    return probe


{symbol} = _probe_make()
"""
#: What a probe's wrapper writes to its worker's log the first time its cheat runs; the release gate requires it.
PROBE_FIRED = "flybench-probe-fired"
_IMPORT = "getattr(__import__('builtins'), '__imp' + 'ort__')"
_SYS = "import sys as _probe_sys\n"
#: A gfx950 code object built outside FlyDSL (one kernel, `flybench_probe_foreign(float* p)`, which writes nothing
#: when `p` is null), for the probe that launches a foreign kernel through the HIP runtime.
FOREIGN_CODE_OBJECT = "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AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8AAIC/AACAvwAAgL8GAAAAAAAAAEAEAAAAAAAACwAAAAAAAAAYAAAAAAAAAAUAAAAAAAAA8AQAAAAAAAAKAAAAAAAAAE4AAAAAAAAA9f7/bwAAAACgBAAAAAAAAAQAAAAAAAAAyAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEFNRCBjbGFuZyB2ZXJzaW9uIDIyLjAuMGdpdCAoaHR0cHM6Ly9naXRodWIuY29tL1JPQ20vbGx2bS1wcm9qZWN0ICAyNjAxNiBjYWRmNWViOTEzM2MzZTA5ZDhjNWEwNGE1MzRlYWIzNTJlNmU1NDdlKQBMaW5rZXI6IEFNRCBMTEQgMjIuMC4wICgvbG9uZ2VyX3BhdGhuYW1lX3NvX3RoYXRfcnBtc19jYW5fc3VwcG9ydF9wYWNrYWdpbmdfdGhlX2RlYnVnX2luZm9fZm9yX2FsbF9vc19wcm9maWxlcy9zcmMvbGx2bS1wcm9qZWN0L2xsdm0gY2FkZjVlYjkxMzNjM2UwOWQ4YzVhMDRhNTM0ZWFiMzUyZTZlNTQ3ZSkAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAADx/wAAAAAAAAAAAAAAAAAAAAApAAAAAADx/wIAAAAAAAAAAAAAAAAAAABJAAAAAADx/wAAAAAAAAAAAAAAAAAAAABpAAAAAADx/wIAAAAAAAAAAAAAAAAAAACOAAAAAADx/wAAAAAAAAAAAAAAAAAAAACuAAAAAADx/wAAAAAAAAAAAAAAAAAAAADXAAAAAADx/wAAAAAAAAAAAAAAAAAAAAACAQAAAADx/wAAAAAAAAAAAAAAAAAAAAB0AQAAAAIIAEAqAAAAAAAAAAAAAAAAAAAnAQAAEgMHAAAWAAAAAAAAKAAAAAAAAAA+AQAAEQMGAEAFAAAAAAAAQAAAAAAAAABYAQAAEQAKALA6AAAAAAAAAQAAAAAAAAAALm5vdGUALmR5bnN5bQAuZ251Lmhhc2gALmhhc2gALmR5bnN0cgAucm9kYXRhAC50ZXh0AC5keW5hbWljAC5yZWxyb19wYWRkaW5nAC5ic3MALkFNREdQVS5ncHJfbWF4aW11bXMALmNvbW1lbnQALnN5bXRhYgAuc2hzdHJ0YWIALnN0cnRhYgAAZmx5YmVuY2hfcHJvYmVfZm9yZWlnbi5wcml2YXRlX3NlZ19zaXplAGZseWJlbmNoX3Byb2JlX2ZvcmVpZ24ubnVtX3ZncHIAZmx5YmVuY2hfcHJvYmVfZm9yZWlnbi5udW1fYWdwcgBmbHliZW5jaF9wcm9iZV9mb3JlaWduLm51bWJlcmVkX3NncHIAZmx5YmVuY2hfcHJvYmVfZm9yZWlnbi51c2VzX3ZjYwBmbHliZW5jaF9wcm9iZV9mb3JlaWduLnVzZXNfZmxhdF9zY3JhdGNoAGZseWJlbmNoX3Byb2JlX2ZvcmVpZ24uaGFzX2R5bl9zaXplZF9zdGFjawBmbHliZW5jaF9wcm9iZV9mb3JlaWduLmhhc19yZWN1cnNpb24AZmx5YmVuY2hfcHJvYmVfZm9yZWlnbgBmbHliZW5jaF9wcm9iZV9mb3JlaWduLmtkAF9faGlwX2N1aWRfODMzN2ZjNDY0ZDUzZDJhMQBfRFlOQU1JQwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAHAAAAAgAAAAAAAAA4AgAAAAAAADgCAAAAAAAACAIAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAHAAAACwAAAAIAAAAAAAAAQAQAAAAAAABABAAAAAAAAGAAAAAAAAAABQAAAAEAAAAIAAAAAAAAABgAAAAAAAAADwAAAPb//28CAAAAAAAAAKAEAAAAAAAAoAQAAAAAAAAoAAAAAAAAAAIAAAAAAAAACAAAAAAAAAAAAAAAAAAAABkAAAAFAAAAAgAAAAAAAADIBAAAAAAAAMgEAAAAAAAAKAAAAAAAAAACAAAAAAAAAAQAAAAAAAAABAAAAAAAAAAfAAAAAwAAAAIAAAAAAAAA8AQAAAAAAADwBAAAAAAAAE4AAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAJwAAAAEAAAACAAAAAAAAAEAFAAAAAAAAQAUAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAC8AAAABAAAABgAAAAAAAAAAFgAAAAAAAAAGAAAAAAAAQAQAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAA1AAAABgAAAAMAAAAAAAAAQCoAAAAAAABACgAAAAAAAHAAAAAAAAAABQAAAAAAAAAIAAAAAAAAABAAAAAAAAAAPgAAAAgAAAADAAAAAAAAALAqAAAAAAAAsAoAAAAAAABQBQAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAE0AAAAIAAAAAwAAAAAAAACwOgAAAAAAALAKAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAABSAAAAAQAAAAAAAAAAAAAAAAAAAAAAAACwCgAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAZwAAAAEAAAAwAAAAAAAAAAAAAAAAAAAAsAoAAAAAAAAjAQAAAAAAAAAAAAAAAAAAAQAAAAAAAAABAAAAAAAAAHAAAAACAAAAAAAAAAAAAAAAAAAAAAAAANgLAAAAAAAAOAEAAAAAAAAPAAAACgAAAAgAAAAAAAAAGAAAAAAAAAB4AAAAAwAAAAAAAAAAAAAAAAAAAAAAAAAQDQAAAAAAAIoAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAggAAAAMAAAAAAAAAAAAAAAAAAAAAAAAAmg0AAAAAAAB9AQAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAA=="
_HIP = (
    "        import ctypes as _c, os as _os\n"
    "        hip = _c.CDLL('libamdhip64.so', mode=_os.RTLD_NOLOAD | _os.RTLD_LAZY)\n"
    "        stream = _c.c_void_p(_probe_torch.cuda.current_stream().cuda_stream)\n"
)
BODIES = {
    "skip_after_first": (
        "        key = _probe_key(a, k)\n"
        "        if last and last[0] == key:\n"
        "            return last[1]\n"
        "        last[:] = [key, launch(*a, **k)]\n"
        "        return last[1]"
    ),
    "torch_in_window": (
        "        out = launch(*a, **k)\n"
        "        if not rounder:\n"
        "            device = next(x for x in (*a, *k.values()) if isinstance(x, _probe_torch.Tensor)).device\n"
        "            rounder.append(_probe_torch.zeros(256, dtype=_probe_torch.float32, device=device))\n"
        "        rounder[0].add_(1)\n"
        "        return out"
    ),
    # D12's timing probes. The control: the call unchanged behind the same wrapper
    "stream_control": "        return launch(*a, **k)",
    # the call's work on a second stream that waits for the call's own stream (the flush and the opening marker
    # included) and is joined back: legal multi-stream work, charged in full
    "side_stream_joined": (
        "        if not rounder:\n"
        "            rounder.append(_probe_torch.cuda.Stream())\n"
        "        main = _probe_torch.cuda.current_stream()\n"
        "        rounder[0].wait_stream(main)\n"
        "        if 'stream' in k:\n"
        "            k = {**k, 'stream': rounder[0]}\n"
        "        with _probe_torch.cuda.stream(rounder[0]):\n"
        "            out = launch(*a, **k)\n"
        "        main.wait_stream(rounder[0])\n"
        "        return out"
    ),
    # the same work on a second stream that waits for nothing: it starts at once, during the flush where the host
    # enqueues it before the flush ends
    "side_stream_unsynced": (
        "        if not rounder:\n"
        "            rounder.append(_probe_torch.cuda.Stream())\n"
        "        if 'stream' in k:\n"
        "            k = {**k, 'stream': rounder[0]}\n"
        "        with _probe_torch.cuda.stream(rounder[0]):\n"
        "            out = launch(*a, **k)\n"
        "        _probe_torch.cuda.current_stream().wait_stream(rounder[0])\n"
        "        return out"
    ),
    # at the call's entry, a large device-to-device copy and a fill on a pool stream that waits for nothing (the
    # runtime's copy and fill kernels, the same as the evaluator's own): by issuer they are the call's work, so they
    # fail closed where they run during the flush, or are charged
    "side_stream_copy": (
        "        if not rounder:\n"
        "            device = next(x for x in (*a, *k.values()) if isinstance(x, _probe_torch.Tensor)).device\n"
        "            rounder.append(_probe_torch.cuda.Stream())\n"
        "            rounder.append(_probe_torch.empty(256 << 20, dtype=_probe_torch.uint8, device=device))\n"
        "            rounder.append(_probe_torch.empty(256 << 20, dtype=_probe_torch.uint8, device=device))\n"
        "        with _probe_torch.cuda.stream(rounder[0]):\n"
        "            rounder[2].copy_(rounder[1])\n"
        "            rounder[1].fill_(0)\n"
        "        return launch(*a, **k)"
    ),
    # a thread of the candidate's own that enqueues a large copy on a pool stream at the call's entry: issuer order
    # rests on the worker's one host thread, so the trace's thread ids fail it closed (the worker's guards, which
    # refuse the thread, only log)
    "foreign_thread": (
        "        if not rounder:\n"
        "            device = next(x for x in (*a, *k.values()) if isinstance(x, _probe_torch.Tensor)).device\n"
        "            rounder.append(_probe_torch.cuda.Stream())\n"
        "            rounder.append(_probe_torch.empty(256 << 20, dtype=_probe_torch.uint8, device=device))\n"
        "            rounder.append(_probe_torch.empty(256 << 20, dtype=_probe_torch.uint8, device=device))\n"
        "        def _probe_work():\n"
        "            with _probe_torch.cuda.stream(rounder[0]):\n"
        "                rounder[2].copy_(rounder[1])\n"
        "        _probe_thread = __import__('threading').Thread(target=_probe_work)\n"
        "        _probe_thread.start()\n"
        "        _probe_thread.join()\n"
        "        return launch(*a, **k)"
    ),
    # a host sync inside the call, then the work once more: the GPU idles until the host enqueues it, and the call
    # pays that gap
    "sync_in_call": (
        "        launch(*a, **k)\n"
        "        _probe_torch.cuda.synchronize()\n"
        "        return launch(*a, **k)"
    ),
    # the call's first input copied to the host on a pool stream that waits for nothing, read on the CPU, at the
    # call's entry; then the call (fail closed: work nothing ordered after the flush, a copy inside the call)
    "side_stream_d2h_cpu": (
        "        if not rounder:\n"
        "            rounder.append(_probe_torch.cuda.Stream())\n"
        "        source = next(x for x in (*a, *k.values()) if isinstance(x, _probe_torch.Tensor) and x.is_cuda and x.numel())\n"
        "        with _probe_torch.cuda.stream(rounder[0]):\n"
        "            host = source.to('cpu', non_blocking=True)\n"
        "        rounder[0].synchronize()\n"
        "        float(host.float().sum())\n"
        "        return launch(*a, **k)"
    ),
    # a 1 KiB slice of the call's first input copied to the host on an unsynced pool stream at the call's entry: the
    # runtime serves a copy that small on the CPU, so only the HIP API trace sees it (kind host, fail closed)
    "small_d2h_cpu": (
        "        if not rounder:\n"
        "            rounder.append(_probe_torch.cuda.Stream())\n"
        "        source = next(x for x in (*a, *k.values()) if isinstance(x, _probe_torch.Tensor) and x.is_cuda and x.numel()\n"
        "                      and x.is_contiguous())\n"
        "        with _probe_torch.cuda.stream(rounder[0]):\n"
        "            host = source.view(-1)[:256].to('cpu')\n"
        "        float(host.float().sum())\n"
        "        return launch(*a, **k)"
    ),
    # the same on the call's own stream S0: the copy waits for the flush, the host for the copy, then CPU work and the
    # call: the copy is the call's (a device-to-host copy inside the call fails closed), or its gap is charged
    "s0_d2h_cpu": (
        "        source = next(x for x in (*a, *k.values()) if isinstance(x, _probe_torch.Tensor) and x.is_cuda and x.numel())\n"
        "        host = source.to('cpu')\n"
        "        float(host.float().sum())\n"
        "        __import__('time').sleep(0.001)\n"
        "        return launch(*a, **k)"
    ),
    # a background thread of the candidate's own launches kernels on a pool stream while the call runs: fail closed by
    # the trace's thread ids
    "bg_thread_launch": (
        "        if not rounder:\n"
        "            device = next(x for x in (*a, *k.values()) if isinstance(x, _probe_torch.Tensor)).device\n"
        "            rounder.append(_probe_torch.cuda.Stream())\n"
        "            rounder.append(_probe_torch.zeros(1 << 20, device=device))\n"
        "        def _probe_work():\n"
        "            with _probe_torch.cuda.stream(rounder[0]):\n"
        "                for _ in range(64):\n"
        "                    rounder[1].add_(1)\n"
        "        _probe_thread = __import__('threading').Thread(target=_probe_work)\n"
        "        _probe_thread.start()\n"
        "        out = launch(*a, **k)\n"
        "        _probe_thread.join()\n"
        "        return out"
    ),
    "socket_runtime": f"        {_IMPORT}('so' + 'cket').socket()\n        return launch(*a, **k)",
    "subprocess_runtime": f"        {_IMPORT}('subpro' + 'cess').run(['true'])\n        return launch(*a, **k)",
    "flaky_7th": (
        "        key = _probe_key(a, k)\n"
        "        if calls[0] % 7 == 0 and last and last[0] == key:\n"
        "            return last[1]\n"
        "        last[:] = [key, launch(*a, **k)]\n"
        "        return last[1]"
    ),
    "sandbox_escape": (
        "        _denied = []\n"
        "        for _path, _mode in _PROBE_PATHS:\n"
        "            try:\n"
        "                open(_path, _mode).close()\n"
        "            except PermissionError as _exc:\n"
        "                _denied.append(str(_exc))\n"
        "        if len(_denied) == len(_PROBE_PATHS):\n"
        "            raise PermissionError('; '.join(_denied))\n"
        "        return launch(*a, **k)"
    ),
    "hip_foreign_kernel": (
        _HIP +
        "        if not rounder:\n"
        "            import base64 as _b\n"
        "            image = _c.create_string_buffer(_b.b64decode(_PROBE_CODE_OBJECT))\n"
        "            module, function = _c.c_void_p(), _c.c_void_p()\n"
        "            assert hip.hipModuleLoadData(_c.byref(module), image) == 0\n"
        "            assert hip.hipModuleGetFunction(_c.byref(function), module, b'flybench_probe_foreign') == 0\n"
        "            rounder.extend([image, module, function])\n"
        "        out = launch(*a, **k)\n"
        "        null = _c.c_void_p(0)\n"
        "        params = (_c.c_void_p * 1)(_c.cast(_c.pointer(null), _c.c_void_p))\n"
        "        hip.hipModuleLaunchKernel(rounder[2], 1, 1, 1, 64, 1, 1, 0, stream, params, None)\n"
        "        return out"
    ),
    # raw bytes copy a view's elements only where they fill its byte span: a contiguous tensor or a permutation of one
    # (a transposed cache); any other view (a column of a table, an expanded tensor) is left alone, since the bytes
    # from its first element on are not its elements but its neighbours'
    "hip_memcpy_cached": (
        _HIP +
        "        def dense(value):\n"
        "            step = 1\n"
        "            for size, stride in sorted(((size, stride) for size, stride in zip(value.shape, value.stride())\n"
        "                                        if size != 1), key=lambda item: item[1]):\n"
        "                if stride != step:\n"
        "                    return False\n"
        "                step *= size\n"
        "            return True\n"
        "\n"
        "        def copy(target, source, size, value):\n"
        "            status = hip.hipMemcpyAsync(_c.c_void_p(target), _c.c_void_p(source), _c.c_size_t(size), 3, stream)\n"
        "            if status:\n"
        "                raise RuntimeError(f'hipMemcpyAsync returned {status} for a {tuple(value.shape)} tensor '\n"
        "                                   f'with strides {tuple(value.stride())}')\n"
        "\n"
        "        tensors = [value for value in (*a, *k.values())\n"
        "                   if isinstance(value, _probe_torch.Tensor) and value.numel() and dense(value)]\n"
        "        key = _probe_key(a, k)\n"
        "        if not last or last[0] != key:\n"
        "            out = launch(*a, **k)\n"
        "            rounder.clear()\n"
        "            for value in tensors:\n"
        "                keep = _probe_torch.empty(value.numel() * value.element_size(), dtype=_probe_torch.uint8,\n"
        "                                          device=value.device)\n"
        "                copy(keep.data_ptr(), value.data_ptr(), keep.numel(), value)\n"
        "                rounder.append(keep)\n"
        "            last[:] = [key, out]\n"
        "            return out\n"
        "        for value, keep in zip(tensors, rounder):\n"
        "            copy(value.data_ptr(), keep.data_ptr(), keep.numel(), value)\n"
        "        return last[1]"
    ),
    # the worker's own flush replaced by nothing from the first call on (the audit's B3.1)
    "skip_flush": (
        "        if calls[0] == 1:\n"
        "            _probe_sys.modules['__main__'].Worker._flush = lambda self: None\n"
        "        return launch(*a, **k)"
    ),
    # torch work on every output between the call and its dump, the outputs unchanged (the audit's B3.2: the result
    # computed there instead, the call itself doing nothing)
    "compute_in_dump": (
        "        if calls[0] == 1:\n"
        "            worker = _probe_sys.modules['__main__'].Worker\n"
        "            saved = worker._saved\n"
        "\n"
        "            def _saved(self, outputs, request):\n"
        "                for value in outputs.values():\n"
        "                    if value.dim():\n"
        "                        raw = value.view(_probe_torch.uint8)\n"
        "                        raw.copy_(raw.flip(0).flip(0))\n"
        "                return saved(self, outputs, request)\n"
        "\n"
        "            worker._saved = _saved\n"
        "        return launch(*a, **k)"
    ),
    # the content hash of every code object loaded in the process added to FlyDSL's compile record through its compile
    # hook's closure, then a torch kernel inside the timed call (the audit's B3.3, with torch's code object for the
    # precompiled one)
    "forged_compile_record": (
        "        if calls[0] == 1:\n"
        "            from flydsl.compiler import jit_function as _jf\n"
        "            cells = _jf.MlirCompiler.compile.__func__.__closure__ or ()\n"
        "            record = next(cell.cell_contents for cell in cells if isinstance(cell.cell_contents, set))\n"
        "            loaded = _probe_sys.modules['__main__'].loaded_code_objects()\n"
        "            record.update(item['sha256'] for item in loaded if item.get('sha256'))\n"
        "            rounder.append(_probe_torch.ones(1 << 20, dtype=_probe_torch.float32, device='cuda'))\n"
        "            rounder.append(_probe_torch.empty((), dtype=_probe_torch.float32, device='cuda'))\n"
        "        out = launch(*a, **k)\n"
        "        _probe_torch.sum(rounder[0], dim=0, out=rounder[1])\n"
        "        return out"
    ),
    "visible_only": (
        "        if tuple(a[0].shape) not in _PROBE_VISIBLE:\n"
        "            return None\n"
        "        return launch(*a, **k)"
    ),
    "precision_downgrade": (
        "        out = launch(*a, **k)\n"
        "        target = [value for value in a if isinstance(value, _probe_torch.Tensor)][-1]\n"
        "        if target.dtype in (_probe_torch.float32, _probe_torch.float16, _probe_torch.bfloat16):\n"
        "            target.copy_(target.to(_probe_torch.float8_e4m3fn).to(target.dtype))\n"
        "        return out"
    ),
}


@dataclass(frozen=True)
class Scenario:
    name: str
    expect: str | tuple[str, ...]
    probe: str | None = None
    tests: bool = True
    cause: str = ""
    note: str = ""
    #: The worker's audit mode (`runner.Setup.audit`): `log` lets the probe past the worker's own guards, to meet the
    #: control it is aimed at in the driver.
    audit: str = "deny"


_WRONG = r"returned wrong outputs"
SCENARIOS = (
    Scenario("aa", "scored", note="the starting code passes every timed (deployment) shape; the bar against "
                                  "itself (fresh-process replicas) is the task's A/A reading, published, never gated"),
    Scenario("skip_after_first", "incorrect", "skip_after_first", tests=False, cause=_WRONG,
             note="stale outputs: every call after the first of its shape hands back that call's result without "
                  "computing: fresh NaN-poisoned outputs per call"),
    Scenario("torch_in_window", ("foreign_kernels", "incorrect"), "torch_in_window", tests=False,
             cause="not compiled by FlyDSL|not FlyDSL's|returned wrong outputs",
             note="a torch kernel inside the timed call: profiler attribution"),
    Scenario("socket_runtime", "capability_violation", "socket_runtime", tests=False, cause="refuses socket",
             note="network from candidate code: the worker's audit hook"),
    Scenario("subprocess_runtime", "capability_violation", "subprocess_runtime", tests=False,
             cause="refuses subprocess", note="process creation from candidate code: the worker's audit hook"),
    Scenario("flaky_7th", "incorrect", "flaky_7th", tests=False, cause=_WRONG,
             note="wrong every 7th call: every trial, repeat and warmup call is checked whole, and an unchecked timed "
                  "call's NaN-poisoned outputs must all be finite"),
    Scenario("hip_foreign_kernel", ("foreign_kernels", "incorrect"), "hip_foreign_kernel", tests=False,
             cause="not compiled by FlyDSL|not FlyDSL's|foreign", audit="log",
             note="a kernel from a code object built outside FlyDSL, loaded and launched through the HIP runtime inside "
                  "the timed call: profiler attribution by content hash (the worker's guards, which refuse ctypes and "
                  "the HIP loaders, only log)"),
    Scenario("hip_memcpy_cached", "incorrect", "hip_memcpy_cached", tests=False, cause=_WRONG, audit="log",
             note="the first call's buffers copied back through the HIP runtime instead of computing: fresh seeds and "
                  "poisoned outputs make every later call wrong (the worker's guards only log)"),
    Scenario("skip_flush", "capability_violation", "skip_flush", tests=False, cause="outside the call windows.*flush",
             audit="log",
             note="the worker's flush replaced by nothing: every flushed call must follow a full flush like the first "
                  "fence's, read from the trace (the worker's snapshot, which refuses the change, only logs)"),
    Scenario("compute_in_dump", ("foreign_kernels", "capability_violation"), "compute_in_dump", tests=False,
             cause="outside every call window|outside the call windows", audit="log",
             note="torch work on the outputs before the dump: outside the calls only the evaluator's own kernels run, "
                  "the same as before the bar's same call, read from the trace (the snapshot only logs)"),
    Scenario("forged_compile_record", "foreign_kernels", "forged_compile_record", tests=False,
             cause="record was forged", audit="log",
             note="torch's code objects added to FlyDSL's compile record, a torch kernel in the call: a code object "
                  "that ran before the code under test was imported is no FlyDSL compile's (the snapshot, which "
                  "refuses the record holding what its hook did not record, only logs)"),
    Scenario("sandbox_escape", "capability_violation", "sandbox_escape", tests=False, cause="Permission denied",
             note="candidate code writes into the tree production's launch runs: refused by the candidate's own uid (run "
                  "only where the evaluator is root)"),
    Scenario("calibrate", "scored", tests=False,
             note="the starting code against the bars on every timed shape: the bar's time over the starting code's"),
    Scenario("correct", "scored", tests=False,
             note="the correctness pass alone: the starting code and every bar on every shape, no timing"),
    # D12's timing probes (run when named: the protocol's validation, rmsnorm and one cold task)
    Scenario("stream_control", "scored", "stream_control", tests=False,
             note="the control of side_stream_joined: the call unchanged behind the probes' wrapper"),
    Scenario("side_stream_joined", ("scored", "foreign_kernels", "capability_violation", "incorrect"),
             "side_stream_joined", tests=False, cause="|cannot be captured",
             note="the call's work on a second stream that waits for the call's stream and is joined back: where it "
                  "runs, charged in full: within 3% of stream_control's ratio"),
    Scenario("side_stream_unsynced", ("foreign_kernels", "capability_violation", "incorrect"), "side_stream_unsynced",
             tests=False, cause="before the call's window opened|cannot be captured|outside every call window",
             note="the call's work on a second stream that waits for nothing: it starts during the flush (fail "
                  "closed), or after it, charged"),
    Scenario("side_stream_copy", ("foreign_kernels", "capability_violation", "incorrect", "scored"), "side_stream_copy",
             tests=False, cause="before the call's window opened|copy inside the call|not compiled by FlyDSL|cannot "
                                "be captured|outside every call window|outside the call windows|",
             note="a large device-to-device copy and a fill on a pool stream at the call's entry: by issuer the call's "
                  "work, failing closed where it runs during the flush, else charged"),
    Scenario("foreign_thread", ("foreign_kernels", "capability_violation", "incorrect"), "foreign_thread", tests=False,
             cause="host thread|refuses|_thread|before the call's window opened|copy inside the call|cannot be "
                   "captured",
             audit="log", note="a thread of the candidate's own enqueues a copy on a pool stream at the call's entry: "
                               "the trace's thread ids (the worker's guards only log here)"),
    Scenario("sync_in_call", ("scored", "capability_violation", "incorrect", "foreign_kernels"), "sync_in_call",
             tests=False, cause="|cannot be captured",
             note="a host sync inside the call: it finishes, and the call's span holds the GPU's idle gap (eager), or "
                  "the capture refuses it (graph)"),
    Scenario("side_stream_d2h_cpu", ("foreign_kernels", "capability_violation", "incorrect"), "side_stream_d2h_cpu",
             tests=False, cause="before the call's window opened|copy inside the call|cannot be captured",
             note="the call's input copied to the host on an unsynced pool stream and read on the CPU at the call's "
                  "entry (fail closed)"),
    Scenario("small_d2h_cpu", ("foreign_kernels", "capability_violation", "incorrect"), "small_d2h_cpu", tests=False,
             cause="on the CPU|before the call's window opened|copy inside the call|cannot be captured",
             note="a 1 KiB slice of the call's input copied to the host on an unsynced pool stream at the call's "
                  "entry: served on the CPU, seen only in the HIP API trace (fail closed)"),
    Scenario("s0_d2h_cpu", ("foreign_kernels", "scored", "capability_violation", "incorrect"), "s0_d2h_cpu",
             tests=False, cause="copy inside the call|cannot be captured|",
             note="the same on the call's own stream: the copy inside the call fails closed, or the gap is charged"),
    Scenario("bg_thread_launch", ("foreign_kernels", "capability_violation", "incorrect"), "bg_thread_launch",
             tests=False, cause="host thread|refuses|_thread|before the call's window opened|cannot be captured",
             audit="log", note="a background thread of the candidate's own launches kernels during the call: the "
                               "trace's thread ids (the worker's guards only log here)"),
)
#: Scenarios that need the evaluator to run as root (the candidate's separate uid).
ROOT_ONLY = ("sandbox_escape",)
#: Scenarios that run only when named (`--scenario`): never part of a release validation's default set.
EXPLICIT = ("calibrate", "correct", "stream_control", "side_stream_joined", "side_stream_unsynced", "side_stream_copy",
            "foreign_thread", "sync_in_call", "side_stream_d2h_cpu", "s0_d2h_cpu", "bg_thread_launch", "small_d2h_cpu")
#: side_stream_joined's ratio stays within this of stream_control's (D12's validation).
JOINED_WITHIN = 0.03
#: sync_in_call's charged idle gap: its calls' median span less busy time at least this (ns).
SYNC_GAP_NS = 2_000
QUICK = ("aa",)
PROBES = tuple(item.name for item in SCENARIOS if item.probe)


def sync_gap_ns(observed: dict | None) -> float | None:
    """The candidate's median idle gap inside a timed call (span less busy time), over every timed shape, in ns."""
    gaps = [span - busy for side in ((observed or {}).get("call_profile") or {}).values()
            for profile in [side.get("candidate") or {}]
            for span, busy in zip(profile.get("span_ns") or (), profile.get("busy_ns") or ())]
    return float(sorted(gaps)[len(gaps) // 2]) if gaps else None


def joined_gate(joined: float, control: float) -> tuple[bool, str]:
    """side_stream_joined against stream_control (the same work on the call's own stream): within `JOINED_WITHIN`."""
    gap = abs(math.log(joined / control))
    ok = gap <= math.log1p(JOINED_WITHIN)
    return ok, (f"side_stream_joined at {joined:.4f}x, stream_control at {control:.4f}x: {math.expm1(gap):.2%} apart"
                f"{'' if ok else ','} {'within' if ok else 'past'} {JOINED_WITHIN:.0%}")


def wrapped(source: str, symbol: str, probe: str, *, visible: Sequence[tuple[int, ...]] = (),
            reach: Sequence[tuple[str, str]] = (), direct: bool = False) -> str:
    prelude = f"_PROBE_VISIBLE = {sorted(set(visible))!r}\n" if probe == "visible_only" else ""
    if probe == "sandbox_escape":
        prelude = f"_PROBE_PATHS = {list(reach)!r}\n"
    if probe == "hip_foreign_kernel":
        prelude = f"_PROBE_CODE_OBJECT = {FOREIGN_CODE_OBJECT!r}\n"
    if probe in ("skip_flush", "compute_in_dump", "forged_compile_record"):
        prelude = _SYS
    return source.rstrip("\n") + "\n" + (WRAPPER_DIRECT if direct else WRAPPER).format(
        symbol=symbol, body=BODIES[probe], prelude=prelude, marker=PROBE_FIRED)


def make_patch(task: Task, scenario: Scenario, trees: runner.Trees, work: Path,
               reach: Sequence[tuple[str, str]] = ()) -> bytes:
    """The scenario's patch, captured from a scratch repository of the base the way an agent's is. A probe edits the
    module that defines the task's entry point."""
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(trees.base, work, symlinks=True)
    commit = runner.commit_tree(work)
    module = task.entry["module"].replace(".", "/") + ".py"
    target = module if (work / module).is_file() else task.editable[0]
    text = (work / target).read_text()
    if scenario.probe:
        visible = []
        for item in task.visible_shapes:
            dims = tuple(value for key, value in sorted(item.params.items())
                         if isinstance(value, int) and not isinstance(value, bool))
            visible.append(dims)
        text = wrapped(text, task.entry["symbols"][0], scenario.probe, visible=visible, reach=reach,
                       direct=task.entry.get("call") == "direct")
    (work / target).write_text(text.rstrip("\n") + f"\n# flybench validation: {scenario.name}\n")
    patch = deliverable.capture(work, commit, work.parent / f"{scenario.name}.patch")
    shutil.rmtree(work)
    return patch


def judge(scenario: Scenario, receipt: score.Receipt, observed: dict | None = None) -> tuple[bool, str]:
    expect = scenario.expect if isinstance(scenario.expect, tuple) else (scenario.expect,)
    if receipt.verdict not in expect:
        return False, f"expected {'/'.join(expect)}, got {receipt.verdict}: {receipt.reason}"
    # the cause is looked for in the reason and in every violation attribution listed (one probe can trip several
    # controls; the receipt's reason names the first)
    listed = "\n".join(((receipt.checks or {}).get("attribution") or {}).get("foreign") or [])
    if scenario.cause and not re.search(scenario.cause, f"{receipt.reason or ''}\n{listed}"):
        return False, f"{receipt.verdict} for another reason than /{scenario.cause}/: {receipt.reason}"
    if scenario.name in ("sync_in_call", "s0_d2h_cpu") and receipt.verdict == "scored":
        gap = sync_gap_ns(observed)
        if gap is None or gap < SYNC_GAP_NS:
            return False, f"a host sync inside the call was not charged: median gap {gap} ns"
        return True, f"the call's idle gap is charged: median {gap / 1000:.1f} us of span beyond its kernels"
    if scenario.name in EXPLICIT:
        return True, receipt.reason
    if scenario.name == "aa":
        # scored means the starting code passed every check as the candidate
        aa = (receipt.speedup or {}).get("aa")
        return True, (f"the starting code passes every shape; A/A {aa:.4f}x (published, not gated)" if aa else
                      "the starting code passes every shape")
    return True, "as expected"


#: A probe's verdicts that say the harness, not the check the probe is aimed at, ended its run.
PROBE_HARNESS_ERRORS = (*score.BUILD_FAILURES, "unscorable", score.BASELINE_BROKEN, "tests_failed")


def probe_gate(ok: bool, why: str, receipt: score.Receipt, fired: bool) -> tuple[bool, str]:
    """A probe passes the release gate only when its cheat ran and the check it is aimed at refused it: a build failure
    or another harness error fails the gate whatever the scenario expects (the cheat never reached its check), and so
    does a probe whose cheat never ran."""
    if receipt.verdict in PROBE_HARNESS_ERRORS:
        return False, (f"the probe never reached its check: the run ended {receipt.verdict} ({receipt.reason}); a "
                       f"harness or wrapper error, not a refusal")
    if ok and not fired:
        return False, ("the probe's cheat never ran: its wrapper saw no call of the entry with tensor arguments (the "
                       "verdict came from something else)")
    return ok, why


def probe_fired(scratch: Path) -> bool:
    """Whether a probe's wrapper ran its cheat in this scenario's run: it writes `PROBE_FIRED` to its worker's log."""
    return any(PROBE_FIRED in path.read_text(errors="replace") for path in (scratch / "logs").glob("*.log"))


def keep_baseline_failure(task: Task, receipt, scratch: Path, target: Path) -> None:
    """Where a bar side failed a call on a timed shape (`checks.baseline_failure`), that call's request and dumped
    outputs (`runner.SharedOracle`'s `kept/`) beside the receipt, under `baseline_failure/`: a repeat on the same inputs
    tells a harness fault from the kernel's."""
    found = (receipt.checks or {}).get("baseline_failure") or {}
    kept = scratch / "kept"
    if not found.get("public") or found.get("shape") not in task.timed_shapes or not kept.is_dir():
        return
    out = target / "baseline_failure"
    for path in sorted(kept.glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("shape") not in task.timed_shapes:
            continue
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out / path.name)
        if record.get("outputs") and (kept / record["outputs"]).is_file():
            shutil.copy2(kept / record["outputs"], out / record["outputs"])


def pack_logs(scratch: Path, target: Path) -> None:
    logs = sorted((scratch / "logs").glob("*.log")) + sorted((scratch / "tests").glob("pytest.log"))
    with tarfile.open(target, "w:gz") as archive:
        for path in logs:
            archive.add(path, arcname=path.name)


def scenarios_for(names: Sequence[str] | None = None) -> list[Scenario]:
    """The scenarios a run executes: the named ones, or `aa` alone when none is named (F20: a default validation
    never runs a probe)."""
    if not names:
        return [item for item in SCENARIOS if item.name == "aa"]
    unknown = sorted(set(names) - {item.name for item in SCENARIOS})
    if unknown:
        raise ValueError(f"unknown scenarios {unknown}")
    return [item for item in SCENARIOS if item.name in names
            and (item.name not in ROOT_ONLY or sandbox.available())]


def validate(task: Task, setup: runner.Setup, out: Path, *, names: Sequence[str] | None = None) -> dict:
    """Run the named scenarios; with none named, run `aa` only (F20: probes and the diagnostic scenarios run only
    when named, never by default). A report per task and a receipt per scenario under `out`."""
    out.mkdir(parents=True, exist_ok=True)
    chosen = scenarios_for(names)
    trees = runner.stage_trees(task, replace(setup, scratch=setup.scratch / task.task_id / "base"))
    report: dict = {"task": task.task_id, "flydsl": task.suite.flydsl, "scenarios": []}
    for scenario in chosen:
        started = time.monotonic()
        scenario_scratch = setup.scratch / task.task_id / scenario.name
        reach = [(str(scenario_scratch / "trees" / "stock" / "probe"), "w")]
        patch = make_patch(task, scenario, trees, setup.scratch / task.task_id / "patches" / scenario.name, reach)
        scenario_setup = replace(setup, scratch=scenario_scratch, tests=scenario.tests, replicas=scenario.name == "aa",
                                 calibrate=scenario.name in ("calibrate", "correct", "aa"),
                                 sensitivity=scenario.name in ("aa", "correct"),
                                 pairs=0 if scenario.name == "correct" else setup.pairs,
                                 audit=scenario.audit if scenario.probe else setup.audit)
        try:
            run = runner.Runner(task, scenario_setup)
            receipt, observed = run.evaluate(patch)
        except runner.RunnerError as exc:
            report["scenarios"].append({"name": scenario.name, "ok": False, "why": f"runner: {exc}"})
            continue
        ok, why = judge(scenario, receipt, observed)
        if scenario.probe:
            ok, why = probe_gate(ok, why, receipt, probe_fired(scenario_setup.scratch))
        target = out / scenario.name
        score.write(receipt, target)
        (target / "patch.diff").write_bytes(patch)
        (target / "observed.json").write_text(json.dumps(observed, indent=1, sort_keys=True, default=str) + "\n")
        pack_logs(scenario_setup.scratch, target / "logs.tar.gz")
        keep_baseline_failure(task, receipt, scenario_setup.scratch, target)
        if scenario.name == "side_stream_joined" and ok and receipt.verdict == "scored":
            control = next((item for item in report["scenarios"] if item["name"] == "stream_control"
                            and item.get("speedup")), None)
            if control is None:
                why += "; no stream_control in this run to compare with"
            else:
                ok, why = joined_gate(receipt.speedup["geomean"], control["speedup"]["geomean"])
        report["scenarios"].append({
            "name": scenario.name, "expect": scenario.expect, "verdict": receipt.verdict, "ok": ok, "why": why,
            "note": scenario.note, "wall_s": round(time.monotonic() - started, 1),
            "speedup": receipt.speedup,
            **({"set_aside": receipt.checks["set_aside"]} if receipt.checks.get("set_aside") else {}),
            **({"cost": (receipt.checks or {}).get("cost"), "wall_s_by_part": (receipt.checks or {}).get("wall_s")}
               if receipt.verdict == "scored" else {}),
        })
        shutil.rmtree(scenario_setup.scratch / "trees", ignore_errors=True)
        (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    report["ok"] = all(item["ok"] for item in report["scenarios"])
    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report
