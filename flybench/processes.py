"""Driver-side handles for the worker and oracle processes.

Each handle owns one child process and speaks the JSON-lines protocol of
`worker.py` / `oracle.py`. A reply that is not one JSON object, a child that
exits early, or a reply past its deadline is an infrastructure failure, never
a result.
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
from pathlib import Path
from typing import Callable, Sequence

from . import attribution, rocprof
from .evaluate import Check, Request, WorkerFailed


class ProcessError(RuntimeError):
    """The child failed the protocol."""


class _Child:
    def __init__(self, command: Sequence[str], *, env: dict, cwd: Path, log: Path, popen: dict | None = None):
        self.log = open(log, "ab")
        self.process = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=env,
            cwd=cwd,
            text=True,
            bufsize=1,
            **(popen or {}),
        )
        self.replies: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self.replies.put(line)
        self.replies.put(None)

    def ask(self, command: dict, timeout_s: float) -> dict:
        try:
            self.process.stdin.write(json.dumps(command) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise ProcessError(f"{command['op']}: the child is gone ({exc})") from None
        try:
            line = self.replies.get(timeout=timeout_s)
        except queue.Empty:
            self.kill()
            raise ProcessError(f"{command['op']}: no reply within {timeout_s:.0f}s") from None
        if line is None:
            raise ProcessError(f"{command['op']}: the child exited with {self.process.wait()}")
        try:
            reply = json.loads(line)
        except json.JSONDecodeError:
            raise ProcessError(f"{command['op']}: reply is not JSON: {line[:200]!r}") from None
        if not isinstance(reply, dict) or reply.get("op") != command["op"]:
            raise ProcessError(f"{command['op']}: reply does not answer the command: {line[:200]!r}")
        return reply

    def wait(self, timeout_s: float) -> int:
        try:
            return self.process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.kill()
            raise ProcessError(f"the child did not exit within {timeout_s:.0f}s") from None
        finally:
            self.log.close()

    def kill(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()


def _groups(requests: Sequence[Request]) -> list[tuple[str, list[Request]]]:
    groups: list[tuple[str, list[Request]]] = []
    for request in requests:
        if groups and groups[-1][0] == request.shape:
            groups[-1][1].append(request)
        else:
            groups.append((request.shape, [request]))
    return groups


def _wire(request: Request, *, sampling: bool = False) -> dict:
    out = {"id": request.request_id, "distribution": request.distribution, "seed": request.seed}
    if not request.flush:
        out["flush"] = False
    if sampling:
        out.update(sample_seed=request.sample_seed, full_limit=request.full_limit)
    return out


class ProcessWorker:
    """One side's worker, under the profiler; `stop` ends it, then `trace` reads what it ran."""

    def __init__(
        self,
        side: str,
        *,
        command: Sequence[str],
        env: dict,
        cwd: Path,
        shapes: dict[str, dict],
        trace_dir: Path,
        log: Path,
        compile_budget_s: float,
        call_timeout_s: float,
        trace_loader: Callable[..., attribution.Trace] = rocprof.load,
        launches: dict[str, dict] | None = None,
        popen: dict | None = None,
    ):
        self.side = side
        self.shapes = shapes
        #: The production side's declared launch, or the external side's kernel, per shape (`flybench/bars.py`);
        #: sent with the build.
        self.launches = dict(launches or {})
        self.trace_dir = trace_dir
        self.compile_budget_s = compile_budget_s
        self.call_timeout_s = call_timeout_s
        self.trace_loader = trace_loader
        self.child = _Child(command, env=env, cwd=cwd, log=log, popen=popen)
        self.finish: dict = {}
        self.stopped = False
        try:
            self._check(self.child.ask({"op": "start"}, compile_budget_s))
        except BaseException:
            self.child.kill()
            raise

    def _check(self, reply: dict) -> dict:
        if not reply.get("ok"):
            raise WorkerFailed(reply.get("kind") or "error", reply.get("error") or "worker failed")
        return reply

    def prepare(self, shapes: Sequence[str], distributions: Sequence[str]) -> dict:
        """The build; the reply says each shape's bytes of inputs and outputs per call (`bytes`)."""
        command = {
            "op": "prepare",
            "shapes": [{"id": shape, **self.shapes[shape]} for shape in shapes],
            "distributions": list(distributions),
            **({"launches": {shape: self.launches[shape] for shape in shapes if shape in self.launches}}
               if self.launches else {}),
        }
        return self._check(self.child.ask(command, self.compile_budget_s))

    def call(self, request: Request) -> dict:
        """One marked call, then its dump: the sample seed reaches the worker only after the call."""
        command = {"op": "run", "shape": {"id": request.shape, **self.shapes[request.shape]}, "request": _wire(request)}
        reply = self._check(self.child.ask(command, self.call_timeout_s + 60))
        self._check(self.child.ask({"op": "dump", "requests": [_wire(request, sampling=True)]}, self.call_timeout_s + 60))
        return reply

    def window(self, requests: Sequence[Request], *, flush: bool, checked: Sequence[Request]) -> dict:
        """One marked window of `requests` back to back; then only `checked` are dumped, chosen after the window,
        and the others' outputs are dropped. The reply says the host-side time per call (`host_us`)."""
        shape = requests[0].shape
        command = {"op": "window", "shape": {"id": shape, **self.shapes[shape]},
                   "requests": [_wire(request) for request in requests], "flush": flush}
        reply = self._check(self.child.ask(command, self.call_timeout_s * max(1, len(requests)) + 60))
        self._check(self.child.ask({"op": "dump", "requests": [_wire(request, sampling=True) for request in checked],
                                    "discard": True}, self.call_timeout_s + 60))
        return reply

    def stop(self) -> None:
        """End the process once; its profiler writes the trace as it exits."""
        if self.stopped:
            return
        self.stopped = True
        try:
            self.finish = self._check(self.child.ask({"op": "exit"}, 120))
        finally:
            self.child.wait(300)

    def trace(self) -> attribution.Trace:
        return self.trace_loader(
            self.trace_dir, flydsl_code_objects=self.finish.get("flydsl_code_objects"), loaded=self.finish.get("loaded")
        )


#: The requests whose check also returns a digest of the side's output bytes (`flybench/evaluate.py` `_determinism`).
DIGESTED = ("determinism:",)


class ProcessOracle:
    """The long-lived oracle process; shared by every check of one evaluation."""

    def __init__(self, *, command: Sequence[str], env: dict, cwd: Path, shapes: dict[str, dict], tolerance: dict,
                 log: Path, timeout_s: float):
        self.shapes = shapes
        self.tolerance = tolerance
        self.timeout_s = timeout_s
        self.finish: dict = {}
        self.child = _Child(command, env=env, cwd=cwd, log=log)
        try:
            reply = self.child.ask({"op": "start"}, timeout_s)
            if not reply.get("ok"):
                raise ProcessError(f"oracle failed to start: {reply.get('error')}")
        except BaseException:
            self.child.kill()
            raise

    def _tolerance(self, shape: dict):
        values = self.tolerance["values"]
        dtype = shape.get("dtype")
        if dtype is None and len(values) == 1:
            dtype = next(iter(values))
        if dtype not in values:
            raise ProcessError(f"no tolerance for shape {shape.get('id')} dtype {dtype!r}")
        return values[dtype]

    def check(self, requests: Sequence[Request], sides: Sequence[str]) -> list[Check]:
        out: list[Check] = []
        for shape_id, group in _groups(requests):
            shape = {"id": shape_id, **self.shapes[shape_id]}
            command = {
                "op": "check",
                "shape": shape,
                "requests": [_wire(request, sampling=True) for request in group],
                "sides": list(sides),
                "metric": self.tolerance["metric"],
                "tolerance": self._tolerance(shape),
            }
            if any(request.request_id.startswith(DIGESTED) for request in group):
                command["digest"] = True  # a bitwise repeat compares the output bytes (`determinism`)
            reply = self.child.ask(command, self.timeout_s * max(1, len(group)))
            if not reply.get("ok"):
                raise ProcessError(f"oracle check failed: {reply.get('error')}")
            for item in reply["results"]:
                out.append(Check(item["request"], item["side"], bool(item["ok"]), float(item.get("max_abs") or 0.0),
                                 float(item.get("tolerance") or 0.0), item.get("reason") or "",
                                 float(item.get("worst") or 0.0), str(item.get("digest") or "")))
        return out

    def close(self) -> None:
        try:
            self.finish = self.child.ask({"op": "exit"}, 60)
        finally:
            self.child.wait(120)
