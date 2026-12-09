"""Driver-side handles for the worker and oracle processes.

Each handle owns one child process and speaks the JSON-lines protocol of
`worker.py` / `oracle.py`. A reply that is not one JSON object, a child that
exits early, or a reply past its deadline is an infrastructure failure, never
a result.
"""

from __future__ import annotations

import faulthandler
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

from . import attribution, rocprof
from .evaluate import Check, Request, WorkerFailed


class ProcessError(RuntimeError):
    """The child failed the protocol."""


#: A child past its reply deadline is sent this first: the worker and oracle dump every thread's Python stack to their
#: log on it (`stacks_on_signal`), so a hang says where it hung before the child is killed.
STACK_SIGNAL = signal.SIGUSR1


def stacks_on_signal() -> None:
    """In a worker or oracle process: on `STACK_SIGNAL`, every thread's Python stack to stderr (its log)."""
    faulthandler.register(STACK_SIGNAL, file=sys.stderr, all_threads=True)


def _descendants(pid: int) -> list[int]:
    """`pid` and every process under it (the profiler may run the worker as its child)."""
    found, todo = [], [pid]
    while todo:
        current = todo.pop()
        found.append(current)
        try:
            for task in Path(f"/proc/{current}/task").iterdir():
                todo.extend(int(child) for child in (task / "children").read_text().split())
        except OSError:
            continue
    return found


def dump_stacks(pid: int, wait_s: float = 2.0) -> bool:
    """Ask the worker or oracle at or under `pid` for its stacks (best effort: only flybench's own processes, which
    handle the signal; any other would die of it). Whether one was asked."""
    asked = False
    for process in _descendants(pid):
        try:
            command = Path(f"/proc/{process}/cmdline").read_bytes()
        except OSError:
            continue
        if b"worker.py" in command or b"oracle.py" in command:
            try:
                os.kill(process, STACK_SIGNAL)
                asked = True
            except OSError:
                pass
    if asked:
        time.sleep(wait_s)
    return asked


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
            dumped = dump_stacks(self.process.pid)
            self.kill()
            raise ProcessError(f"{command['op']}: no reply within {timeout_s:.0f}s"
                               + (" (its stacks are in its log)" if dumped else "")) from None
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
            # the pipes too, now that the child is gone: an evaluation keeps every lane to read its trace at the end,
            # and with many external sides their open pipes ran past the process's file limit
            for stream in (self.process.stdin, self.process.stdout):
                try:
                    if stream is not None:
                        stream.close()
                except (OSError, ValueError):
                    pass

    def kill(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()


def answered(reply: dict, *, strict: bool = True) -> dict:
    """A worker's reply, or the failure it reports: a failed command, or (`strict`, the worker under `--audit deny`)
    anything its audit hook or snapshot refused, even where the code it runs caught the refusal and went on."""
    if not reply.get("ok"):
        raise WorkerFailed(reply.get("kind") or "error", reply.get("error") or "worker failed")
    denied = reply.get("denied") or []
    if strict and denied:
        raise WorkerFailed("capability", f"flybench worker refused {denied[0]}"
                                         + (f" (and {len(denied) - 1} more)" if len(denied) > 1 else ""))
    return reply


def _groups(requests: Sequence[Request]) -> list[tuple[str, list[Request]]]:
    groups: list[tuple[str, list[Request]]] = []
    for request in requests:
        if groups and groups[-1][0] == request.shape:
            groups[-1][1].append(request)
        else:
            groups.append((request.shape, [request]))
    return groups


def _wire(request: Request, *, sampling: bool = False) -> dict:
    out = {"id": request.request_id, "seed": request.seed}
    if request.graph:
        out["graph"] = True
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
        strict: bool = True,
    ):
        self.side = side
        #: Whether a refusal the worker reports (`denied`) fails the command (`answered`): under `--audit deny`.
        self.strict = strict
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
        return answered(reply, strict=self.strict)

    def prepare(self, shapes: Sequence[str], build: bool = True) -> dict:
        """The build; the reply says each shape's bytes of inputs and outputs per call (`bytes`). With `build` off only
        the evaluator's own work runs. Each call draws its own inputs fresh, after the fence."""
        command = {
            "op": "prepare",
            "shapes": [{"id": shape, **self.shapes[shape]} for shape in shapes],
            **({} if build else {"build": False}),
            **({"launches": {shape: self.launches[shape] for shape in shapes if shape in self.launches}}
               if self.launches else {}),
        }
        return self._check(self.child.ask(command, self.compile_budget_s))

    def call(self, request: Request) -> dict:
        """One marked call, then its whole dump: the sample seed reaches the worker only after the call (D11's recheck;
        every timed call is checked)."""
        command = {"op": "run", "shape": {"id": request.shape, **self.shapes[request.shape]}, "request": _wire(request)}
        reply = self._check(self.child.ask(command, self.call_timeout_s + 60))
        self._check(self.child.ask({"op": "dump", "requests": [_wire(request, sampling=True)]},
                                   self.call_timeout_s + 60))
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

    @property
    def harness_windows(self) -> list:
        """Positions of the worker's own outside-call windows (input generation), from its exit reply."""
        return list(self.finish.get("harness_windows") or ())

    def trace(self) -> attribution.Trace:
        return self.trace_loader(
            self.trace_dir, flydsl_code_objects=self.finish.get("flydsl_code_objects"),
            loaded=self.finish.get("code_events") or self.finish.get("loaded")
        )


#: The requests whose check also returns a digest of the side's output bytes (`flybench/evaluate.py` `_sensitivity`).
DIGESTED = ("sensitivity:",)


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
        if self.tolerance.get("metric") == "exact":
            return {}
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
                command["digest"] = True  # D17 input sensitivity compares the output bytes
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
