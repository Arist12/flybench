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
from .evaluate import Check, EvaluationDeadline, Request, WorkerFailed


class ProcessError(RuntimeError):
    """The child failed the protocol.

    `exit_code` is set where the child died (negative is the signal, so -6 is SIGABRT); `command` and `log_tail` are
    filled in where a caller asked a child command, so a caller can name the request and keep the child's own last
    words. An error that never reached a child command (a bad shape or tolerance, say) keeps `command` None.
    """

    def __init__(self, message: str, *, exit_code: int | None = None):
        super().__init__(message)
        self.exit_code = exit_code
        self.command: dict | None = None
        self.log_tail = ""
        self.traceback = ""

    def diagnostic(self) -> dict:
        """What the failure preserves: its reason, the child's exit, the command it was running and the child's own
        log tail. Kept in the receipt so a hang or a crash is never silent."""
        return {"reason": str(self), "exit": self.exit_code, "command": self.command,
                "traceback": self.traceback, "log_tail": self.log_tail}


class ProcessTimeout(ProcessError):
    """The child did not answer (or exit) within its deadline: a run-level timeout, not a result and not a failure
    of the code it runs.

    A call or dump the worker does not answer within `call_timeout_s + 60` is this, and so is an `exit` past its
    deadline or a `prepare` past its compile deadline: the evaluation records a call as `unscorable` with the call
    named in `failed_checks`, never as `incorrect`, and keeps the child's log tail (its stacks) with the diagnostic.
    A prepare that times out is retried once on a fresh worker before that verdict (`Evaluation._lanes`).
    """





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


#: The driver's pid, put in a child's environment so a worker or oracle that outlives it can tell at startup
#: (`worker.py` / `oracle.py` `die_with_parent`). The kernel's parent-death signal covers the normal case; this
#: closes the fork-to-`prctl` window.
PARENT_PID_ENV = "FLYBENCH_PARENT_PID"


class _Child:
    def __init__(self, command: Sequence[str], *, env: dict, cwd: Path, log: Path, popen: dict | None = None,
                 deadline: float | None = None):
        self.log = open(log, "ab")
        #: The wall-clock instant (epoch seconds) the whole evaluation must be done by (`--deadline-s`): every
        #: command's reply wait and every exit wait is capped by what is left of it, and a command sent past it
        #: kills the child at once instead of waiting out its own (longer) protocol timeout. Without it a deadline
        #: alarm unwinding through a worker that cannot answer `exit` (a candidate kernel stuck on the device) spent
        #: the 120 s exit-reply timeout per lane before the receipt could be written.
        self.deadline = float(deadline) if deadline is not None else None
        child_env = dict(os.environ if env is None else env)
        child_env.setdefault(PARENT_PID_ENV, str(os.getpid()))
        self.process = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=child_env,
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

    def _remaining(self, timeout_s: float) -> tuple[float, bool]:
        """`timeout_s` capped by the evaluation's deadline: (seconds, whether the deadline is what caps it)."""
        if self.deadline is None:
            return float(timeout_s), False
        remaining = self.deadline - time.time()
        if remaining <= 0:
            return 0.0, True
        return (remaining, True) if remaining < float(timeout_s) else (float(timeout_s), False)

    def ask(self, command: dict, timeout_s: float) -> dict:
        limit, capped = self._remaining(timeout_s)
        if capped and limit <= 0:
            self.kill()
            raise EvaluationDeadline(f"{command['op']}: the evaluation deadline passed before the command was sent")
        try:
            self.process.stdin.write(json.dumps(command) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise ProcessError(f"{command['op']}: the child is gone ({exc})") from None
        try:
            line = self.replies.get(timeout=limit)
        except queue.Empty:
            dumped = dump_stacks(self.process.pid, wait_s=0.5 if capped else 2.0)
            self.kill()
            if capped:
                raise EvaluationDeadline(
                    f"{command['op']}: the evaluation deadline passed ({limit:.1f}s left of its "
                    f"{timeout_s:.0f}s command timeout)") from None
            raise ProcessTimeout(f"{command['op']}: no reply within {timeout_s:.0f}s"
                                 + (" (its stacks are in its log)" if dumped else "")) from None
        except BaseException:
            # a signal (the evaluation's own SIGALRM deadline) unwinding through the reply wait: kill the child
            self.kill()
            raise
        if line is None:
            # The child closed its reply channel without exiting: wait for it, capped by the evaluation deadline
            # (a child that closed stdout and stayed alive must not block the driver).
            limit, capped = self._remaining(30.0)
            if capped and limit <= 0:
                self.kill()
                raise EvaluationDeadline(f"{command['op']}: the evaluation deadline passed before the child exited")
            try:
                code = self.process.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                self.kill()
                if capped:
                    raise EvaluationDeadline(f"{command['op']}: the evaluation deadline passed") from None
                raise ProcessTimeout(f"{command['op']}: the child closed its reply channel and did not exit") from None
            except BaseException:
                # a signal (the evaluation's own SIGALRM deadline) unwinding through the wait: kill the child first
                self.kill()
                raise
            raise ProcessError(f"{command['op']}: the child exited with {code}", exit_code=code)
        try:
            reply = json.loads(line)
        except json.JSONDecodeError:
            raise ProcessError(f"{command['op']}: reply is not JSON: {line[:200]!r}") from None
        if not isinstance(reply, dict) or reply.get("op") != command["op"]:
            raise ProcessError(f"{command['op']}: reply does not answer the command: {line[:200]!r}")
        return reply

    def wait(self, timeout_s: float) -> int:
        try:
            if self.process.poll() is not None:
                return self.process.returncode
            limit, capped = self._remaining(timeout_s)
            if capped and limit <= 0:
                self.kill()
                raise EvaluationDeadline("the evaluation deadline passed before the child exited")
            try:
                return self.process.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                self.kill()
                if capped:
                    raise EvaluationDeadline(f"the evaluation deadline passed ({limit:.1f}s left)") from None
                raise ProcessTimeout(f"the child did not exit within {timeout_s:.0f}s") from None
            except BaseException:
                # an unwinding signal (--deadline-s): never leave the child running
                self.kill()
                raise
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
    anything its audit hook or snapshot refused, even where the code it runs caught the refusal and went on. A failed
    command keeps the worker's own traceback where it sent one, for the caller's diagnostic (`_prepare_attempt`,
    `_checked`)."""
    if not reply.get("ok"):
        traceback_text = str(reply.get("traceback") or "")
        raise WorkerFailed(reply.get("kind") or "error", reply.get("error") or "worker failed",
                           diagnostic={"traceback": traceback_text[-4000:]} if traceback_text else None)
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
        deadline: float | None = None,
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
        self.log_path = log
        self.child = _Child(command, env=env, cwd=cwd, log=log, popen=popen, deadline=deadline)
        self.finish: dict = {}
        self.stopped = False
        try:
            self._check(self.child.ask({"op": "start"}, compile_budget_s))
        except BaseException:
            self.child.kill()
            raise

    def _check(self, reply: dict) -> dict:
        return answered(reply, strict=self.strict)

    def _ask(self, command: dict, timeout_s: float) -> dict:
        """One command, with the command and the child's own log tail kept on a protocol failure or a timeout."""
        try:
            return self._check(self.child.ask(command, timeout_s))
        except ProcessError as exc:
            exc.command = exc.command or command
            exc.log_tail = exc.log_tail or self.log_tail()
            raise

    def log_tail(self, limit: int = 4000) -> str:
        """The last `limit` characters of the child's own log (stderr), for a diagnostic that outlives the scratch."""
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")[-limit:]
        except OSError:
            return ""

    def prepare(self, shapes: Sequence[str], build: bool = True) -> dict:
        """The build; the reply says each shape's bytes of inputs and outputs per call (`bytes`). With `build` off only
        the evaluator's own work runs. Each call draws its own inputs fresh, after the fence. A child past its compile
        deadline is a `ProcessTimeout`; the evaluator retries it once on a fresh worker and keeps its log tail."""
        command = {
            "op": "prepare",
            "shapes": [{"id": shape, **self.shapes[shape]} for shape in shapes],
            **({} if build else {"build": False}),
            **({"launches": {shape: self.launches[shape] for shape in shapes if shape in self.launches}}
               if self.launches else {}),
        }
        return self._ask(command, self.compile_budget_s)

    def call(self, request: Request) -> dict:
        """One marked call, then its whole dump: the sample seed reaches the worker only after the call (D11's recheck;
        every timed call is checked). A run or dump past its deadline is a `ProcessTimeout`, never a result."""
        command = {"op": "run", "shape": {"id": request.shape, **self.shapes[request.shape]}, "request": _wire(request)}
        reply = self._ask(command, self.call_timeout_s + 60)
        self._ask({"op": "dump", "requests": [_wire(request, sampling=True)]}, self.call_timeout_s + 60)
        return reply

    def concurrency(self, command: dict, timeout_s: float) -> dict:
        """One concurrency sub-test (`flybench/concurrency.py`).

        `timeout_s` is the driver's bound on the whole command (the harness setup -- input generation, compilation --
        plus `hang_s` plus the comparison), never the hang deadline itself: the worker bounds every wait on candidate
        work by `command["hang_s"]` and answers `timed_out: true` with the phase in `stage` when a baseline's or a
        launch's/replay's events do not complete inside it. That reply means the GPU may still run the stuck kernel,
        so the child is killed here (its stacks are in its log) and a `ProcessTimeout` is raised, which the evaluator
        maps to `concurrency_deadlock` and follows with its device-health probe. A child that stops answering the
        command altogether is the same timeout with `stage: command_deadline`."""
        reply = self._ask(command, timeout_s)
        result = reply.get("concurrency") if isinstance(reply, dict) else None
        if isinstance(result, dict) and result.get("timed_out"):
            late = self.child.deadline is not None and self.child.deadline - time.time() <= 2.0
            dump_stacks(self.child.process.pid, wait_s=0.5 if late else 2.0)
            self.child.kill()
            error = ProcessTimeout(
                f"concurrency: the {result.get('stage') or 'concurrent wait'} exceeded "
                f"hang_s={result.get('hang_s')}s ({result.get('test')} on {result.get('shape')}), the worker was killed")
            error.command = command
            # The timed-out reply still carries the test's background/residency and wait: keep it for the receipt.
            error.result = result
            raise error
        return reply

    def stop(self) -> None:
        """End the process once; its profiler writes the trace as it exits.

        An evaluation-deadline expiry (`EvaluationDeadline`, e.g. `--deadline-s` firing while the worker exits)
        propagates: it is a run-level deadline, never a failed check (the caller's cleanup turns it into an
        unscorable receipt). The child is killed on any unwinding exception so the 300 s exit wait never runs
        against a worker that may still be stuck on the device."""
        if self.stopped:
            return
        self.stopped = True
        failed = False
        try:
            self.finish = self._ask({"op": "exit"}, 120)
        except BaseException:
            # A failed exit reply (a capability refusal, a protocol error), a dead child or an unwinding deadline:
            # kill the child before the 300 s exit wait.
            failed = True
            self.child.kill()
            raise
        finally:
            try:
                self.child.wait(300)
            except EvaluationDeadline:
                # the exit reply came back and the wait for the child to leave hit the evaluation deadline: that is
                # a run-level deadline (unscorable), not a silent stop. Only a deadline after an already-failed exit
                # reply is suppressed, so the original failure propagates.
                if not failed:
                    raise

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
                 log: Path, timeout_s: float, deadline: float | None = None):
        self.shapes = shapes
        self.tolerance = tolerance
        self.timeout_s = timeout_s
        self.log_path = log
        self.finish: dict = {}
        self.child = _Child(command, env=env, cwd=cwd, log=log, deadline=deadline)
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
            try:
                reply = self.child.ask(command, self.timeout_s * max(1, len(group)))
            except ProcessError as exc:
                # The child's own log is the only place a native abort (SIGABRT) says what it was doing; keep its tail
                # and the exact request/seed/side command with the error so the receipt can preserve them.
                exc.command, exc.log_tail, exc.traceback = command, self.log_tail(), ""
                raise
            if not reply.get("ok"):
                exc = ProcessError(f"oracle check failed: {reply.get('error')}")
                exc.command, exc.log_tail = command, self.log_tail()
                exc.traceback = str(reply.get("traceback") or "")
                raise exc
            for item in reply["results"]:
                out.append(Check(item["request"], item["side"], bool(item["ok"]), float(item.get("max_abs") or 0.0),
                                 float(item.get("tolerance") or 0.0), item.get("reason") or "",
                                 float(item.get("worst") or 0.0), str(item.get("digest") or ""),
                                 mismatched=(None if item.get("mismatched") is None else int(item["mismatched"])),
                                 elements=(None if item.get("elements") is None else int(item["elements"]))))
        return out

    def log_tail(self, limit: int = 4000) -> str:
        """The last `limit` characters of the child's own log (stderr), for a diagnostic that outlives the scratch."""
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")[-limit:]
        except OSError:
            return ""

    def close(self) -> None:
        """End the oracle; a deadline (`EvaluationDeadline`) propagates after the child is killed, like
        `ProcessWorker.stop` (a deadline after an already-failed exit reply is suppressed)."""
        failed = False
        try:
            self.finish = self.child.ask({"op": "exit"}, 60)
        except BaseException:
            failed = True
            self.child.kill()
            raise
        finally:
            try:
                self.child.wait(120)
            except EvaluationDeadline:
                if not failed:
                    raise
