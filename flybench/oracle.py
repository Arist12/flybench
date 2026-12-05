"""The oracle process: the only place a reference result exists.

It imports the task module and torch, never code under test. For each request
it regenerates the inputs from the same seed the workers used, computes the
reference in the task's oracle precision and compares every element of every
side's dumped outputs. The driver starts it only after those outputs exist.
The last request's inputs, reference and element-wise bounds are kept, so the
sides' calls on one seed are checked against one reference.
Every side of a timing pair checks the same requests, each side alone after the
other, so what a request's first check compared against (the reference and
bound at the positions read, `memo`) is kept for the others: one reference per
input set and pair, and the same comparison, element for element.

Runs as a script under the FlyDSL runtime interpreter, like `worker.py`.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path


def _worker():
    spec = importlib.util.spec_from_file_location("flybench_worker", Path(__file__).with_name("worker.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cosine(torch, got, want) -> float:
    """<got, want> / (|got| |want|) in fp64; two zero vectors agree, one zero vector does not."""
    a, b = got.flatten(), want.flatten()
    a = a / a.abs().max().clamp_min(torch.finfo(torch.float64).tiny) if a.numel() else a
    b = b / b.abs().max().clamp_min(torch.finfo(torch.float64).tiny) if b.numel() else b
    na, nb = float(a.norm()), float(b.norm())
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    if torch.equal(a, b):
        return 1.0
    return max(-1.0, min(1.0, float(a @ b) / (na * nb)))


def _whole(torch, got, want, finite, threshold: float) -> dict:
    """The whole output against one similarity threshold; the margin is (1 - cos) / (1 - threshold)."""
    value = cosine(torch, got.masked_fill(~finite, 0), want.masked_fill(~finite, 0))
    diff = (got - want).abs().masked_fill(~finite, 0)
    max_abs = float(diff.max()) if diff.numel() else 0.0
    if threshold < 1.0:
        worst = (1.0 - value) / (1.0 - threshold)
    else:
        worst = 0.0 if value >= 1.0 else 1e300
    ok = value >= threshold
    return {
        "ok": ok,
        "reason": "" if ok else f"cosine similarity {value:.6f} is below {threshold}",
        "cosine": value,
        "max_abs": max_abs if math.isfinite(max_abs) else 1e300,
        "elements": int(diff.numel()),
        "tolerance": threshold,
        "worst": worst,
    }


def compare(torch, out, ref, metric: str, tolerance, *, limit=None, check=None) -> dict:
    """Every element against the reference: no fraction of matches ever passes.

    `limit` is an element-wise bound a task states itself (for example a
    row-scale-aware softmax bound); otherwise `metric` builds one. `cosine`
    is the one whole-output metric: one similarity over every element. A task
    bound's tolerance may also name a `cosine` floor the whole output must keep.
    `check(got, want)` is a task's own comparison of the whole output (for
    example a bound on each row's error norm), run once the shapes and the
    non-finite elements agree; it returns `ok`, `reason` and `worst`.
    """
    if out is None:
        return {"ok": False, "reason": "output missing"}
    if tuple(out.shape) != tuple(ref.shape):
        return {"ok": False, "reason": f"shape {tuple(out.shape)} != {tuple(ref.shape)}"}
    got = out.to(device=ref.device, dtype=torch.float64)
    want = ref.to(torch.float64)
    finite = torch.isfinite(want)
    nan_ok = torch.isnan(want) == torch.isnan(got)
    inf_ok = torch.where(torch.isinf(want), got == want, torch.isfinite(got) | ~finite)
    if not bool(nan_ok.all()) or not bool(inf_ok.all()):
        bad = int((~(nan_ok & inf_ok)).sum())
        return {"ok": False, "reason": f"{bad} element(s) non-finite where the reference is finite (or the reverse)"}
    if check is not None:
        result = dict(check(got, want))
        diff = (got - want).abs().masked_fill(~finite, 0)
        max_abs = float(diff.max()) if diff.numel() else 0.0
        result.setdefault("max_abs", max_abs if math.isfinite(max_abs) else 1e300)
        result.setdefault("elements", int(diff.numel()))
        result.setdefault("reason", "")
        result["ok"] = bool(result.get("ok"))
        worst = float(result.get("worst", 0.0 if result["ok"] else 1e300))
        result["worst"] = worst if math.isfinite(worst) else 1e300
        return result
    if limit is None and metric == "cosine":
        return _whole(torch, got, want, finite, float(tolerance))
    diff = (got - want).abs().masked_fill(~finite, 0)
    scale = want.abs().masked_fill(~finite, 0)
    if limit is not None:
        limit = limit.to(device=diff.device, dtype=torch.float64)
        bound = float(limit.min()) if limit.numel() else 0.0
    elif metric == "allclose":
        atol, rtol = float(tolerance["atol"]), float(tolerance["rtol"])
        limit = atol + rtol * scale
        bound = atol
    elif metric == "max_abs":
        limit = torch.full_like(diff, float(tolerance))
        bound = float(tolerance)
    elif metric == "max_rel":
        limit = float(tolerance) * scale.clamp_min(torch.finfo(torch.float64).tiny)
        bound = float(tolerance)
    elif metric == "exact":
        limit = torch.zeros_like(diff)
        bound = 0.0
    else:
        return {"ok": False, "reason": f"unknown metric {metric!r}"}
    over = diff > limit
    worst = float((diff / limit.clamp_min(torch.finfo(torch.float64).tiny)).max()) if diff.numel() else 0.0
    max_abs = float(diff.max()) if diff.numel() else 0.0
    rel = diff / scale.clamp_min(torch.finfo(torch.float64).tiny)
    result = {
        "max_abs": max_abs if math.isfinite(max_abs) else 1e300,
        "max_rel": float(rel.max()) if rel.numel() else 0.0,
        "mismatched": int(over.sum()),
        "elements": int(diff.numel()),
        "tolerance": bound,
        "worst": worst if math.isfinite(worst) else 1e300,
    }
    if result["mismatched"]:
        first = int(over.flatten().nonzero()[0])
        result.update(ok=False, reason=f"{result['mismatched']} of {result['elements']} elements outside tolerance; first at flat index {first}")
    else:
        result.update(ok=True, reason="")
    floor = tolerance.get("cosine") if limit is not None and isinstance(tolerance, dict) else None
    if floor is not None:
        whole = _whole(torch, got, want, finite, float(floor))
        result.update(cosine=whole["cosine"], worst=max(result["worst"], whole["worst"]))
        if result["ok"] and not whole["ok"]:
            result.update(ok=False, reason=whole["reason"])
    return result


def fingerprint(torch, inputs) -> dict:
    """A cheap per-input digest (shape, dtype and the sum of the raw bytes) to tell whether anything wrote it."""
    out = {}
    for name, value in inputs.items():
        if isinstance(value, torch.Tensor):
            raw = value.detach().contiguous().view(-1).view(torch.uint8)
            out[name] = (tuple(value.shape), str(value.dtype), int(raw.sum().item()) if raw.numel() else 0)
        else:
            out[name] = repr(value)
    return out


class Oracle:
    #: GPU bytes the memo of compared references may hold, the oldest entry dropped first (a pair's requests, each
    #: kept until the pair's last side has checked it; an entry dropped is computed again, the same way).
    MEMO_BYTES = 32 << 30
    #: The largest input a memo entry keeps for the task's `decode` (its routing tables, never weights or
    #: activations); a decode that reads another input takes the full path.
    MEMO_INPUT_BYTES = 16 << 20

    def __init__(self, args):
        import torch

        self.torch = torch
        worker = _worker()
        self.dump_name = worker.dump_name
        self.sample_index = worker.sample_index
        self.task = worker.load_task(Path(args.task))
        self.dump = Path(args.dump)
        self.kept: tuple | None = None
        self.memo: collections.OrderedDict = collections.OrderedDict()
        self.memo_bytes = 0
        self.memo_counts = {"hits": 0, "computed": 0}
        torch.cuda.init()
        self.device = torch.device("cuda", 0)

    def _reference(self, shape, request, tolerance):
        """The request's inputs, reference and bounds by output name; kept for the next request of the same seed."""
        key = (json.dumps(shape, sort_keys=True), request["distribution"], int(request["seed"]), json.dumps(tolerance))
        kept = getattr(self, "kept", None)
        if kept is not None and kept[0] == key:
            return kept[1:]
        self.kept = None
        self.torch.cuda.empty_cache()
        # The oracle draws the call's inputs itself, from the seed, in its own process: no side's call (some write
        # their inputs, e.g. a monokernel's ring pools) ever touches them. A task whose reference or bound changes
        # them is refused rather than checked against what it changed.
        inputs = self.task.make_inputs(shape, request["distribution"], int(request["seed"]), self.device)
        drawn = fingerprint(self.torch, inputs)
        reference = self.task.reference(inputs, shape)
        canonical = getattr(self.task, "canonical", None)
        if canonical is not None:
            reference = canonical(reference, shape)
        bound = getattr(self.task, "bound", None)
        limits = {name: bound(name, ref, tolerance, inputs, shape) if bound else None for name, ref in reference.items()}
        changed = sorted(name for name, value in fingerprint(self.torch, inputs).items() if drawn.get(name) != value)
        if changed:
            raise RuntimeError(f"the task's reference or bound wrote its inputs ({', '.join(changed[:4])}); "
                               f"a reference must read the inputs as drawn")
        self.kept = (key, inputs, reference, limits)
        return inputs, reference, limits

    def _memo_key(self, shape, request, tolerance, metric):
        """A request's memo key, or None where its checks cannot be answered from a memo: a task's own whole-output
        `check` and a canonical form read the whole outputs. Timing-pair calls are never answered from the memo:
        every side's check then does the same GPU work between its calls, so the side that runs first in a pair
        (which would otherwise fill the memo for the others) is not timed on a GPU the oracle keeps busier."""
        if str(request.get("id", "")).startswith(("timed:", "warmup:")):
            return None
        if getattr(self.task, "canonical", None) is not None or (metric == "task" and
                                                                  getattr(self.task, "check", None) is not None):
            return None
        return (json.dumps(shape, sort_keys=True), request["distribution"], int(request["seed"]),
                json.dumps(tolerance, sort_keys=True), request.get("sample_seed"), request.get("full_limit"))

    def _memo_put(self, key, entry):
        size = sum(tensor.numel() * tensor.element_size() for part in entry["parts"].values()
                   for tensor in (part["ref"], part["limit"], part.get("at"), part.get("index"),
                                  *(part.get("inputs") or {}).values()) if tensor is not None)
        if size > self.MEMO_BYTES:
            return
        while self.memo and self.memo_bytes + size > self.MEMO_BYTES:
            _, dropped = self.memo.popitem(last=False)
            self.memo_bytes -= dropped["bytes"]
        self.memo[key] = {**entry, "bytes": size}
        self.memo_bytes += size

    def _small_inputs(self, inputs):
        """The inputs a memo entry keeps for `decode`: those of at most `MEMO_INPUT_BYTES`."""
        torch = self.torch
        return {name: value for name, value in inputs.items()
                if isinstance(value, torch.Tensor) and value.numel() * value.element_size() <= self.MEMO_INPUT_BYTES}

    def check(self, command):
        torch = self.torch
        shape = command["shape"]
        metric = command["metric"]
        tolerance = command["tolerance"]
        results = []
        if "memo" not in vars(self):  # an oracle made without __init__ (the tests' CPU oracles)
            self.memo, self.memo_bytes, self.memo_counts = collections.OrderedDict(), 0, {"hits": 0, "computed": 0}
        for request in command["requests"]:
            key = self._memo_key(shape, request, tolerance, metric)
            entry = self.memo.get(key) if key is not None else None
            full = None
            if entry is not None:
                self.memo.move_to_end(key)
                self.memo_counts["hits"] += 1
            else:
                full = self._reference(shape, request, tolerance)
                self.memo_counts["computed"] += 1
                entry = {"names": list(full[1]), "parts": {}} if key is not None else None
            stored = entry is not None and full is not None
            for side in command["sides"]:
                path = self.dump / side / self.dump_name(request["id"])
                if not path.is_file():
                    results.append({"request": request["id"], "side": side, "ok": False, "reason": "no dumped outputs"})
                    continue
                outputs = torch.load(path, map_location="cpu", weights_only=True)
                digest = self._digest(outputs) if command.get("digest") else None
                if full is not None:
                    outputs, unordered = self._canonical(outputs, full[1], shape)
                    if unordered:
                        results.append({"request": request["id"], "side": side, "ok": False, "reason": unordered})
                        continue
                checks = {}
                for name in (entry["names"] if entry is not None else full[1]):
                    item = None
                    if full is None:
                        item = self._from_memo(entry["parts"].get(name), outputs.get(name), request, metric,
                                               tolerance, name, shape, outputs)
                        if item is None:  # this side's output reads what the memo does not hold: the full path
                            full = self._reference(shape, request, tolerance)
                    if item is None:
                        inputs, reference, limits = full
                        part = {} if stored and name not in entry["parts"] else None
                        item = self._compare(outputs.get(name), reference[name], limits[name], request, metric,
                                             tolerance, name, inputs, shape, outputs, part=part)
                        if part:
                            entry["parts"][name] = part
                    checks[name] = item
                failed = [f"{name}: {item['reason']}" for name, item in checks.items() if not item["ok"]]
                result = {
                    "request": request["id"],
                    "side": side,
                    "ok": not failed,
                    "max_abs": max((item.get("max_abs", 0.0) for item in checks.values()), default=0.0),
                    "tolerance": min((item.get("tolerance", 0.0) for item in checks.values()), default=0.0),
                    "worst": max((item.get("worst", 0.0) for item in checks.values()), default=0.0),
                    "reason": "; ".join(failed),
                }
                if digest is not None:
                    result["digest"] = digest
                similarities = [item["cosine"] for item in checks.values() if "cosine" in item]
                if similarities:
                    result["cosine"] = min(similarities)
                results.append(result)
            if stored and entry["parts"]:
                self._memo_put(key, entry)
        return {"results": results}

    def _digest(self, outputs) -> str:
        """sha256 of a side's dumped outputs as the worker stored them (each output's name, dtype, shape and bytes, a
        sampled one's positions and values): two calls whose digests differ wrote different bytes (the
        bitwise repeat, `determinism`)."""
        torch = self.torch
        digest = hashlib.sha256()

        def put(name, value):
            if isinstance(value, dict):
                for key in sorted(value):
                    put(f"{name}.{key}", value[key])
            elif isinstance(value, torch.Tensor):
                flat = value.detach().cpu().contiguous().reshape(-1)
                digest.update(f"{name}|{flat.dtype}|{tuple(value.shape)}|".encode())
                digest.update(flat.view(torch.uint8).numpy().tobytes() if flat.numel() else b"")
            else:
                digest.update(f"{name}|{value!r}|".encode())

        for name in sorted(outputs):
            put(name, outputs[name])
        return digest.hexdigest()

    def finish(self):
        cuda = self.torch.cuda
        return {"memory_gb": {"peak_allocated": round(cuda.max_memory_allocated() / 1e9, 2),
                              "peak_reserved": round(cuda.max_memory_reserved() / 1e9, 2)},
                "memo": dict(self.memo_counts)}

    def _canonical(self, outputs, reference, shape):
        """A side's outputs in the task's canonical form, the one its reference was put in; or why they have none.

        A canonical form orders whole outputs, so a sampled output it reads (the task's `CANONICAL_OUTPUTS`, every
        output by default) is the task's error; a missing one is left for the comparison to report.
        """
        canonical = getattr(self.task, "canonical", None)
        if canonical is None or any(outputs.get(name) is None for name in reference):
            return outputs, None
        if any(isinstance(outputs[name], dict) for name in getattr(self.task, "CANONICAL_OUTPUTS", reference)):
            raise RuntimeError("the task's canonical form needs whole outputs, and an output was sampled")
        try:
            return canonical(dict(outputs), shape), None
        except Exception as exc:
            return outputs, f"outputs have no canonical form: {type(exc).__name__}: {exc}"

    def _decode(self, got, ref, limit, request, name, outputs, inputs, shape):
        """A stored output in the values its reference holds, by the task's `decode` (`DECODED_OUTPUTS` names the
        outputs it reads): `decode(name, stored, index, outputs, inputs, shape)` gets the output as the worker
        stored it (an MX output's codes, say, whose scales are another output) and the flat positions it sampled
        (None when it is whole), and returns the values with the flat positions of the reference they stand for
        (None: the reference's whole shape). A sample's positions are checked against the driver's seed first."""
        torch = self.torch
        if isinstance(got, dict):
            index = self.sample_index(torch, int(got.get("numel", -1)), request["sample_seed"], name, ref.device)
            if not torch.equal(got["index"].to(ref.device), index):
                raise ValueError("sampled positions do not match the driver's seed")
            values, at = self.task.decode(name, got["values"], got["index"], outputs, inputs, shape)
        else:
            values, at = self.task.decode(name, got, None, outputs, inputs, shape)
        if at is None:
            return values, ref, limit, None
        at = at.to(ref.device)
        return values, ref.flatten()[at], (None if limit is None else limit.flatten()[at]), at

    def _from_memo(self, part, got, request, metric, tolerance, name, shape, outputs):
        """`_compare` of this side's output against what the request's first check compared (`part`); None where this
        output takes another path there (another kind of dump, element count, sampled or decoded positions, or a
        decode the kept inputs cannot run), which the full path then checks."""
        torch = self.torch
        if part is None or got is None or part["sampled"] != isinstance(got, dict):
            return None
        if part["sampled"]:
            if int(got.get("numel", -1)) != part["numel"]:
                return None
            index = self.sample_index(torch, part["numel"], request["sample_seed"], name, part["ref"].device)
            if not torch.equal(got["index"].to(index.device), index):
                return None
        if part["decoded"]:
            try:
                values, at = self.task.decode(name, got["values"] if part["sampled"] else got,
                                              got["index"] if part["sampled"] else None, outputs, part["inputs"], shape)
            except Exception:
                return None
            if (at is None) != (part["at"] is None) or at is not None and not torch.equal(at.to(part["at"].device),
                                                                                          part["at"]):
                return None
            got = values
        elif part["sampled"]:
            got = got["values"]
        return compare(torch, got, part["ref"], metric, tolerance, limit=part["limit"])

    def _compare(self, got, ref, limit, request, metric, tolerance, name, inputs=None, shape=None, outputs=None,
                 part=None):
        """`part`, a dict, gets what the comparison read (the reference and bound at the positions compared, and
        for `decode` the positions and its small inputs): the memo the request's other sides are checked against."""
        torch = self.torch
        numel = int(got.get("numel", -1)) if isinstance(got, dict) else None
        if got is not None and name in getattr(self.task, "DECODED_OUTPUTS", ()):
            try:
                got, ref, limit, at = self._decode(got, ref, limit, request, name, outputs or {}, inputs, shape)
            except Exception as exc:
                return {"ok": False, "reason": f"the output does not decode: {type(exc).__name__}: {exc}"}
            if part is not None:
                part.update(sampled=numel is not None, decoded=True, numel=numel, at=at,
                            inputs=self._small_inputs(inputs), ref=ref, limit=limit)
        own = getattr(self.task, "check", None) if metric == "task" else None
        if own is not None:
            if isinstance(got, dict):
                return {"ok": False, "reason": "the task's check needs whole outputs, and this output was sampled "
                                               "(the task's tolerance must state whole: true)"}
            return compare(torch, got, ref, metric, tolerance,
                           check=lambda out, want: own(name, out, want, tolerance, inputs, shape))
        if isinstance(got, dict):
            if int(got.get("numel", -1)) != ref.numel():
                return {"ok": False, "reason": f"sampled output has {got.get('numel')} elements, expected {ref.numel()}"}
            index = self.sample_index(torch, ref.numel(), request["sample_seed"], name, ref.device)
            if not torch.equal(got["index"].to(ref.device), index):
                return {"ok": False, "reason": "sampled positions do not match the driver's seed"}
            ref = ref.flatten()[index]
            limit = None if limit is None else limit.flatten()[index]
            got = got["values"]
            if part is not None:
                part.update(sampled=True, decoded=False, numel=numel, index=index, ref=ref, limit=limit)
        elif part is not None and not part:
            part.update(sampled=False, decoded=False, ref=ref, limit=limit)
        return compare(torch, got, ref, metric, tolerance, limit=limit)


def serve(factory, channel, commands=sys.stdin) -> int:
    oracle = None
    for line in commands:
        if not line.strip():
            continue
        command = json.loads(line)
        reply: dict = {"op": command.get("op")}
        try:
            if command["op"] == "start":
                oracle = factory()
                reply.update(ok=True)
            elif command["op"] == "check":
                reply.update(ok=True, **oracle.check(command))
            elif command["op"] == "exit":
                reply.update(ok=True, **(oracle.finish() if oracle else {}))
                channel.write(json.dumps(reply) + "\n")
                channel.flush()
                return 0
            else:
                reply.update(ok=False, error=f"unknown op {command['op']!r}")
        except Exception as exc:
            reply.update(ok=False, kind="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-4000:])
        channel.write(json.dumps(reply) + "\n")
        channel.flush()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--dump", required=True)
    args = parser.parse_args(argv)
    channel = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return serve(lambda: Oracle(args), channel)


if __name__ == "__main__":
    raise SystemExit(main())
