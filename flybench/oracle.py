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


#: Elements one comparison piece holds: the fp64 temporaries of a piece (the output, the reference, their difference,
#: the bound and its ratio) stay inside a few hundred MiB, so a comparison never makes a whole-output fp64 copy. A
#: 32,768 x 206,600 output is 6.8G elements: one fp64 copy of it is 54 GiB (and the old whole-output path took five).
CHUNK_ELEMENTS = 1 << 24


def _flat(value):
    """The tensor as one flat view (a no-op for the contiguous dumps, references and bounds the oracle compares)."""
    return value.reshape(-1)


def _piece(value, start: int, end: int):
    return _flat(value)[start:end]


def _ranges(numel: int, chunk: int):
    for start in range(0, numel, chunk):
        yield start, min(numel, start + chunk)


def _whole(torch, got, want, threshold: float, chunk: int) -> dict:
    """The whole output against one similarity threshold, accumulated piece by piece (never a whole fp64 copy); the
    margin is (1 - cos) / (1 - threshold). Each element's normalization and product is the fp64 one the whole-output
    path computed; only the order of the final scalar sums differs (they are accumulated in fp64)."""
    tiny = torch.finfo(torch.float64).tiny
    numel = int(want.numel())
    amax, bmax, equal, max_abs = 0.0, 0.0, True, 0.0
    for start, end in _ranges(numel, chunk):
        a = _piece(got, start, end).to(torch.float64)
        b = _piece(want, start, end).to(torch.float64)
        finite = torch.isfinite(b)
        a = a.masked_fill(~finite, 0)
        b = b.masked_fill(~finite, 0)
        if a.numel():
            amax = max(amax, float(a.abs().max()))
            bmax = max(bmax, float(b.abs().max()))
            max_abs = max(max_abs, float((a - b).abs().max()))
        equal = equal and bool(torch.equal(a, b))
    if amax == 0.0 or bmax == 0.0:
        value = 1.0 if amax == bmax else 0.0
    elif equal:
        value = 1.0
    else:
        dot = na2 = nb2 = 0.0
        for start, end in _ranges(numel, chunk):
            a = _piece(got, start, end).to(torch.float64)
            b = _piece(want, start, end).to(torch.float64)
            finite = torch.isfinite(b)
            a = a.masked_fill(~finite, 0) / max(amax, tiny)
            b = b.masked_fill(~finite, 0) / max(bmax, tiny)
            if a.numel():
                dot += float((a * b).sum())
                na2 += float((a * a).sum())
                nb2 += float((b * b).sum())
        na, nb = math.sqrt(na2), math.sqrt(nb2)
        value = 1.0 if na == 0.0 or nb == 0.0 else max(-1.0, min(1.0, dot / (na * nb)))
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
        "elements": numel,
        "tolerance": threshold,
        "worst": worst,
    }


def compare(torch, out, ref, metric: str, tolerance, *, limit=None, check=None, chunk: int | None = None) -> dict:
    """Every element against the reference: no fraction of matches ever passes.

    `limit` is an element-wise bound a task states itself (for example a
    row-scale-aware softmax bound); otherwise `metric` builds one. `cosine`
    is the one whole-output metric: one similarity over every element. A task
    bound's tolerance may also name a `cosine` floor the whole output must keep.
    `check(got, want)` is a task's own comparison of the whole output (for
    example a bound on each row's error norm), run once the shapes and the
    non-finite elements agree; it returns `ok`, `reason` and `worst`. It gets
    the output and the reference in their stored dtypes and must cast in blocks
    itself where it needs float64 (the oracle never makes a whole fp64 copy).

    The comparison runs in pieces of at most `chunk` (default `CHUNK_ELEMENTS`)
    elements: every piece's arithmetic is the fp64 one, so each element's
    difference, bound and ratio are unchanged; the maxima, counts and the first
    mismatch are folded over the pieces in order.
    """
    if out is None:
        return {"ok": False, "reason": "output missing", "worst": 1e300}
    if tuple(out.shape) != tuple(ref.shape):
        return {"ok": False, "reason": f"shape {tuple(out.shape)} != {tuple(ref.shape)}", "worst": 1e300}
    chunk = int(CHUNK_ELEMENTS if chunk is None else chunk)
    if chunk < 1:
        raise ValueError("chunk must be at least one element")
    tiny = torch.finfo(torch.float64).tiny
    got = out.to(device=ref.device)
    want = ref
    numel = int(want.numel())
    bad = 0
    for start, end in _ranges(numel, chunk):
        g = _piece(got, start, end).to(torch.float64)
        w = _piece(want, start, end).to(torch.float64)
        finite = torch.isfinite(w)
        nan_ok = torch.isnan(w) == torch.isnan(g)
        inf_ok = torch.where(torch.isinf(w), g == w, torch.isfinite(g) | ~finite)
        if not bool((nan_ok & inf_ok).all()):
            bad += int((~(nan_ok & inf_ok)).sum())
    if bad:
        # a non-finite output is a failure at inf, never a worst of 0 that a maximum would pass over
        return {"ok": False, "reason": f"{bad} element(s) non-finite where the reference is finite (or the reverse)",
                "worst": 1e300, "mismatched": bad, "elements": numel}
    if check is not None:
        result = dict(check(got, want))
        max_abs = 0.0
        for start, end in _ranges(numel, chunk):
            g = _piece(got, start, end).to(torch.float64)
            w = _piece(want, start, end).to(torch.float64)
            diff = (g - w).abs().masked_fill(~torch.isfinite(w), 0)
            if diff.numel():
                max_abs = max(max_abs, float(diff.max()))
        result.setdefault("max_abs", max_abs if math.isfinite(max_abs) else 1e300)
        result.setdefault("mismatched", None)
        result.setdefault("elements", numel)
        result.setdefault("reason", "")
        result["ok"] = bool(result.get("ok"))
        worst = float(result.get("worst", 0.0 if result["ok"] else 1e300))
        result["worst"] = worst if math.isfinite(worst) else 1e300
        return result
    if limit is None and metric == "cosine":
        return _whole(torch, got, want, float(tolerance), chunk)
    if limit is not None:
        bound = math.inf if numel else 0.0
    elif metric == "allclose":
        atol, rtol = float(tolerance["atol"]), float(tolerance["rtol"])
        bound = atol
    elif metric == "max_abs":
        bound = float(tolerance)
    elif metric == "max_rel":
        bound = float(tolerance)
    elif metric == "exact":
        bound = 0.0
    else:
        return {"ok": False, "reason": f"unknown metric {metric!r}"}
    worst, max_abs, max_rel, mismatched, first = 0.0, 0.0, 0.0, 0, None
    for start, end in _ranges(numel, chunk):
        g = _piece(got, start, end).to(torch.float64)
        w = _piece(want, start, end).to(torch.float64)
        finite = torch.isfinite(w)
        diff = (g - w).abs().masked_fill(~finite, 0)
        scale = w.abs().masked_fill(~finite, 0)
        if limit is not None:
            piece_limit = _piece(limit, start, end).to(device=ref.device, dtype=torch.float64)
            bound = min(bound, float(piece_limit.min())) if diff.numel() else bound
            bound_limit = piece_limit
        elif metric == "allclose":
            bound_limit = atol + rtol * scale
        elif metric == "max_abs":
            bound_limit = torch.full_like(diff, float(tolerance))
        elif metric == "max_rel":
            bound_limit = float(tolerance) * scale.clamp_min(tiny)
        else:  # exact
            bound_limit = torch.zeros_like(diff)
        if not diff.numel():
            continue
        over = diff > bound_limit
        worst = max(worst, float((diff / bound_limit.clamp_min(tiny)).max()))
        max_abs = max(max_abs, float(diff.max()))
        max_rel = max(max_rel, float((diff / scale.clamp_min(tiny)).max()))
        count = int(over.sum())
        mismatched += count
        if count and first is None:
            first = start + int(over.flatten().nonzero()[0])
    result = {
        "max_abs": max_abs if math.isfinite(max_abs) else 1e300,
        "max_rel": max_rel,
        "mismatched": mismatched,
        "elements": numel,
        "tolerance": bound,
        "worst": worst if math.isfinite(worst) else 1e300,
    }
    if mismatched:
        result.update(ok=False, reason=f"{mismatched} of {numel} elements outside tolerance; first at flat index {first}")
    else:
        result.update(ok=True, reason="")
    floor = tolerance.get("cosine") if limit is not None and isinstance(tolerance, dict) else None
    if floor is not None:
        whole = _whole(torch, got, want, float(floor), chunk)
        result.update(cosine=whole["cosine"], worst=max(result["worst"], whole["worst"]))
        if result["ok"] and not whole["ok"]:
            result.update(ok=False, reason=whole["reason"])
    return result


def fingerprint(torch, inputs) -> dict:
    """A cheap per-input digest (shape, dtype and the sum of the raw bytes) to tell whether anything wrote it."""
    out = {}
    for name, value in inputs.items():
        if isinstance(value, torch.Tensor):
            # a fresh copy with contiguous strides: a size-1 view keeps its stride through .contiguous(), and a byte
            # view of a wider dtype needs stride 1
            flat = value.detach().reshape(-1)
            if flat.numel() <= 1 or flat.stride(0) != 1:  # only what cannot be viewed as bytes is copied
                flat = flat.clone(memory_format=torch.contiguous_format)
            raw = flat.view(torch.uint8)
            # summed in 1 GiB pieces: a whole multi-GiB pool (and a copy of it) would not fit beside it
            total = sum(int(piece.sum(dtype=torch.int64).item()) for piece in raw.split(1 << 30)) if raw.numel() else 0
            out[name] = (tuple(value.shape), str(value.dtype), total)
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

    def _reference(self, shape, request, tolerance, metric="task"):
        """The request's inputs, reference and bounds by output name; kept for the next request of the same seed."""
        key = (json.dumps(shape, sort_keys=True), int(request["seed"]), json.dumps(tolerance))
        kept = getattr(self, "kept", None)
        if kept is not None and kept[0] == key:
            return kept[1:]
        self.kept = None
        self.torch.cuda.empty_cache()
        # The oracle draws the call's inputs itself, from the seed, in its own process: no side's call (some write
        # their inputs, e.g. a monokernel's pool tensors) ever touches them. A task whose reference or bound changes
        # them is refused rather than checked against what it changed.
        inputs = self.task.make_inputs(shape, int(request["seed"]), self.device)
        drawn = fingerprint(self.torch, inputs)
        reference = self.task.reference(inputs, shape)
        # GPU MODE's AMD references cast to the task's output dtype (e.g. mxfp4-mm: fp32 matmul, then .to(bf16));
        # compare every element of that cast reference with every element of the side's output (RULES D11).
        specs = self.task.output_specs(shape)
        reference = {name: (value.to(dtype=specs[name][1])
                             if name in specs and getattr(value, "is_floating_point", lambda: False)()
                             and specs[name][1].is_floating_point else value)
                     for name, value in reference.items()}
        canonical = getattr(self.task, "canonical", None)
        if canonical is not None:
            reference = canonical(reference, shape)
        # A task bound/check is the old `metric: task` contract (index outputs keep their exact-set checks); every
        # other task uses the family's element-wise |out - ref| <= atol + rtol |ref| (D11).
        bound = getattr(self.task, "bound", None) if metric == "task" else None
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
        if getattr(self.task, "canonical", None) is not None or (
                metric in ("task", "exact") and getattr(self.task, "check", None) is not None):
            return None
        return (json.dumps(shape, sort_keys=True), int(request["seed"]),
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
                full = self._reference(shape, request, tolerance, metric)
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
                            full = self._reference(shape, request, tolerance, metric)
                    if item is None:
                        inputs, reference, limits = full
                        part = {} if stored and name not in entry["parts"] else None
                        item = self._compare(outputs.get(name), reference[name], limits[name], request, metric,
                                             tolerance, name, inputs, shape, outputs, part=part)
                        if part:
                            entry["parts"][name] = part
                    checks[name] = item
                    if item.get("references") is not None:
                        # a task's check that may meet one of several references (`references`: those this run
                        # met): a shape passes only if one reference holds every checked run of it, per side
                        if "met" not in vars(self):
                            self.met = {}
                        # `JOINT_REFERENCES`: one reference must hold for every output of the run as well
                        key = (side, json.dumps(shape, sort_keys=True),
                               None if getattr(self.task, "JOINT_REFERENCES", False) else name)
                        held = set(item["references"]) & self.met.get(key, set(item["references"]))
                        self.met[key] = held
                        if item["ok"] and not held:
                            checks[name] = item = {**item, "ok": False,
                                                   "reason": "no one reference holds every checked run of this shape"}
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
        input-sensitivity check (`sensitivity`)."""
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
        full, at = ref, None
        if got is not None and name in getattr(self.task, "DECODED_OUTPUTS", ()):
            try:
                got, ref, limit, at = self._decode(got, ref, limit, request, name, outputs or {}, inputs, shape)
                full = full if at is not None else ref
            except Exception as exc:
                return {"ok": False, "reason": f"the output does not decode: {type(exc).__name__}: {exc}"}
            if part is not None:
                part.update(sampled=numel is not None, decoded=True, numel=numel, at=at,
                            inputs=self._small_inputs(inputs), ref=ref, limit=limit)
        own = getattr(self.task, "check", None) if metric in ("task", "exact") else None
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
            at = index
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--dump", required=True)
    args = parser.parse_args(argv)
    stacks_on_signal()
    channel = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return serve(lambda: Oracle(args), channel)


if __name__ == "__main__":
    raise SystemExit(main())
