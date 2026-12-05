"""FlyDSL bench task: the sparse-attention (DSA) indexer's per-row top-k over fp32 logits, prefill rows.

Starting code: aiter's FlyDSL top-k in FlyDSL's tree under `kernels/aiter/` (aiter commit 7a8a0a37, imports rewritten):
the one-block radix kernel `flydsl_radix_topk_one_block`, the single-launch decode kernels behind
`_decode_with_backend` (split-row, one-workgroup, adaptive) and aiter's decode gate
(`kernels/aiter/_deps/ops/topk_decode_gate.py`). After the lightning indexer's logits, every query row keeps the K
highest-scoring keys of its window (GLM-5.3, GLM-5.3-Flash, Kimi-K3.1-Pro, DeepSeek-V4.1-Flash).

Shape keys (any family member is accepted; out-of-range combinations are clamped as stated):
- `R` rows of the call; `W` logits columns (the buffer's width, which picks the kernel); `K` the top-k, read as 512
  below 1024 and 2048 from 1024 on (the served values); `E` the production entry: 1 `top_k_per_row_prefill`
  (explicit [ks, ke) windows), 2 `top_k_per_row_decode` (next_n 1, every window starts at column 0).
- `V` 2: the selected logits are written too (`values`); only with `E` 2, as served; 1 (default): indices only.
- Decode rows (task `topk.f32.decode`): `B` requests of R // B rows each (the remainder to the first ones; B <= R),
  request b's live length `L - (b L) // (2 B)` (L <= W: the longest, the others spread down to about L / 2), row j of a
  request `n - 1 - j` shorter (causal over its draft tokens).
- Prefill rows (task `topk.f32.prefill`): one prefill chunk over one sequence of W keys (`Q` 2: two packed sequences,
  entry 1 only), the call's rows ending `T - R` rows before the step's last row (T default R), each row's window
  causal to its own token; `P` > 1: one pooled key every P tokens (GLM-5.3-Flash's k-pool), so row i's window ends at
  (token + 1) // P; `PAD` 2: the row pitch is W rounded up to a multiple of 256 (SGLang's padded rows).
- A call holds at most 2 GiB of logits: R is capped at 2^29 // pitch, as the engines split their calls.

Logit positions outside every row's window hold +3e38 (an engine may leave them uncleared), so a kernel that reads
outside a window selects them and fails the check.
"""

import torch

#: Which rows this task's shapes describe ("decode" or "prefill").
SCENARIO = "prefill"
#: The value outside every row's window: a kernel that reads it selects it.
OUTSIDE = 3.0e38
#: The reference's stand-in for an empty slot (a row with fewer than K live keys): the lowest finite fp32, which no
#: input logit takes, so the reference stays finite.
EMPTY = float(torch.finfo(torch.float32).min)
MAX_LOGIT_BYTES = 1 << 31


def problem(shape):
    width = max(1, int(shape["W"]))
    k = 2048 if int(shape.get("K", 2048)) >= 1024 else 512
    entry = 1 if int(shape.get("E", 1)) == 1 else 2
    pitch = width
    if SCENARIO == "prefill" and int(shape.get("PAD", 1)) == 2:
        pitch = -(-width // 256) * 256
    rows = max(1, min(int(shape["R"]), MAX_LOGIT_BYTES // (4 * pitch)))
    return {"rows": rows, "width": width, "pitch": pitch, "k": k, "entry": entry,
            "values": entry == 2 and int(shape.get("V", 1)) == 2,
            "seqs": 2 if entry == 1 and int(shape.get("Q", 1)) == 2 else 1,
            "after": max(0, int(shape.get("T", rows)) - rows), "pool": max(1, int(shape.get("P", 1))),
            "requests": max(1, min(int(shape.get("B", 1)), rows)),
            "longest": min(max(1, int(shape.get("L", width))), width)}


def output_specs(shape):
    p = problem(shape)
    specs = {"indices": ((p["rows"], p["k"]), torch.int32)}
    if p["values"]:
        specs["values"] = ((p["rows"], p["k"]), torch.float32)
    return specs


def _prefill_windows(p, device):
    """[ks, ke) of a prefill chunk's rows: one sequence of `width` keys (or `seqs` packed ones, each its share of the
    rows and keys), the step's last rows before `after` more, causal to their own token over pooled keys."""
    rows, width, pool, after = p["rows"], p["width"], p["pool"], p["after"]
    seqs = min(p["seqs"], rows, width)
    ks, ke = [], []
    key0 = 0
    for s in range(seqs):
        r = rows // seqs + (1 if s < rows % seqs else 0)
        n = width // seqs + (1 if s < width % seqs else 0)
        tokens = n * pool
        tail = after if s == seqs - 1 else 0
        tail = min(tail, max(0, tokens - r))
        token = torch.arange(r, device=device) + (tokens - tail - r)  # each row's token, 0-based
        end = torch.div(token + 1, pool, rounding_mode="floor").clamp(min=1, max=n)
        ks.append(torch.full((r,), key0, dtype=torch.int64, device=device))
        ke.append(end + key0)
        key0 += n
    return torch.cat(ks).to(torch.int32), torch.cat(ke).to(torch.int32)


def _decode_windows(p, device):
    """[0, len) of decode / verify rows: `requests` requests of rows // requests rows (the remainder to the first),
    request b's length L - (b L) // (2 B), row j of a request n - 1 - j shorter."""
    rows, count, longest = p["rows"], p["requests"], p["longest"]
    lens = []
    for b in range(count):
        n = rows // count + (1 if b < rows % count else 0)
        top = longest - (b * longest) // (2 * count)
        lens += [max(1, top - (n - 1 - j)) for j in range(n)]
    ke = torch.tensor(lens, dtype=torch.int32, device=device)
    return torch.zeros_like(ke), ke


def windows(p, device):
    return _decode_windows(p, device) if SCENARIO == "decode" else _prefill_windows(p, device)


def make_inputs(shape, distribution, seed, device):
    """Logits `[R, W]` (a view of `[R, pitch]`), fp32, and each row's window `ks`, `ke` (int32 `[R]`).

    - `structured`: scores shaped like the lightning indexer's (a sum over heads of w_h relu(q_h . k)): per row, two
      signed weights a, b times two rectified standard normals, plus 0.25 times a standard normal, so rows differ in
      scale and sign balance and each row's top is a long right tail.
    - `normal`: standard normal draws.
    - `sparse`: standard normal draws rounded to multiples of 1/4, a sparse set of distinct values, so thousands of
      logits tie at the K-th value (any of them may be kept).
    Positions outside every row's window are then set to +3e38."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    rows, pitch = p["rows"], p["pitch"]
    if distribution == "structured":
        a = torch.randn(rows, 1, generator=gen, device=device)
        b = torch.randn(rows, 1, generator=gen, device=device)
        logits = torch.randn(rows, pitch, generator=gen, device=device).relu_().mul_(a)
        logits.addcmul_(torch.randn(rows, pitch, generator=gen, device=device).relu_(), b.expand(rows, pitch))
        logits.add_(torch.randn(rows, pitch, generator=gen, device=device), alpha=0.25)
    elif distribution == "normal":
        logits = torch.randn(rows, pitch, generator=gen, device=device)
    elif distribution == "sparse":
        logits = torch.randn(rows, pitch, generator=gen, device=device).mul_(4.0).round_().mul_(0.25)
    else:
        raise ValueError(f"unknown distribution {distribution!r}")
    ks, ke = windows(p, device)
    cols = torch.arange(pitch, device=device)
    step = max(1, (1 << 28) // pitch)
    for first in range(0, rows, step):
        last = min(rows, first + step)
        outside = (cols[None, :] < ks[first:last, None]) | (cols[None, :] >= ke[first:last, None])
        logits[first:last].masked_fill_(outside, OUTSIDE)
    return {"logits": logits[:, : p["width"]], "ks": ks, "ke": ke}


def _top_values(inputs, p):
    """Each row's K largest logits of its window, descending, EMPTY past the window's length: the multiset any
    correct selection holds (fp32 values, exact: a selection does no arithmetic)."""
    rows, k = p["rows"], p["k"]
    out = torch.full((rows, k), EMPTY, dtype=torch.float32, device=inputs["logits"].device)
    ks, ke = inputs["ks"].long(), inputs["ke"].long()
    cols = torch.arange(p["width"], device=out.device)
    step = max(1, (1 << 26) // p["width"])
    for first in range(0, rows, step):
        last = min(rows, first + step)
        block = inputs["logits"][first:last].float()
        inside = (cols[None, :] >= ks[first:last, None]) & (cols[None, :] < ke[first:last, None])
        top = torch.topk(block.masked_fill(~inside, float("-inf")), min(k, p["width"]), dim=1, sorted=True).values
        out[first:last, : top.shape[1]] = top.masked_fill(top == float("-inf"), EMPTY)
    return out


def reference(inputs, shape):
    """Per output, each row's K largest window logits, descending, EMPTY in empty slots. A selection is a set, so
    `check` compares the logits at the returned positions (sorted) against it, never positions against positions."""
    p = problem(shape)
    top = _top_values(inputs, p)
    return {"indices": top, "values": top} if p["values"] else {"indices": top}


#: `values` is checked in the logits it must equal (`decode`): the logit at each returned position.
DECODED_OUTPUTS = ("values",)


def decode(name, stored, index, outputs, inputs, shape):
    """`values` as checked: each written value where it equals the logit at its row's returned position (EMPTY where
    the position is -1 and the value -inf), NaN where it does not, so a value that is not its position's logit fails."""
    if index is not None:
        raise ValueError("values are checked whole")
    logits = inputs["logits"]
    idx = outputs["indices"].to(logits.device).long()
    got = stored.to(logits.device).float()
    valid = idx >= 0
    want = torch.gather(logits, 1, idx.clamp(min=0, max=logits.shape[1] - 1)).float()
    want = want.masked_fill(~valid, float("-inf"))
    same = got == want
    out = torch.where(same, got, torch.full_like(got, float("nan")))
    return out.masked_fill(same & ~valid, EMPTY).double(), None


def _fail(reason):
    return {"ok": False, "reason": reason, "worst": float("inf")}


def check(name, got, ref, tolerance, inputs, shape):
    """Exact check of a whole selection (ties at the K-th value may go either way).

    `indices`: every row holds min(K, len) distinct positions of its window (logits columns in [ks, ke), len = ke - ks)
    and -1 in the other slots, and the logits at those positions, sorted, equal the row's K largest exactly.
    `values` (decoded: the logit at each position): sorted, equal the row's K largest exactly."""
    p = problem(shape)
    device = inputs["logits"].device
    want = ref.to(device).double()
    want = want.masked_fill(want == EMPTY, float("-inf"))
    if name == "values":
        have = got.to(device).double()
        have = have.masked_fill(have == EMPTY, float("-inf")).sort(dim=1, descending=True).values
        if not torch.equal(have, want):
            r = int((have != want).any(dim=1).nonzero()[0])
            return _fail(f"row {r}: the written values are not the row's top-{p['k']} logits")
        return {"ok": True, "reason": "", "worst": 0.0}
    idx = got.to(device).long()
    ks, ke = inputs["ks"].long(), inputs["ke"].long()
    lens = (ke - ks).clamp(min=0)
    valid = idx >= 0
    counted = valid.sum(dim=1)
    expect = lens.clamp(max=p["k"])
    if not torch.equal(counted, expect):
        r = int((counted != expect).nonzero()[0])
        return _fail(f"row {r}: {int(counted[r])} positions, want {int(expect[r])}")
    outside = (idx < -1) | (valid & ((idx < ks[:, None]) | (idx >= ke[:, None])))
    if bool(outside.any()):
        r = int(outside.any(dim=1).nonzero()[0])
        return _fail(f"row {r}: a position outside [{int(ks[r])}, {int(ke[r])})")
    ordered = idx.sort(dim=1).values
    twice = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
    if bool(twice.any()):
        r = int(twice.any(dim=1).nonzero()[0])
        return _fail(f"row {r}: a position selected twice")
    picked = torch.gather(inputs["logits"], 1, idx.clamp(min=0)).double().masked_fill(~valid, float("-inf"))
    picked = picked.sort(dim=1, descending=True).values
    if not torch.equal(picked, want):
        diff = picked != want
        r = int(diff.any(dim=1).nonzero()[0])
        c = int(diff[r].nonzero()[0])
        return _fail(f"row {r}: rank {c} selected {float(picked[r, c])!r}, the top-{p['k']} has {float(want[r, c])!r}")
    return {"ok": True, "reason": "", "worst": 0.0}


def prepare(shape, inputs, outputs, launch=None):
    """aiter's gfx950 FlyDSL dispatch for the shape's entry, without its HIP routes: the prefill entry runs the
    one-block radix kernel; the decode entry asks aiter's gate (`decode_backend_for_shape`, no max_row_len) and runs
    its single-launch kernel where it answers so and the arguments meet the kernel's contract, else the one-block
    radix kernel in decode mode, as `aiter.ops.topk.top_k_per_row_decode` does. The task has no launch space."""
    if launch is not None:
        raise ValueError("this task's bars name no launch")
    from kernels.aiter._deps.ops import topk_decode_gate as gate
    from kernels.aiter.topk import topk_per_row as fly

    p = problem(shape)
    if p["entry"] == 1:
        return ("prefill", fly, None)
    logits = inputs["logits"]
    backend = gate.decode_backend_for_shape(logits, inputs["ke"], p["rows"], p["k"], False, outputs.get("values"), None)
    if backend != gate.BACKEND_DEFAULT and not fly.is_flydsl_top_k_per_row_decode_supported(
            logits, 1, inputs["ke"], outputs["indices"], p["rows"], logits.stride(0), 1, p["k"], outputs.get("values")):
        backend = gate.BACKEND_DEFAULT
    return ("decode", fly, backend)


def run(prepared, inputs, outputs, shape):
    kind, fly, backend = prepared
    p = problem(shape)
    logits = inputs["logits"]
    if kind == "prefill":
        fly.flydsl_radix_topk_one_block(logits, inputs["ks"], inputs["ke"], outputs["indices"], outputs.get("values"),
                                        p["rows"], logits.stride(0), 1, p["k"], False, is_decode=False)
    elif backend != "default":
        fly._decode_with_backend(logits, 1, inputs["ke"], outputs["indices"], p["rows"], logits.stride(0), 1, p["k"],
                                 False, outputs.get("values"), backend, None, validated=True)
    else:
        fly.flydsl_radix_topk_one_block(logits, None, inputs["ke"], outputs["indices"], outputs.get("values"),
                                        p["rows"], logits.stride(0), 1, p["k"], False, is_decode=True, next_n=1)
