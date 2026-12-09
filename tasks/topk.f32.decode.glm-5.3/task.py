"""FlyDSL bench task: the sparse-attention (DSA) indexer's per-row top-k over fp32 logits, decode rows.

Starting code: aiter's FlyDSL top-k in FlyDSL's tree under `kernels/aiter/` (aiter commit 7a8a0a37, imports rewritten):
the one-block radix kernel `flydsl_radix_topk_one_block`, the single-launch decode kernels behind
`_decode_with_backend` (split-row, one-workgroup, adaptive) and aiter's decode gate
(`kernels/aiter/_deps/ops/topk_decode_gate.py`). After the lightning indexer's logits, every query row keeps the K
highest-scoring keys of its window (GLM-5.3, GLM-5.3-Flash, Kimi-K3.1-Pro, DeepSeek-V4.1-Flash).

Production's own kernels where they are not this FlyDSL code (`external_*` below, environment
topk-33efb7dc-bb337091-a61996b4): sgl-kernel's DSA top-k and SGLang's top-k v2 JIT kernel (GLM-5.3), each run as its
selection without the page-table transform SGLang fuses into it, and aiter's HIP sampled top-k (Kimi-K3.1-Pro's vLLM).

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


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

#: Which rows this task's shapes describe ("decode" or "prefill").
SCENARIO = "decode"
#: The value outside every row's window: a kernel that reads it selects it.
OUTSIDE = 3.0e38
#: The reference's stand-in for an empty slot (a row with fewer than K live keys): the lowest finite fp32, which no
#: input logit takes, so the reference stays finite.
EMPTY = float(torch.finfo(torch.float32).min)


def problem(shape):
    width = max(1, int(shape["W"]))
    k = 2048 if int(shape.get("K", 2048)) >= 1024 else 512
    entry = 1 if int(shape.get("E", 1)) == 1 else 2
    pitch = width
    if SCENARIO == "prefill" and int(shape.get("PAD", 1)) == 2:
        pitch = -(-width // 256) * 256
    rows = max(1, int(shape["R"]))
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


def make_inputs(shape, seed, device):
    """Logits `[R, W]` (a view of `[R, pitch]`), fp32, and each row's window `ks`, `ke` (int32 `[R]`).

    One GPU MODE-style draw (D11, F2): standard-normal logits, the windows from the shape, positions outside every
    row's window set to +3e38 (an engine may leave them uncleared, so a kernel that reads outside a window selects
    them and fails the exact-set check). No cap: the declared R is run as declared (F15)."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    rows, pitch = p["rows"], p["pitch"]
    logits = torch.randn(rows, pitch, generator=gen, device=device)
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


def _fp32_reference(fn):
    """Run the reference math in fp32 (RULES D11): `REF` is the dtype every task-layer float computation names.
    The bound and check math reads `REF` after the reference returns, when it is the module default (fp64)."""
    def wrapped(inputs, shape):
        global REF
        saved, REF = REF, torch.float32
        try:
            return fn(inputs, shape)
        finally:
            REF = saved
    return wrapped
@_fp32_reference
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
    return out.masked_fill(same & ~valid, EMPTY).to(REF), None


def _fail(reason):
    return {"ok": False, "reason": reason, "worst": float("inf")}


def check(name, got, ref, tolerance, inputs, shape):
    """Exact check of a whole selection (ties at the K-th value may go either way).

    `indices`: every row holds min(K, len) distinct positions of its window (logits columns in [ks, ke), len = ke - ks)
    and -1 in the other slots, and the logits at those positions, sorted, equal the row's K largest exactly.
    `values` (decoded: the logit at each position): sorted, equal the row's K largest exactly."""
    p = problem(shape)
    device = inputs["logits"].device
    want = ref.to(device).to(REF)
    want = want.masked_fill(want == EMPTY, float("-inf"))
    if name == "values":
        have = got.to(device).to(REF)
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
    picked = torch.gather(inputs["logits"], 1, idx.clamp(min=0)).to(REF).masked_fill(~valid, float("-inf"))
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


# ---- external: production's own selection kernels (environment topk-33efb7dc-bb337091-a61996b4) ----------------------
# GLM-5.3 (SGLang) and Kimi-K3.1-Pro (vLLM) serve some of this task's shapes with kernels that are not the task's FlyDSL
# code. Each runs from the external environment, built from the image that serves it, on the task's inputs and outputs.
# SGLang's served entries fuse a page-table (or ragged-offset) transform into the selection; the bar runs the same
# selection kernels with that transform off, which each production library exposes as an entry of its own:
# sgl-kernel's `fast_topk` (`fast_topk_v2`) launches exactly the kernels `fast_topk_transform_fused` launches, with an
# identity output map (csrc/elementwise/topk.hip `launch(..., OutMap{}, ...)`; the transform is a separate tail pass,
# include/hip/dsa_topk_coop.cuh `transform_to_pages`), and the top-k v2 JIT kernel compiles its page-table gather out
# when no page table is passed (topk_v2.cuh `TopKMode::INDICES`); its packed prefill entry is its ragged entry's
# selection (`ragged_select_transform`) with a page-table output in place of `topk_ragged_kernel`'s additive offset.

def _vendor_dir(package):
    """Where the external environment's vendor directory holds `package` (a directory on its import path)."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(f"{package} (environment topk-33efb7dc-bb337091-a61996b4) is not on the path")
    return Path(list(spec.submodule_search_locations)[0])


_LOADED = {}


def _sgl_kernel_topk():
    """sgl-kernel's DSA top-k ops (sglang 1305b183, SGLang image 33efb7dc) as `torch.ops.sgl_kernel`."""
    if "sgl" not in _LOADED:
        torch.ops.load_library(str(_vendor_dir("sgl_kernel_dsa_topk") / "sgl_kernel_dsa_topk.so"))
        _LOADED["sgl"] = torch.ops.sgl_kernel
    return _LOADED["sgl"]


def _sglang_topk_v2():
    """SGLang's DeepSeek-V4 top-k v2 JIT module (sglang ca4bedff, SGLang image bb337091), loaded through tvm-ffi. The
    optional torch DLPack addon tvm-ffi would JIT-build at import only speeds the host-side tensor exchange."""
    if "v2" not in _LOADED:
        import os

        os.environ.setdefault("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1")
        import tvm_ffi

        _LOADED["v2"] = tvm_ffi.load_module(
            str(_vendor_dir("sglang_topk_v2") / "sgl_kernel_jit_dpsk_v4_topk_v2_false.so"))
    return _LOADED["v2"]


def _windows_from_zero(inputs, what):
    if bool((inputs["ks"] != 0).any()):
        raise ValueError(f"{what} returns positions relative to each window's start; every window here must start "
                         f"at column 0")


def external_sgl_kernel_fast_topk(shape, inputs, outputs):
    """SGLang's sgl-kernel DSA top-k (GLM-5.3 FP8 TP8, image 33efb7dc): `fast_topk_v2(score, lengths, 2048, row_starts)`
    -> `torch.ops.sgl_kernel.fast_topk`, the selection `fast_topk_transform_fused` runs (one-block coop kernel, or the
    row-split hist/hist/scatter/refine launches from a 65536-wide pitch where the batch leaves CUs idle), without its
    page-table output map. Lengths are the windows' (`ke - ks`, staged as the engine's metadata is); prefill rows pass
    `row_starts` as SGLang's extend does, decode and verify rows none."""
    p = problem(shape)
    if p["k"] != 2048:
        raise ValueError("sgl-kernel's DSA top-k is built for k 2048 only")
    _windows_from_zero(inputs, "fast_topk")
    ops = _sgl_kernel_topk()
    ragged = p["entry"] == 1

    def stage(inputs):
        return {**inputs, "lengths": (inputs["ke"] - inputs["ks"]).to(torch.int32).contiguous()}

    def call(inputs, outputs):
        ops.fast_topk(inputs["logits"], outputs["indices"], inputs["lengths"], inputs["ks"] if ragged else None)

    return stage, call


def external_sglang_topk_v2(shape, inputs, outputs):
    """SGLang's DeepSeek-V4 top-k v2 JIT kernel (GLM-5.3 MXFP4 TP4 EP4, image bb337091). Decode and verify rows: the
    entry `topk_transform_paged_v2` calls, `transform_paged(scores, seq_lens, page_table=None, out, page_size,
    plan)`, whose INDICES mode is the PAGE_TABLE mode production runs with the gather compiled out (ROCm split
    hist/select launches, or one block a row); the per-forward plan (`plan_topk_v2`) is staged. Prefill rows: the packed
    extend entry's selection, `transform_ragged(scores, seq_lens, row_starts, out_offsets=0, out)`."""
    p = problem(shape)
    _windows_from_zero(inputs, "the top-k v2 kernel")
    module = _sglang_topk_v2()
    paged = p["entry"] == 2

    def stage(inputs):
        lengths = (inputs["ke"] - inputs["ks"]).to(torch.int32).contiguous()
        staged = {**inputs, "lengths": lengths}
        if paged:
            plan = torch.zeros((lengths.shape[0] + 1, 2), dtype=torch.int32, device=lengths.device)
            module.topk_plan(lengths, plan, -1)
            staged["plan"] = plan
        else:
            staged["offsets"] = torch.zeros_like(lengths)
        return staged

    def call(inputs, outputs):
        if paged:
            module.topk_transform_paged(inputs["logits"], inputs["lengths"], None, outputs["indices"], 64,
                                        inputs["plan"], None)
        else:
            module.topk_transform_ragged(inputs["logits"], inputs["lengths"], inputs["ks"], inputs["offsets"],
                                         outputs["indices"])

    return stage, call


def external_aiter_topk_sampled(shape, inputs, outputs):
    """Kimi-K3.1-Pro's vLLM selection for wide verify and decode rows (image a61996b4, aiter 52846bc2):
    vllm/models/kimi_k3/amd/dsa.py `_select` -> `aiter.ops.topk.top_k_per_row_prefill_sampled(logits, starts=0,
    lengths, out, None, rows, stride0, 1, k, workspace=scratch)`, its HIP sampled kernels, with the scratch it keeps for
    the shape (`topk_sampled_workspace_size`)."""
    from aiter.ops.topk import top_k_per_row_prefill_sampled, topk_sampled_workspace_size

    p = problem(shape)
    logits = inputs["logits"]
    if outputs.get("values") is not None:
        raise ValueError("vLLM routes rows that also write values to top_k_per_row_decode")
    rows, pitch = p["rows"], logits.stride(0)
    scratch = torch.empty(int(topk_sampled_workspace_size(rows, pitch, p["k"])), dtype=torch.uint8,
                          device=logits.device)

    def call(inputs, outputs):
        top_k_per_row_prefill_sampled(inputs["logits"], inputs["ks"], inputs["ke"], outputs["indices"], None, rows,
                                      inputs["logits"].stride(0), 1, p["k"], workspace=scratch)

    return call
