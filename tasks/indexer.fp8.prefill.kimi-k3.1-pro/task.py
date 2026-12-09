"""FlyDSL bench task: the sparse-attention indexer's fp8 MQA logits over a long context (prefill), aiter's FlyDSL
kernel.

Stock: aiter `aiter/ops/flydsl/fp8_mqa_logits_kernels.py::flydsl_fp8_mqa_logits` (the variant registry, the KV-split
heuristic and the launch) and its kernel builders in `aiter/ops/flydsl/kernels/mqa_logits/fp8_mqa_logits.py`, in
FlyDSL's tree under `kernels/aiter/` (stock patch aiter-flydsl-7a8a0a37: aiter 7a8a0a37's files, imports rewritten;
both files are byte for byte those of 98237ce4);
aiter's drop-in replacement for its Triton/Gluon `fp8_mqa_logits`, which the engines' ROCm indexers call. The deployment of this task is Kimi-K3.1-Pro's single InferenceX AgentX deployment (vLLM PD, TP8 EP8 prefill /
TP8 EP1 decode, image kimi-k31-278c367); vLLM's rocm_fp8_mqa_logits calls aiter's fp8_mqa_logits (the Gluon
kernel on gfx950). The served
case is the lightning indexer of GLM-5.3, GLM-5.3-Flash and Kimi-K3.1-Pro in prefill: 32 heads of 128, a step's rows
scoring the keys of their context (fp8 e4m3fn queries and keys, one fp32 scale per key, fp32 head weights): `logits[i,
j] = sum_h w[i, h] relu(scale[j] q[i, h] . k[j])` for j in row i's window `[ks[i], ke[i])`.

Trusted task layer: inputs, the fp32 reference, the PyTorch eager baseline, the adapter and production's Gluon entry
(the external baseline). Shape keys:

- `M` the call's query rows, `N` its keys, `H32` heads / 32 (1 or 2), `D64` head size / 64 (1 or 2), `dtype` fp8 (the
  operands; the logits are fp32).
- `W` the windows: 1, one sequence; 2, two sequences packed in one call, as a batched prefill packs them (the first
  M // 2 rows over the first N // 2 keys and the rest over the rest).
- `T` the step's rows from the call's first one on (at most M, the default: the call holds the step's last rows): an
  engine that splits a step's rows into several calls (to keep the logits under its budget, or over the attention-TP
  ranks) hands a call rows from the middle of the step, every row still causal to its own token; row i's token is
  `T - 1 - i` tokens before the sequence's last one.
- `P` the key pool (default 1): GLM-5.3-Flash's k-pool scores a row against its context's pooled index keys, every
  `P` tokens one key, so a sequence of `N P` tokens has N keys and row i's window ends at (its token + 1) // P.
- `C` who masks the logits outside the windows: 1 (default) the kernel writes -inf there (`clean_logits=True`); 2 the
  caller does (`clean_logits=False`, SGLang's DSA indexer: its top-k transform reads ks / ke), so the kernel need not
  write them and the check reads only the windows (`decode`).

A shape whose rows exceed its sequence's tokens runs as many rows as there are tokens. SGLang keeps one call's logits
under 2 GiB (`mqa_logits_utils.MQA_LOGITS_MAX_BYTES_ROCM`), vLLM under 512 MiB.

The entry allocates the logits (`[M, N]`, a view of rows padded to 256 columns) and returns them, as production uses
it; the adapter stores the returned tensor as the output.
"""

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
#: fp32 elements of the reference's per-chunk score tensor.
CHUNK = 1 << 27


def problem(shape):
    keys = max(1, int(shape["N"]))
    pool = max(1, int(shape.get("P", 1)))
    tokens = keys * pool
    rows = min(max(1, int(shape["M"])), tokens)
    after = min(max(0, int(shape.get("T", rows)) - rows), tokens - rows)
    two = int(shape.get("W", 1)) == 2 and rows >= 2 and keys - keys // 2 >= rows - rows // 2 and keys // 2 >= rows // 2
    return {"rows": rows, "keys": keys, "heads": 32 * (2 if int(shape.get("H32", 1)) >= 2 else 1),
            "head": 64 * (2 if int(shape.get("D64", 2)) >= 2 else 1), "two": two, "pool": pool, "after": after,
            "caller_masks": int(shape.get("C", 1)) == 2}


def output_specs(shape):
    p = problem(shape)
    return {"logits": ((p["rows"], p["keys"]), torch.float32)}


def _ends(rows, keys, pool, after, device):
    """Each of `rows` rows' window end over a sequence of `keys` keys (`keys * pool` tokens), the rows the last ones
    before `after` more rows of the extend: causal to its own token, over pooled keys."""
    token = torch.arange(rows, device=device) + (keys * pool - after - rows)  # each row's token, 0-based
    return torch.div(token + 1, pool, rounding_mode="floor").clamp(min=0, max=keys)


def windows(p, device):
    """Each row's [ks, ke)."""
    M, N, pool, after = p["rows"], p["keys"], p["pool"], p["after"]
    if not p["two"]:
        return torch.zeros(M, dtype=torch.int32, device=device), _ends(M, N, pool, after, device).to(torch.int32)
    ma, na = M // 2, N // 2
    first = _ends(ma, na, pool, 0, device)
    second = _ends(M - ma, N - na, pool, after, device) + na
    ks = torch.cat([torch.zeros(ma, dtype=torch.int64, device=device),
                    torch.full((M - ma,), na, dtype=torch.int64, device=device)])
    return ks.to(torch.int32), torch.cat([first, second]).to(torch.int32)


def make_inputs(shape, seed, device):
    """One GPU MODE-style draw (D11, F2): standard-normal queries, keys and head weights; the queries are clamped to
    fp8 e4m3fn and each key is quantized to fp8 under an fp32 scale (aiter's op test's data)."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    M, N, H, D = p["rows"], p["keys"], p["heads"], p["head"]
    q = torch.randn(M, H, D, generator=gen, device=device)
    k = torch.randn(N, D, generator=gen, device=device)
    w = torch.randn(M, H, generator=gen, device=device)
    q = q.clamp(-FP8_MAX, FP8_MAX).to(FP8)
    scale = (k.abs().amax(dim=1).clamp(min=1e-4) / FP8_MAX).float()
    kv = (k / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    ks, ke = windows(p, device)
    return {"q": q, "kv": kv, "kv_scales": scale, "weights": w.float().contiguous(), "ks": ks, "ke": ke}


def _logits(inputs, p, dtype):
    """The logits in `dtype`, chunked over rows: every key up to the last window's end scored, then masked to each
    row's window (the keys past every window are -inf without being scored)."""
    M, N, H = p["rows"], p["keys"], p["heads"]
    end = max(1, min(N, int(inputs["ke"].max())))
    k = inputs["kv"][:end].to(dtype) * inputs["kv_scales"][:end].to(dtype)[:, None]
    out = torch.full((M, N), float("-inf"), dtype=dtype, device=k.device)
    cols = torch.arange(end, device=k.device)
    step = max(1, CHUNK // (H * end))
    for first in range(0, M, step):
        last = min(M, first + step)
        score = torch.einsum("mhd,nd->mhn", inputs["q"][first:last].to(dtype), k).relu_()
        block = torch.einsum("mhn,mh->mn", score, inputs["weights"][first:last].to(dtype))
        ks, ke = inputs["ks"][first:last, None], inputs["ke"][first:last, None]
        out[first:last, :end] = block.masked_fill_((cols[None, :] < ks) | (cols[None, :] >= ke), float("-inf"))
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
    return {"logits": _logits(inputs, problem(shape), REF)}


def check(name, got, ref, tolerance, inputs, shape):
    """Per element `|out - ref| <= t F_i G_j`: `F_i = sum_h |w[i, h]| |q[i, h]|` and `G_j = scale[j] |k[j]|`
    (Euclidean norms), which bound every head's term of the logit, `|w scale q . k| <= |w| |q| scale |k|`
    (Cauchy-Schwarz); `t` in task.json. The bound is separable, so it is applied in row blocks and the comparison
    never materializes a [rows, keys] bound. Both sides are -inf outside every row's window (the reference and
    `decode`), which the harness has already checked element for element."""
    rows = (inputs["weights"].to(torch.float64).abs()
            * inputs["q"].to(torch.float64).norm(dim=-1)).sum(dim=1)
    cols = inputs["kv_scales"].to(torch.float64) * inputs["kv"].to(torch.float64).norm(dim=-1)
    step = max(1, (1 << 26) // max(1, int(ref.shape[1])))
    worst, bad, first = 0.0, 0, None
    for r0 in range(0, int(ref.shape[0]), step):
        r1 = min(int(ref.shape[0]), r0 + step)
        # each row block's difference is cast here: a whole [rows, keys] fp64 copy is 54 GiB at 32,768 x 206,600
        diff = (got[r0:r1].to(torch.float64) - ref[r0:r1].to(torch.float64)).abs()
        diff = diff.masked_fill(~torch.isfinite(ref[r0:r1]), 0.0)
        limit = float(tolerance) * rows[r0:r1, None] * cols[None, :]
        over = diff > limit
        count = int(over.sum())
        if count:
            ri = int(over.any(dim=1).nonzero()[0])
            if first is None:
                first = (r0 + ri, int(over[ri].nonzero()[0]))
            bad += count
        worst = max(worst, float((diff / limit.clamp_min(torch.finfo(torch.float64).tiny)).max()))
    if bad:
        return {"ok": False, "reason": f"{bad} of {ref.numel()} elements outside the bound; first at row {first[0]}, "
                                        f"column {first[1]}", "worst": worst}
    return {"ok": True, "reason": "", "worst": worst}


#: The logits a caller masks itself (`C` 2, clean_logits=False): what the kernel leaves outside the windows is not the
#: kernel's to write, so the check reads the logits as the caller does, -inf outside every row's window.
DECODED_OUTPUTS = ("logits",)


def decode(name, stored, index, outputs, inputs, shape):
    """The logits as the caller reads them: as stored where the kernel masks them (`C` 1); where the caller does (`C`
    2), -inf outside each row's window (SGLang's top-k transform reads only `[ks, ke)`), whole or at the sampled flat
    positions."""
    p = problem(shape)
    if not p["caller_masks"]:
        return stored, index
    device = inputs["ks"].device
    values = stored.to(device)
    if index is None:
        cols = torch.arange(p["keys"], device=device)
        outside = (cols[None, :] < inputs["ks"][:, None].long()) | (cols[None, :] >= inputs["ke"][:, None].long())
        return values.view(p["rows"], p["keys"]).masked_fill(outside, float("-inf")), None
    flat = index.to(device).long()
    row, col = flat // p["keys"], flat % p["keys"]
    outside = (col < inputs["ks"].long()[row]) | (col >= inputs["ke"].long()[row])
    return values.masked_fill(outside, float("-inf")), index


def torch_eager(inputs, outputs, shape):
    outputs["logits"].copy_(_logits(inputs, problem(shape), torch.float32))


def prepare(shape, inputs, outputs, launch=None):
    """The entry with production's clean_logits; production's baseline names the kernel variant (`variant`), the best
    point of the stock's own sweep, else the entry picks it from the shape."""
    from kernels.aiter.fp8_mqa_logits_kernels import flydsl_fp8_mqa_logits

    variant = (launch or {}).get("variant")
    return flydsl_fp8_mqa_logits, not problem(shape)["caller_masks"], variant


def run(prepared, inputs, outputs, shape):
    entry, clean, variant = prepared
    outputs["logits"] = entry(inputs["q"], inputs["kv"], inputs["kv_scales"], inputs["weights"], inputs["ks"],
                              inputs["ke"], clean_logits=clean, variant=variant)


def external_aiter_gluon_fp8_mqa_logits(shape, inputs, outputs, kv_scales_2d=False):
    """Production's kernel: aiter's `fp8_mqa_logits` (`aiter/ops/triton/attention/fp8_mqa_logits.py`), which on gfx950
    with Triton 3.6 or newer launches the Gluon `_gluon_fp8_mqa_logits_kernel`, from the external environment's aiter
    at the configuration's pin and its Triton; called as the engine calls it: SGLang's indexers with their
    clean_logits (False for the DSA indexer, True for GLM-5.3-Flash's k-pool) and one scale per key, vLLM v0.29.0's
    `rocm_fp8_mqa_logits` with aiter's default (True) and the scales as `[N, 1]` (`kv_scales_2d`)."""
    from aiter.ops.triton.attention.fp8_mqa_logits import fp8_mqa_logits

    clean = not problem(shape)["caller_masks"]

    def call(inputs, outputs):
        scales = inputs["kv_scales"].view(-1, 1) if kv_scales_2d else inputs["kv_scales"]
        outputs["logits"] = fp8_mqa_logits(inputs["q"], inputs["kv"], scales, inputs["weights"], inputs["ks"],
                                           inputs["ke"], clean_logits=clean)

    return call
