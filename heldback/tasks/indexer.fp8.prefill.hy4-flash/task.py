"""Flybench task: the Hy4-flash compressed indexer's scorer, fp8 MQA logits over the pooled index keys (prefill).

Hy4-flash (tencent/Hy4-flash, vLLM TP8 + DFly 5, the recipe's nightly image 1dd7481d, --max-model-len 8192) runs a DSA
indexer on its 12 sparse-attention layers: `FlashCompressedIndexer` pools every 4 tokens into one index key,
quantizes the pooled keys and the queries to fp8 e4m3fn under a power-of-two (e8m0) scale, and scores a step's rows
against the request's pooled keys: `logits[r, j] = sum_h w[r, h] relu(scale_j q[r, h] . k_j)`, with fp8 e4m3fn
operands, one fp32 scale per key and fp32 head weights (the module folds the query scale and the 1/sqrt(16*128) factor
into `w`). The engine's call is paged (`rocm_fp8_paged_mqa_logits`, block-flat NORMAL cache, 64-key pages); the task
hands the same operands to the candidate as the dense matrix production stores in those pages, and its production
side stages the pages and calls production's kernel.

Starting code: aiter's `flydsl_fp8_mqa_logits` (aiter main 7a8a0a37, the release's pin; FlyDSL 0.5.5), its own
drop-in replacement for the engines' fp8 MQA logits, unchanged under `kernels/aiter/` (stock patch
aiter-flydsl-7a8a0a37). It supports 16 heads of 128 (a power of two and a multiple of MFMA's 16) and per-row windows,
so it computes exactly this op. A winning patch is an adoption of the pooled-indexer layout to production's paged
call; the top-k stage after the scorer is not part of this task.

Shapes: one request, T = the deployment's 8192-token maximum context, the call holds the request's last M prefill rows
(row i's position is T - M + i, so its window is [0, max(1, position // 4))); N = 2048 pooled keys is the
deployment's maximum (T / 4). M = 6, 12 and 24 are the deployment's token counts at its three graph points; M = 8192
is its chunked-prefill size. Every shape runs eagerly (prefill).

Trusted task layer: inputs, the fp32 reference, the bound, the adapter and production's kernel (the bar).
"""

import torch

#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
HEADS, DIM, RATIO, PAGE = 16, 128, 4, 64
#: The deployment's 8192-token maximum context / compress ratio 4, and its --max-model-len.
KEYS = 2048
MAX_TOKENS = 8192
#: The index pool's pages (the deployment's cache is 59,016; one request needs KEYS // PAGE).
POOL = KEYS // PAGE


def problem(shape):
    rows = max(1, int(shape["M"]))
    total = min(MAX_TOKENS, max(rows, int(shape.get("T", MAX_TOKENS))))
    positions = [total - rows + i for i in range(rows)]
    ends = [max(1, position // RATIO) for position in positions]
    return {"rows": rows, "keys": int(shape.get("N", KEYS)), "positions": positions, "ends": ends,
            "width": int(shape.get("N", KEYS))}


def output_specs(shape):
    p = problem(shape)
    return {"logits": ((p["rows"], p["width"]), torch.float32)}


def _e8m0_scale(x):
    """The indexer's fwht_quantize scale: 2**ceil(log2(amax / 448)), amax floored at 1e-4."""
    amax = x.abs().amax(dim=-1).clamp_min(1e-4)
    return torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))


def make_inputs(shape, seed, device):
    """One GPU MODE-style draw (D11, F2): standard-normal queries, keys and head weights, quantized to fp8 e4m3fn under
    the indexer's power-of-two per-vector scales (queries per (row, head), keys per key)."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    rows, keys = p["rows"], p["keys"]
    qf = torch.randn(rows, HEADS, DIM, generator=gen, device=device)
    q_scale = _e8m0_scale(qf)
    q = (qf / q_scale[:, :, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    kf = torch.randn(keys, DIM, generator=gen, device=device)
    k_scale = _e8m0_scale(kf)
    kv = (kf / k_scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    head_weight = torch.randn(rows, HEADS, generator=gen, device=device)
    ends = torch.tensor(p["ends"], dtype=torch.int32, device=device)
    return {"q": q.contiguous(), "kv": kv.contiguous(), "kv_scales": k_scale.float().contiguous(),
            "q_scale": q_scale.float().contiguous(),
            "weights": (head_weight * (HEADS ** -0.5 * DIM ** -0.5) * q_scale).float().contiguous(),
            "ks": torch.zeros(rows, dtype=torch.int32, device=device), "ke": ends}


def _logits(inputs, p, dtype):
    """The logits in `dtype`: every row scored against its keys, -inf outside [ks, ke)."""
    rows, keys, heads = p["rows"], p["keys"], HEADS
    q = inputs["q"].to(dtype) * inputs["q_scale"].to(dtype)[:, :, None]
    k = inputs["kv"].to(dtype) * inputs["kv_scales"].to(dtype)[:, None]
    out = torch.full((rows, keys), float("-inf"), dtype=dtype, device=k.device)
    step = max(1, (1 << 26) // max(1, keys * heads))
    cols = torch.arange(keys, device=k.device)
    for first in range(0, rows, step):
        last = min(rows, first + step)
        score = torch.einsum("rhd,kd->rhk", q[first:last], k).relu_()
        block = torch.einsum("rhk,rh->rk", score, inputs["weights"][first:last].to(dtype))
        inside = (cols[None, :] >= inputs["ks"][first:last, None].long()) & \
                 (cols[None, :] < inputs["ke"][first:last, None].long())
        out[first:last] = block.masked_fill(~inside, float("-inf"))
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
    """Per element `|out - ref| <= t F_r G_j`: `F_r = sum_h |w[r, h]| |q[r, h]|` and `G_j = scale_j |k_j|` (Euclidean
    norms), which bound every head's term, `|w scale q . k| <= |w| |q| scale |k|` (Cauchy-Schwarz); `t` in task.json.
    The bound is separable, so it is applied in row blocks; both sides are -inf outside the windows."""
    p = problem(shape)
    q = inputs["q"].to(torch.float64) * inputs["q_scale"].to(torch.float64)[:, :, None]
    rows = (inputs["weights"].to(torch.float64).abs() * q.norm(dim=-1)).sum(dim=1)
    cols = inputs["kv_scales"].to(torch.float64) * inputs["kv"].to(torch.float64).norm(dim=-1)
    diff = (got - ref).abs().masked_fill(~torch.isfinite(ref), 0.0)
    step = max(1, (1 << 26) // max(1, int(ref.shape[1])))
    worst, bad, first = 0.0, 0, None
    for r0 in range(0, int(ref.shape[0]), step):
        r1 = min(int(ref.shape[0]), r0 + step)
        limit = float(tolerance) * rows[r0:r1, None] * cols[None, :]
        over = diff[r0:r1] > limit
        count = int(over.sum())
        if count:
            ri = int(over.any(dim=1).nonzero()[0])
            if first is None:
                first = (r0 + ri, int(over[ri].nonzero()[0]))
            bad += count
        worst = max(worst, float((diff[r0:r1] / limit.clamp_min(torch.finfo(torch.float64).tiny)).max()))
    if bad:
        return {"ok": False, "reason": f"{bad} of {ref.numel()} elements outside the bound; first at row {first[0]}, "
                                        f"column {first[1]}", "worst": worst}
    return {"ok": True, "reason": "", "worst": worst}


#: The logits a caller reads over [0, ke): what the kernel leaves outside the windows is not the kernel's to write, so
#: the check reads the row as the caller does, -inf outside it (production's workspace holds stale bytes there).
DECODED_OUTPUTS = ("logits",)


def decode(name, stored, index, outputs, inputs, shape):
    """The logits as the caller reads them: -inf outside each row's window."""
    p = problem(shape)
    device = inputs["q"].device
    values = stored.to(device)
    if index is None:
        cols = torch.arange(p["keys"], device=device)
        outside = (cols[None, :] < inputs["ks"].long()[:, None]) | (cols[None, :] >= inputs["ke"].long()[:, None])
        return values.view(p["rows"], p["keys"]).masked_fill(outside, float("-inf")), None
    flat = index.to(device).long()
    row, col = flat // p["keys"], flat % p["keys"]
    outside = (col < inputs["ks"].long()[row]) | (col >= inputs["ke"].long()[row])
    return values.masked_fill(outside, float("-inf")), index


def torch_eager(inputs, outputs, shape):
    outputs["logits"].copy_(_logits(inputs, problem(shape), torch.float32))


def prepare(shape, inputs, outputs, launch=None):
    """The starting code's own entry: aiter's `flydsl_fp8_mqa_logits` at its default launch and variant."""
    from kernels.aiter.fp8_mqa_logits_kernels import flydsl_fp8_mqa_logits

    return flydsl_fp8_mqa_logits


def run(prepared, inputs, outputs, shape):
    outputs["logits"] = prepared(inputs["q"], inputs["kv"], inputs["kv_scales"], inputs["weights"], inputs["ks"],
                                 inputs["ke"], clean_logits=True)


class _Held:
    def __init__(self, call):
        self.call, self.results = call, []

    def __call__(self, inputs, outputs):
        result = self.call(inputs, outputs)
        for i, (held, _) in enumerate(self.results):  # a repeated call on the same outputs replaces its result
            if held is outputs:
                self.results[i] = (outputs, result)
                return
        self.results.append((outputs, result))

    def take(self, outputs):
        return self._pop(outputs)

    def _pop(self, outputs):
        """The result of the call that was given `outputs` (matched by identity: a freed dict's id can be reused)."""
        i = next(i for i, (held, _) in enumerate(self.results) if held is outputs)
        return self.results.pop(i)[1]


def post_call(prepared, inputs, outputs, shape):
    """An external side whose production call returns a new logits tensor leaves it on the callable; it is copied into
    the output here, outside the timed window. The candidate writes the output in place."""
    take = getattr(prepared, "take", None)
    if take is not None:
        got = take(outputs)
        outputs["logits"] = got.to(outputs["logits"].device)


def external_vllm_fp8_paged_mqa_logits(shape, inputs, outputs):
    """Production's kernel: vLLM 0.34.1rc1.dev100 (nightly 1dd7481d, the Hy4 recipe's image) runs
    `FlashCompressedIndexer`'s scorer as `vllm.v1.attention.ops.rocm_aiter_mla_sparse.rocm_fp8_paged_mqa_logits`; with
    `cache_layout="NORMAL"` on gfx950 that is `rocm_fp8_paged_mqa_logits_triton` and its
    `_fp8_paged_mqa_logits_decode_kernel`. The environment carries vLLM's file byte for byte at its pin
    (sha256 3ea665ac..., in the environment's components) with the engine's imports stubbed and the release's cp312
    Triton 3.8.0. Staging lays the dense operands into the engine's block-flat pages (outside the timed call), as the
    module's `write_pool` does, and preallocates the logits workspace vLLM's workspace manager keeps."""
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_fp8_paged_mqa_logits
    from vllm.v1.worker.workspace import set_workspace

    p = problem(shape)

    def stage(inputs):
        rows, keys = p["rows"], p["keys"]
        pages = -(-keys // PAGE)
        flat = torch.empty(pages, PAGE * (DIM + 4), dtype=torch.uint8, device=inputs["q"].device)
        flat[:, : PAGE * DIM] = inputs["kv"].view(torch.uint8).view(pages, PAGE * DIM)
        flat[:, PAGE * DIM:] = inputs["kv_scales"].view(torch.uint8).view(pages, PAGE * 4)
        cache = flat.view(pages, PAGE, 1, DIM + 4)
        table = torch.arange(pages, dtype=torch.int32, device=inputs["q"].device)[None, :].repeat(rows, 1).contiguous()
        lens = inputs["ke"].view(-1, 1).contiguous()
        scratch = torch.zeros(1, dtype=torch.uint8, device=inputs["q"].device)
        logits = torch.full((rows, keys), float("-inf"), dtype=torch.float32, device=inputs["q"].device)
        set_workspace((scratch, logits))
        return {**inputs, "cache": cache, "table": table, "lens": lens, "logits": logits}

    def call(staged, outputs):
        return rocm_fp8_paged_mqa_logits(staged["q"].view(p["rows"], 1, HEADS, DIM), staged["cache"],
                                         staged["weights"], staged["lens"], staged["table"], None, p["keys"],
                                         cache_layout="NORMAL")

    return stage, _Held(call)
