"""FlyDSL bench task: target-verify attention over an fp8 e4m3 paged KV cache (8 query rows a request, GQA 8, head 64),
fused with the attention output's per-head RMSNorm (no weight) and sigmoid gate, bf16 out.

Stock: `kernels/attention/paged_attn_norm_gate.py::paged_attn_norm_gate`, which the stock patch adds: SGLang main's
FlyDSL verify kernel (`kernels/attention/muse_verify_flydsl.py`, ported) and a bench-written FlyDSL merge + norm + gate.
The served case is Muse Spark Open under SGLang on MI355X (InferenceX agentic recipe, DFLASH 8: each step verifies 8
tokens a request): every attention layer's verify call, its split-KV merge deferred into the o-norm + o-gate kernel
(`verify_reduce_norm_gate`), over the fp8 e4m3 KV cache (scale 1); 16 full layers (NoPE, causal) and 46 sliding layers
(2047 keys). TP8 (16 query / 2 KV heads a rank, page 16) and TP4 (32 / 4, page 128).

Trusted task layer: inputs, the fp32 reference, the PyTorch eager baseline, the adapter and production's calls as the
external baseline. Shape keys: `M` requests in flight, `P` the requests SGLang's CUDA graph pads the step with (context 1
on the pool's padding page 0, as SGLang fills a padded slot), `N` the longest pre-verify context (tokens before the 8
verify tokens), `V` fixed (1) or varied (2) contexts, `G` KV heads (8 query heads each), `B` page size code (page =
8 * 2^B tokens: 1 -> 16, 4 -> 128), `W` keys in a sliding window (0 or absent: full causal; Muse's sliding layers 2047);
`dtype` the cache's (fp8). A shape is long-ctx when its last row attends more than 16,384 keys.

Contexts are derived (Muse Spark Open has no context capture): GLM-5.3's served request lengths (p10 / p50 / p90 =
29,800 / 106,960 / 206,600 tokens) under Muse's batching (the recipes' CUDA-graph batches, SGLang's 1,048,576-token
window). A varied batch (`V` 2) draws each request's context from that distribution, capped at `N` (`traffic_lengths`: a
log-normal through the three quantiles); a batch whose longest context is at most 16,384 tokens (the decode scenario's
full layers) draws log-uniformly in [N / 16, N] instead. The first request is at `N`.
"""

import math

import torch

#: The dtype the task layer's float draws and reference math name (D11: fp32).
REF = torch.float32

VERIFY = 8
HEAD_DIM = 64
#: SGLang's softmax scale (head_dim ** -0.5); the model's 5.473 query temperature is already in q.
SCALE = 0.125
Q_TEMPERATURE = 5.4730064863875
EPS = 1e-5
#: Free pages between a request's own, as the allocator leaves them: one per this many used pages.
FREE_EVERY = 8
CONTEXT_P10, CONTEXT_P50, CONTEXT_P90 = 29800, 106960, 206600
Z90 = 1.2815515655446004
#: the norm's sqrt(eps), as heads that park their attention on near-zero values do; the norm's eps shapes their output.


#: Muse Spark's sliding window: a row sees its own key and the 2046 before it (SGLang's window tuple (2046, 0)).
WINDOW = 2047
#: Attended keys above which a shape is long-ctx.
LONG_KEYS = 16384


def problem(shape):
    real, pad = max(int(shape["M"]), 1), max(int(shape.get("P", 0)), 0)
    kv_heads = int(shape["G"])
    return {"real": real, "pad": pad, "batch": real + pad, "ctx": max(int(shape["N"]), 1),
            "varlen": int(shape.get("V", 1)) == 2, "heads": 8 * kv_heads, "kv_heads": kv_heads,
            "page": 8 << int(shape["B"]), "window": max(int(shape.get("W", 0)), 0), "rows": (real + pad) * VERIFY}


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["rows"], p["heads"] * HEAD_DIM), torch.bfloat16)}


def traffic_lengths(count, longest, generator, device):
    """`count` contexts: from the borrowed request lengths (log-normal about the p50, its lower half's sigma fitted to the
    p10 and its upper half's to the p90), in [1, longest]; a batch of short requests (longest + 8 <= LONG_KEYS) draws
    log-uniformly in [longest / 16, longest]. The first one is at `longest`."""
    if longest + VERIFY <= LONG_KEYS:
        lo = math.log(max(1.0, longest / 16))
        u = torch.randn(count, generator=generator, device=device, dtype=REF)
        ctx = torch.exp(lo + u * (math.log(longest) - lo))
    else:
        z = torch.randn(count, generator=generator, device=device, dtype=REF)
        low = math.log(CONTEXT_P50 / CONTEXT_P10) / Z90
        high = math.log(CONTEXT_P90 / CONTEXT_P50) / Z90
        ctx = torch.exp(math.log(CONTEXT_P50) + z * torch.where(z < 0, low, high))
    lengths = ctx.round().clamp(min=1, max=longest).to(torch.int64)
    lengths[0] = longest
    return lengths


def _first_key(ctx, window):
    """The first position any of a request's 8 rows can see (row 0 sits at position ctx)."""
    return 0 if not window else max(0, ctx - window + 1)


def _rms_normalize(x):
    return x / x.float().square().mean(-1, keepdim=True).add(1e-6).sqrt()


def make_inputs(shape, seed, device):
    """A paged pool (page 0 is the padding page), each request's pages scattered over it, one free page in FREE_EVERY
    used ones. A full layer's request holds the pages of all its positions; a sliding layer's only those its window can
    reach (its table's earlier entries name page 0, as a sliding pool's freed slots do). q is the model's: per-head RMS
    1 times the 5.473 temperature; K per-head RMS 1 (the model's k-norm); both through the fp8 cache with scale 1. The
    gate is drawn standard normal."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    R, Bt, page, G, H, W = (p[k] for k in ("real", "batch", "page", "kv_heads", "heads", "window"))
    if p["varlen"]:
        ctx = traffic_lengths(R, p["ctx"], gen, device)
    else:
        ctx = torch.full((R,), p["ctx"], dtype=torch.int64, device=device)
    ctx = torch.cat([ctx, torch.ones(Bt - R, dtype=torch.int64, device=device)])
    seqused = ctx + VERIFY
    width = -(-int(seqused.max()) // page)
    first_page = [(_first_key(int(c), W) // page) if b < R else 0 for b, c in enumerate(ctx.tolist())]
    counts = [(-(-int(s) // page) - f) if b < R else 0 for b, (s, f) in enumerate(zip(seqused.tolist(), first_page))]
    used = sum(counts)
    pool = 1 + used + used // FREE_EVERY + 1
    ids = (1 + torch.randperm(pool - 1, generator=gen, device=device)[:used]).to(torch.int32)
    table = torch.zeros(Bt, width, dtype=torch.int32, device=device)
    at = 0
    for b in range(R):
        table[b, first_page[b]:first_page[b] + counts[b]] = ids[at:at + counts[b]]
        at += counts[b]
    T = Bt * VERIFY
    q = torch.randn(T, H, HEAD_DIM, generator=gen, device=device)
    q = (_rms_normalize(q) * Q_TEMPERATURE).to(torch.bfloat16)
    k_cache = torch.empty(pool, page, G, HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    v_cache = torch.empty_like(k_cache)
    step = max(1, (1 << 24) // (page * G * HEAD_DIM))
    for first in range(0, pool, step):
        n = min(step, pool - first)
        k = torch.randn(n, page, G, HEAD_DIM, generator=gen, device=device)
        v = torch.randn(n, page, G, HEAD_DIM, generator=gen, device=device)
        k_cache[first:first + n] = _rms_normalize(k).to(torch.float8_e4m3fn)
        v_cache[first:first + n] = v.to(torch.float8_e4m3fn)
    gate = torch.randn(T, H * HEAD_DIM, generator=gen, device=device).to(torch.bfloat16)
    return {"q": q.contiguous(), "k_cache": k_cache, "v_cache": v_cache, "block_table": table,
            "seqused_k": seqused, "gate": gate}


def _keys(inputs, b, lo, hi, dtype):
    """K and V of request b's positions lo .. hi - 1: [n, G, 64] each."""
    page = inputs["k_cache"].shape[1]
    pos = torch.arange(lo, hi, device=inputs["q"].device)
    pages = inputs["block_table"][b, pos // page].long()
    rows = pos % page
    return inputs["k_cache"][pages, rows].to(dtype), inputs["v_cache"][pages, rows].to(dtype)


def _attention(inputs, shape, dtype, chunk=32768):
    """o [T, H, 64]: row i of request b at position p = seqused - 8 + i sees keys 0 .. p (full layer) or p - W + 1 .. p
    (sliding layer), one KV head per 8 query heads, scale 0.125; keys in chunks with a running softmax."""
    p = problem(shape)
    G, W = p["kv_heads"], p["window"]
    q_all = inputs["q"].to(dtype)
    out = torch.empty(p["rows"], p["heads"], HEAD_DIM, dtype=dtype, device=q_all.device)
    seqused = inputs["seqused_k"].tolist()
    for b in range(p["batch"]):
        s = int(seqused[b])
        ctx = s - VERIFY
        lo = _first_key(ctx, W)
        q = q_all[b * VERIFY:(b + 1) * VERIFY].view(VERIFY, G, 8, HEAD_DIM)
        position = ctx + torch.arange(VERIFY, device=q.device)
        m = torch.full((VERIFY, G, 8), -math.inf, dtype=dtype, device=q.device)
        den = torch.zeros(VERIFY, G, 8, dtype=dtype, device=q.device)
        acc = torch.zeros(VERIFY, G, 8, HEAD_DIM, dtype=dtype, device=q.device)
        for start in range(lo, s, chunk):
            stop = min(s, start + chunk)
            k, v = _keys(inputs, b, start, stop, dtype)
            key = torch.arange(start, stop, device=q.device)
            visible = key[None, :] <= position[:, None]
            if W:
                visible &= key[None, :] > position[:, None] - W
            logits = torch.einsum("igjd,ngd->igjn", q, k) * SCALE
            logits = logits.masked_fill(~visible[:, None, None, :], -math.inf)
            m_new = torch.maximum(m, logits.amax(-1))
            alpha = torch.exp(m - m_new)
            w = torch.exp(logits - m_new[..., None])
            den = den * alpha + w.sum(-1)
            acc = acc * alpha[..., None] + torch.einsum("igjn,ngd->igjd", w, v)
            m = m_new
        out[b * VERIFY:(b + 1) * VERIFY] = (acc / den[..., None]).view(VERIFY, p["heads"], HEAD_DIM)
    return out


def _norm_gate(o, gate, dtype):
    o = o.to(dtype)
    y = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + EPS)
    return (y.reshape(o.shape[0], -1) * torch.sigmoid(gate.to(dtype)))


def reference(inputs, shape):
    return {"out": _norm_gate(_attention(inputs, shape, torch.float32), inputs["gate"], torch.float32)}


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_norm_gate(_attention(inputs, shape, torch.float32), inputs["gate"], torch.float32))


def prepare(shape, inputs, outputs, launch=None):
    from kernels.attention.paged_attn_norm_gate import compile_paged_attn_norm_gate

    return compile_paged_attn_norm_gate()


def run(prepared, inputs, outputs, shape):
    prepared(outputs["out"], inputs["q"], inputs["k_cache"], inputs["v_cache"], inputs["block_table"],
             inputs["seqused_k"], inputs["gate"], problem(shape)["window"], SCALE, EPS)


def post_call(prepared, inputs, outputs, shape):
    """An external side whose production call leaves its output elsewhere copies it in here, outside the timed
    window (the evaluator runs this hook after every call and after every batched window)."""
    take = getattr(prepared, "take", None)
    if take is not None:
        for name, value in take(outputs).items():
            outputs[name].copy_(value)


class _Held:
    def __init__(self, call, view):
        self.call, self.view, self.results = call, view, []

    def __call__(self, inputs, outputs):
        result = self.call(inputs, outputs)
        for i, (held, _) in enumerate(self.results):  # a repeated call on the same outputs replaces its result
            if held is outputs:
                self.results[i] = (outputs, result)
                return
        self.results.append((outputs, result))

    def take(self, outputs):
        i = next(i for i, (held, _) in enumerate(self.results) if held is outputs)
        return self.view(self.results.pop(i)[1])


def external_sglang_muse_verify(shape, inputs, outputs):
    """SGLang's Muse Spark target verify (sglang c722c0a1 in lmsysorg/sglang-rocm@sha256:d231181d, the InferenceX agentic
    recipe's image): `_muse_verify_attention` (srt/layers/attention/aiter_backend.py:237-345, every Muse verify kernel
    enabled, as the image's defaults leave them) with the merge deferred (`VERIFY_REDUCE_DEFERRAL.requested`), then
    `verify_reduce_norm_gate(state, [T, H * 64], bf16, gate [T, 1, H * 64], 1e-5, None)`
    (srt/rocm_muse_spark/model.py:693-707). Full layers: FlyDSL `gqa_verify_flydsl` (even split) or, from 6 requests at
    2 KV heads and 4 at 4, `gqa_verify_flydsl_balanced` (its plan kernel included, as every layer runs it); sliding
    layers: FlyDSL `swa_verify_flydsl` from 48 requests at 2 KV heads and 16 at 4, else Triton `swa_verify_splitkv` up to
    8 requests, else Triton `gqa_verify_splitkv`. Unit k / v descales, the int64 verify lengths SGLang keeps per graph,
    and the per-layer attention output buffer (only its shape is read when the merge is deferred) are made outside the
    timed window."""
    from sglang.kernels.ops.attention.gqa_verify_splitkv import gqa_verify_splitkv
    from sglang.kernels.ops.attention.muse_verify_balanced import (gqa_verify_flydsl_balanced, swa_verify_flydsl,
                                                                   use_balanced_full, use_flydsl_sliding)
    from sglang.kernels.ops.attention.muse_verify_flydsl import gqa_verify_flydsl
    from sglang.kernels.ops.attention.swa_verify_splitkv import swa_verify_splitkv
    from sglang.kernels.ops.attention.verify_reduce_norm_gate import verify_reduce_norm_gate

    p = problem(shape)
    n, G, H, W, T = p["batch"], p["kv_heads"], p["heads"], p["window"], p["rows"]
    kv_scale = max(1, G // 2)

    def stage(inputs):
        dev = inputs["q"].device
        return {**inputs, "cu": torch.arange(n + 1, dtype=torch.int32, device=dev) * VERIFY,
                "one": torch.ones(1, dtype=torch.float32, device=dev),
                "o": torch.empty(T, H, HEAD_DIM, dtype=torch.bfloat16, device=dev),
                "gate_view": inputs["gate"].view(T, 1, H * HEAD_DIM)}

    def call(staged, outputs):
        q, k, v, o, one = staged["q"], staged["k_cache"], staged["v_cache"], staged["o"], staged["one"]
        seqused, table = staged["seqused_k"], staged["block_table"]
        if W:
            if use_flydsl_sliding(n, G):
                state = swa_verify_flydsl(q, k, v, o, seqused, table, SCALE, one, one, window=W, defer_reduce=True)
            elif n <= 8:
                state = swa_verify_splitkv(q, k, v, o, staged["cu"], VERIFY, seqused, None, SCALE, True, (W - 1, 0),
                                           table, 0.0, None, one, one, num_splits=16 // kv_scale, defer_reduce=True)
            else:
                state = gqa_verify_splitkv(q, k, v, o, staged["cu"], seqused, table, SCALE, W, one, one,
                                           splits=(16 if n <= 16 else 8) // kv_scale, bn=64, num_warps=4, num_stages=2,
                                           defer_reduce=True)
        else:
            verify = gqa_verify_flydsl_balanced if use_balanced_full(n, G) else gqa_verify_flydsl
            state = verify(q, k, v, o, seqused, table, SCALE, one, one, defer_reduce=True)
        return verify_reduce_norm_gate((*state, one), (T, H * HEAD_DIM), torch.bfloat16, staged["gate_view"], EPS,
                                       None)

    return stage, _Held(call, lambda y: {"out": y})


def external_sglang_cookbook_verify(shape, inputs, outputs):
    """The SGLang cookbook's Muse Spark target verify (MI355X mxfp4 recipe, TP4 EP4, page 16, DFLASH 8; image
    lmsysorg/sglang-rocm@sha256:72065dfc): per layer, aiter Triton `unified_attention(q, k, v, out, cu_seqlens_q = 8 i,
    max_seqlen_q 8, seqused_k = seq_lens + 8 (added inside the graph, per layer), max_seqlen_k = table width * page,
    0.125, causal, window (-1, -1) | (2046, 0), table, softcap 0, q_descale None, k / v_descale [1.0], sinks None)`
    (srt/layers/attention/aiter_backend.py:4175-4312; full layers take its 3D split-KV kernel and reduce, sliding layers
    the 2D kernel; no Muse tile patch in this aiter), then the model's o-norm + o-gate, the Triton
    `FusedRMSNormGate.forward_triton` (weightless, eps 1e-5) on the [T, H * 64] output (srt/rocm_muse_spark/
    fused_norm_gate.py; the attention module's call at model.py:466-467). The pre-verify lengths, descales and the
    attention output buffer are made outside the timed window."""
    from aiter.ops.triton.attention.unified_attention import unified_attention
    from sglang.srt.rocm_muse_spark.fused_norm_gate import FusedRMSNormGate

    p = problem(shape)
    n, H, W, T, page = p["batch"], p["heads"], p["window"], p["rows"], p["page"]

    class _WeightlessNorm:  # what the op reads of MuseSpark1xRMSNorm(head_dim, eps=1e-5, has_weight=False)
        eps, hidden_size, has_weight = EPS, HEAD_DIM, False

    norm_gate = FusedRMSNormGate(_WeightlessNorm(), True, HEAD_DIM)

    def stage(inputs):
        dev = inputs["q"].device
        return {**inputs, "seq_lens": inputs["seqused_k"] - VERIFY,
                "cu": torch.arange(n + 1, dtype=torch.int32, device=dev) * VERIFY,
                "one": torch.ones(1, dtype=torch.float32, device=dev),
                "o": torch.empty(T, H, HEAD_DIM, dtype=torch.bfloat16, device=dev),
                "max_kv": int(inputs["block_table"].shape[1]) * page}

    def call(staged, outputs):
        o, one = staged["o"], staged["one"]
        unified_attention(q=staged["q"], k=staged["k_cache"], v=staged["v_cache"], out=o, cu_seqlens_q=staged["cu"],
                          max_seqlen_q=VERIFY, seqused_k=staged["seq_lens"] + VERIFY, max_seqlen_k=staged["max_kv"],
                          softmax_scale=SCALE, causal=True, window_size=(W - 1, 0) if W else (-1, -1),
                          block_table=staged["block_table"], softcap=0, q_descale=None, k_descale=one, v_descale=one,
                          sinks=None)
        return norm_gate.forward(o.view(T, H * HEAD_DIM), staged["gate"])

    return stage, _Held(call, lambda y: {"out": y})


