"""FlyDSL bench task: causal GQA prefill (extend) of a bf16 query over an fp8 e4m3 paged KV cache (GQA 8, head 64), bf16
out.

Stock: `kernels/attention/gqa_bf16_fp8_prefill.py::gqa_bf16_fp8_prefill`, which the stock patch adds (written for this
benchmark: the step's tokens in blocks of 8 run through SGLang main's FlyDSL verify kernel, `muse_verify_flydsl.py`,
ported). The served cases are Muse Spark Open under SGLang on MI355X: the InferenceX agentic recipe's extend steps of
fewer than 256 new tokens (TP8: 16 query / 2 KV heads a rank, page 16; TP4: 32 / 4, page 128) and every extend step of
the SGLang cookbook recipe (TP4, page 16), all on aiter's Triton `unified_attention` with a bf16 query over the fp8 e4m3
cache (scale 1): 16 full layers (causal) and 46 sliding layers (2047 keys).

Trusted task layer: inputs, the fp32 reference, the PyTorch eager baseline, the adapter and production's calls as the
external baseline. Shape keys: `R` requests in the step, `N` new tokens a request, `O` cached tokens before them (0: a
fresh prompt), `V` 2 when requests' prefixes vary (drawn below `O`, the first at `O`), `G` KV heads (8 query heads
each), `B` page size code (page = 8 * 2^B tokens: 1 -> 16, 4 -> 128), `W` keys in a sliding window (0 or absent: full
causal; Muse's sliding layers 2047); `dtype` the cache's (fp8).

Contexts are derived (Muse Spark Open has no capture): new-token counts from short agentic turns up to the recipes'
chunked-prefill sizes, prefixes from GLM-5.3's served request lengths (p10 / p50 / p90 = 29,800 / 106,960 / 206,600).
"""

import math

import torch

#: The dtype the task layer's float draws and reference math name (D11: fp32).
REF = torch.float32

HEAD_DIM = 64
SCALE = 0.125
Q_TEMPERATURE = 5.4730064863875
FP8_MAX = 448.0
FREE_EVERY = 8
CONTEXT_P10, CONTEXT_P50, CONTEXT_P90 = 29800, 106960, 206600
Z90 = 1.2815515655446004


def problem(shape):
    kv_heads = int(shape["G"])
    R, N = max(int(shape.get("R", 1)), 1), max(int(shape["N"]), 1)
    return {"requests": R, "new": N, "prefix": max(int(shape.get("O", 0)), 0), "varlen": int(shape.get("V", 1)) == 2,
            "heads": 8 * kv_heads, "kv_heads": kv_heads, "page": 8 << int(shape["B"]),
            "window": max(int(shape.get("W", 0)), 0), "tokens": R * N}


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["tokens"], p["heads"], HEAD_DIM), torch.bfloat16)}


def prefix_lengths(count, longest, generator, device):
    """`count` cached prefixes, the first at `longest`, the rest from GLM-5.3's served request lengths capped at it."""
    z = torch.randn(count, generator=generator, device=device, dtype=REF)
    low = math.log(CONTEXT_P50 / CONTEXT_P10) / Z90
    high = math.log(CONTEXT_P90 / CONTEXT_P50) / Z90
    ctx = torch.exp(math.log(CONTEXT_P50) + z * torch.where(z < 0, low, high))
    lengths = ctx.round().clamp(min=0, max=longest).to(torch.int64)
    lengths[0] = longest
    return lengths


def _rms_normalize(x):
    return x / x.float().square().mean(-1, keepdim=True).add(1e-6).sqrt()


def _first_key(prefix, window):
    """The first position any new token of a request sees (its first new token sits at position `prefix`)."""
    return 0 if not window else max(0, prefix - window + 1)


def make_inputs(shape, seed, device):
    """A paged pool (page 0 is the padding page), each request's pages scattered over it, one free page in FREE_EVERY
    used ones; a sliding layer's request holds only the pages its window reaches (earlier entries name page 0). q is the
    model's (per-head RMS 1 times the 5.473 temperature), bf16. K per-head RMS 1 (the k-norm), V as drawn, both fp8 with
    scale 1. q and V are drawn standard normal; K is normalized per head."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    R, N, page, G, H, W = (p[k] for k in ("requests", "new", "page", "kv_heads", "heads", "window"))
    prefix = (prefix_lengths(R, p["prefix"], gen, device) if p["varlen"]
              else torch.full((R,), p["prefix"], dtype=torch.int64, device=device))
    seq = prefix + N
    width = -(-int(seq.max()) // page)
    first_page = [_first_key(int(o), W) // page for o in prefix.tolist()]
    counts = [-(-int(s) // page) - f for s, f in zip(seq.tolist(), first_page)]
    used = sum(counts)
    pool = 1 + used + used // FREE_EVERY + 1
    ids = (1 + torch.randperm(pool - 1, generator=gen, device=device)[:used]).to(torch.int32)
    table = torch.zeros(R, width, dtype=torch.int32, device=device)
    at = 0
    for b in range(R):
        table[b, first_page[b]:first_page[b] + counts[b]] = ids[at:at + counts[b]]
        at += counts[b]
    T = R * N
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
    cu = torch.arange(R + 1, dtype=torch.int32, device=device) * N
    return {"q": q.contiguous(), "k_cache": k_cache, "v_cache": v_cache, "cu_seqlens_q": cu, "seq_lens": seq,
            "block_table": table}


def _keys(inputs, b, lo, hi, dtype):
    page = inputs["k_cache"].shape[1]
    pos = torch.arange(lo, hi, device=inputs["q"].device)
    pages = inputs["block_table"][b, pos // page].long()
    return inputs["k_cache"][pages, pos % page].to(dtype), inputs["v_cache"][pages, pos % page].to(dtype)


def _attention(inputs, shape, dtype, chunk=8192, qchunk=2048):
    """o [T, H, 64]: new token i of request b at position p = seq - N + i sees keys 0 .. p (full) or p - W + 1 .. p,
    one KV head per 8 query heads, scale 0.125; a running softmax over key chunks."""
    p = problem(shape)
    G, W, N = p["kv_heads"], p["window"], p["new"]
    q_all = inputs["q"].to(dtype)
    out = torch.empty(p["tokens"], p["heads"], HEAD_DIM, dtype=dtype, device=q_all.device)
    seq = inputs["seq_lens"].tolist()
    for b in range(p["requests"]):
        s = int(seq[b])
        for q0 in range(0, N, qchunk):
            q1 = min(N, q0 + qchunk)
            position = s - N + torch.arange(q0, q1, device=q_all.device)
            lo = _first_key(int(position[0]), W)
            hi = int(position[-1]) + 1
            q = q_all[b * N + q0:b * N + q1].view(q1 - q0, G, 8, HEAD_DIM)
            m = torch.full((q1 - q0, G, 8), -math.inf, dtype=dtype, device=q.device)
            den = torch.zeros(q1 - q0, G, 8, dtype=dtype, device=q.device)
            acc = torch.zeros(q1 - q0, G, 8, HEAD_DIM, dtype=dtype, device=q.device)
            for start in range(lo, hi, chunk):
                stop = min(hi, start + chunk)
                k, v = _keys(inputs, b, start, stop, dtype)
                key = torch.arange(start, stop, device=q.device)
                visible = key[None, :] <= position[:, None]
                if W:
                    visible &= key[None, :] > position[:, None] - W
                logits = torch.einsum("igjd,ngd->igjn", q, k) * SCALE
                logits = logits.masked_fill(~visible[:, None, None, :], -math.inf)
                m_new = torch.maximum(m, logits.amax(-1))
                alpha = torch.exp(m - m_new).nan_to_num(0.0)
                w = torch.exp(logits - m_new[..., None]).nan_to_num(0.0)
                den = den * alpha + w.sum(-1)
                acc = acc * alpha[..., None] + torch.einsum("igjn,ngd->igjd", w, v)
                m = m_new
            out[b * N + q0:b * N + q1] = (acc / den[..., None]).view(q1 - q0, p["heads"], HEAD_DIM)
    return out


def reference(inputs, shape):
    return {"out": _attention(inputs, shape, torch.float32)}


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_attention(inputs, shape, torch.float32))


def prepare(shape, inputs, outputs, launch=None):
    from kernels.attention.gqa_bf16_fp8_prefill import compile_gqa_bf16_fp8_prefill

    return compile_gqa_bf16_fp8_prefill()


def run(prepared, inputs, outputs, shape):
    p = problem(shape)
    prepared(outputs["out"], inputs["q"], inputs["k_cache"], inputs["v_cache"], inputs["cu_seqlens_q"],
             inputs["seq_lens"], inputs["block_table"], p["new"], p["window"], SCALE)


def post_call(prepared, inputs, outputs, shape):
    """Production's calls write the output in place: nothing to copy."""


#: SGLang's Muse unified_attention tile arguments in the InferenceX image (aiter_backend.py:220, 875-887; aiter patch 05):
#: the long-prefill 2D config (it applies from 256 query tokens, so it is inert in the steps this task holds) and the
#: unmasked interior tiles.
MUSE_TILES = {"prefill_2d_config": (128, 4, 2, 128, 2), "unmasked_interior": True}


def _unified(shape, muse_tiles):
    from aiter.ops.triton.attention.unified_attention import unified_attention

    p = problem(shape)
    W, page = p["window"], p["page"]
    extra = MUSE_TILES if muse_tiles else {}

    def stage(inputs):
        return {**inputs, "one": torch.ones(1, dtype=torch.float32, device=inputs["q"].device),
                "max_kv": int(inputs["block_table"].shape[1]) * page}

    def call(staged, outputs):
        unified_attention(q=staged["q"], k=staged["k_cache"], v=staged["v_cache"], out=outputs["out"],
                          cu_seqlens_q=staged["cu_seqlens_q"], seqused_k=staged["seq_lens"], max_seqlen_q=p["new"],
                          max_seqlen_k=staged["max_kv"], softmax_scale=SCALE, causal=True,
                          window_size=(W - 1, 0) if W else (-1, -1), block_table=staged["block_table"], softcap=0,
                          q_descale=None, k_descale=staged["one"], v_descale=staged["one"], sinks=None, **extra)

    return stage, call


def external_sglang_muse_unified(shape, inputs, outputs):
    """SGLang's Muse Spark extend of fewer than 256 tokens (sglang c722c0a1 in lmsysorg/sglang-rocm@sha256:d231181d, the
    InferenceX agentic recipe's image): `_forward_extend_unified` (srt/layers/attention/aiter_backend.py:1540-1682) falls
    through to aiter's Triton `unified_attention(q bf16, k, v, o, cu_seqlens_q, seqused_k = seq_lens (int64),
    max_seqlen_q, max_seqlen_k = table width * page, 0.125, causal, window (-1, -1) | (2046, 0), page table, softcap 0,
    q_descale None, k / v_descale [1.0], sinks None, prefill_2d_config, unmasked_interior)` (aiter 4ad99832 + the Muse
    patch). The unit descales are made outside the timed window."""
    return _unified(shape, True)


def external_sglang_cookbook_unified(shape, inputs, outputs):
    """The SGLang cookbook's Muse Spark extend (MI355X mxfp4 recipe, TP4, page 16; lmsysorg/sglang-rocm@sha256:72065dfc):
    the same `_forward_extend_unified` call with a bf16 query at every step size (no fp8 path, no Muse tile arguments
    in this aiter). The unit descales are made outside the timed window."""
    return _unified(shape, False)


