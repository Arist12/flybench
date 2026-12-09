"""FlyDSL bench task: sparse GQA prefill (Qwen sparse attention, QSA), bf16 query, K/V cache and output.

Stock: aiter's FlyDSL QSA sparse decode (`aiter/ops/flydsl/qsa_sparse_decode.py::flydsl_qsa_sparse_decode` and its
kernels `kernels/qsa/sparse_decode_attn.py` + `sparse_decode_reduce.py`, aiter main 7a8a0a37) under `kernels/aiter/`
(stock patches aiter-flydsl-7a8a0a37 and aiter-flydsl-qsa-decode-7a8a0a37: aiter's files, imports rewritten, plus an
`out=` argument), launched with `num_splits = recommended_num_splits(rows, kv_heads, topk)`. aiter's FlyDSL QSA sparse
prefill (`aiter/ops/flydsl/qsa_sparse_prefill.py`) runs on gfx942 only; the decode entry takes prefill rows as they are
(every row attends its own selection), and is what vLLM runs on prefill rows.

The served case: Qwen4-35B-A3B's 10 QSA layers on MI355X, TP1, in prefill (chunked at 16,384 tokens a step): 16 query
heads over 2 KV heads of 256, every query row attending its own selected positions of its request: the indexer's
top-512 compressed blocks of 4 tokens (all of them while the row sees at most 512 whole blocks), expanded to their
tokens, then the open block's causal tail, -1 padded to 2,051 (aiter's `qsa_expand_block_indices` layout). vLLM (recipe
image vllm-openai-rocm:qwen4, f0b1907a; amd_kernels 9015fa38, FlyDSL 0.5.0) runs amd_kernels' FlyDSL decode on prefill
rows (its FlyDSL prefill declines the served cache's strides); SGLang (cookbook, main 95fd438) runs its Triton
sparse-GQA prefill (over the chunk's own K/V for a fresh prompt, else over K/V packed from the cache).

Trusted task layer: inputs, the reference, the PyTorch eager baseline, the adapter and production's kernels as
the external baselines. Shape keys: `M` query rows, `n` rows a request (its chunk; the requests are M / n rounded up,
the last one holding the rows left over), `L` (optional) the requests' token counts after the step, else `Q` = [lo, hi]:
request b of B takes the lo + (hi - lo) (b + 1/2) / B quantile of the served contexts (`context_quantile`), else (a
drawn correctness shape) every request holds a prefix of O - 1 tokens before its rows, cut to fit the pool; a
request holds at least its rows; row j of a request of L tokens and m rows sits at position L - m + j. `H` query heads, `G` KV heads, `K`
selection width (2,051), `S` cache slots (the pool), `P` the page size a request's slots come in, `C` the deployment
(1 SGLang, 2 vLLM); `dtype` the cache's (bf16).
"""

import math

import torch

D = 256
#: Qwen4's softmax scale: head_dim ** -0.5.
SCALE = 0.0625
#: Compressed blocks the indexer keeps, tokens a block.
BLOCKS, BLOCK = 512, 4
#: Served contexts (p10 / p50 / p90 tokens): GLM-5.3's served requests, borrowed (no Qwen4 context capture).
CONTEXT_P10, CONTEXT_P50, CONTEXT_P90 = 29800, 106960, 206600
Z90 = 1.2815515655446004
#: rows per fp32 block of the reference and per block of the selection
CHUNK_ROWS, SELECT_ROWS = 32, 512


#: InferenceX's agentic workload: the AgentX corpus's prompt lengths at these quantiles (as indexer.fp8.decode states
#: them), used for the InferenceX Qwen3.8 deployment's contexts (shape key `D` 2), capped at its context length.
AGENTX_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90, 0.99)
AGENTX_PROMPT_TOKENS = (32704, 64768, 142016, 310464, 549504, 863488)
CONTEXT_CAP = 262144


def agentx_context(u):
    """The AgentX corpus's prompt length at quantile u (linear between the stated quantiles, clipped to p10..p99),
    capped at the deployment's 262,144-token context."""
    u = min(max(u, AGENTX_QUANTILES[0]), AGENTX_QUANTILES[-1])
    for (u0, v0), (u1, v1) in zip(zip(AGENTX_QUANTILES, AGENTX_PROMPT_TOKENS),
                                  zip(AGENTX_QUANTILES[1:], AGENTX_PROMPT_TOKENS[1:])):
        if u <= u1:
            return min(CONTEXT_CAP, int(round(v0 + (v1 - v0) * (u - u0) / (u1 - u0))))
    return min(CONTEXT_CAP, AGENTX_PROMPT_TOKENS[-1])


def context_quantile(u):
    """The served context (tokens) at quantile u: log-normal through p10 / p50 / p90, each half its own spread."""
    from statistics import NormalDist

    z = NormalDist().inv_cdf(min(max(u, 1e-4), 1 - 1e-4))
    spread = math.log(CONTEXT_P50 / CONTEXT_P10) if z < 0 else math.log(CONTEXT_P90 / CONTEXT_P50)
    return int(round(math.exp(math.log(CONTEXT_P50) + z * spread / Z90)))


#: The K/V cache's storage by the shape's dtype: bf16, or fp8 e4m3fn read with a unit scale (the InferenceX Qwen3.8
#: HiCache points' --kv-cache-dtype fp8_e4m3).
KV_DTYPES = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}


def _gather(cache, slots):
    """cache[slots], for an fp8 cache through its bytes (fp8 indexing is not on every torch build)."""
    if cache.dtype == torch.bfloat16:
        return cache[slots]
    return cache.view(torch.uint8)[slots].view(cache.dtype)


def problem(shape):
    M = max(1, int(shape["M"]))
    n = min(max(1, int(shape.get("n", M))), M)
    B = -(-M // n)
    counts = [n] * (B - 1) + [M - n * (B - 1)]
    if shape.get("L") is not None:
        lens = [int(x) for x in shape["L"]]
        if len(lens) != B:
            raise ValueError(f"{len(lens)} request lengths for {M} rows of {n}")
    elif shape.get("Q") is not None:
        lo, hi = (float(x) for x in shape["Q"])
        quantile = agentx_context if int(shape.get("D", 1)) == 2 else context_quantile
        lens = [quantile(lo + (hi - lo) * (b + 0.5) / B) for b in range(B)]
    else:
        lens = [m + max(0, int(shape.get("O", 1)) - 1) for m in counts]
    lens = [max(x, m) for x, m in zip(lens, counts)]
    P = int(shape.get("P", 64))
    S = int(shape["S"])
    budget = int((S // P - 1 - B) * P * 0.95)
    if shape.get("L") is None and sum(lens) > budget:
        prefix = max(0, (budget - M) // B)
        lens = [min(x, m + prefix) for x, m in zip(lens, counts)]
    if sum(-(-x // P) for x in lens) > S // P - 1:
        raise ValueError(f"shape needs {sum(-(-x // P) for x in lens)} pages, pool has {S // P - 1}")
    return {"rows": M, "per_req": n, "requests": B, "counts": counts, "L": lens, "heads": int(shape.get("H", 16)),
            "kv_heads": int(shape.get("G", 2)), "width": int(shape.get("K", BLOCKS * BLOCK + BLOCK - 1)),
            "slots": S, "page": P, "config": int(shape.get("C", 1))}


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["rows"], p["heads"], D), torch.bfloat16)}


def _expand(groups, seen, width):
    """aiter's `qsa_expand_block_indices` (`_expand_selected_groups`): the row's groups' 4 positions each in columns
    [0, 4 min(whole, 512)), the open block's tail right after, -1 after that."""
    whole = seen // BLOCK
    history_end = whole.clamp(max=groups.shape[1]) * BLOCK
    cols = torch.arange(width, device=groups.device)[None, :]
    group = groups.gather(1, (cols // BLOCK).clamp(max=groups.shape[1] - 1).expand(groups.shape[0], -1))
    history = torch.where((cols < history_end[:, None]) & (group >= 0) & (group < whole[:, None]),
                          group * BLOCK + cols % BLOCK, -1)
    offset = cols - history_end[:, None]
    tail = torch.where((offset >= 0) & (offset < (seen - whole * BLOCK)[:, None]), whole[:, None] * BLOCK + offset, -1)
    return torch.where(cols < history_end[:, None], history, tail).to(torch.int32)


def make_inputs(shape, seed, device):
    """A pool of S slots (zeros where no request lives), in pages of P; each request holds its L tokens on pages
    scattered over the pool, mapped by its `req_to_token` row. Row j of a request of L tokens and m rows sees its first
    L - m + 1 + j tokens (`seq_lens`) and selects, as the indexer does, every whole block while it sees at most 512 of
    them, else the 512 best by a score shared by the request's rows plus a per-row perturbation, expanded as aiter
    expands them. q, K and V are drawn standard normal."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    M, B, H, G, K, S, P = (p[k] for k in ("rows", "requests", "heads", "kv_heads", "width", "slots", "page"))
    group = H // G
    lens, counts = p["L"], p["counts"]
    need = [-(-x // P) for x in lens]
    pages = 1 + torch.randperm(S // P - 1, generator=gen, device=device)[:sum(need)]
    req_to_token = torch.zeros(B, max(lens), dtype=torch.int32, device=device)
    start = 0
    for b in range(B):
        mine = pages[start:start + need[b]]
        start += need[b]
        pos = torch.arange(lens[b], device=device)
        req_to_token[b, :lens[b]] = (mine[pos // P] * P + pos % P).to(torch.int32)
    rows_req = torch.repeat_interleave(torch.arange(B, device=device), torch.tensor(counts, device=device))
    seq_lens = torch.cat([torch.arange(L - m + 1, L + 1, device=device) for L, m in zip(lens, counts)])
    q = torch.randn(M, H, D, generator=gen, device=device)
    k_cache = torch.zeros(S, G, D, dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros(S, G, D, dtype=torch.bfloat16, device=device)
    for b in range(B):
        for t0 in range(0, lens[b], 1 << 16):
            slots = req_to_token[b, t0:min(lens[b], t0 + (1 << 16))].long()
            for cache in (k_cache, v_cache):
                cache[slots] = (torch.randn(slots.numel(), G, D, generator=gen, device=device)).to(
                    torch.bfloat16)
    indices = torch.empty(M, K, dtype=torch.int32, device=device)
    first = 0
    for b in range(B):
        L, m = lens[b], counts[b]
        blocks = L // BLOCK
        score = torch.randn(max(blocks, 1), generator=gen, device=device)
        for r0 in range(first, first + m, SELECT_ROWS):
            r1 = min(first + m, r0 + SELECT_ROWS)
            seen = seq_lens[r0:r1]
            whole = seen // BLOCK
            span = max(int(whole.max()), BLOCKS)
            cols = torch.arange(span, device=device)
            noisy = torch.full((r1 - r0, span), float("-inf"), device=device)
            noisy[:, :min(span, score.numel())] = score[None, :span] + 0.5 * torch.randn(
                r1 - r0, min(span, score.numel()), generator=gen, device=device)
            noisy = noisy.masked_fill(cols[None, :] >= whole[:, None], float("-inf"))
            best = noisy.topk(BLOCKS, dim=1).indices
            groups = torch.where((whole[:, None] <= BLOCKS), cols[None, :BLOCKS].expand(r1 - r0, -1), best)
            groups = torch.where(groups < whole[:, None], groups, -1)
            indices[r0:r1] = _expand(groups, seen, K)
        first += m
    kv_dtype = KV_DTYPES[shape.get("dtype", "bf16")]
    if kv_dtype != torch.bfloat16:
        k_cache, v_cache = k_cache.to(kv_dtype), v_cache.to(kv_dtype)
    return {"q": q.to(torch.bfloat16).contiguous(), "k_cache": k_cache, "v_cache": v_cache,
            "req_to_token": req_to_token, "row_req_pool_indices": rows_req.to(torch.int32), "indices": indices,
            "seq_lens": seq_lens.to(torch.int32)}


def _attention(inputs, shape, dtype):
    """Every row's attention over its listed positions below its seq_len, in blocks of rows."""
    p = problem(shape)
    M, H, G = p["rows"], p["heads"], p["kv_heads"]
    group = H // G
    out = torch.empty((M, H, D), dtype=dtype, device=inputs["q"].device)
    reqs = inputs["row_req_pool_indices"].long()
    for r0 in range(0, M, CHUNK_ROWS):
        r1 = min(M, r0 + CHUNK_ROWS)
        ind = inputs["indices"][r0:r1].long()
        valid = (ind >= 0) & (ind < inputs["seq_lens"][r0:r1, None].long())
        slots = inputs["req_to_token"][reqs[r0:r1, None], ind.clamp(min=0)].long()
        k = _gather(inputs["k_cache"], slots).to(torch.bfloat16)                     # [c, K, G, D]
        v = _gather(inputs["v_cache"], slots).to(torch.bfloat16)
        q = inputs["q"][r0:r1].to(torch.bfloat16).view(r1 - r0, G, group, D)
        logits = torch.einsum("cgqd,ckgd->cgqk", q, k).to(dtype) * SCALE
        logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))
        w = torch.softmax(logits, dim=-1)
        out[r0:r1] = torch.einsum("cgqk,ckgd->cgqd", w.to(torch.bfloat16), v).to(dtype).reshape(r1 - r0, H, D)
    return out


def reference(inputs, shape):
    return {"out": _attention(inputs, shape, torch.float32)}


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_attention(inputs, shape, torch.float32))


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry: aiter's recommended split count for the rows (or `launch["num_splits"]`)."""
    from kernels.aiter import qsa_sparse_decode as mod

    p = problem(shape)
    splits = (launch or {}).get("num_splits") or mod.recommended_num_splits(
        p["rows"], p["kv_heads"], p["width"], inputs["q"].device)
    return mod.compile_qsa_sparse_decode(int(splits))


def run(prepared, inputs, outputs, shape):
    prepared(inputs["q"], inputs["k_cache"], inputs["v_cache"], inputs["req_to_token"],
             inputs["row_req_pool_indices"], inputs["indices"], inputs["seq_lens"], SCALE, out=outputs["out"])


def post_call(prepared, inputs, outputs, shape):
    """An external side whose production call returns a new tensor leaves it on the callable; it is copied into the
    output here, outside the timed window. The candidate writes the output in place."""
    take = getattr(prepared, "take", None)
    if take is not None:
        outputs["out"].copy_(take(outputs))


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


def _paged(inputs, P, G):
    """vLLM's paged cache [blocks, G, P, 512] (K then V per token and KV head, stored token-major as vLLM's hybrid
    allocator lays it out: strides (.., 512, 1024, 1)) holding the same K/V, and the block table of the requests'
    pages."""
    slots = inputs["k_cache"].shape[0]
    blocks = slots // P
    kv = torch.empty((blocks, P, G, 2 * D), dtype=torch.bfloat16, device=inputs["q"].device)
    kv[..., :D] = inputs["k_cache"][:blocks * P].view(blocks, P, G, D)
    kv[..., D:] = inputs["v_cache"][:blocks * P].view(blocks, P, G, D)
    kv = kv.transpose(1, 2)                              # token-major storage, viewed [blocks, G, P, 512]
    return kv, (inputs["req_to_token"][:, ::P] // P).to(torch.int32).contiguous()


def external_vllm_amd_qsa_prefill(shape, inputs, outputs):
    """vLLM's Qwen4 prefill (vllm/vllm-openai-rocm:qwen4, f0b1907a: Inferact/nur 683f0b06, amd_kernels 9015fa38,
    FlyDSL 0.5.0): `Qwen4ExpQSAImpl.forward` zeroes the output, asks amd_kernels' prefill blocker, which declines the
    served cache ("cannot read cache strides (12638208, 512, 1024, 1) in place": the hybrid allocator's 1,088-token
    blocks; capture kcs-1204 qwen4-35b-a3b/vllm server.log:415, and the capture's prefill steps run only
    `sparse_decode_attn_kernel`), so every prefill row goes to `amd_kernels.attention.qsa_sparse_decode_paged(query,
    kv_cache [blocks, 2, page, 512] bf16, logical_indices, block_table, token_to_req, softmax_scale, out)`. The cache
    is re-laid out to vLLM's paged layout in staging (the same K/V, pages of P), outside the timed window."""
    from amd_kernels.attention import qsa_sparse_decode_paged

    p = problem(shape)

    def stage(inputs):
        kv, block_table = _paged(inputs, p["page"], p["kv_heads"])
        return {**inputs, "kv": kv, "block_table": block_table, "o": torch.empty_like(inputs["q"])}

    def call(staged, outputs):
        staged["o"].zero_()
        return qsa_sparse_decode_paged(staged["q"], staged["kv"], staged["indices"], staged["block_table"],
                                       staged["row_req_pool_indices"], softmax_scale=SCALE, out=staged["o"])

    return stage, _Held(call)


def external_sglang_triton_qsa_prefill(shape, inputs, outputs):
    """SGLang's Qwen4 prefill: the published image 13d190d0 (sglang 4cbe4cbf, Triton 3.8.0+git4cff872c) and the
    cookbook pin main 95fd438 (Triton 3.9.0) run the same Python, so one callable serves both environments:
    `QwenSparseAttnBackend.forward_extend` -> for a batch with no
    prefix, `qsa.sparse_attn.sparse_gqa_fwd_interface_triton(q, k, v (the chunk's own [T, 2, 256]), max seq len,
    topk_indices, cu_seqlens_q, 1/16)`; otherwise `pack_qsa_prefill_kv(k_buffer, v_buffer, req_to_token, req_indices,
    cu_k, total_k, max_k)` then `sparse_gqa_fwd_interface_triton_ck(q, packed_k, packed_v, topk_indices, cu_q, cu_k,
    seq_lens, 1/16)` (Triton; it reads the longest chunk on the host). Both return a new [M, 16, 256] tensor. The
    chunk's K/V and the cumulative lengths are made in staging (production has them before the call)."""
    from sglang.srt.layers.attention.qsa.sparse_attn import (pack_qsa_prefill_kv, sparse_gqa_fwd_interface_triton,
                                                             sparse_gqa_fwd_interface_triton_ck)

    p = problem(shape)
    fresh = all(L == m for L, m in zip(p["L"], p["counts"]))

    def stage(inputs):
        device = inputs["q"].device
        cu_q = torch.nn.functional.pad(torch.tensor(p["counts"], device=device).cumsum(0), (1, 0)).to(torch.int32)
        lens = torch.tensor(p["L"], dtype=torch.int32, device=device)
        cu_k = torch.nn.functional.pad(lens.cumsum(0), (1, 0)).to(torch.int32)
        staged = {**inputs, "cu_q": cu_q, "cu_k": cu_k, "lens": lens,
                  "req_indices": torch.arange(p["requests"], dtype=torch.int64, device=device)}
        if fresh:
            slots = torch.cat([inputs["req_to_token"][b, :L] for b, L in enumerate(p["L"])]).long()
            # production hands the chunk's own bf16 K/V (before the cache's store): here the stored values in bf16
            staged["k"] = _gather(inputs["k_cache"], slots).to(torch.bfloat16).contiguous()
            staged["v"] = _gather(inputs["v_cache"], slots).to(torch.bfloat16).contiguous()
        return staged

    def call(staged, outputs):
        if fresh:
            return sparse_gqa_fwd_interface_triton(staged["q"], staged["k"], staged["v"], max(p["L"]),
                                                   staged["indices"], staged["cu_q"], SCALE)
        packed_k, packed_v = pack_qsa_prefill_kv(k=staged["k_cache"], v=staged["v_cache"],
                                                 req_to_token=staged["req_to_token"],
                                                 req_indices=staged["req_indices"], cu_k=staged["cu_k"],
                                                 total_k=sum(p["L"]), max_k=max(p["L"]), output_dtype=torch.bfloat16)
        return sparse_gqa_fwd_interface_triton_ck(staged["q"], packed_k, packed_v, staged["indices"], staged["cu_q"],
                                                  staged["cu_k"], staged["lens"], SCALE)

    return stage, _Held(call)


def external_sglang_cb_triton_qsa_prefill(shape, inputs, outputs):
    """The SGLang cookbook's Qwen3.8-Flash-Next prefill on MI355X (TP8: 3 query / 1 KV heads a rank; image f2e3928c,
    sglang-qwen-next): `QwenSparseAttnBackend.forward_extend` -> for a batch with no prefix,
    `qsa.sparse_attn.sparse_gqa_fwd_interface_triton(q, k, v (the chunk's own), max seq len, topk_indices, cu_seqlens_q,
    1/16)`; otherwise each request's whole context gathered from the pool (`k_buffer.index_select(0,
    req_to_token[r, :L])`, concatenated), then `sparse_gqa_fwd_interface_triton_ck(q, k_cat, v_cat, topk_indices,
    cu_seqlens_q, cu_seqlens_k, seq_lens, 1/16)`. The gathers run inside the call, as in production; the chunk's K/V and
    the cumulative lengths are made in staging."""
    from sglang.srt.layers.attention.qsa.sparse_attn import (sparse_gqa_fwd_interface_triton,
                                                             sparse_gqa_fwd_interface_triton_ck)

    p = problem(shape)
    fresh = all(L == m for L, m in zip(p["L"], p["counts"]))

    def stage(inputs):
        device = inputs["q"].device
        cu_q = torch.nn.functional.pad(torch.tensor(p["counts"], device=device).cumsum(0), (1, 0)).to(torch.int32)
        lens = torch.tensor(p["L"], dtype=torch.int32, device=device)
        cu_k = torch.nn.functional.pad(lens.cumsum(0), (1, 0)).to(torch.int32)
        rows = [inputs["req_to_token"][b, :L].long() for b, L in enumerate(p["L"])]
        staged = {**inputs, "cu_q": cu_q, "cu_k": cu_k, "lens": lens, "rows": rows,
                  "ind": inputs["indices"].to(torch.int32).contiguous()}
        if fresh:
            slots = torch.cat(rows)
            staged["kc"] = inputs["k_cache"][slots].contiguous()
            staged["vc"] = inputs["v_cache"][slots].contiguous()
        return staged

    def call(s, outputs):
        if fresh:
            return sparse_gqa_fwd_interface_triton(s["q"], s["kc"], s["vc"], max(p["L"]), s["ind"], s["cu_q"], SCALE)
        k = torch.cat([s["k_cache"].index_select(0, r) for r in s["rows"]])
        v = torch.cat([s["v_cache"].index_select(0, r) for r in s["rows"]])
        return sparse_gqa_fwd_interface_triton_ck(s["q"], k, v, s["ind"], s["cu_q"], s["cu_k"], s["lens"], SCALE)

    return stage, _Held(call)


def _kv_views38(inputs, P, G):
    """vLLM 3d7020db2's main cache for one QSA layer: one [blocks, P, G, 512] allocation (K then V per token and KV
    head; fp8 as uint8 storage viewed as e4m3), which `Qwen4ExpQSAImpl.forward` reads as `kv_cache.transpose(1, 2)
    .split(256, dim=-1)` of the backend's [blocks, G, P, 512] view: key and value [blocks, P, G, 256], strides (P G 512,
    G 512, 512, 1). Holds the same K/V as the task's slot caches, with the block table of the requests' pages."""
    k, v = inputs["k_cache"], inputs["v_cache"]
    blocks = k.shape[0] // P
    kv = torch.empty((blocks, P, G, 2 * D), dtype=k.dtype, device=k.device)
    raw = (lambda t: t) if k.dtype == torch.bfloat16 else (lambda t: t.view(torch.uint8))
    raw(kv)[..., :D] = raw(k)[:blocks * P].view(blocks, P, G, D)
    raw(kv)[..., D:] = raw(v)[:blocks * P].view(blocks, P, G, D)
    return kv[..., :D], kv[..., D:], (inputs["req_to_token"][:, ::P] // P).to(torch.int32).contiguous()


def external_vllm38_triton_qsa_prefill(shape, inputs, outputs):
    """vLLM's Qwen3.8-Flash-Next prefill (the image the Qwen3.8 vLLM TP4 capture ran, vllm/vllm-openai-rocm:nightly
    sha256:47f19fe9: vLLM 0.35.0rc1.dev111+g3d7020db2, Triton 3.8.0+git669b31ac). vLLM's AMD QSA has one entry for every
    row, prefill and decode alike: `Qwen4ExpQSAImpl.forward` zeroes the output, then `amd/ops/qsa.qsa_sparse_paged_attention(query [M, H, 256] bf16, key_cache, value_cache (views of one
    [blocks, P, G, 512] bf16 allocation, P = the hybrid planner's block: 832 tokens at TP4, 1,600 at TP2),
    logical_indices [M, 2051] int32 (-1 past the row's visible tokens), block_table, token_to_req, out)`: Triton
    `_qsa_sparse_paged_gqa_splitk_kernel` (+ `_qsa_merge_splitk_kernel` when split), its own tile / split profile by
    rows x KV heads, scale 1/sqrt(256) as a kernel constant. The cache and table are made in staging, outside the
    timed window."""
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention

    p = problem(shape)

    def stage(inputs):
        key, value, block_table = _kv_views38(inputs, p["page"], p["kv_heads"])
        ind = inputs["indices"].clone()                  # the task's prefill indices are -1 past each row's tokens
        return {**inputs, "key": key, "value": value, "block_table": block_table,
                "vind": ind.to(torch.int32).contiguous(), "o": torch.empty_like(inputs["q"])}

    def call(staged, outputs):
        staged["o"].zero_()
        return qsa_sparse_paged_attention(staged["q"], staged["key"], staged["value"], staged["vind"],
                                          staged["block_table"], staged["row_req_pool_indices"], staged["o"])

    return stage, _Held(call)


