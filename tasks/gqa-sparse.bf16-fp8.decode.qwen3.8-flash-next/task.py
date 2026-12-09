"""FlyDSL bench task: sparse GQA decode (Qwen sparse attention, QSA), bf16 query, K/V cache and output.

Stock: aiter's FlyDSL QSA sparse decode (`aiter/ops/flydsl/qsa_sparse_decode.py::flydsl_qsa_sparse_decode` and its
kernels `kernels/qsa/sparse_decode_attn.py` + `sparse_decode_reduce.py`, aiter main 7a8a0a37) under `kernels/aiter/`
(stock patches aiter-flydsl-7a8a0a37 and aiter-flydsl-qsa-decode-7a8a0a37: aiter's files, imports rewritten, plus an
`out=` argument), launched as SGLang launches it: `num_splits = recommended_num_splits(rows, kv_heads, topk)`.

The served case: Qwen4-35B-A3B's 10 QSA layers (and its MTP layer) on MI355X, TP1: 16 query heads over 2 KV heads of
256, every query row attending its own 2,051 selected positions of its request (the indexer's top-512 compressed
blocks of 4 tokens, plus the open block's causal tail), -1 padded. SGLang (cookbook, main 95fd438 + aiter 09497204,
FlyDSL 0.5.0) runs aiter's FlyDSL decode; vLLM (recipe image vllm-openai-rocm:qwen4, f0b1907a; amd_kernels 9015fa38,
FlyDSL 0.5.0) runs amd_kernels' FlyDSL copy of it over its paged cache, after zeroing the output.

Trusted task layer: inputs, the fp32 reference, the PyTorch eager baseline, the adapter and production's kernels as
the external baselines. Shape keys: `M` query rows (`R` rows a request: 4 for a verify step, 1 for a draft decode
step), `H` query heads, `G` KV heads, `K` selection width (2,051), `S` cache slots (the pool), `P` the page size a
request's slots come in, `C` the deployment (1 SGLang, 2 vLLM); `dtype` the cache's (bf16).
"""

import math

import torch

#: The dtype the task layer's float draws and reference math name (D11: fp32).
REF = torch.float32

D = 256
#: Qwen4's softmax scale: head_dim ** -0.5.
SCALE = 0.0625
#: Compressed blocks the indexer keeps, tokens a block.
BLOCKS, BLOCK = 512, 4
SPREAD = 1.25
#: Served contexts (p10 / p50 / p90 tokens): GLM-5.3's served requests, borrowed (no Qwen4 context capture).
CONTEXT_P10, CONTEXT_P50, CONTEXT_P90 = 29800, 106960, 206600
Z90 = 1.2815515655446004
#: SGLang sizes its split workspace once for its largest graph batch (verify 4 x 32 rows).
SGLANG_GRAPH_ROWS = 128


#: The K/V cache's storage by the shape's dtype: bf16, or fp8 e4m3fn read with a unit scale (the InferenceX Qwen3.8
#: HiCache points' --kv-cache-dtype fp8_e4m3).
KV_DTYPES = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}


def _gather(cache, slots):
    """cache[slots], for an fp8 cache through its bytes (fp8 indexing is not on every torch build)."""
    if cache.dtype == torch.bfloat16:
        return cache[slots]
    return cache.view(torch.uint8)[slots].view(cache.dtype)


def problem(shape):
    M = int(shape["M"])
    R = max(1, int(shape.get("R", 1)))
    return {"rows": M, "per_req": R, "requests": -(-M // R), "heads": int(shape.get("H", 16)),
            "kv_heads": int(shape.get("G", 2)), "width": int(shape.get("K", BLOCKS * BLOCK + BLOCK - 1)),
            "slots": int(shape["S"]), "page": int(shape.get("P", 64)), "config": int(shape.get("C", 1))}


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["rows"], p["heads"], D), torch.bfloat16)}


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


def context_lengths(count, generator, device, source=1):
    if source == 2:
        u = 0.10 + 0.89 * torch.randn(count, generator=generator, device=device, dtype=REF)
        return torch.tensor([agentx_context(float(x)) for x in u], dtype=torch.long, device=device)
    return _glm_context_lengths(count, generator, device)


def _glm_context_lengths(count, generator, device):
    z = torch.randn(count, generator=generator, device=device, dtype=REF)
    low = math.log(CONTEXT_P50 / CONTEXT_P10) / Z90
    high = math.log(CONTEXT_P90 / CONTEXT_P50) / Z90
    return torch.exp(math.log(CONTEXT_P50) + z * torch.where(z < 0, low, high)).round().long()


def make_inputs(shape, seed, device):
    """A pool of S slots (zeros where no request lives), in pages of P; each of the M / R requests holds a served
    context on pages scattered over the pool, mapped by its `req_to_token` row. Row j of a request of L tokens and m
    rows sees its first L - m + 1 + j tokens (`seq_lens`) and lists, in a random block order, the 4 positions of each
    of 512 blocks picked out of one shared set of 1.25 x 512 of the request's whole blocks, then the open block's tail
    (its last positions below seq_len), then -1 up to K. q, K and V are drawn standard normal.

    The draw runs on the host and the finished tensors are copied to `device`: the task layer's draw runs between the
    timed calls, and a GPU kernel the evaluator did not run before its first fence (randperm's CUB merge sort, the
    size sums, the index kernels) would fail attribution."""
    host = torch.device("cpu")
    real = torch.device(device)
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    hgen = torch.Generator().manual_seed(seed)
    M, R, B, H, G, K, S, P = (p[k] for k in ("rows", "per_req", "requests", "heads", "kv_heads", "width", "slots",
                                             "page"))
    group = H // G
    keep = BLOCKS
    cand = int(math.ceil(SPREAD * keep))
    ctx = context_lengths(B, gen, device, int(shape.get("D", 1))).clamp(min=(cand + 2) * BLOCK + R)
    need = -(-ctx // P)
    pages_free = S // P - 1
    if int(need.sum()) > pages_free:
        ctx = (ctx.to(REF) * (pages_free - B) * P / float(need.sum()) * 0.98).long().clamp(min=(cand + 2) * BLOCK + R)
        need = -(-ctx // P)
    if int(need.sum()) > pages_free:
        floor = (cand + 2) * BLOCK + R
        extra = (ctx - floor).clamp(min=0).to(REF)
        room = max(0.0, (pages_free - 2 * B) * P * 0.98 - floor * B)
        ctx = floor + (extra * room / max(float(extra.sum()), 1.0)).long()
        need = -(-ctx // P)
    if int(need.sum()) > pages_free:
        raise ValueError(f"{B} requests need {int(need.sum())} pages of {P}, the pool has {pages_free}")
    pages = 1 + torch.randperm(pages_free, generator=hgen)[:int(need.sum())]
    width = int(ctx.max())
    req_to_token = torch.zeros(B, width, dtype=torch.int32)
    start = 0
    for b in range(B):
        mine = pages[start:start + int(need[b])]
        start += int(need[b])
        pos = torch.arange(int(ctx[b]))
        req_to_token[b, :int(ctx[b])] = (mine[pos // P] * P + pos % P).to(torch.int32)
    rows_req = torch.arange(M) // R
    seq_lens = torch.empty(M, dtype=torch.int32)
    indices = torch.full((M, K), -1, dtype=torch.int32)
    for b in range(B):
        m = min(R, M - b * R)
        L = int(ctx[b])
        whole = (L - m + 1) // BLOCK
        blocks = torch.randperm(whole, generator=hgen)[:cand]
        for j in range(m):
            r = b * R + j
            seen = L - m + 1 + j
            seq_lens[r] = seen
            chosen = blocks[torch.randperm(cand, generator=hgen)[:keep]]
            positions = (chosen[:, None] * BLOCK + torch.arange(BLOCK)).reshape(-1)
            tail = torch.arange((seen // BLOCK) * BLOCK, seen)[:BLOCK - 1]
            listed = torch.cat([positions, tail])[:K]
            indices[r, :listed.numel()] = listed.to(torch.int32)
    k_cache = torch.zeros(S, G, D, dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros(S, G, D, dtype=torch.bfloat16, device=device)
    rows_slots = torch.cat([req_to_token[b, :int(ctx[b])].long() for b in range(B)])
    n = rows_slots.numel()
    q = torch.randn(M, H, D, generator=gen, device=device)
    k = torch.randn(n, G, D, generator=gen, device=device)
    v = torch.randn(n, G, D, generator=gen, device=device)
    k_cache[rows_slots.to(device)] = k.to(torch.bfloat16)
    v_cache[rows_slots.to(device)] = v.to(torch.bfloat16)
    q = q.to(torch.bfloat16).contiguous()
    kv_dtype = KV_DTYPES[shape.get("dtype", "bf16")]
    if kv_dtype != torch.bfloat16:
        k_cache, v_cache = k_cache.to(kv_dtype), v_cache.to(kv_dtype)
    return {"q": q, "k_cache": k_cache, "v_cache": v_cache, "req_to_token": req_to_token.to(real),
            "row_req_pool_indices": rows_req.to(torch.int32).to(real), "indices": indices.to(real),
            "seq_lens": seq_lens.to(real)}


def _attention(inputs, shape, dtype):
    p = problem(shape)
    q, kc, vc = inputs["q"], inputs["k_cache"], inputs["v_cache"]
    group = p["heads"] // p["kv_heads"]
    out = torch.empty((p["rows"], p["heads"], D), dtype=dtype, device=q.device)
    ind, lens, reqs = inputs["indices"], inputs["seq_lens"], inputs["row_req_pool_indices"].long()
    for t in range(p["rows"]):
        pos = ind[t].long()
        pos = pos[(pos >= 0) & (pos < int(lens[t]))]
        slots = inputs["req_to_token"][reqs[t], pos].long()
        k, v = _gather(kc, slots).to(dtype), _gather(vc, slots).to(dtype)            # [n, G, D]
        for g in range(p["kv_heads"]):
            qs = q[t, g * group:(g + 1) * group].to(dtype)                            # [group, D]
            w = torch.softmax((qs @ k[:, g].T) * SCALE, -1)
            out[t, g * group:(g + 1) * group] = w @ v[:, g]
    return out


def reference(inputs, shape):
    return {"out": _attention(inputs, shape, torch.float32)}


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_attention(inputs, shape, torch.float32))


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry at SGLang's launch: aiter's recommended split count for the rows (or `launch["num_splits"]`)."""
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


def external_sglang_flydsl_qsa_decode(shape, inputs, outputs):
    """SGLang main's Qwen4 decode, the alternative to the served image's (cookbook pin main 95fd438 + aiter
    09497204, FlyDSL 0.5.0; its image is unpublished):
    `QwenSparseAttnBackend._forward_flydsl_fused_sparse` -> `aiter.ops.flydsl.qsa_sparse_decode.
    flydsl_qsa_sparse_decode(q [M, 16, 256] bf16, k_buffer, v_buffer [S, 2, 256] bf16, req_to_token,
    row_req_pool_indices, topk_indices [M, 2051] int32, sequence_lengths, scaling, num_splits =
    recommended_num_splits(M, 2, 2051), workspace = the backend's, sized once for its largest graph batch)`, a new
    [M, 16, 256] bf16 tensor. aiter 09497204's entry and kernels are byte-identical to aiter main 7a8a0a37's (the
    starting code); production runs them at FlyDSL 0.5.0."""
    from aiter.ops.flydsl import qsa_sparse_decode as mod

    p = problem(shape)
    device = inputs["q"].device
    splits = mod.recommended_num_splits(p["rows"], p["kv_heads"], p["width"], device)
    capacity = max(p["rows"] * p["heads"] * splits,
                   mod.workspace_partials(max(p["rows"], SGLANG_GRAPH_ROWS), p["heads"], p["kv_heads"], p["width"],
                                          device))
    workspace = (torch.empty(capacity, dtype=torch.float32, device=device),
                 torch.empty(capacity, dtype=torch.float32, device=device),
                 torch.empty(capacity * D, dtype=torch.float32, device=device))

    def call(staged, outputs):
        return mod.flydsl_qsa_sparse_decode(staged["q"], staged["k_cache"], staged["v_cache"], staged["req_to_token"],
                                            staged["row_req_pool_indices"], staged["indices"], staged["seq_lens"],
                                            SCALE, num_splits=splits, workspace=workspace)

    return None, _Held(call)


def external_sglang13_triton_qsa_decode(shape, inputs, outputs):
    """SGLang's Qwen4 decode as the published image serves it (lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4,
    13d190d0: sglang 4cbe4cbf, Triton 3.8.0+git4cff872c; the image the Qwen4 SGLang capture ran):
    `QwenSparseAttnBackend._forward_paged_attention` -> `qsa.sparse_attn.sparse_gqa_decode_splitk_triton(q, k_buffer,
    v_buffer, req_to_token, row_req_pool_indices, topk_indices, sequence_lengths, scaling)`
    (`SGLANG_QSA_HIP_SPLITK_DECODE` on by default): Triton `_sparse_gqa_decode_split` + `_sparse_gqa_decode_combine`
    (both captured), split count from its own rule, a new [M, 16, 256] tensor."""
    from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_decode_splitk_triton

    def call(staged, outputs):
        return sparse_gqa_decode_splitk_triton(staged["q"], staged["k_cache"], staged["v_cache"],
                                               staged["req_to_token"], staged["row_req_pool_indices"],
                                               staged["indices"], staged["seq_lens"], SCALE)

    return None, _Held(call)


def external_vllm_amd_qsa_decode(shape, inputs, outputs):
    """vLLM's Qwen4 decode (vllm/vllm-openai-rocm:qwen4, f0b1907a: Inferact/nur 683f0b06, amd_kernels 9015fa38,
    FlyDSL 0.5.0): `Qwen4ExpQSAImpl.forward` zeroes the output, then `amd_kernels.attention.qsa_sparse_decode_paged(
    query [M, 16, 256], kv_cache [blocks, 2, page, 512] bf16 (K then V per token and head, stored token-major: strides
    (.., 512, 1024, 1) as vLLM's hybrid allocator lays it out, 1,088-token blocks), logical_indices [M, 2051],
    block_table, token_to_req, softmax_scale, out)` (amd_kernels' copy of aiter's FlyDSL decode, reading the cache
    through the block table; its own recommended split count). The cache is re-laid out to vLLM's paged layout in
    staging (the same K/V, pages of P), outside the timed window."""
    from amd_kernels.attention import qsa_sparse_decode_paged

    p = problem(shape)
    P, G = p["page"], p["kv_heads"]

    def stage(inputs):
        slots = inputs["k_cache"].shape[0]
        blocks = slots // P
        kv = torch.empty((blocks, P, G, 2 * D), dtype=torch.bfloat16, device=inputs["q"].device)
        kv[..., :D] = inputs["k_cache"][:blocks * P].view(blocks, P, G, D)
        kv[..., D:] = inputs["v_cache"][:blocks * P].view(blocks, P, G, D)
        kv = kv.transpose(1, 2)                          # vLLM's view: token-major storage, [blocks, G, P, 512]
        r2t = inputs["req_to_token"]
        block_table = (r2t[:, ::P] // P).contiguous()   # a request's slots come in whole pages
        ind = inputs["indices"].clone()
        lens = inputs["seq_lens"].long()
        ind[(ind.long() >= lens[:, None])] = -1          # vLLM's expand writes -1 past the row's visible tokens
        out = torch.empty_like(inputs["q"])
        return {**inputs, "kv": kv, "block_table": block_table.to(torch.int32), "vind": ind.contiguous(), "o": out}

    def call(staged, outputs):
        staged["o"].zero_()
        return qsa_sparse_decode_paged(staged["q"], staged["kv"], staged["vind"], staged["block_table"],
                                       staged["row_req_pool_indices"], softmax_scale=SCALE, out=staged["o"])

    return stage, _Held(call)


def external_sglang_triton_packed_qsa_decode(shape, inputs, outputs):
    """SGLang's packed decode, as InferenceX Qwen3.8 fp4 runs it at its HiCache points (lmsysorg/sglang-rocm fc800d43,
    `--kv-cache-dtype fp8_e4m3`) and the SGLang cookbook's Qwen3.8 TP8 deployment (f2e3928c) for every step:
    `QwenSparseAttnBackend._forward_paged_attention` on HIP -> `qsa.sparse_attn.qwen_sparse_fa2_cu_seqlens_triton(
    seq_lens, topk_indices, valid_counts, cu_seqlens_k, M, 2051)`, `qwen_sparse_kv_extraction_compact_triton(k_buffer,
    v_buffer, req_to_token, row_req_pool_indices, topk_indices, seq_lens, cu_seqlens_k, packed_k, packed_v, M, 2051)`
    (gathers each row's valid K/V into bf16 scratch: an fp8 pool is converted while gathering), the relative indices
    (`arange(2051)` masked past each row's count), then `sparse_gqa_packed_decode_triton(q, packed_k, packed_v,
    relative_indices, cu_seqlens_q, cu_seqlens_k, valid_counts, 1/16)` (Triton `_sparse_gqa_chunk_prefill`, one query
    a row). The bf16 scratch and the metadata buffers are allocated in staging (production keeps them across steps)."""
    from sglang.srt.layers.attention.qsa.sparse_attn import (qwen_sparse_fa2_cu_seqlens_triton,
                                                             qwen_sparse_kv_extraction_compact_triton,
                                                             sparse_gqa_packed_decode_triton)

    def stage(inputs):
        q, k = inputs["q"], inputs["k_cache"]
        M, topk = inputs["indices"].shape
        dev = q.device
        return {**inputs, "ind": inputs["indices"].to(torch.int32).contiguous(),
                "seq": inputs["seq_lens"].to(torch.int32).contiguous(),
                "counts": torch.empty(M, dtype=torch.int32, device=dev),
                "cu_k": torch.empty(M + 1, dtype=torch.int32, device=dev),
                "cu_q": torch.arange(M + 1, dtype=torch.int32, device=dev),
                "cols": torch.arange(topk, dtype=torch.int32, device=dev),
                "pk": torch.empty((M * topk, k.shape[1], k.shape[2]), dtype=q.dtype, device=dev),
                "pv": torch.empty((M * topk, k.shape[1], k.shape[2]), dtype=q.dtype, device=dev)}

    def call(s, outputs):
        M, topk = s["ind"].shape
        qwen_sparse_fa2_cu_seqlens_triton(s["seq"], s["ind"], s["counts"], s["cu_k"], M, topk)
        qwen_sparse_kv_extraction_compact_triton(s["k_cache"], s["v_cache"], s["req_to_token"],
                                                 s["row_req_pool_indices"], s["ind"], s["seq"], s["cu_k"], s["pk"],
                                                 s["pv"], M, topk)
        rel = s["cols"].expand(M, -1)
        rel = rel.masked_fill(rel >= s["counts"][:, None], -1).contiguous()
        return sparse_gqa_packed_decode_triton(s["q"], s["pk"], s["pv"], rel, s["cu_q"], s["cu_k"], s["counts"], SCALE)

    return stage, _Held(call)


def external_sglang_cb_qsa_decode(shape, inputs, outputs):
    """The SGLang cookbook's Qwen3.8-Flash-Next decode on MI355X (TP8: 3 query / 1 KV heads a rank; image f2e3928c,
    sglang-qwen-next with AITER PR #4882): `QwenSparseAttnBackend._forward_paged_attention` on ROCm (no PAI-FA3, no
    flash_attn / flash-attn-4, so its packed varlen fallback is AITER's) -> `qsa.sparse_attn.
    qwen_sparse_fa2_cu_seqlens_triton(seq_lens, topk_indices, valid_counts, cu_seqlens_k, M, 2051)`,
    `qwen_sparse_kv_extraction_compact_triton(k_buffer, v_buffer, req_to_token, req_pool_indices, topk_indices,
    seq_lens, cu_seqlens_k, packed_k, packed_v, M, 2051)` (each row's valid K/V gathered), then
    `aiter.ops.mha.flash_attn_varlen_func(q, packed_k, packed_v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=1,
    max_seqlen_k=2051, softmax_scale=1/16, causal=True)` (CK varlen forward, the image's prebuilt
    mha_varlen_fwd_bf16 module). The scratch and metadata buffers are allocated in staging (production keeps them)."""
    from aiter.ops.mha import flash_attn_varlen_func
    from sglang.srt.layers.attention.qsa.sparse_attn import (qwen_sparse_fa2_cu_seqlens_triton,
                                                             qwen_sparse_kv_extraction_compact_triton)

    def stage(inputs):
        q, k = inputs["q"], inputs["k_cache"]
        M, topk = inputs["indices"].shape
        dev = q.device
        return {**inputs, "ind": inputs["indices"].to(torch.int32).contiguous(),
                "seq": inputs["seq_lens"].to(torch.int32).contiguous(),
                "counts": torch.empty(M, dtype=torch.int32, device=dev),
                "cu_k": torch.empty(M + 1, dtype=torch.int32, device=dev),
                "cu_q": torch.arange(M + 1, dtype=torch.int32, device=dev),
                "pk": torch.empty((M * topk, k.shape[1], k.shape[2]), dtype=k.dtype, device=dev),
                "pv": torch.empty((M * topk, k.shape[1], k.shape[2]), dtype=k.dtype, device=dev)}

    def call(s, outputs):
        M, topk = s["ind"].shape
        qwen_sparse_fa2_cu_seqlens_triton(s["seq"], s["ind"], s["counts"], s["cu_k"], M, topk)
        qwen_sparse_kv_extraction_compact_triton(s["k_cache"], s["v_cache"], s["req_to_token"],
                                                 s["row_req_pool_indices"], s["ind"], s["seq"], s["cu_k"], s["pk"],
                                                 s["pv"], M, topk)
        return flash_attn_varlen_func(q=s["q"], k=s["pk"], v=s["pv"], cu_seqlens_q=s["cu_q"], cu_seqlens_k=s["cu_k"],
                                      max_seqlen_q=1, max_seqlen_k=topk, softmax_scale=SCALE, causal=True)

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


def external_vllm38_triton_qsa_decode(shape, inputs, outputs):
    """vLLM's Qwen3.8-Flash-Next decode (the image the Qwen3.8 vLLM TP4 capture ran, vllm/vllm-openai-rocm:nightly
    sha256:47f19fe9: vLLM 0.35.0rc1.dev111+g3d7020db2, Triton 3.8.0+git669b31ac): `Qwen4ExpQSAImpl.forward` zeroes the
    output, then `amd/ops/qsa.qsa_sparse_paged_attention(query [M, H, 256] bf16, key_cache, value_cache (views of one
    [blocks, P, G, 512] bf16 allocation, P = the hybrid planner's block: 832 tokens at TP4, 1,600 at TP2),
    logical_indices [M, 2051] int32 (-1 past the row's visible tokens), block_table, token_to_req, out)`: Triton
    `_qsa_sparse_paged_gqa_splitk_kernel` (+ `_qsa_merge_splitk_kernel` when split), its own tile / split profile by
    rows x KV heads, scale 1/sqrt(256) as a kernel constant. The cache and table are made in staging, outside the
    timed window."""
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention

    p = problem(shape)

    def stage(inputs):
        key, value, block_table = _kv_views38(inputs, p["page"], p["kv_heads"])
        ind = inputs["indices"].clone()
        ind[ind.long() >= inputs["seq_lens"].long()[:, None]] = -1
        return {**inputs, "key": key, "value": value, "block_table": block_table,
                "vind": ind.to(torch.int32).contiguous(), "o": torch.empty_like(inputs["q"])}

    def call(staged, outputs):
        staged["o"].zero_()
        return qsa_sparse_paged_attention(staged["q"], staged["key"], staged["value"], staged["vind"],
                                          staged["block_table"], staged["row_req_pool_indices"], staged["o"])

    return stage, _Held(call)


