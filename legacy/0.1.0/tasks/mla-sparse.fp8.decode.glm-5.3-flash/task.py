"""FlyDSL bench task: sparse (DSA top-k) MLA decode, fp8 e4m3fn query and latent cache, bf16 output.

Stock: `kernels/attention/mla_sparse_decode.py::mla_sparse_decode`, which the stock patch adds (no FlyDSL kernel ran
this op before it). The served case is GLM-5.3 on MI355X: every MLA layer's decode attends, per query row, the 2,048
cache rows its DSA indexer picked, over a token-granular latent cache (one row of 512 latent dims plus 64 rope dims
per token, fp8 with unit scales), heads 64 / TP. Four deployments call it, each with its own kernel: SGLang FP8
(TileLang `tilelang_sparse_fwd`, TP8 and TP4), SGLang MXFP4 (SGLang's Triton `triton_sparse_mla_fwd`, TP4) and vLLM
FP8 (aiter's asm `mla_decode_fwd` over per-row lists, heads padded to 16, TP8).

Trusted task layer: inputs, the fp32 reference, the PyTorch eager baseline, the adapter and production's kernels as
the external baselines. Shape keys: `M` query rows (the step's verify rows: `R` per request), `G` query heads / 8,
`K` index width (2,048 for GLM-5.3's top-k; 2,112 for GLM-5.3-Flash's, whose 2,048 pooled entries plus up to 3
live tail rows are padded to a multiple of 64), `N` valid entries per row (the rest are -1), `S` cache rows (the
backing pool, at the deployment's size), `P` its page size (rows a request owns contiguously), `D` the record (1: 576
dims, 512 latent + 64 rope, GLM-5.3; 2: 512 dims, no rope, GLM-5.3-Flash), `Q` the query's dtype (1 fp8; 2 bf16:
GLM-5.3-Flash hands TileLang a bf16 query it casts to fp8 inside the call), `C` the deployment (1 SGLang TileLang,
2 SGLang Triton, 3 vLLM aiter, 4 SGLang TileLang for GLM-5.3-Flash); `dtype` the cache's (fp8).
"""

import math

import torch

#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float32

QK_DIM, V_DIM = 576, 512
#: The record's dims per `D`: GLM-5.3's latent + rope, GLM-5.3-Flash's latent only (its value is the whole record).
QK_DIMS = {1: 576, 2: 512}
#: GLM-5.3's softmax scale: (qk_nope 192 + rope 64) ** -0.5, as every engine passes it.
SCALE = 0.0625
#: A request's rows pick their keys out of 1.25x as many candidates, so neighbouring verify rows share most of theirs.
SPREAD = 1.25
CONFIGS = {1: "sglang-tilelang", 2: "sglang-triton", 3: "vllm-aiter"}


def problem(shape):
    M, H = int(shape["M"]), 8 * int(shape["G"])
    R = max(1, int(shape.get("R", 1)))
    K = -(-int(shape.get("K", 2048)) // 64) * 64   # the index list's width, padded to a multiple of 64 as serving pads it
    N = min(max(1, int(shape.get("N", K))), K)
    return {"rows": M, "heads": H, "per_req": R, "requests": -(-M // R), "topk": K, "valid": N,
            "slots": int(shape["S"]), "page": int(shape.get("P", 64)), "config": int(shape.get("C", 1)),
            "qk": QK_DIMS[int(shape.get("D", 1))], "q_bf16": int(shape.get("Q", 1)) == 2,
            "pool": max(1, int(shape.get("A", 1)))}


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["rows"], p["heads"], V_DIM), torch.bfloat16)}


def _fp8(values):
    return values.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


#: GLM-5.3's served request contexts (p10 / p50 / p90 tokens, the production deployment's AgentX traffic).
CONTEXT_P10, CONTEXT_P50, CONTEXT_P90 = 29800, 106960, 206600
Z90 = 1.2815515655446004


def context_lengths(count, generator, device):
    """`count` request contexts: log-normal about the p50, each half's sigma fitted to the p10 / p90."""
    z = torch.randn(count, generator=generator, device=device, dtype=REF)
    low = math.log(CONTEXT_P50 / CONTEXT_P10) / Z90
    high = math.log(CONTEXT_P90 / CONTEXT_P50) / Z90
    return torch.exp(math.log(CONTEXT_P50) + z * torch.where(z < 0, low, high)).round().long()


def make_inputs(shape, seed, device):
    """One GPU MODE-style draw (D11, F2): a cache of S rows of finite fp8 bytes in pages of P rows (page 0 is the
    pool's padding page, which no request owns) and standard-normal q. Each of the M / R requests holds a context
    drawn from GLM-5.3's served contexts (at least N + R tokens, scaled down together if the pool cannot hold them)
    on pages scattered over the pool; its R verify rows pick their N keys out of one shared set of SPREAD x N
    context positions (neighbouring rows' top-k sets overlap), in random order, then -1 up to K. Only listed rows
    hold drawn values. The query is rounded to its dtype (`Q`); the reference reads it as given.

    The page permutation and every index list are drawn or built on the host: the task layer's draw runs between the
    timed calls, and a GPU kernel the evaluator did not run before its first fence (randperm's CUB merge sort, the
    size sums, the index kernels) would fail attribution. The dense random values stay on the GPU."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    hgen = torch.Generator().manual_seed(seed)
    if p["pool"] > 1:
        return _pooled_inputs(p, gen, hgen, device)
    M, H, R, B, K, N, S, P = (p[k] for k in ("rows", "heads", "per_req", "requests", "topk", "valid", "slots",
                                             "page"))
    D = p["qk"]
    cand = max(N, int(math.ceil(SPREAD * N)))
    pages_free = S // P - 1
    ctx = context_lengths(B, gen, device).clamp(min=max(cand, N + R))
    need = -(-ctx // P)
    ctx_cpu, need_cpu = ctx.cpu(), need.cpu()
    if int(need_cpu.sum()) > pages_free:  # fit the batch into the pool, as the scheduler would
        ctx = (ctx.to(REF) * pages_free / float(need_cpu.sum()) * 0.98).long().clamp(min=max(cand, N + R))
        need = -(-ctx // P)
        ctx_cpu, need_cpu = ctx.cpu(), need.cpu()
    if int(need_cpu.sum()) > pages_free:  # a drawn shape whose pool cannot hold its requests: the pool grows to fit them
        pages_free = int(need_cpu.sum())
        S = (pages_free + 1) * P
    pages = 1 + torch.randperm(pages_free, generator=hgen)[:int(need_cpu.sum())]
    pool = torch.randint(0, 256, (S, D), dtype=torch.uint8, generator=gen, device=device)
    pool[(pool & 0x7F) == 0x7F] = 0  # finite garbage: no fp8 NaN pattern
    owned, start = [], 0
    for b in range(B):
        positions = torch.randperm(int(ctx_cpu[b]), generator=hgen)[:cand]
        mine = pages[start:start + int(need_cpu[b])]
        start += int(need_cpu[b])
        owned.append((mine[positions // P] * P + positions % P).to(torch.int32))
    owned = torch.stack(owned)  # [B, cand] cache rows
    rows = []
    for b in range(B):
        for _ in range(R):
            rows.append(owned[b, torch.randperm(cand, generator=hgen)[:N]])
    indices = torch.full((M, K), -1, dtype=torch.int32)
    indices[:, :N] = torch.stack(rows)[:M]
    indices = indices.to(device)
    used = owned.reshape(-1).long()
    used_gpu = used.to(device)
    q = torch.randn(M, H, D, generator=gen, device=device)
    keys = torch.randn(used.numel(), D, generator=gen, device=device).view(B, cand, D).reshape(-1, D)
    q = q.to(torch.bfloat16) if p["q_bf16"] else _fp8(q)
    pool[used_gpu] = _fp8(keys).view(torch.uint8)
    return {"q": q, "kv": pool.view(torch.float8_e4m3fn), "indices": indices}


def _pooled_inputs(p, gen, hgen, device):
    """`A` > 1 (GLM-5.3-Flash's KPool, as its indexer's `fast_kpool_topk_transform_fused` lists keys): each request's
    context (drawn as for `A` 1) on pages scattered over the pool; its verify row i (seq_len = ctx - R + i + 1 tokens)
    lists the A tokens of (K - 64) / A pools picked out of one shared set of SPREAD times as many closed pools, then
    its seq_len % A tail tokens, in random order, then -1 up to K. Only listed rows hold drawn values. The index
    lists are host-side, as in `make_inputs`."""
    M, H, R, B, K, S, P, A, D = (p[k] for k in ("rows", "heads", "per_req", "requests", "topk", "slots", "page", "pool",
                                                "qk"))
    groups = (K - 64) // A
    cand = int(math.ceil(SPREAD * groups))
    pages_free = S // P - 1
    ctx = context_lengths(B, gen, device).clamp(min=A * cand + R + A)
    need = -(-ctx // P)
    ctx_cpu, need_cpu = ctx.cpu(), need.cpu()
    if int(need_cpu.sum()) > pages_free:
        ctx = (ctx.to(REF) * pages_free / float(need_cpu.sum()) * 0.98).long().clamp(min=A * cand + R + A)
        need = -(-ctx // P)
        ctx_cpu, need_cpu = ctx.cpu(), need.cpu()
    if int(need_cpu.sum()) > pages_free:  # a drawn shape whose pool cannot hold its requests: the pool grows to fit them
        pages_free = int(need_cpu.sum())
        S = (pages_free + 1) * P
    pages = 1 + torch.randperm(pages_free, generator=hgen)[:int(need_cpu.sum())]
    pool = torch.randint(0, 256, (S, D), dtype=torch.uint8, generator=gen, device=device)
    pool[(pool & 0x7F) == 0x7F] = 0
    q = torch.randn(M, H, D, generator=gen, device=device)
    slot_in_pool = torch.arange(A)
    indices = torch.full((M, K), -1, dtype=torch.int32)
    written, values = [], []
    start = 0
    for b in range(B):
        L = int(ctx_cpu[b])
        mine = pages[start:start + int(need_cpu[b])]
        start += int(need_cpu[b])
        slot = lambda t: (mine[t // P] * P + t % P).to(torch.int32)
        closed_min = (L - R + 1) // A  # the request's first row's closed pools
        pools = torch.randperm(closed_min, generator=hgen)[:cand]
        toks = (pools[:, None] * A + slot_in_pool).reshape(-1)
        tail_toks = torch.arange(closed_min * A, L)
        keys = torch.randn(toks.numel(), D, generator=gen, device=device)
        tail_keys = torch.randn(tail_toks.numel(), D, generator=gen, device=device)
        rows = range(b * R, min(M, (b + 1) * R))
        written += [slot(toks), slot(tail_toks)]
        values += [keys, tail_keys]
        for i, t in enumerate(rows):
            seq = L - R + 1 + i
            closed = seq // A
            row_toks = (pools[torch.randperm(cand, generator=hgen)[:groups]][:, None] * A
                        + slot_in_pool).reshape(-1)
            row_toks = torch.cat([row_toks, torch.arange(closed * A, seq)])
            listed = slot(row_toks)
            indices[t, :listed.numel()] = listed[torch.randperm(listed.numel(), generator=hgen)]
    pool[torch.cat(written).long().to(device)] = _fp8(torch.cat(values)).view(torch.uint8)
    q = q.to(torch.bfloat16) if p["q_bf16"] else _fp8(q)
    return {"q": q, "kv": pool.view(torch.float8_e4m3fn), "indices": indices.to(device)}


def _attention(inputs, shape, dtype):
    p = problem(shape)
    q, kv, indices = inputs["q"], inputs["kv"], inputs["indices"]
    out = torch.empty((p["rows"], p["heads"], V_DIM), dtype=dtype, device=q.device)
    rms = torch.empty((p["rows"], 1, 1), dtype=REF, device=q.device)
    for t in range(p["rows"]):
        sel = indices[t][indices[t] >= 0].long()
        k = kv[sel].to(dtype)
        logits = (q[t].to(dtype) @ k.T) * SCALE
        out[t] = torch.softmax(logits, -1) @ k[:, :V_DIM]
        rms[t] = k[:, :V_DIM].to(REF).square().mean().sqrt()
    return out, rms


def reference(inputs, shape):
    return {"out": _attention(inputs, shape, torch.float32)[0]}


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_attention(inputs, shape, torch.float32)[0])


def prepare(shape, inputs, outputs, launch=None):
    from kernels.attention.mla_sparse_decode import compile_mla_sparse_decode

    return compile_mla_sparse_decode()


def run(prepared, inputs, outputs, shape):
    prepared(outputs["out"], inputs["q"], inputs["kv"], inputs["indices"], SCALE)


def post_call(prepared, inputs, outputs, shape):
    """An external side whose production call returns a new tensor (TileLang, Triton) or writes production's padded
    heads (aiter) leaves it on the callable; it is copied into the output here, outside the timed window (the evaluator
    runs this hook after every call and after every batched window). The candidate writes the output in place."""
    take = getattr(prepared, "take", None)
    if take is not None:
        outputs["out"].copy_(take(outputs))


class _Held:
    """A production call that leaves its output elsewhere: `call(staged, outputs)` returns it; `take(outputs)` hands
    back (and forgets) the [M, H, 512] result of the call that was given `outputs`."""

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
        return self.view(self._pop(outputs))

    def _pop(self, outputs):
        """The result of the call that was given `outputs` (matched by identity: a freed dict's id can be reused)."""
        i = next(i for i, (held, _) in enumerate(self.results) if held is outputs)
        return self.results.pop(i)[1]


def _pin_tilelang_arch():
    """TileLang finds the GPU's arch by running rocminfo, which the evaluator's external worker cannot; without it
    TileLang compiles for gfx900. Answer with the arch torch reports for the worker's device (an environment fix: the
    production kernel source and TileLang are unchanged)."""
    import importlib

    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    # by module path: `tilelang.jit` the attribute is the decorator, not the package
    for name in ("tilelang.contrib.rocm", "tilelang.contrib.hipcc", "tilelang.jit.adapter.libgen", "tvm.contrib.rocm"):
        importlib.import_module(name).get_rocm_arch = lambda rocm_path=None, _arch=arch: _arch


def external_sglang_tilelang_sparse(shape, inputs, outputs):
    """SGLang's TileLang sparse MLA, as DeepseekSparseAttnBackend `_forward_tilelang` calls it:
    `tilelang_sparse_fwd(q, kv_cache [S, 1, D], page_table_1.unsqueeze(1) [M, 1, K] int32, sm_scale 1/16, d_v 512)`
    (K a multiple of 64: no padding), TileLang's fp8 partial kernel and its combine, a new [1, M, H, 512] bf16
    tensor. GLM-5.3 FP8 (image 33efb7dc, sglang 1305b183 / 732d34b9): q [M, H, 576] fp8. GLM-5.3-Flash (image
    1438dd8b, sglang baa9befa): q [M, 16, 512] bf16, which tilelang_sparse_fwd casts to fp8 (`q.to(kv.dtype)`) inside
    the call, so inside the timed window."""
    _pin_tilelang_arch()
    from sglang.kernels.ops.attention.dsa.tilelang_kernel import tilelang_sparse_fwd

    p = problem(shape)

    def stage(inputs):
        return {**inputs, "kv3": inputs["kv"].view(-1, 1, p["qk"]), "ind3": inputs["indices"].unsqueeze(1)}

    def call(staged, outputs):
        return tilelang_sparse_fwd(q=staged["q"], kv=staged["kv3"], indices=staged["ind3"], sm_scale=SCALE, d_v=V_DIM)

    return stage, _Held(call, lambda out: out.view(p["rows"], p["heads"], V_DIM))


def external_sglang_triton_sparse(shape, inputs, outputs):
    """SGLang's MXFP4 GLM-5.3 decode (image bb337091, sglang ca4bedff): DeepseekSparseAttnBackend.forward_extend
    (target verify) -> `triton_sparse_mla_fwd(q_nope = q[..., :512], q_rope = q[..., 512:] (strided views of the
    [M, 16, 576] fp8 query), kv [S, 1, 576] fp8, page_table_1.unsqueeze(1), sm_scale 1/16, d_v 512,
    topk_length None, max_topk_length min(max_seq_len_k, 2048) = 2048)`, a new [1, M, H, 512] bf16 tensor."""
    from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd

    p = problem(shape)

    def stage(inputs):
        q = inputs["q"]
        return {**inputs, "q_nope": q[..., :V_DIM], "q_rope": q[..., V_DIM:], "kv3": inputs["kv"].view(-1, 1, QK_DIM),
                "ind3": inputs["indices"].unsqueeze(1)}

    def call(staged, outputs):
        return triton_sparse_mla_fwd(q_nope=staged["q_nope"], q_rope=staged["q_rope"], kv=staged["kv3"],
                                     indices=staged["ind3"], sm_scale=SCALE, d_v=V_DIM, topk_length=None,
                                     max_topk_length=min(p["topk"], 2048))

    return stage, _Held(call, lambda out: out.view(p["rows"], p["heads"], V_DIM))


#: vLLM's max_num_batched_tokens in the GLM-5.3 recipe (the capture's reduce_indptr holds 16,385 entries).
MAX_BATCHED_TOKENS = 16384


def _vllm_max_split(topk, cus):
    """vLLM v0.29.0 ROCMAiterMLASparseMetadataBuilder._sparse_decode_max_split at a long context: the next power of
    two of min(max_seq_len, topk) // 128, capped by the CU count."""
    work = max(1, min(topk, topk) // 128)
    return min(1 << (work - 1).bit_length(), cus)


def external_vllm_aiter_sparse(shape, inputs, outputs):
    """vLLM's FP8 GLM-5.3 decode (vllm/vllm-openai-rocm:v0.29.0, e5e47f6a; amd-aiter 0.1.19): ROCMAiterMLASparseImpl.
    forward_mqa -> AiterMLAHelper.get_mla_padded_q (8 heads repeat_interleave'd to 16) -> aiter.mla.mla_decode_fwd(q
    [M, 16, 576] fp8, kv [S, 1, 1, 576] fp8, o [M, 16, 512] bf16, 1/16, qo_indptr arange(M + 1), 1, paged_kv_indptr
    (cumsum of each row's valid count), paged_kv_indices (each row's valid entries, packed), last_page_len ones,
    q_scale = k_scale = 1.0, and the persistent work metadata the builder computes once per step with
    get_mla_metadata_v1(..., num_heads 16, 1, True, page_size 1, kv_granularity 16, max_seqlen_qo 1, uni_seqlen_qo 1,
    fast_mode True, max_split_per_batch)). The metadata, the padded query and the packed lists are staged outside the
    timed window (production builds them once per step, or per layer in a kernel of its own before this one)."""
    from aiter import dtypes, get_mla_metadata_info_v1, get_mla_metadata_v1
    from aiter.mla import mla_decode_fwd

    p = problem(shape)
    M, H = p["rows"], p["heads"]
    mla_heads = -(-H // 16) * 16
    device = inputs["q"].device
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    # sized as the builder sizes them: max_num_batched_tokens (16,384 in the recipe), the model dtype, fp8 KV
    (info_meta, info_indptr, info_set, info_rind, info_rfinal, info_rpartial) = get_mla_metadata_info_v1(
        max(M, MAX_BATCHED_TOKENS), 1, mla_heads, dtypes.bf16, dtypes.fp8, is_sparse=True, fast_mode=True)
    def stage(inputs):
        q, ind = inputs["q"], inputs["indices"]
        qpad = q if mla_heads == H else q.repeat_interleave(mla_heads // H, dim=1)
        counts = (ind >= 0).sum(dim=1).to(torch.int32)
        kv_indptr = torch.zeros(M + 1, dtype=torch.int32, device=device)
        kv_indptr[1:] = torch.cumsum(counts, 0)
        kv_indices = ind[ind >= 0].contiguous()
        qo_indptr = torch.arange(M + 1, dtype=torch.int32, device=device)
        last = torch.ones(M, dtype=torch.int32, device=device)
        meta = {name: torch.empty(size, dtype=dtype, device=device) for name, (size, dtype) in zip(
            ("work_meta_data", "work_info_set", "work_indptr", "reduce_indptr", "reduce_final_map",
             "reduce_partial_map"), (info_meta, info_set, info_indptr, info_rind, info_rfinal, info_rpartial))}
        get_mla_metadata_v1(qo_indptr, kv_indptr, last, mla_heads, 1, True, meta["work_meta_data"],
                            meta["work_info_set"], meta["work_indptr"], meta["reduce_indptr"],
                            meta["reduce_final_map"], meta["reduce_partial_map"], page_size=1, kv_granularity=16,
                            max_seqlen_qo=1, uni_seqlen_qo=1, fast_mode=True,
                            max_split_per_batch=_vllm_max_split(p["topk"], cus))
        torch.cuda.synchronize(device)
        one = torch.ones((), dtype=torch.float32, device=device)
        o = torch.empty((M, mla_heads, V_DIM), dtype=torch.bfloat16, device=device)
        return {**inputs, "qpad": qpad, "kv4": inputs["kv"].view(-1, 1, 1, QK_DIM), "qo_indptr": qo_indptr,
                "kv_indptr": kv_indptr, "kv_indices": kv_indices, "last": last, "one": one, "o": o, **meta}

    def call(staged, outputs):
        # vllm._aiter_ops._rocm_aiter_mla_decode_fwd_impl: positional q, kv, o, qo_indptr, kv_indptr, kv_indices,
        # last_page_lens, max_seqlen_qo; sm_scale, logit_cap, the scales and the work metadata by keyword
        mla_decode_fwd(staged["qpad"], staged["kv4"], staged["o"], staged["qo_indptr"], staged["kv_indptr"],
                       staged["kv_indices"], staged["last"], 1, sm_scale=SCALE, logit_cap=0.0,
                       q_scale=staged["one"], kv_scale=staged["one"], work_meta_data=staged["work_meta_data"],
                       work_indptr=staged["work_indptr"], work_info_set=staged["work_info_set"],
                       reduce_indptr=staged["reduce_indptr"], reduce_final_map=staged["reduce_final_map"],
                       reduce_partial_map=staged["reduce_partial_map"])
        return staged["o"]

    step = mla_heads // H
    return stage, _Held(call, lambda o: o[:, ::step] if step > 1 else o)


