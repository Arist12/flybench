"""FlyDSL bench task: sparse (DSA top-k) MLA prefill, fp8 e4m3fn query and latent cache, bf16 output.

Stock: `kernels/attention/mla_sparse_prefill.py::mla_sparse_prefill`, which the stock patch adds (no FlyDSL kernel ran
this op before it). The served case is GLM-5.3 on MI355X prefilling with its DSA indexer: each of a prefill chunk's
rows attends the (at most) 2,048 earlier cache rows its indexer picked (all of them while the row's position is below
2,048), over a token-granular latent cache (512 latent dims plus 64 rope dims per token, fp8, unit scales), heads
64 / TP. The same four deployments as the decode task, with the same kernels: SGLang FP8 (TileLang
`tilelang_sparse_fwd`, TP8 and TP4), SGLang MXFP4 (SGLang's Triton `triton_sparse_mla_fwd`, TP4) and vLLM FP8 (aiter's
asm `mla_decode_fwd` over per-row lists, heads padded to 16, TP8).

Trusted task layer: inputs, the reference, the PyTorch eager baseline, the adapter and production's kernels as
the external baselines. Shape keys: `M` the chunk's rows (one request's consecutive positions O .. O + M - 1), `O`
the tokens of the request before the chunk, `G` query heads / 8, `K` index width (2,048 for GLM-5.3's top-k; 2,112
for GLM-5.3-Flash's), `A` tokens a pooled index key covers (1: GLM-5.3, every key one token; 4: GLM-5.3-Flash's
KPool, whose rows list the 4 tokens of each of up to (K - 64) / 4 = 512 closed pools picked by score, plus the up to 3
tail tokens of the open pool), `S` cache rows (the deployment's pool), `P` its page size, `D` the record (1: 576 dims, 512 latent + 64
rope; 2: 512 dims, no rope), `Q` the query's dtype (1 fp8; 2 bf16), `C` the deployment (1 SGLang TileLang, 2 SGLang
Triton, 3 vLLM aiter, 4 SGLang TileLang for GLM-5.3-Flash); `dtype` the cache's (fp8).
"""

import math

import torch

QK_DIM, V_DIM = 576, 512
#: The record's dims per `D`: GLM-5.3's latent + rope, GLM-5.3-Flash's latent only (its value is the whole record).
QK_DIMS = {1: 576, 2: 512}
#: Index columns beyond the top-k a pooled (`A` > 1) row carries for its open pool's tail, padded to a multiple of 64.
TAIL_COLUMNS = 64
#: GLM-5.3's softmax scale: (qk_nope 192 + rope 64) ** -0.5, as every engine passes it.
SCALE = 0.0625
#: Rows that share one draw of key scores (the indexer's picks of neighbouring positions overlap).
BLOCK = 64
#: Weight of a row's own score noise against its block's shared scores (0: identical picks across the block).
ROW_NOISE = 0.3


def problem(shape):
    M, H = int(shape["M"]), 8 * int(shape["G"])
    O = int(shape.get("O", 0))
    K, A = -(-int(shape.get("K", 2048)) // 64) * 64, max(1, int(shape.get("A", 1)))   # K padded to 64, as serving pads it
    return {"rows": M, "heads": H, "prefix": O, "context": O + M, "topk": K, "pool": A,
            "picks": K - TAIL_COLUMNS if A > 1 else K, "slots": int(shape["S"]), "page": int(shape.get("P", 64)),
            "config": int(shape.get("C", 1)), "qk": QK_DIMS[int(shape.get("D", 1))],
            "q_bf16": int(shape.get("Q", 1)) == 2}


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["rows"], p["heads"], V_DIM), torch.bfloat16)}


def _fp8(values):
    return values.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


def make_inputs(shape, seed, device):
    """A cache of S rows of arbitrary finite fp8 bytes in pages of P rows (page 0 is the pool's padding page); the
    request's O + M tokens on pages scattered over the pool. Row r (position O + r) lists, in random order then -1 up
    to K: every position 0 .. O + r while there are at most K of them, else K of them picked by score, the scores of
    each block of BLOCK rows shared plus ROW_NOISE of each row's own. Only the request's own rows hold drawn values;
    q and the keys are drawn standard normal."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    if p["pool"] > 1:
        return _pooled_inputs(p, gen, device)
    M, H, O, L, K, S, P = (p[k] for k in ("rows", "heads", "prefix", "context", "topk", "slots", "page"))
    D = p["qk"]
    need = -(-L // P)
    if need > S // P - 1:  # a drawn shape whose pool cannot hold its context: the pool grows to fit it
        S = (need + 1) * P
    pages = 1 + torch.randperm(S // P - 1, generator=gen, device=device)[:need]
    every = torch.arange(L, device=device)
    slot_of = (pages[every // P] * P + every % P).to(torch.int32)
    pool = torch.randint(0, 256, (S, D), dtype=torch.uint8, generator=gen, device=device)
    pool[(pool & 0x7F) == 0x7F] = 0  # finite garbage: no fp8 NaN pattern
    q = torch.randn(M, H, D, generator=gen, device=device)
    keys = torch.randn(L, D, generator=gen, device=device)
    q = q if p["q_bf16"] else _fp8(q)
    indices = torch.full((M, K), -1, dtype=torch.int32, device=device)
    pos = O + torch.arange(M, device=device)
    dense = int((pos < K).sum())
    if dense:  # rows that see at most K positions list them all
        span = torch.arange(K, device=device)
        keep = span[None, :] <= pos[:dense, None]
        indices[:dense] = torch.where(keep, slot_of[span.clamp(max=L - 1)][None, :], -1)
    for first in range(dense, M, BLOCK):
        last = min(M, first + BLOCK)
        top = int(pos[last - 1]) + 1
        shared = torch.randn(top, generator=gen, device=device)
        rows = last - first
        score = shared[None, :] + ROW_NOISE * torch.randn(rows, top, generator=gen, device=device)
        score.masked_fill_(torch.arange(top, device=device)[None, :] > pos[first:last, None], -1.0)
        pick = score.topk(K, dim=1).indices.sort(dim=1).values  # the GPU's top-k returns its picks in no fixed order
        pick = pick.gather(1, torch.randn(rows, K, generator=gen, device=device).argsort(dim=1))
        indices[first:last] = slot_of[pick]
    pool[slot_of.long()] = _fp8(keys).view(torch.uint8)
    if p["q_bf16"]:
        q = q.to(torch.bfloat16)
    return {"q": q, "kv": pool.view(torch.float8_e4m3fn), "indices": indices}


def _pooled_inputs(p, gen, device):
    """`A` > 1 (GLM-5.3-Flash's KPool, as its indexer's `fast_kpool_topk_transform_fused` lists keys): every A tokens
    of a request close a pool; row r (position p = O + r) has c = (p + 1) // A closed pools and t = (p + 1) % A tail
    tokens. It lists the A tokens of every closed pool while c <= (K - 64) / A, else of (K - 64) / A pools picked by
    score (shared across each block of BLOCK rows plus ROW_NOISE of the row's own), then its t tail tokens, in random
    order, then -1 up to K. The request's tokens sit on pages scattered over the cache; the rest of it holds arbitrary
    finite bytes. The query is rounded to its dtype (`Q`)."""
    M, H, O, L, K, S, P, A, picks, D = (p[k] for k in ("rows", "heads", "prefix", "context", "topk", "slots", "page",
                                                       "pool", "picks", "qk"))
    groups = picks // A
    need = -(-L // P)
    if need > S // P - 1:  # a drawn shape whose pool cannot hold its context: the pool grows to fit it
        S = (need + 1) * P
    pages = 1 + torch.randperm(S // P - 1, generator=gen, device=device)[:need]
    every = torch.arange(L, device=device)
    token_slot = (pages[every // P] * P + every % P).to(torch.int32)
    cache = torch.randint(0, 256, (S, D), dtype=torch.uint8, generator=gen, device=device)
    cache[(cache & 0x7F) == 0x7F] = 0  # finite garbage: no fp8 NaN pattern
    q = torch.randn(M, H, D, generator=gen, device=device)
    keys = torch.randn(L, D, generator=gen, device=device)
    pos = O + torch.arange(M, device=device)
    closed = (pos + 1) // A
    slot_in_pool = torch.arange(A, device=device)
    indices = torch.full((M, K), -1, dtype=torch.int32, device=device)
    for first in range(0, M, BLOCK):
        last = min(M, first + BLOCK)
        rows = last - first
        top = max(1, int(closed[last - 1]))
        shared = torch.randn(top, generator=gen, device=device)
        score = shared[None, :] + ROW_NOISE * torch.randn(rows, top, generator=gen, device=device)
        mine = closed[first:last, None]
        score.masked_fill_(torch.arange(top, device=device)[None, :] >= mine, float("-inf"))
        take = min(top, groups)
        pick = score.topk(take, dim=1).indices.sort(dim=1).values  # the GPU's top-k: no fixed order
        ok = pick < mine  # a pool the row has closed, never one its top-k filled past the row
        tokens = (pick[..., None] * A + slot_in_pool).reshape(rows, take * A)
        listed = torch.where(ok.repeat_interleave(A, dim=1), token_slot[tokens.clamp(max=L - 1)], -1)
        # the open pool's tail: tokens A c .. O + r
        tail_pos = mine * A + torch.arange(A - 1, device=device)[None, :]
        tails = torch.where(tail_pos <= pos[first:last, None], token_slot[tail_pos.clamp(max=L - 1)], -1)
        listed = torch.cat([listed, tails], dim=1)
        order = torch.randn(rows, listed.shape[1], generator=gen, device=device).masked_fill(listed < 0, 2.0)
        listed = listed.gather(1, order.argsort(dim=1))
        indices[first:last, :listed.shape[1]] = listed
    cache[token_slot.long()] = _fp8(keys).view(torch.uint8)
    q = q.to(torch.bfloat16) if p["q_bf16"] else _fp8(q)
    return {"q": q, "kv": cache.view(torch.float8_e4m3fn), "indices": indices}


#: Rows the reference gathers at once.
CHUNK = 32


def _attention(inputs, shape, dtype):
    p = problem(shape)
    q, kv, indices = inputs["q"], inputs["kv"], inputs["indices"]
    M = p["rows"]
    out = torch.empty((M, p["heads"], V_DIM), dtype=dtype, device=q.device)
    for first in range(0, M, CHUNK):
        last = min(M, first + CHUNK)
        ind = indices[first:last]
        valid = ind >= 0
        k = kv[ind.clamp(min=0).long()].to(torch.bfloat16)               # [c, K, 576]
        logits = torch.einsum("chd,ckd->chk", q[first:last].to(torch.bfloat16), k).to(dtype) * SCALE
        logits.masked_fill_(~valid[:, None, :], float("-inf"))
        out[first:last] = torch.einsum("chk,ckd->chd", torch.softmax(logits, -1).to(torch.bfloat16),
                                       k[..., :V_DIM]).to(dtype)
        del k, logits
    return out


def reference(inputs, shape):
    return {"out": _attention(inputs, shape, torch.float32)}


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_attention(inputs, shape, torch.float32))


def prepare(shape, inputs, outputs, launch=None):
    from kernels.attention.mla_sparse_prefill import compile_mla_sparse_prefill

    return compile_mla_sparse_prefill()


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
    """SGLang's FP8 GLM-5.3 prefill (EXTEND; images 33efb7dc, sglang 1305b183 / 732d34b9): DeepseekSparseAttnBackend
    `_forward_tilelang` -> `tilelang_sparse_fwd(q [M, H, 576] fp8, kv_cache [S, 1, 576] fp8, page_table_1.unsqueeze(1)
    [M, 1, 2048] int32, sm_scale 1/16, d_v 512)` (the top-k width is a multiple of 64: no padding), TileLang's fp8
    partial kernel and its combine, a new [1, M, H, 512] bf16 tensor."""
    _pin_tilelang_arch()
    from sglang.kernels.ops.attention.dsa.tilelang_kernel import tilelang_sparse_fwd

    p = problem(shape)

    def stage(inputs):
        return {**inputs, "kv3": inputs["kv"].view(-1, 1, p["qk"]), "ind3": inputs["indices"].unsqueeze(1)}

    def call(staged, outputs):
        return tilelang_sparse_fwd(q=staged["q"], kv=staged["kv3"], indices=staged["ind3"], sm_scale=SCALE, d_v=V_DIM)

    return stage, _Held(call, lambda out: out.view(p["rows"], p["heads"], V_DIM))


def external_sglang_triton_sparse(shape, inputs, outputs):
    """SGLang's MXFP4 GLM-5.3 prefill (EXTEND; image bb337091, sglang ca4bedff): DeepseekSparseAttnBackend.forward_extend
    -> `triton_sparse_mla_fwd(q_nope = q[..., :512], q_rope = q[..., 512:] (strided views of the
    [M, 16, 576] fp8 query), kv [S, 1, 576] fp8, page_table_1.unsqueeze(1), sm_scale 1/16, d_v 512,
    topk_length None, max_topk_length min(max_seq_len_k, 2048))`, a new [1, M, H, 512] bf16 tensor (single-pass `_sparse_mla_fused_kernel`
    or split-K, by its own choice)."""
    from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd

    p = problem(shape)

    def stage(inputs):
        q = inputs["q"]
        return {**inputs, "q_nope": q[..., :V_DIM], "q_rope": q[..., V_DIM:], "kv3": inputs["kv"].view(-1, 1, QK_DIM),
                "ind3": inputs["indices"].unsqueeze(1)}

    def call(staged, outputs):
        return triton_sparse_mla_fwd(q_nope=staged["q_nope"], q_rope=staged["q_rope"], kv=staged["kv3"],
                                     indices=staged["ind3"], sm_scale=SCALE, d_v=V_DIM, topk_length=None,
                                     max_topk_length=min(p["context"], p["topk"]))

    return stage, _Held(call, lambda out: out.view(p["rows"], p["heads"], V_DIM))


#: vLLM's max_num_batched_tokens in the GLM-5.3 recipe (the capture's reduce_indptr holds 16,385 entries).
MAX_BATCHED_TOKENS = 16384


def _vllm_max_split(topk, cus):
    """vLLM v0.29.0 ROCMAiterMLASparseMetadataBuilder._sparse_decode_max_split at a long context: the next power of
    two of min(max_seq_len, topk) // 128, capped by the CU count."""
    work = max(1, min(topk, topk) // 128)
    return min(1 << (work - 1).bit_length(), cus)


def external_vllm_aiter_sparse(shape, inputs, outputs):
    """vLLM's FP8 GLM-5.3 prefill (EXTEND / MIXED rows; vllm/vllm-openai-rocm:v0.29.0, e5e47f6a; amd-aiter 0.1.19): the
    same sparse path as its decode, ROCMAiterMLASparseImpl.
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
                            max_split_per_batch=_vllm_max_split(min(p["context"], p["topk"]), cus))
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


