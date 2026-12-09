"""FlyDSL bench task: sparse (DSA top-k) MLA prefill, bf16 query over an fp8_ds_mla latent cache (fp8 e4m3 latent
with fp32 power-of-two scales per 128 dims, bf16 rope), bf16 output.

Stock: `kernels/attention/mla_sparse_b128_prefill.py::mla_sparse_b128_prefill`, vLLM's FlyDSL sparse MLA kernel (its
in-tree copy of aiter's `sparse_mla_fp8ds_gfx950`, from the Kimi-K3.1-Pro image) ported to FlyDSL 0.5.5 with a
[T, K] top-k index mode. The served case is Kimi-K3.1-Pro on MI355X prefilling with its DSA indexer: each of a
prefill chunk's rows attends the (at most) 2,048 earlier cache records its indexer picked, 656 bytes each, 12 heads
a rank (96 over TP8). The deployment is Kimi-K3.1-Pro's single InferenceX AgentX deployment (vLLM PD, prefill TP8 EP8); its
VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA=1 path runs vLLM's FlyDSL `flydsl_sparse_mla_fp8ds_fwd`. SGLang TP8's HIP
`sparse_mla_prefill_gfx950` (chunks up to 4,096 rows) and its Triton
`triton_sparse_mla_fwd`; vLLM TP8 runs this FlyDSL kernel at FlyDSL 0.4.0.

Trusted task layer: inputs, the reference, the PyTorch eager baseline, the adapter and production's kernels as
the external baselines. Shape keys: `M` the chunk's rows (one request's consecutive positions O .. O + M - 1), `O`
the request's tokens before the chunk, `H` query heads, `K` index width (2,048), `S` cache records, `P` page size,
`C` the deployment (1 SGLang HIP, 2 SGLang Triton, 3 vLLM FlyDSL).
"""

import math

import torch

#: The dtype the task layer's float draws and reference math name (D11: fp32).
REF = torch.float32

LATENT, ROPE = 512, 64
QK_DIM, V_DIM = LATENT + ROPE, LATENT
RECORD = LATENT + 16 + 2 * ROPE  # 656
#: Kimi-K3.1-Pro's softmax scale: (qk_nope 128 + rope 64) ** -0.5.
SCALE = 0.07216878364870322
BLOCK = 64
ROW_NOISE = 0.3


def problem(shape):
    M, H = int(shape["M"]), int(shape["H"])
    O = int(shape.get("O", 0))
    return {"rows": M, "heads": H, "prefix": O, "context": O + M, "topk": int(shape.get("K", 2048)),
            "slots": int(shape["S"]), "page": int(shape.get("P", 64)), "config": int(shape.get("C", 1))}


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["rows"], p["heads"], V_DIM), torch.bfloat16)}


def encode(latent, rope):
    """fp8_ds_mla records of `latent` [n, 512] and `rope` [n, 64]: per 128 dims scale = 2^ceil(log2(amax / 448))
    (amax floored at 1e-4), as vLLM's and SGLang's cache writers store it."""
    n = latent.shape[0]
    blocks = latent.view(n, 4, 128)
    amax = blocks.abs().amax(-1).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    rec = torch.empty((n, RECORD), dtype=torch.uint8, device=latent.device)
    rec[:, :LATENT] = (blocks / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(n, LATENT).view(
        torch.uint8)
    rec[:, LATENT:LATENT + 16] = scale.float().contiguous().view(torch.uint8).view(n, 16)
    rec[:, LATENT + 16:] = rope.to(torch.bfloat16).contiguous().view(torch.uint8).view(n, 2 * ROPE)
    return rec


def decode(rec, dtype=None):
    dtype = REF if dtype is None else dtype
    """The [n, 576] keys of fp8_ds_mla records (latent x scale, then rope)."""
    n = rec.shape[0]
    lat = rec[:, :LATENT].contiguous().view(torch.float8_e4m3fn).to(dtype).view(n, 4, 128)
    scale = rec[:, LATENT:LATENT + 16].contiguous().view(torch.float32).to(dtype).view(n, 4, 1)
    rope = rec[:, LATENT + 16:].contiguous().view(torch.bfloat16).to(dtype)
    return torch.cat([(lat * scale).view(n, LATENT), rope], dim=1)


def make_inputs(shape, seed, device):
    """A cache of S fp8_ds_mla records (left as allocated: unlisted records may hold anything, record 0 excepted,
    which holds zeros) in pages of P rows (page 0 is the pool's padding page); the
    request's O + M tokens on pages scattered over the pool. Row r (position O + r) lists, in random order then -1 up
    to K: every position 0 .. O + r while there are at most K of them, else K of them picked by score, the scores of
    each block of BLOCK rows shared plus ROW_NOISE of each row's own. Only the request's own rows hold drawn values;
    q and the keys are drawn standard normal."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    M, H, O, L, K, S, P = (p[k] for k in ("rows", "heads", "prefix", "context", "topk", "slots", "page"))
    need = -(-L // P)
    if need > S // P - 1:
        raise ValueError("the pool is too small for the shape's context")
    pages = 1 + torch.randperm(S // P - 1, generator=gen, device=device)[:need]
    every = torch.arange(L, device=device)
    slot_of = (pages[every // P] * P + every % P).to(torch.int32)
    pool = torch.empty((S, RECORD), dtype=torch.uint8, device=device)
    pool[0] = 0
    q = torch.randn(M, H, QK_DIM, generator=gen, device=device)
    keys = torch.randn(L, QK_DIM, generator=gen, device=device)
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
    pool[slot_of.long()] = encode(keys[:, :LATENT], keys[:, LATENT:])
    return {"q": q.to(torch.bfloat16), "kv": pool, "indices": indices}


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
        flat = ind.clamp(min=0).long().reshape(-1)
        k = decode(kv[flat], torch.bfloat16).view(last - first, -1, QK_DIM)     # [c, K, 576]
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
    from kernels.attention.mla_sparse_b128_prefill import compile_mla_sparse_b128_prefill

    return compile_mla_sparse_b128_prefill()


def run(prepared, inputs, outputs, shape):
    prepared(outputs["out"], inputs["q"], inputs["kv"], inputs["indices"], SCALE)


def post_call(prepared, inputs, outputs, shape):
    """An external side whose production call returns a new tensor leaves it on the callable; it is copied into the
    output here, outside the timed window. The candidate writes the output in place."""
    take = getattr(prepared, "take", None)
    if take is not None:
        outputs["out"].copy_(take(outputs))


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
        return self.view(self._pop(outputs))

    def _pop(self, outputs):
        """The result of the call that was given `outputs` (matched by identity: a freed dict's id can be reused)."""
        i = next(i for i, (held, _) in enumerate(self.results) if held is outputs)
        return self.results.pop(i)[1]


def _sglang_q(q):
    """The query as SGLang's Kimi path holds it: nope head-major ([H, M, 512] memory), rope a view of [M, H, 192]."""
    M, H = q.shape[:2]
    nope = q[..., :LATENT].transpose(0, 1).contiguous().transpose(0, 1)
    qpe = torch.empty((M, H, 192), dtype=torch.bfloat16, device=q.device)
    qpe[..., 128:] = q[..., LATENT:]
    return nope, qpe[..., 128:]


def external_sglang_hip_fp8ds_prefill(shape, inputs, outputs):
    """SGLang's Kimi-K3.1-Pro prefill (lmsysorg/sglang@6af91676, kevin-mii/sglang-k31-amd e67b2062), chunks of at
    most 4,096 rows: `sparse_mla_prefill_gfx950(q_nope, q_rope, kv [S, 1, 656] fp8, page_table_1.unsqueeze(1),
    sm_scale, d_v 512, return_lse False)`, SGLang's HIP kernel (csrc/attention/sparse_mla_prefill_gfx950.cuh, JIT
    compiled by SGLang's load_jit), a new [M, 12, 512] bf16 tensor."""
    from sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx950 import sparse_mla_prefill_gfx950

    p = problem(shape)

    def stage(inputs):
        nope, rope = _sglang_q(inputs["q"])
        return {**inputs, "q_nope": nope, "q_rope": rope,
                "kv3": inputs["kv"].view(torch.float8_e4m3fn).view(-1, 1, RECORD),
                "ind3": inputs["indices"].unsqueeze(1)}

    def call(staged, outputs):
        return sparse_mla_prefill_gfx950(staged["q_nope"], staged["q_rope"], staged["kv3"], staged["ind3"], SCALE,
                                         d_v=V_DIM, return_lse=False)

    def view(result):
        out = result[0] if isinstance(result, tuple) else result
        return out.view(p["rows"], p["heads"], V_DIM)

    return stage, _Held(call, view)


def external_sglang_triton_fp8ds_prefill(shape, inputs, outputs):
    """SGLang's Kimi-K3.1-Pro prefill chunks above 4,096 rows (same image): `triton_sparse_mla_fwd(q_nope, q_rope, kv
    [S, 1, 656] fp8, page_table_1.unsqueeze(1), sm_scale, d_v 512, topk_length None, max_topk_length 2048)`, a new
    [1, M, 12, 512] bf16 tensor."""
    from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd

    p = problem(shape)

    def stage(inputs):
        nope, rope = _sglang_q(inputs["q"])
        return {**inputs, "q_nope": nope, "q_rope": rope,
                "kv3": inputs["kv"].view(torch.float8_e4m3fn).view(-1, 1, RECORD),
                "ind3": inputs["indices"].unsqueeze(1)}

    def call(staged, outputs):
        return triton_sparse_mla_fwd(q_nope=staged["q_nope"], q_rope=staged["q_rope"], kv=staged["kv3"],
                                     indices=staged["ind3"], sm_scale=SCALE, d_v=V_DIM, topk_length=None,
                                     max_topk_length=min(p["context"], p["topk"]))

    return stage, _Held(call, lambda out: out.view(p["rows"], p["heads"], V_DIM))


def external_vllm_flydsl_fp8ds_prefill(shape, inputs, outputs):
    """vLLM's Kimi-K3.1-Pro prefill (vllm/vllm-openai-rocm:kimi-k31-5c14fe8, a61996b4; FlyDSL 0.4.0):
    `vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla.flydsl_sparse_mla_fp8ds_fwd(q [M, 12, 576] bf16, kv [S, 1, 656],
    kv_indptr (arange(M + 1) * 2048), kv_indices (the [M, 2048] table flattened), softmax_scale, has_invalid True,
    out [M, 12, 512] bf16, return_lse False)`: the starting kernel's own source at production's FlyDSL; the CSR
    pointer is staged outside the timed window (vLLM builds it per step)."""
    from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla import flydsl_sparse_mla_fp8ds_fwd

    p = problem(shape)
    M, K = p["rows"], p["topk"]

    def stage(inputs):
        ind = inputs["indices"]
        indptr = torch.arange(M + 1, dtype=torch.int32, device=ind.device) * K
        return {**inputs, "indptr": indptr, "flat": ind.view(-1), "kv3": inputs["kv"].view(-1, 1, RECORD)}

    def call(staged, outputs):
        flydsl_sparse_mla_fp8ds_fwd(staged["q"], staged["kv3"], staged["indptr"], staged["flat"], SCALE,
                                    has_invalid=True, out=outputs["out"], return_lse=False)

    return stage, call


