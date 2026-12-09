"""FlyDSL bench task: sparse (DSA top-k) MLA decode, bf16 query over an fp8_ds_mla latent cache (fp8 e4m3 latent with
fp32 power-of-two scales per 128 dims, bf16 rope), bf16 output and, where production merges ranks, the row LSE.

Stock: `kernels/attention/mla_sparse_b128_decode.py::mla_sparse_b128_decode`, vLLM's FlyDSL sparse MLA kernel (its
in-tree copy of aiter's `sparse_mla_fp8ds_gfx950`, from the Kimi-K3.1-Pro image) ported to FlyDSL 0.5.5 with a
[T, K] top-k index mode. The served case is Kimi-K3.1-Pro on MI355X: every MLA layer's decode attends, per query row,
the 2,048 cache records its DSA indexer picked, 656 bytes each (512 e4m3 latent | 4 f32 scales | 64 bf16 rope).
The deployment is Kimi-K3.1-Pro's single InferenceX AgentX deployment (vLLM PD, decode TP8 EP1 DCP8); its
ROCM_AITER_MLA_SPARSE path runs aiter's Gluon `sparse_mla_fwd` with `return_lse`. SGLang TP8 (12 heads a rank)
runs SGLang's Triton `triton_sparse_mla_fwd`; vLLM TP8 with decode context parallelism
8 (all 96 heads a rank, each rank its 1/8 of the keys, the row LSE merged across ranks) runs aiter's Gluon
`sparse_mla_fwd`.

Trusted task layer: inputs, the fp32 reference, the PyTorch eager baseline, the adapter and production's kernels as
the external baselines. Shape keys: `M` query rows (`R` verify rows a request), `H` query heads, `K` index width
(2,048), `N` valid entries a row (the rest -1: 2,048 for a whole-context rank, 256 for one of 8 DCP ranks), `D` the
DCP degree (a rank holds 1/D of each context), `L` 2 when the LSE is an output too (1: the output only), `S` cache records (the rank's pool),
`P` page size, `C` the deployment (1 SGLang Triton, 2 vLLM DCP Gluon).
"""

import math

import torch

#: The dtype the task layer's float draws and reference math name (D11: fp32).
REF = torch.float32

LATENT, ROPE = 512, 64
QK_DIM, V_DIM = LATENT + ROPE, LATENT
RECORD = LATENT + 16 + 2 * ROPE  # 656
#: Kimi-K3.1-Pro's softmax scale: (qk_nope 128 + rope 64) ** -0.5, as both engines pass it.
SCALE = 0.07216878364870322
SPREAD = 1.25
#: Served contexts (p10 / p50 / p90 tokens): GLM-5.3's served requests, borrowed (no Kimi-K3.1-Pro context capture).
CONTEXT_P10, CONTEXT_P50, CONTEXT_P90 = 29800, 106960, 206600
Z90 = 1.2815515655446004


def problem(shape):
    M, H = int(shape["M"]), int(shape["H"])
    R = max(1, int(shape.get("R", 1)))
    K = int(shape.get("K", 2048))
    return {"rows": M, "heads": H, "per_req": R, "requests": -(-M // R), "topk": K,
            "valid": min(max(1, int(shape.get("N", K))), K), "lse": int(shape.get("L", 1)) == 2,
            "dcp": max(1, int(shape.get("D", 1))),
            "slots": int(shape["S"]), "page": int(shape.get("P", 64)), "config": int(shape.get("C", 1))}


def output_specs(shape):
    p = problem(shape)
    out = {"out": ((p["rows"], p["heads"], V_DIM), torch.bfloat16)}
    if p["lse"]:
        out["lse"] = ((p["rows"], p["heads"]), torch.float32)
    return out


def context_lengths(count, generator, device):
    z = torch.randn(count, generator=generator, device=device, dtype=REF)
    low = math.log(CONTEXT_P50 / CONTEXT_P10) / Z90
    high = math.log(CONTEXT_P90 / CONTEXT_P50) / Z90
    return torch.exp(math.log(CONTEXT_P50) + z * torch.where(z < 0, low, high)).round().long()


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
    """A cache of S records (left as allocated: unlisted records may hold anything, record 0 excepted, which holds
    zeros) in pages of P; each of the M / R requests holds a context drawn from the served contexts on pages scattered
    over the pool, and its R verify rows pick N of one shared set of SPREAD x N context positions, in random order,
    then -1 up to K. q and the keys are drawn standard normal.

    The page permutation and every index list are drawn or built on the host: the task layer's draw runs between the
    timed calls, and a GPU kernel the evaluator did not run before its first fence (randperm's CUB merge sort, the
    size sums, the index kernels) would fail attribution. The dense random values stay on the GPU."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    hgen = torch.Generator().manual_seed(seed)
    M, H, R, B, K, N, S, P = (p[k] for k in ("rows", "heads", "per_req", "requests", "topk", "valid", "slots",
                                             "page"))
    cand = max(N, int(math.ceil(SPREAD * N)))
    pages_free = S // P - 1
    ctx = (context_lengths(B, gen, device) // p["dcp"]).clamp(min=max(cand, N + R))
    need = -(-ctx // P)
    ctx_cpu, need_cpu = ctx.cpu(), need.cpu()
    if int(need_cpu.sum()) > pages_free:
        ctx = (ctx.to(REF) * pages_free / float(need_cpu.sum()) * 0.98).long().clamp(min=max(cand, N + R))
        need = -(-ctx // P)
        ctx_cpu, need_cpu = ctx.cpu(), need.cpu()
    if int(need_cpu.sum()) > pages_free:  # a drawn shape whose pool cannot hold its requests: the pool grows to fit them
        pages_free = int(need_cpu.sum())
        S = (pages_free + 1) * P
    pages = 1 + torch.randperm(pages_free, generator=hgen)[:int(need_cpu.sum())]
    pool = torch.empty((S, RECORD), dtype=torch.uint8, device=device)
    pool[0] = 0
    owned, start = [], 0
    for b in range(B):
        positions = torch.randperm(int(ctx_cpu[b]), generator=hgen)[:cand]
        mine = pages[start:start + int(need_cpu[b])]
        start += int(need_cpu[b])
        owned.append((mine[positions // P] * P + positions % P).to(torch.int32))
    owned = torch.stack(owned)
    rows = []
    for b in range(B):
        for _ in range(R):
            rows.append(owned[b, torch.randperm(cand, generator=hgen)[:N]])
    indices = torch.full((M, K), -1, dtype=torch.int32)
    indices[:, :N] = torch.stack(rows)[:M]
    indices = indices.to(device)
    used = owned.reshape(-1).long()
    used_gpu = used.to(device)
    q = torch.randn(M, H, QK_DIM, generator=gen, device=device)
    keys = torch.randn(used.numel(), QK_DIM, generator=gen, device=device)
    pool[used_gpu] = encode(keys[:, :LATENT], keys[:, LATENT:])
    return {"q": q.to(torch.bfloat16), "kv": pool, "indices": indices}


def _attention(inputs, shape, dtype):
    p = problem(shape)
    q, kv, indices = inputs["q"], inputs["kv"], inputs["indices"]
    out = torch.empty((p["rows"], p["heads"], V_DIM), dtype=dtype, device=q.device)
    lse = torch.empty((p["rows"], p["heads"]), dtype=dtype, device=q.device)
    for t in range(p["rows"]):
        k = decode(kv[indices[t][indices[t] >= 0].long()], dtype)
        logits = (q[t].to(dtype) @ k.T) * SCALE
        out[t] = torch.softmax(logits, -1) @ k[:, :V_DIM]
        lse[t] = torch.logsumexp(logits, -1)
    return out, lse


def reference(inputs, shape):
    out, lse = _attention(inputs, shape, torch.float32)
    return {"out": out, "lse": lse} if problem(shape)["lse"] else {"out": out}


def torch_eager(inputs, outputs, shape):
    out, lse = _attention(inputs, shape, torch.float32)
    outputs["out"].copy_(out)
    if "lse" in outputs:
        outputs["lse"].copy_(lse)


def prepare(shape, inputs, outputs, launch=None):
    from kernels.attention.mla_sparse_b128_decode import compile_mla_sparse_b128_decode

    return compile_mla_sparse_b128_decode()


def run(prepared, inputs, outputs, shape):
    prepared(outputs["out"], inputs["q"], inputs["kv"], inputs["indices"], SCALE, lse=outputs.get("lse"))


def post_call(prepared, inputs, outputs, shape):
    """An external side whose production call returns new tensors leaves them on the callable; they are copied into
    the outputs here, outside the timed window. The candidate writes the outputs in place."""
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
        return self.view(self._pop(outputs))

    def _pop(self, outputs):
        """The result of the call that was given `outputs` (matched by identity: a freed dict's id can be reused)."""
        i = next(i for i, (held, _) in enumerate(self.results) if held is outputs)
        return self.results.pop(i)[1]


def external_sglang_triton_fp8ds(shape, inputs, outputs):
    """SGLang's Kimi-K3.1-Pro decode (lmsysorg/sglang@6af91676, the kevin-mii/sglang-k31-amd fork at e67b2062; Triton
    3.8.0): DeepseekSparseAttnBackend target verify -> `triton_sparse_mla_fwd(q_nope [M, 12, 512] bf16 (head-major
    [12, M, 512] memory, as the absorbed query's batched matmul leaves it), q_rope [M, 12, 64] bf16 (a view of the
    [M, 12, 192] rope'd query, offset 128), kv [S, 1, 656] fp8 view of the records, page_table_1.unsqueeze(1)
    [M, 1, 2048], sm_scale, d_v 512, topk_length None, max_topk_length 2048)`, a new [1, M, 12, 512] bf16 tensor."""
    from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd

    p = problem(shape)
    M, H = p["rows"], p["heads"]

    def stage(inputs):
        q = inputs["q"]
        nope = q[..., :LATENT].transpose(0, 1).contiguous().transpose(0, 1)        # [M, H, 512], head-major
        qpe = torch.empty((M, H, 192), dtype=torch.bfloat16, device=q.device)
        qpe[..., 128:] = q[..., LATENT:]
        return {**inputs, "q_nope": nope, "q_rope": qpe[..., 128:],
                "kv3": inputs["kv"].view(torch.float8_e4m3fn).view(-1, 1, RECORD),
                "ind3": inputs["indices"].unsqueeze(1)}

    def call(staged, outputs):
        return triton_sparse_mla_fwd(q_nope=staged["q_nope"], q_rope=staged["q_rope"], kv=staged["kv3"],
                                     indices=staged["ind3"], sm_scale=SCALE, d_v=V_DIM, topk_length=None,
                                     max_topk_length=min(p["topk"], 2048))

    return stage, _Held(call, lambda out: {"out": out.view(M, H, V_DIM)})


def external_vllm_gluon_fp8ds_dcp(shape, inputs, outputs):
    """vLLM's Kimi-K3.1-Pro decode under decode context parallelism 8 (vllm/vllm-openai-rocm:kimi-k31-5c14fe8,
    a61996b4; InferenceX's AgentX recipe at concurrency 4-48): one rank's call, `aiter.ops.triton.attention.sparse_mla.
    sparse_mla_fwd(q [M, 96, 576] bf16, kv [S, 1, 656] uint8, kv_indptr [M + 1] (the rank's owned entries per row),
    kv_indices (packed), scale, attn_sink None, dot_precision 'bf16', extra_* None, has_invalid False, kv_lora_rank
    512, kv_scale None, out [M, 96, 512] bf16, out_mxfp8 None, q_scale None, qk_rope_head_dim 64, return_lse True)`,
    whose LSE the DCP merge then uses. The packed lists are staged outside the timed window."""
    from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

    p = problem(shape)
    M = p["rows"]

    def stage(inputs):
        ind = inputs["indices"]
        counts = (ind >= 0).sum(dim=1).to(torch.int32)
        indptr = torch.zeros(M + 1, dtype=torch.int32, device=ind.device)
        indptr[1:] = torch.cumsum(counts, 0)
        packed = torch.zeros(M * p["topk"], dtype=torch.int32, device=ind.device)
        valid = ind[ind >= 0]
        packed[:valid.numel()] = valid
        out = torch.empty((M, p["heads"], V_DIM), dtype=torch.bfloat16, device=ind.device)
        return {**inputs, "indptr": indptr, "packed": packed, "kv3": inputs["kv"].view(-1, 1, RECORD), "o": out}

    def call(staged, outputs):
        result = sparse_mla_fwd(staged["q"], staged["kv3"], staged["indptr"], staged["packed"], SCALE,
                                attn_sink=None, dot_precision="bf16", extra_indices=None, extra_indptr=None,
                                extra_kv=None, has_invalid=False, inv_rope_cos_sin_cache=None,
                                inv_rope_positions=None, kv_lora_rank=LATENT, kv_scale=None, out=staged["o"],
                                out_mxfp8=None, q_scale=None, qk_rope_head_dim=ROPE, return_lse=True)
        return result

    def view(result):
        out, lse = result if isinstance(result, tuple) else (result, None)
        return {"out": out, **({"lse": lse} if lse is not None else {})}

    return stage, _Held(call, view)


