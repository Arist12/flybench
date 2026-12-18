"""FlyDSL bench task: block-sparse GQA decode (MiniMax-M3.1-Flash's MSA attention), bf16 query over an NVFP4 paged
K/V cache, bf16 output.

Stock: `kernels/aiter/kernels/sparse_pa_nvfp4_decode.py::sparse_pa_nvfp4_decode`, aiter's FlyDSL NVFP4 sparse paged
attention (aiter main 7a8a0a37, imports rewritten only). The served case is MiniMax-M3.1-Flash on MI355X at TP4: 16
query heads share one KV head (d 128); each query row attends the causal tokens of the 16 128-token blocks its MSA
indexer picked (block 0 and the row's own block always among them), out of a paged cache that stores K and V as e2m1
values with an e4m3 scale per 16 dims and one fp32 scale per side. Verify steps carry R rows a request (DSpark 7: 8
rows; DSpark 3: 4). ATOM runs this kernel at aiter a485545d3 / FlyDSL 0.5.0, vLLM (recipes image) its in-tree FlyDSL
decode, vLLM (InferenceX image) amd_kernels' FlyDSL decode, SGLang its Gluon `flash_decode_nvfp4_gfx950`.

Trusted task layer: inputs, the fp32 reference, the PyTorch eager baseline, the adapter and production's kernels as
the external baselines. Shape keys: `M` query rows (`R` a request, M / R requests; a drawn M that R does not
divide takes R = gcd(M, R)), `N` valid blocks a row (16 for a
context of 16 blocks or more; fewer: the request's whole context), `S` cache pages (the rank's pool), `C` the
deployment (1 ATOM aiter FlyDSL, 2 vLLM recipes in-tree FlyDSL, 3 SGLang Gluon, 4 vLLM InferenceX amd_kernels).
"""

import json
import math

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float32

HQ, D, BLK, TOPK = 16, 128, 128, 16
DATA_B, SCALE_B = BLK * D // 2, BLK * D // 16
SIDE_B = DATA_B + SCALE_B  # 9216 bytes: one head's 128 tokens, one side
PAGE_B = 2 * SIDE_B  # one KV head: K side then V side
#: MiniMax-M3.1-Flash's softmax scale, head_dim ** -0.5 (every engine passes it).
SCALE = 128 ** -0.5
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
#: The byte every page holds before the cache writer fills it (0x77: e2m1 6 | 6, e4m3 448): a stray read is large.
FILL = 0x77
SPREAD = 1.25
#: Served contexts (p10 / p50 / p90 tokens): agentic requests (GLM-5.3's served requests, borrowed: no MiniMax capture).
CONTEXT_P10, CONTEXT_P50, CONTEXT_P90 = 29800, 106960, 206600
Z90 = 1.2815515655446004


def problem(shape):
    M = int(shape["M"])
    # R rows a request; a drawn M that R does not divide takes R = gcd(M, R) (every request has the same rows)
    R = math.gcd(M, max(1, int(shape.get("R", 1))))
    return {"rows": M, "per_req": R, "requests": M // R, "valid": min(max(1, int(shape.get("N", TOPK))), TOPK),
            # a pool too small for every request's shortest context grows to hold them
            "pages": max(int(shape["S"]), (M // R) * (TOPK + 3) + 1), "config": int(shape.get("C", 1))}


def output_specs(shape):
    return {"out": ((problem(shape)["rows"], HQ, D), torch.bfloat16)}


def context_lengths(count, generator, device):
    z = torch.randn(count, generator=generator, device=device, dtype=REF)
    low = math.log(CONTEXT_P50 / CONTEXT_P10) / Z90
    high = math.log(CONTEXT_P90 / CONTEXT_P50) / Z90
    return torch.exp(math.log(CONTEXT_P50) + z * torch.where(z < 0, low, high)).round().long()


# ---- the NVFP4 page layout (aiter's sparse_pa_nvfp4, vLLM's [pages, 2 * Hkv, 128, 72] view of the same bytes)

def _offsets(device):
    t = torch.arange(BLK, device=device)[:, None]
    d = torch.arange(D, device=device)[None, :]
    j = torch.arange(D // 16, device=device)[None, :]
    r = t % 32
    n = 4 * (r // 8) + r % 4
    return {"k_data": (t * (D // 2) + d // 2).expand(BLK, D),  # nibble d % 2
            "k_scale": ((((t // 32) * 4 + j // 2) * 16 + n) * 2 + (r % 8) // 4) * 2 + j % 2,
            "v_data": (((t // 8) * D + d) * 4 + (t % 8) // 2).expand(BLK, D),  # nibble t % 2
            "v_scale": (j * BLK + t).expand(BLK, D // 16)}


def quantize(x, global_scale):
    """x [..., 128] -> (e2m1 codes [..., 128] uint8, e4m3 scales [..., 8] uint8): per 16 dims scale = e4m3(amax / 6)
    of x / global_scale, code = the nearest e2m1 value of x / (global_scale * scale)."""
    g = (x.float() / global_scale).view(*x.shape[:-1], D // 16, 16)
    scale = (g.abs().amax(-1) / 6.0).clamp(min=2.0 ** -9, max=448.0).to(torch.float8_e4m3fn)
    y = g / scale.float()[..., None]
    grid = torch.tensor(E2M1, device=x.device)
    idx = (y.abs()[..., None] - grid).abs().argmin(-1)
    codes = idx.to(torch.uint8) | (((y < 0) & (idx > 0)).to(torch.uint8) << 3)
    return codes.view(x.shape), scale.view(torch.uint8)


def dequant(codes, scales, global_scale, dtype=None):
    dtype = REF if dtype is None else dtype
    mag = torch.tensor(E2M1, dtype=dtype, device=codes.device)[(codes & 7).long()]
    val = torch.where((codes & 8) > 0, -mag, mag)
    s = scales.view(torch.float8_e4m3fn).to(dtype)
    return (val.view(*codes.shape[:-1], D // 16, 16) * s[..., None]).view(codes.shape) * float(global_scale)


def pack(kc, ks, vc, vs):
    """codes [n, 128 tokens, 128] and scales [n, 128 tokens, 8] of K and V -> [n, PAGE_B] uint8 pages (one KV head)."""
    n, dev = kc.shape[0], kc.device
    o = _offsets(dev)
    page = torch.zeros((n, PAGE_B), dtype=torch.int32, device=dev)
    lo = (torch.arange(D, device=dev) % 2 == 0)[None, :].expand(BLK, D)
    kd = torch.where(lo, kc.int() & 15, (kc.int() & 15) << 4)
    page.index_add_(1, o["k_data"].reshape(-1), kd.reshape(n, -1))
    page[:, DATA_B + o["k_scale"].reshape(-1)] = ks.reshape(n, -1).int()
    vlo = (torch.arange(BLK, device=dev) % 2 == 0)[:, None].expand(BLK, D)
    vd = torch.where(vlo, vc.int() & 15, (vc.int() & 15) << 4)
    page.index_add_(1, SIDE_B + o["v_data"].reshape(-1), vd.reshape(n, -1))
    page[:, SIDE_B + DATA_B + o["v_scale"].reshape(-1)] = vs.reshape(n, -1).int()
    return page.to(torch.uint8)


def unpack(pages):
    """[n, PAGE_B] uint8 -> (kc, ks, vc, vs) as `pack` takes them."""
    n, dev = pages.shape[0], pages.device
    o = _offsets(dev)
    p = pages.long()
    kb = p[:, o["k_data"].reshape(-1)].view(n, BLK, D)
    odd = (torch.arange(D, device=dev) % 2 == 1)[None, None, :]
    kc = torch.where(odd, kb >> 4, kb & 15).to(torch.uint8)
    ks = p[:, DATA_B + o["k_scale"].reshape(-1)].view(n, BLK, D // 16).to(torch.uint8)
    vb = p[:, SIDE_B + o["v_data"].reshape(-1)].view(n, BLK, D)
    vodd = (torch.arange(BLK, device=dev) % 2 == 1)[None, :, None]
    vc = torch.where(vodd, vb >> 4, vb & 15).to(torch.uint8)
    vs = p[:, SIDE_B + DATA_B + o["v_scale"].reshape(-1)].view(n, BLK, D // 16).to(torch.uint8)
    return kc, ks, vc, vs


# ---- inputs

def _selections(p, ctx, gen, device):
    """Each row's blocks: block 0, the row's own block and N - 2 of one request-wide candidate set (SPREAD x), in a
    random order, then -1; a context of N blocks or fewer lists all its blocks."""
    M, R, B, N = p["rows"], p["per_req"], p["requests"], p["valid"]
    topk = torch.full((1, M, TOPK), -1, dtype=torch.int32, device=device)
    for b in range(B):
        nblk = -(-int(ctx[b]) // BLK)
        if nblk <= N:
            cand = torch.arange(1, nblk, device=device)
        else:
            cand = 1 + torch.randperm(nblk - 3, generator=gen, device=device)[:max(1, math.ceil(SPREAD * (N - 2)))]
        for i in range(R):
            local = (int(ctx[b]) - R + i) // BLK
            if nblk <= N:
                rows_blocks = torch.arange(0, local + 1, device=device)
            else:
                pick = cand[torch.randperm(cand.numel(), generator=gen, device=device)[:N - 2]]
                rows_blocks = torch.cat([torch.tensor([0, local], device=device), pick])
                rows_blocks = torch.unique(rows_blocks)
            rows_blocks = rows_blocks[torch.randperm(rows_blocks.numel(), generator=gen, device=device)]
            topk[0, b * R + i, :rows_blocks.numel()] = rows_blocks.to(torch.int32)
    return topk



def make_inputs(shape, seed, device):
    """A pool of S pages (every byte FILL until written; page 0 never used); each request holds a served context on
    pages scattered over the pool (contexts scaled down if the pool cannot hold them all), its R verify rows the last
    R positions; the written pages are every block a row lists, with q, keys and values drawn standard normal and
    K and V NVFP4-quantized, with the global scales production binds (1)."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    M, R, B, N, S = p["rows"], p["per_req"], p["requests"], p["valid"], p["pages"]
    if N < TOPK:
        ctx = (N - 1) * BLK + R + torch.randint(0, BLK - R + 1, (B,), generator=gen, device=device)
    else:
        ctx = context_lengths(B, gen, device).clamp(min=(TOPK + 2) * BLK + R)
        need = -(-ctx // BLK)
        if int(need.sum()) > S - 1:
            ctx = (ctx.to(REF) * (S - 1) / float(need.sum()) * 0.98).long().clamp(min=(TOPK + 2) * BLK + R)
            if int((-(-ctx // BLK)).sum()) > S - 1:  # the floor pushed it back over: every request its shortest
                ctx = torch.full_like(ctx, (TOPK + 2) * BLK + R)
    need = -(-ctx // BLK)
    if int(need.sum()) > S - 1:
        raise ValueError(f"{S} pages cannot hold {B} contexts")
    max_blocks = int(need.max())
    pool_pages = 1 + torch.randperm(S - 1, generator=gen, device=device)[:int(need.sum())]
    block_table = torch.zeros((B, max_blocks), dtype=torch.int32, device=device)
    start = 0
    for b in range(B):
        block_table[b, :int(need[b])] = pool_pages[start:start + int(need[b])].to(torch.int32)
        start += int(need[b])
    topk = _selections(p, ctx, gen, device)
    req = (torch.arange(M, device=device) // R)
    listed = torch.unique(torch.stack([req.repeat_interleave(TOPK), topk[0].reshape(-1).long()], 1)[
        topk[0].reshape(-1) >= 0], dim=0)                                            # (request, block) pairs
    phys = block_table[listed[:, 0], listed[:, 1]].long()
    n = phys.numel()
    q = torch.randn(M, HQ, D, generator=gen, device=device)
    k = torch.randn(n, BLK, D, generator=gen, device=device)
    v = torch.randn(n, BLK, D, generator=gen, device=device)
    # the global scales production binds: 1 (ATOM: torch.ones in build_kv_cache_tensor; vLLM: no kv scales)
    k_scale = torch.ones(1, dtype=torch.float32, device=device)
    v_scale = torch.ones(1, dtype=torch.float32, device=device)
    kc, ks = quantize(k, float(k_scale))
    vc, vs = quantize(v, float(v_scale))
    kv = torch.full((S, PAGE_B), FILL, dtype=torch.uint8, device=device)
    kv[phys] = pack(kc, ks, vc, vs)
    return {"q": q.to(torch.bfloat16), "kv": kv, "topk": topk, "block_table": block_table,
            "seq_lens": ctx.to(torch.int32), "k_scale": k_scale, "v_scale": v_scale}


# ---- reference

def _attention(inputs, shape, dtype, chunk=32):
    p = problem(shape)
    q, kv, topk, bt, seq = inputs["q"], inputs["kv"], inputs["topk"][0], inputs["block_table"], inputs["seq_lens"]
    M, R = p["rows"], p["per_req"]
    req = torch.arange(M, device=q.device) // R
    pos = (seq.long()[req] - R + torch.arange(M, device=q.device) % R)
    blocks = topk.long().clamp(min=0)
    phys = bt.long()[req[:, None], blocks]                                    # [M, 16]
    used, slot = torch.unique(phys[topk >= 0], return_inverse=True)
    kc, ks, vc, vs = unpack(kv[used])
    K = dequant(kc, ks, inputs["k_scale"], dtype)
    V = dequant(vc, vs, inputs["v_scale"], dtype)
    index = torch.zeros_like(phys)
    index[topk >= 0] = slot
    out = torch.empty((M, HQ, D), dtype=dtype, device=q.device)
    tok = torch.arange(BLK, device=q.device)
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        idx = index[s:e]
        valid = (topk[s:e] >= 0)[:, :, None] & ((blocks[s:e, :, None] * BLK + tok) <= pos[s:e, None, None])
        keys = K[idx].view(e - s, TOPK * BLK, D)
        vals = V[idx].view(e - s, TOPK * BLK, D)
        mask = valid.view(e - s, TOPK * BLK)
        logits = torch.einsum("rhd,rkd->rhk", q[s:e].to(dtype), keys) * SCALE
        logits = logits.masked_fill(~mask[:, None, :], float("-inf"))
        out[s:e] = torch.einsum("rhk,rkd->rhd", torch.softmax(logits, -1), vals)
    return out


def reference(inputs, shape):
    return {"out": _attention(inputs, shape, torch.float32)}



def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_attention(inputs, shape, torch.float32))


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry's launcher for the shape. Its split workspaces (one per concurrent launch: the kernel's
    default is one per device, which two streams would share) and the scale placeholder are allocated here, ahead of
    the call: a decode call is graph-captured from its first call, and the kernel refuses to allocate under capture."""
    from kernels.aiter.kernels.sparse_pa_nvfp4_entry import compile_sparse_pa_nvfp4_decode, prime_decode_workspaces

    prime_decode_workspaces(inputs["q"].device.index)
    return compile_sparse_pa_nvfp4_decode(problem(shape)["per_req"], SCALE)


def run(launch_, inputs, outputs, shape):
    launch_(outputs["out"], inputs["q"], inputs["kv"], inputs["topk"], inputs["block_table"], inputs["seq_lens"],
            inputs["k_scale"], inputs["v_scale"])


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


def external_atom_flydsl_nvfp4(shape, inputs, outputs):
    """ATOM's decode (rocm/atom-dev@sha256:57c08153, aiter a485545d3, FlyDSL 0.5.0; InferenceX's AgentX recipe):
    `SparseMHAPagedAttentionImpl._sparse_decode` -> `aiter.ops.flydsl.sparse_pa_nvfp4_decode(q [M, 16, 128] bf16,
    k_cache [pages, 18432] uint8, topk_idx [1, M, 16], block_table, seq_lens, scale, out=, k_scale=, v_scale=,
    query_len=8)`: this task's kernel at production's aiter and FlyDSL."""
    from aiter.ops.flydsl import sparse_pa_nvfp4_decode

    R = problem(shape)["per_req"]

    def stage(inputs):
        # ATOM's aiter allocates its default split workspace and scale placeholder on first use, which a graph
        # capture refuses: allocated here, outside it (as the starter's prepare does)
        from aiter.ops.flydsl.kernels.sparse_pa_nvfp4_decode import _split_buffers

        _split_buffers(inputs["q"].device.index)
        return inputs

    def call(staged, outs):
        sparse_pa_nvfp4_decode(staged["q"], staged["kv"], staged["topk"], staged["block_table"], staged["seq_lens"],
                               SCALE, out=outs["out"], k_scale=staged["k_scale"], v_scale=staged["v_scale"],
                               query_len=R)

    return stage, call


def external_vllm_flydsl_nvfp4(shape, inputs, outputs):
    """vLLM's decode (vLLM recipes image vllm/vllm-openai-rocm:minimax-m31-flash@sha256:ae868121, vLLM 8d0f05a0,
    FlyDSL 0.4.0): `MiniMaxM3SparseRocmNvfp4Impl.forward` -> `minimax_m3_nvfp4_sparse_decode_fly(q [M, 16, 128] bf16,
    kv_cache [pages, 2, 128, 72] uint8, topk [1, M, 16], block_table, seq_lens, scale, out, k_scale=layer._k_scale,
    v_scale=layer._v_scale, decode_query_len=4)`: the in-tree FlyDSL kernel (bf16 MFMA, K / V rounded to e4m3)."""
    from vllm.models.minimax_m3.amd.ops.nvfp4_sparse_decode.host import minimax_m3_nvfp4_sparse_decode_fly

    R = problem(shape)["per_req"]

    def call(staged, outs):
        minimax_m3_nvfp4_sparse_decode_fly(staged["q"], staged["kv4"], staged["topk"], staged["block_table"],
                                           staged["seq_lens"], SCALE, outs["out"], k_scale=staged["k_scale"],
                                           v_scale=staged["v_scale"], decode_query_len=R)

    def stage(inputs):
        return {**inputs, "kv4": inputs["kv"].view(-1, 2, BLK, 72)}

    return stage, call


def external_vllm_amdk_nvfp4(shape, inputs, outputs):
    """vLLM's decode in InferenceX's image (vllm/vllm-openai-rocm@sha256:f8e8ab23, amd_kernels 0dd38334a9, FlyDSL
    0.5.0; minimaxm31flash-fp4-mi355x-vllm-agentic-dspark): `akr_attn.decode` -> `amd_kernels.attention.
    nvfp4_sparse_decode_gqa16_d128_p128_top16.host.nvfp4_sparse_decode(q, kv_cache [pages, 2, 128, 72], topk,
    block_table, seq_lens, scale, out, k_scale, v_scale, decode_query_len=8, compute_type=float16)`. Production writes
    o_proj's MXFP8 input instead of `out` from 8 rows (`quant_out`); the bar runs the bf16-output variant."""
    from amd_kernels.attention.nvfp4_sparse_decode_gqa16_d128_p128_top16.host import nvfp4_sparse_decode

    R = problem(shape)["per_req"]

    def call(staged, outs):
        nvfp4_sparse_decode(staged["q"], staged["kv4"], staged["topk"], staged["block_table"], staged["seq_lens"],
                            SCALE, outs["out"], k_scale=staged["k_scale"], v_scale=staged["v_scale"],
                            decode_query_len=R, quant_out=None, compute_type=torch.float16)

    def stage(inputs):
        return {**inputs, "kv4": inputs["kv"].view(-1, 2, BLK, 72)}

    return stage, call


def sglang_cache(kv):
    """The task's pages as SGLang's MSA-v1 `Nvfp4Cache` pair: payload [pages, 128, 64] uint8 (dims 2j | 2j + 1 << 4),
    scales [pages, 128, 8] e4m3 bits, K and V apart."""
    out = []
    S = kv.shape[0]
    for side in range(2):
        payload = torch.empty((S, BLK, D // 2), dtype=torch.uint8, device=kv.device)
        scales = torch.empty((S, BLK, D // 16), dtype=torch.uint8, device=kv.device)
        for s in range(0, S, 4096):
            kc, ks, vc, vs = unpack(kv[s:s + 4096])
            c, sc = (kc, ks) if side == 0 else (vc, vs)
            payload[s:s + 4096] = (c[..., 0::2] & 15) | ((c[..., 1::2] & 15) << 4)
            scales[s:s + 4096] = sc
        out.append((payload, scales))
    return out


def external_sglang_gluon_nvfp4(shape, inputs, outputs, module="sglang.kernels.ops.attention.minimax_sparse.decode."
                                                                  "nvfp4_decode"):
    """SGLang's verify decode (InferenceX image lmsysorg/sglang:dev-minimax-m31-flash-mi35x@sha256:2d74f6ea, sglang
    amd-support-m31 855e3157d9): `minimax_sparse_decode` -> `flash_decode_with_gqa_share_sparse_nvfp4(q [M, 16, 128],
    k_cache / v_cache Nvfp4Cache (payload [pages, 128, 64], scales [pages, 128, 8]), req_to_token, seq_lens (a row's
    tokens), slot_ids (a row's request), 128, topk_idx [1, M, 16], sm_scale, k_scale=, v_scale=)` -> the Gluon
    `flash_decode_nvfp4_gfx950`, a new [M, 16, 128] output. Production asks for o_proj's fp8 input (`out_quant`); the
    bar runs the bf16-output variant. The cache conversion is staged outside the timed window."""
    import importlib

    from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache

    decode = importlib.import_module(module)
    p = problem(shape)
    M, R = p["rows"], p["per_req"]

    def stage(inputs):
        (kp, ksc), (vp, vsc) = sglang_cache(inputs["kv"])
        bt, seq = inputs["block_table"].long(), inputs["seq_lens"].long()
        t = torch.arange(bt.shape[1] * BLK, device=bt.device)
        req_to_token = (bt[:, t // BLK] * BLK + t % BLK).to(torch.int32)
        req = torch.arange(M, device=bt.device) // R
        rows_len = (seq[req] - R + 1 + torch.arange(M, device=bt.device) % R).to(torch.int32)
        return {"q": inputs["q"], "k": Nvfp4Cache(payload=kp, scales=ksc), "v": Nvfp4Cache(payload=vp, scales=vsc),
                "req_to_token": req_to_token, "seq": rows_len, "slots": req.to(torch.int32), "topk": inputs["topk"],
                "k_scale": float(inputs["k_scale"]), "v_scale": float(inputs["v_scale"])}

    def call(staged, outs):
        return decode.flash_decode_with_gqa_share_sparse_nvfp4(
            staged["q"], staged["k"], staged["v"], staged["req_to_token"], staged["seq"], staged["slots"], BLK,
            staged["topk"], sm_scale=SCALE, k_scale=staged["k_scale"], v_scale=staged["v_scale"])

    return stage, _Held(call, lambda out: {"out": out.view(M, HQ, D)})


