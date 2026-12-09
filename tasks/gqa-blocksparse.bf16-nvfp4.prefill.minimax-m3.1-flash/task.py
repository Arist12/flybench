"""FlyDSL bench task: block-sparse GQA prefill (MiniMax-M3.1-Flash's MSA attention), bf16 query over an NVFP4 paged
K/V cache, bf16 output.

Stock: `kernels/aiter/kernels/sparse_pa_nvfp4_prefill.py::sparse_pa_nvfp4_prefill`, aiter's FlyDSL NVFP4 sparse
paged-attention prefill (aiter main 7a8a0a37, imports rewritten only). The served case is MiniMax-M3.1-Flash on MI355X
at TP4 prefilling a chunk: 16 query heads share one KV head (d 128); each chunk row attends the causal tokens of the
(at most) 16 128-token blocks its MSA indexer picked (block 0 and the row's own block always among them; a row with
16 blocks or fewer behind it lists them all), out of a paged cache that stores K and V as e2m1 values with an e4m3
scale per 16 dims and one fp32 scale per side; the chunk's own K / V are in the cache already. ATOM runs this kernel
at aiter a485545d3 / FlyDSL 0.5.0, vLLM (recipes image) its in-tree FlyDSL prefill (fp16 MFMA), vLLM (InferenceX
image) amd_kernels' FlyDSL prefill (fp16, lazy rescale), SGLang its Gluon `gluon_sparse_prefill`.

Trusted task layer: inputs, the fp32 reference, the PyTorch eager baseline, the adapter and production's kernels as
the external baselines. Shape keys: `M` the chunk's rows (one request's positions O .. O + M - 1), `O` the request's
tokens before the chunk, `S` cache pages (the rank's pool), `C` the deployment (1 ATOM aiter FlyDSL, 2 vLLM recipes
in-tree FlyDSL, 3 SGLang Gluon, 4 vLLM InferenceX amd_kernels).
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


def problem(shape):
    return {"rows": int(shape["M"]), "prefix": max(0, int(shape.get("O", 0))), "pages": int(shape["S"]),
            "config": int(shape.get("C", 1))}


def output_specs(shape):
    return {"out": ((problem(shape)["rows"], HQ, D), torch.bfloat16)}


# ---- inputs

def _selections(M, O, gen, device):
    """Row i (position O + i, block b = (O + i) // 128): blocks 0 .. b when b < 16, else block 0, block b and 14 of
    blocks 1 .. b - 1, preferring a chunk-wide candidate set of SPREAD x 14 blocks (neighbouring rows pick alike), in
    a random order, then -1."""
    nblk = -(-(O + M) // BLK)
    pos = O + torch.arange(M, device=device)
    local = pos // BLK
    cand = torch.zeros(nblk, device=device)
    pool = torch.arange(1, max(1, nblk - 1), device=device)
    cand[pool[torch.randperm(pool.numel(), generator=gen, device=device)[:math.ceil(SPREAD * (TOPK - 2))]]] = 1.0
    # float64 draws: float32 ones tie once 1 is added, and torch.topk breaks ties differently from process to
    # process (every worker must rebuild the same lists)
    score = torch.randn(M, nblk, generator=gen, device=device, dtype=torch.float64) + cand.to(torch.float64)
    blk = torch.arange(nblk, device=device)[None, :]
    score = score.masked_fill((blk < 1) | (blk >= local[:, None]), -1.0)
    width = min(TOPK - 2, nblk)
    others = torch.zeros((M, TOPK - 2), dtype=torch.long, device=device)
    ok = torch.zeros((M, TOPK - 2), dtype=torch.bool, device=device)
    others[:, :width] = score.topk(width, dim=1).indices
    ok[:, :width] = score.gather(1, others[:, :width]) >= 0
    rows = torch.cat([torch.zeros(M, 1, dtype=torch.long, device=device), local[:, None], others], 1)
    keep = torch.cat([torch.ones(M, 1, dtype=torch.bool, device=device), local[:, None] > 0, ok], 1)
    order = torch.argsort(torch.randn(M, TOPK, generator=gen, device=device, dtype=torch.float64)
                          + (~keep).to(torch.float64) * 2,
                          dim=1, stable=True)
    rows = torch.where(keep, rows, torch.full_like(rows, -1)).gather(1, order)
    return rows.to(torch.int32)[None]



def make_inputs(shape, seed, device):
    """A pool of S pages (every byte FILL until written; page 0 never used); the request's O + M tokens on pages
    scattered over the pool; the written pages are every block a row lists, with q, keys and values drawn standard
    normal and K and V NVFP4-quantized, with the global scales production binds (1)."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    M, O, S = p["rows"], p["prefix"], p["pages"]
    nblk = -(-(O + M) // BLK)
    if nblk > S - 1:
        raise ValueError(f"{S} pages cannot hold {O + M} tokens")
    block_table = (1 + torch.randperm(S - 1, generator=gen, device=device)[:nblk]).to(torch.int32)[None]
    topk = _selections(M, O, gen, device)
    listed = torch.unique(topk[topk >= 0].long())
    phys = block_table[0, listed].long()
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
    pos = O + torch.arange(M, device=device, dtype=torch.int32)
    return {"q": q.to(torch.bfloat16), "kv": kv, "topk": topk, "block_table": block_table,
            "row_req": torch.zeros(M, dtype=torch.int32, device=device), "row_pos": pos, "row_kv_lens": pos + 1,
            "k_scale": k_scale, "v_scale": v_scale}


# ---- reference

def _attention(inputs, shape, dtype, chunk=64):
    q, kv, topk, bt = inputs["q"], inputs["kv"], inputs["topk"][0], inputs["block_table"]
    M = q.shape[0]
    pos = inputs["row_pos"].long()
    blocks = topk.long().clamp(min=0)
    phys = bt.long()[inputs["row_req"].long()[:, None], blocks]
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
        valid = (topk[s:e] >= 0)[:, :, None] & ((blocks[s:e, :, None] * BLK + tok) <= pos[s:e, None, None])
        keys = K[index[s:e]].view(e - s, TOPK * BLK, D)
        vals = V[index[s:e]].view(e - s, TOPK * BLK, D)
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
    """The stock entry's launcher."""
    from kernels.aiter.kernels.sparse_pa_nvfp4_entry import compile_sparse_pa_nvfp4_prefill

    return compile_sparse_pa_nvfp4_prefill(SCALE)


def run(launch_, inputs, outputs, shape):
    launch_(outputs["out"], inputs["q"], inputs["kv"], inputs["topk"], inputs["block_table"], inputs["row_req"],
            inputs["row_kv_lens"], inputs["k_scale"], inputs["v_scale"])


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


def external_atom_flydsl_nvfp4_prefill(shape, inputs, outputs):
    """ATOM's prefill (rocm/atom-dev@sha256:57c08153, aiter a485545d3, FlyDSL 0.5.0; InferenceX's AgentX recipe):
    `SparseMHAPagedAttentionImpl._sparse_prefill` -> `aiter.ops.flydsl.sparse_pa_nvfp4_prefill(q [M, 16, 128] bf16,
    k_cache [pages, 18432] uint8, topk_idx [1, M, 16], block_tables, row_req_id, row_kv_lens, scale, out=, k_scale=,
    v_scale=)`: this task's kernel at production's aiter and FlyDSL."""
    from aiter.ops.flydsl import sparse_pa_nvfp4_prefill

    def call(staged, outs):
        sparse_pa_nvfp4_prefill(staged["q"], staged["kv"], staged["topk"], staged["block_table"], staged["row_req"],
                                staged["row_kv_lens"], SCALE, out=outs["out"], k_scale=staged["k_scale"],
                                v_scale=staged["v_scale"])

    return None, call


def external_vllm_flydsl_nvfp4_prefill(shape, inputs, outputs):
    """vLLM's prefill (vLLM recipes image vllm/vllm-openai-rocm:minimax-m31-flash@sha256:ae868121, vLLM 8d0f05a0,
    FlyDSL 0.4.0): `MiniMaxM3SparseRocmNvfp4Impl.forward` -> `minimax_m3_nvfp4_sparse_prefill(q [M, 16, 128] bf16,
    kv_cache [pages, 2, 128, 72] uint8, topk [1, M, 16], block_table, query_req_id, query_abs_pos, 1, scale, out,
    k_scale=layer._k_scale, v_scale=layer._v_scale)`: the in-tree FlyDSL kernel (fp16 MFMA)."""
    from vllm.models.minimax_m3.amd.ops.nvfp4_prefill.host import minimax_m3_nvfp4_sparse_prefill

    def stage(inputs):
        return {**inputs, "kv4": inputs["kv"].view(-1, 2, BLK, 72)}

    def call(staged, outs):
        minimax_m3_nvfp4_sparse_prefill(staged["q"], staged["kv4"], staged["topk"], staged["block_table"],
                                        staged["row_req"], staged["row_pos"], 1, SCALE, outs["out"],
                                        k_scale=staged["k_scale"], v_scale=staged["v_scale"])

    return stage, call


def external_vllm_amdk_nvfp4_prefill(shape, inputs, outputs):
    """vLLM's prefill in InferenceX's image (vllm/vllm-openai-rocm@sha256:f8e8ab23, amd_kernels 0dd38334a9, FlyDSL
    0.5.0): `akr_attn.kernels().sparse_prefill` = `amd_kernels.attention.nvfp4_sparse_prefill_gqa16_d128_p128_top16.
    host.nvfp4_sparse_prefill(q, kv_cache [pages, 2, 128, 72], topk, block_table, query_req_id, query_abs_pos, 1,
    scale, out, k_scale, v_scale, compute_dtype='fp16', lazy_rescale=True)`."""
    from amd_kernels.attention.nvfp4_sparse_prefill_gqa16_d128_p128_top16.host import nvfp4_sparse_prefill

    def stage(inputs):
        return {**inputs, "kv4": inputs["kv"].view(-1, 2, BLK, 72)}

    def call(staged, outs):
        nvfp4_sparse_prefill(staged["q"], staged["kv4"], staged["topk"], staged["block_table"], staged["row_req"],
                             staged["row_pos"], 1, SCALE, outs["out"], k_scale=staged["k_scale"],
                             v_scale=staged["v_scale"], compute_dtype="fp16", lazy_rescale=True)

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


def external_sglang_gluon_nvfp4_prefill(shape, inputs, outputs, module="sglang.kernels.ops.attention.minimax_sparse."
                                                                         "prefill.gluon_prefill"):
    """SGLang's extend (InferenceX image lmsysorg/sglang:dev-minimax-m31-flash-mi35x@sha256:2d74f6ea, sglang
    amd-support-m31 855e3157d9): `minimax_sparse_prefill` -> `gluon_sparse_prefill(q [M, 16, 128], Nvfp4Cache K / V,
    topk_idx [1, M, 16], req_to_token, req_pool_indices, cu_seqlens, seq_lens, prefix_lens, seq_lens_cpu, 128,
    sm_scale, k_scale, v_scale, q_lens_cpu)` (gathers the context into its SHUFFLE scratch, then the Gluon kernel), a
    new [M, 16, 128] output. Production may ask for o_proj's fp8 input (`out_quant`); the bar runs the bf16 output."""
    import importlib

    from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache

    prefill = importlib.import_module(module)
    p = problem(shape)
    M, O = p["rows"], p["prefix"]

    def stage(inputs):
        (kp, ksc), (vp, vsc) = sglang_cache(inputs["kv"])
        bt = inputs["block_table"].long()
        t = torch.arange(bt.shape[1] * BLK, device=bt.device)
        dev = bt.device
        return {"q": inputs["q"], "k": Nvfp4Cache(payload=kp, scales=ksc), "v": Nvfp4Cache(payload=vp, scales=vsc),
                "topk": inputs["topk"], "req_to_token": (bt[:, t // BLK] * BLK + t % BLK).to(torch.int32),
                "req": torch.zeros(1, dtype=torch.int32, device=dev),
                "cu": torch.tensor([0, M], dtype=torch.int32, device=dev),
                "seq": torch.tensor([O + M], dtype=torch.int32, device=dev),
                "prefix": torch.tensor([O], dtype=torch.int32, device=dev),
                "seq_cpu": torch.tensor([O + M], dtype=torch.int32),
                "k_scale": float(inputs["k_scale"]), "v_scale": float(inputs["v_scale"])}

    def call(staged, outs):
        return prefill.gluon_sparse_prefill(
            q=staged["q"], k_cache=staged["k"], v_cache=staged["v"], topk_idx=staged["topk"],
            req_to_token=staged["req_to_token"], req_pool_indices=staged["req"], cu_seqlens=staged["cu"],
            seq_lens=staged["seq"], prefix_lens=staged["prefix"], seq_lens_cpu=staged["seq_cpu"], block_size_k=BLK,
            sm_scale=SCALE, k_scale=staged["k_scale"], v_scale=staged["v_scale"], q_lens_cpu=[M])

    return stage, _Held(call, lambda out: {"out": out.view(M, HQ, D)})


