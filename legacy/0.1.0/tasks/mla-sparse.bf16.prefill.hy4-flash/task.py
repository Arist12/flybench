"""Flybench bench task: sparse (DSA top-k / sliding-window) MLA prefill over a bf16 latent cache, bf16 query and
output, per-head attention sink.

The served case is Hy4-flash on MI355X prefilling with vLLM 0.34.1rc1.dev100 (TP8, DFly 5): every attention layer
runs `aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd` over the model's bf16 latent cache. A query row is
576 bf16 values (512 latent dims, then 64 rope dims); a cache record is the same 576 values, and a record's value is
its first 512 dims. Row t attends the cache records its row of the index stream names (CSR: `indptr[t]` ..
`indptr[t+1]`), plus one virtual per-head key with logit `sink[h]` and value 0:
`out[t,h] = softmax(scale * q[t,h] . k_i ++ sink[h]) . k_i[:512]`.
Twelve of the deployment's 42 layers are DSA layers (top-k 2,048, 32 heads -> 4 a rank) and thirty are sliding-window
layers (window 512, 64 heads -> 8 a rank); both call the same kernel with a 576-wide bf16 cache.

Trusted task layer: inputs, the fp32 reference, the PyTorch eager baseline, the adapter and production's kernel as
the external baseline. Shape keys: `M` the chunk's rows (one request's consecutive positions O .. O + M - 1), `O` the
request's tokens before the chunk, `H` query heads, `K` the index width (2,048 DSA, 512 SWA), `S` cache records,
`P` the deployment's cache page size, `C` the configuration (1 DSA, 2 SWA).
"""

import math

import torch

#: The dtype the task layer's float draws and reference math name (D11: fp32).
REF = torch.float32

LATENT, ROPE = 512, 64
QK_DIM, V_DIM = LATENT + ROPE, LATENT
#: Hy4-flash's softmax scale: (qk_nope 192 + rope 64) ** -0.5, as vLLM passes it.
SCALE = 0.0625
#: Rows the reference gathers at once (a bounded [chunk, K, 576] fp32 slab).
CHUNK = 16


def problem(shape):
    M, H = int(shape["M"]), int(shape["H"])
    return {"rows": M, "heads": H, "prefix": int(shape.get("O", 0)), "context": int(shape.get("O", 0)) + M,
            "index_width": int(shape["K"]), "slots": int(shape["S"]), "page": int(shape.get("P", 64)),
            "config": int(shape.get("C", 1))}


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["rows"], p["heads"], V_DIM), torch.bfloat16)}


def make_inputs(shape, seed, device):
    """A bf16 cache of S records (record 0 is zero; records no index names may hold anything), a request's M rows on
    positions O .. O + M - 1, each row's CSR index list (valid, causal positions; DSA rows list every earlier position
    while they number at most K, else K distinct earlier positions drawn at random; SWA rows list the last
    min(position + 1, K) positions), a randn per-head sink; q randn. The index structure is drawn on the host (a GPU
    draw between the calls would be a kernel the evaluator did not launch); the dense values are drawn on the device."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    hgen = torch.Generator().manual_seed(seed)
    M, H, O, K, S = (p[k] for k in ("rows", "heads", "prefix", "index_width", "slots"))
    if S < O + M:
        raise ValueError("the cache pool is too small for the shape's context")
    q = torch.randn(M, H, QK_DIM, generator=gen, device=device)
    kv = torch.randn(S, QK_DIM, generator=gen, device=device)
    kv[0] = 0
    sink = torch.randn(H, generator=gen, device=device)
    pos = O + torch.arange(M, dtype=torch.int64)
    lengths = (pos + 1).clamp(max=K)
    rows = []
    for t in range(M):
        n = int(lengths[t])
        if n == K:
            if p["config"] == 1:  # DSA: K distinct earlier positions drawn at random, in drawn order (production's
                # top-k over the index logits picks a scattered subset, never one contiguous block)
                rows.append(torch.randperm(int(pos[t]) + 1, generator=hgen)[:K])
            else:                 # SWA: the last K positions of the request
                rows.append(torch.arange(int(pos[t]) - K + 1, int(pos[t]) + 1))
        else:                     # every earlier position (and itself), in drawn order
            rows.append(torch.randperm(n, generator=hgen))
    indptr = torch.zeros(M + 1, dtype=torch.int32)
    indptr[1:] = torch.tensor([len(row) for row in rows], dtype=torch.int32).cumsum(0)
    indices = torch.cat(rows).to(torch.int32)
    return {"q": q.to(torch.bfloat16), "kv": kv.to(torch.bfloat16), "indptr": indptr.to(device),
            "indices": indices.to(device), "sink": sink}


def _attention(inputs, shape, dtype):
    """out [M, H, 512] in `dtype`: per-row softmax over the CSR entries and the sink, then P.V (V = k[:512])."""
    p = problem(shape)
    q, kv, indptr, indices, sink = (inputs[k] for k in ("q", "kv", "indptr", "indices", "sink"))
    M, H = p["rows"], p["heads"]
    out = torch.empty((M, H, V_DIM), dtype=dtype, device=q.device)
    for first in range(0, M, CHUNK):
        last = min(M, first + CHUNK)
        starts = indptr[first:last].long()
        lens = (indptr[first + 1:last + 1].long() - starts).tolist()
        width = max(lens)
        idx = torch.zeros((last - first, width), dtype=torch.int64, device=q.device)
        mask = torch.zeros((last - first, width), dtype=torch.bool, device=q.device)
        for i, (start, n) in enumerate(zip(starts.tolist(), lens)):
            idx[i, :n] = indices[start:start + n].long()
            mask[i, :n] = True
        k = kv[idx].to(dtype)                                                    # [c, K, 576]
        logits = torch.einsum("chd,ckd->chk", q[first:last].to(dtype), k) * SCALE
        logits = logits.masked_fill(~mask[:, None, :], float("-inf"))
        s = sink.to(dtype)[None, :, None].expand(last - first, H, 1)
        prob = torch.softmax(torch.cat([logits, s], -1), -1)[..., :-1]
        out[first:last] = torch.einsum("chk,ckd->chd", prob, k[..., :V_DIM])
        del k, logits, prob
    return out


def reference(inputs, shape):
    return {"out": _attention(inputs, shape, torch.float32)}


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_attention(inputs, shape, torch.float32))


def prepare(shape, inputs, outputs, launch=None):
    from kernels.attention.mla_sparse_bf16_prefill import compile_mla_sparse_bf16_prefill

    return compile_mla_sparse_bf16_prefill()


def run(prepared, inputs, outputs, shape):
    prepared(outputs["out"], inputs["q"], inputs["kv"], inputs["indptr"], inputs["indices"], inputs["sink"], SCALE)


def external_vllm_sparse_mla_bf16_prefill(shape, inputs, outputs):
    """vLLM 0.34.1rc1.dev100 (Hy4-flash, vllm/vllm-openai-rocm:nightly-c2cc003c5, TP8): the MLA prefill/extend path
    `_forward_mla_aiter` -> `rocm_aiter_ops.triton_sparse_mla_fwd` -> `aiter.ops.triton.attention.sparse_mla.
    sparse_mla_fwd(q [M, H, 576] bf16, kv [S, 1, 1, 576] bf16, out [M, H, 512] bf16, sm_scale 1/16, indptr [M+1],
    indices, kv_lora_rank 512, qk_rope_head_dim 64, attn_sink [H], has_invalid False)`: aiter 0.1.29.post1's Gluon
    sparse MLA on gfx950. The 4-D cache view is staged outside the timed window (vLLM hands the kernel that view)."""
    from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

    def stage(inputs):
        return {**inputs, "kv4": inputs["kv"].view(-1, 1, 1, QK_DIM)}

    def call(staged, outputs):
        sparse_mla_fwd(staged["q"], staged["kv4"], staged["indptr"], staged["indices"], SCALE,
                       kv_scale=None, kv_lora_rank=LATENT, qk_rope_head_dim=ROPE, has_invalid=False,
                       dot_precision="bf16", attn_sink=staged["sink"], out=outputs["out"], return_lse=False)

    return stage, call
