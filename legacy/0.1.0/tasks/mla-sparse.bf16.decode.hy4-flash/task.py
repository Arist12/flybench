"""FlyDSL bench task: sparse (DSA top-k / sliding-window) MLA decode, bf16 query over a bf16 latent cache, bf16
output, with a per-head attention sink.

Stock: `kernels/attention/mla_sparse_bf16_decode.py::mla_sparse_bf16_decode`, an adaptation of the release's
`kernels/attention/mla_sparse_decode.py` starting kernel (written for this benchmark, fp8 cache) to Hy4-flash's
bf16 cache and per-head sink. The served case is Hy4-flash on MI355X at TP8 + DFly 5: every MLA layer's decode
attends, per query row, the keys its DSA indexer picked (2,048 entries in the DSA layers) or its 512-token sliding
window (the SWA layers), over a bf16 latent cache (512 latent dims, which are also the value, plus 64 rope dims);
vLLM runs aiter's Triton `sparse_mla_fwd` for it.

Trusted task layer: inputs, the fp32 reference, the PyTorch eager baseline, the adapter and production's kernel as
the external baseline. Shape keys: `M` query rows (the spec-verify width 6 x 1/2/4 requests), `H` heads a rank
holds (4 DSA / 8 SWA), `K` index width (2,048 DSA / 512 SWA), `N` valid entries a row (K: the captured calls carry
no -1 padding), `S` cache records (the context length / pool), `P` page size, `C` the call site (1 DSA, 2 SWA),
`W` the SWA window (512; 0 for DSA); `dtype` the cache's (bf16).
"""

import torch

#: The dtype the task layer's float draws and reference math name (D11: fp32).
REF = torch.float32

LATENT, ROPE = 512, 64
QK_DIM, V_DIM = LATENT + ROPE, LATENT
#: Hy4-flash's softmax scale: qk_head_dim 256 ** -0.5, as vLLM passes it to `sparse_mla_fwd`.
SCALE = 0.0625


def problem(shape):
    M, H = int(shape["M"]), int(shape["H"])
    K = int(shape.get("K", 2048))
    N = min(max(1, int(shape.get("N", K))), K)
    return {"rows": M, "heads": H, "topk": K, "valid": N, "slots": int(shape["S"]),
            "page": int(shape.get("P", 256)), "config": int(shape.get("C", 1))}


def output_specs(shape):
    p = problem(shape)
    return {"out": ((p["rows"], p["heads"], V_DIM), torch.bfloat16)}


def make_inputs(shape, seed, device):
    """`q` [M, H, 576] bf16 and a bf16 cache `kv` [S, 576]; row t attends N distinct cache rows, then -1 padding up
    to K. The draw runs between the timed calls; the harness marks its window, so its kernels are the harness's, not
    the candidate's."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    M, H, K, N, S = (p[key] for key in ("rows", "heads", "topk", "valid", "slots"))
    if N > S - 1:
        raise ValueError(f"mla-sparse.bf16.decode.hy4-flash: {N} keys from a {S}-record pool")
    q = torch.randn(M, H, QK_DIM, generator=gen, device=device).to(torch.bfloat16)
    kv = torch.randn(S, QK_DIM, generator=gen, device=device).to(torch.bfloat16)
    sink = torch.randn(H, generator=gen, device=device, dtype=torch.float32)
    indices = torch.full((M, K), -1, dtype=torch.int32, device=device)
    for t in range(M):
        indices[t, :N] = torch.randperm(S - 1, generator=gen, device=device)[:N].to(torch.int32) + 1
    return {"q": q, "kv": kv, "indices": indices, "sink": sink}


def _attention(inputs, shape, dtype):
    p = problem(shape)
    q, kv, indices, sink = inputs["q"], inputs["kv"], inputs["indices"], inputs["sink"]
    rows = p["rows"]
    valid = indices >= 0
    k = kv[indices.long().clamp(min=0)].to(dtype)                       # [M, K, 576], padding rows masked below
    logits = torch.einsum("mhd,mkd->mhk", q.to(dtype), k) * SCALE
    logits = logits.masked_fill(~valid[:, None, :], -1.0e30)
    s = sink.to(dtype)
    m = torch.maximum(logits.amax(-1), s)
    e = torch.exp(logits - m[..., None]) * valid[:, None, :]
    den = e.sum(-1) + torch.exp(s - m)
    return torch.einsum("mhk,mkv->mhv", e, k[:, :, :V_DIM]) / den[..., None]


def reference(inputs, shape):
    return {"out": _attention(inputs, shape, torch.float32)}


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_attention(inputs, shape, torch.float32))


def prepare(shape, inputs, outputs, launch=None):
    from kernels.attention.mla_sparse_bf16_decode import compile_mla_sparse_bf16_decode

    return compile_mla_sparse_bf16_decode()


def run(prepared, inputs, outputs, shape):
    prepared(outputs["out"], inputs["q"], inputs["kv"], inputs["indices"], SCALE, inputs["sink"])


def external_vllm_sparse_mla_bf16(shape, inputs, outputs):
    """vLLM's Hy4-flash decode at the recipe's image (vllm/vllm-openai-rocm nightly 1dd7481d, aiter 0.1.29.post1):
    one rank's `aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd(q [M, H, 576] bf16, kv [S, 1, 1, 576] bf16,
    kv_indptr [M + 1] i32, kv_indices (packed) i32, 0.0625, attn_sink=[H] f32, dot_precision='bf16',
    kv_lora_rank=512, qk_rope_head_dim=64, out [M, H, 512] bf16, return_lse=False)`. The CSR lists are staged
    outside the timed window."""
    from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

    p = problem(shape)
    M, N = p["rows"], p["valid"]

    def stage(inputs):
        ind = inputs["indices"]
        packed = ind[:, :N].reshape(-1).contiguous()
        indptr = torch.arange(0, M * N + 1, N, dtype=torch.int32).to(ind.device)
        return {**inputs, "indptr": indptr, "packed": packed, "kv4": inputs["kv"].view(-1, 1, 1, QK_DIM)}

    def call(staged, outputs):
        sparse_mla_fwd(staged["q"], staged["kv4"], staged["indptr"], staged["packed"], SCALE,
                       kv_scale=torch.empty(0, dtype=torch.float32, device=staged["q"].device),
                       kv_lora_rank=LATENT, qk_rope_head_dim=ROPE, has_invalid=False,
                       dot_precision="bf16", out=outputs["out"], attn_sink=staged["sink"], return_lse=False)

    return stage, call
