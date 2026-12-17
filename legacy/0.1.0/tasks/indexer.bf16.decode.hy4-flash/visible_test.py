"""Visible semantics test for the Hy4-flash paged fp8 MQA-logits task.

Hy4's indexer geometry: 16 query heads of 128, a 64-key fp8 page with 64 fp32 scales, compress ratio 4, rows at
their own positions against the keys of their request. The test pads the 16 heads to the starter kernel's 32 and
preshuffles the cache exactly as the task layer's `prepare` does, then compares with an fp32 reference.
"""

import pytest
import torch

from kernels.aiter.kernels.mqa_logits.fp8_paged_mqa_logits_gfx950 import flydsl_fp8_paged_mqa_logits

FP8 = torch.float8_e4m3fn
HEADS, DIM, KB, INDEX_DIM = 16, 128, 64, 132
# rows, rows a request, request token counts, width
CASES = [(8, 4, [300, 70], 256), (5, 5, [21], 64), (300, 6, [1024, 2048, 4000], 1024)]


def _preshuffle(raw):
    pages = raw.shape[0]
    x = raw.view(torch.uint8).view(pages, KB // 16, 16, DIM // 32, 2, 16)
    return x.permute(0, 1, 3, 4, 2, 5).contiguous().view(pages, KB * DIM)


def _split_kv(rows, width):
    pages = -(-width // KB)
    return max(1, min(pages, -(-(256 * 3) // rows)))


@pytest.mark.parametrize(("R", "n", "L", "W"), CASES)
def test_hy4_indexer_logits_match_reference(R, n, L, W):
    torch.manual_seed(R * 17 + W)
    dev, pool = "cuda", 4096
    counts = [n] * (len(L) - 1) + [R - n * (len(L) - 1)]
    gen = torch.Generator(device=dev).manual_seed(R * 17 + W)
    q = torch.randn(R, HEADS, DIM, generator=gen, device=dev).clamp(-448, 448).to(FP8)
    w = torch.randn(R, HEADS, generator=gen, device=dev) * (HEADS * DIM) ** -0.5
    total = sum(-(-(max((length - m + 1 + j) // 4 for j in range(m))) // KB) for length, m in zip(L, counts))
    perm = torch.randperm(pool, generator=gen, device=dev)[:total].to(torch.int32)
    values = torch.empty(pool, KB, DIM, dtype=FP8, device=dev)
    scales = torch.empty(pool, KB, dtype=torch.float32, device=dev)
    k = torch.randn(total * KB, DIM, generator=gen, device=dev)
    scale = (k.abs().amax(dim=1).clamp_min(1e-4) / 448.0).float()
    values[perm] = (k / scale[:, None]).clamp(-448, 448).to(FP8).view(total, KB, DIM)
    scales[perm] = scale.view(total, KB)
    table = torch.zeros(len(L), W // KB, dtype=torch.int32, device=dev)
    used = 0
    ctx = []
    for b, (length, m) in enumerate(zip(L, counts)):
        vis = [min(W, max(0, (length - m + 1 + j) // 4)) for j in range(m)]
        ctx += vis
        need = -(-max(vis) // KB)
        table[b, :need] = perm[used:used + need]
        used += need
    row_table = table.repeat_interleave(torch.tensor(counts, device=dev), dim=0)
    visible = torch.tensor(ctx, dtype=torch.int32, device=dev)
    cache = torch.empty(pool, KB, 1, INDEX_DIM, dtype=torch.uint8, device=dev)
    flat = cache.view(torch.uint8).reshape(pool, KB * INDEX_DIM)
    flat[perm, : KB * DIM] = _preshuffle(values[perm].contiguous())
    flat[perm, KB * DIM:] = scales[perm].view(torch.uint8).reshape(total, KB * 4)
    q32 = torch.zeros(R, 1, 32, DIM, dtype=FP8, device=dev)
    q32[:, 0, :HEADS] = q
    w32 = torch.zeros(R, 32, dtype=torch.float32, device=dev)
    w32[:, :HEADS] = w
    out = torch.full((R, W), float("nan"), dtype=torch.float32, device=dev)
    flydsl_fp8_paged_mqa_logits(q32, cache, w32, out, visible.clamp_min(1)[:, None].contiguous(), row_table, W,
                                Preshuffle=True, KVBlockSize=KB, SplitKV=_split_kv(R, W))
    torch.cuda.synchronize()
    for r in range(R):
        v = int(visible[r])
        if not v:
            continue
        pages = row_table[r, : -(-v // KB)].long()
        keys = values[pages].reshape(-1, DIM)[:v].double() * scales[pages].reshape(-1)[:v].double()[:, None]
        score = (q[r].double() @ keys.T).relu()
        want = (score * w[r].double()[:, None]).sum(0)
        limit = 2e-4 * (w[r].double().abs() * q[r].double().norm(dim=-1)).sum() * keys.norm(dim=-1)
        assert ((out[r, :v].double() - want).abs() <= limit).all()
