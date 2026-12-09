"""Visible semantics test for the Muse Spark bf16-query GQA prefill task (FlyDSL tree; no SGLang needed).

Checks the contract on small geometries: a bf16 query, an fp8 e4m3 paged cache
with a scattered page table, requests with and without a cached prefix, full and sliding windows, page 16 to 128,
against an fp64 reference. The scored evaluation adds drawn shapes, seeds, distributions and production-size pools.
"""

import pytest
import torch

from kernels.attention.gqa_bf16_fp8_prefill import gqa_bf16_fp8_prefill

# KV heads, page, window, new tokens a request, cached prefixes
CASES = [(2, 16, 0, [30, 7], [1000, 0]), (4, 128, 0, [256, 1], [0, 3000]), (2, 16, 2047, [50, 300], [3000, 100]),
         (4, 64, 300, [27, 400], [0, 900])]


@pytest.mark.parametrize(("G", "page", "W", "new", "prefix"), CASES)
def test_gqa_bf16_fp8_prefill_matches_reference(G, page, W, new, prefix):
    gen = torch.Generator().manual_seed(G * 7 + page + W)
    H = 8 * G
    seq = [n + p for n, p in zip(new, prefix)]
    width = max(-(-s // page) for s in seq)
    pages = 1 + len(seq) * width
    table = (1 + torch.randperm(pages - 1, generator=gen)[:len(seq) * width]).view(len(seq), width).to(torch.int32)
    k = torch.randn(pages, page, G, 64, generator=gen)
    k = (k / k.square().mean(-1, keepdim=True).sqrt()).to(torch.float8_e4m3fn)
    v = torch.randn(pages, page, G, 64, generator=gen).to(torch.float8_e4m3fn)
    T = sum(new)
    q = torch.randn(T, H, 64, generator=gen)
    q = q / q.square().mean(-1, keepdim=True).sqrt() * 5.473
    q16 = q.to(torch.bfloat16)
    cu = torch.tensor([0] + torch.tensor(new).cumsum(0).tolist(), dtype=torch.int32)
    want = torch.empty(T, H, 64, dtype=torch.float64)
    for b, (n, s) in enumerate(zip(new, seq)):
        pos = torch.arange(s)
        kk = k[table[b, pos // page].long(), pos % page].double().repeat_interleave(8, 1)
        vv = v[table[b, pos // page].long(), pos % page].double().repeat_interleave(8, 1)
        p = (s - n) + torch.arange(n)
        logits = torch.einsum("thd,khd->thk", q16[cu[b]:cu[b + 1]].double(), kk) * 0.125
        vis = pos[None, :] <= p[:, None]
        if W:
            vis &= pos[None, :] > p[:, None] - W
        logits = logits.masked_fill(~vis[:, None, :], float("-inf"))
        want[cu[b]:cu[b + 1]] = torch.einsum("thk,khd->thd", torch.softmax(logits, -1), vv)
    dev = "cuda"
    out = torch.full((T, H, 64), float("nan"), dtype=torch.bfloat16, device=dev)
    gqa_bf16_fp8_prefill(out, q16.to(dev), k.to(dev), v.to(dev), cu.to(dev), torch.tensor(seq, device=dev),
                         table.to(dev), max(new), W)
    got = out.cpu().double()
    assert torch.isfinite(got).all()
    rms = float(want.square().mean().sqrt())
    assert ((got - want).abs() <= 2 ** -5 * (want.abs() + rms / 2)).all()
