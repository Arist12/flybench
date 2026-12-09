"""Visible semantics test for the Muse Spark target-verify attention + RMSNorm + sigmoid gate task (FlyDSL tree; no
SGLang needed).

Checks the contract on small geometries: 8 verify rows a request, GQA 8, head 64, an fp8 e4m3 paged cache with a
scattered page table, full and 2047-key sliding layers, page 16 and 128, mixed contexts, against an fp64 reference.
The scored evaluation adds drawn shapes, seeds, distributions and production-size pools.
"""

import math

import pytest
import torch

from kernels.attention.paged_attn_norm_gate import paged_attn_norm_gate

# requests, KV heads, page, window, longest context
CASES = [(1, 2, 16, 0, 700), (3, 4, 128, 0, 1500), (2, 2, 16, 2047, 2600), (5, 4, 128, 2047, 1000)]


def _reference(q, k, v, table, seqused, gate, window, page):
    T, H, _ = q.shape
    out = torch.empty(T, H, 64, dtype=torch.float64)
    for b, s in enumerate(seqused.tolist()):
        pos = torch.arange(s)
        kk = k[table[b, pos // page].long(), pos % page].double()  # [s, G, 64]
        vv = v[table[b, pos // page].long(), pos % page].double()
        for i in range(8):
            p = s - 8 + i
            lo = 0 if not window else max(0, p - window + 1)
            for h in range(H):
                logits = kk[lo:p + 1, h // 8] @ q[8 * b + i, h].double() * 0.125
                out[8 * b + i, h] = torch.softmax(logits, 0) @ vv[lo:p + 1, h // 8]
    y = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + 1e-5)
    return y.reshape(T, -1) * torch.sigmoid(gate.double())


@pytest.mark.parametrize(("B", "G", "page", "window", "longest"), CASES)
def test_paged_attn_norm_gate_matches_reference(B, G, page, window, longest):
    gen = torch.Generator().manual_seed(B * 31 + G + page + window)
    H = 8 * G
    seqused = torch.tensor([longest] + [int(x) for x in torch.randint(9, longest, (B - 1,), generator=gen)]) + 8
    width = -(-int(seqused.max()) // page)
    pages = 1 + B * width
    table = (1 + torch.randperm(pages - 1, generator=gen)[:B * width]).view(B, width).to(torch.int32)
    q = torch.randn(8 * B, H, 64, generator=gen)
    q = (q / q.square().mean(-1, keepdim=True).sqrt() * 5.473).to(torch.bfloat16)
    k = torch.randn(pages, page, G, 64, generator=gen)
    k = (k / k.square().mean(-1, keepdim=True).sqrt()).to(torch.float8_e4m3fn)
    v = torch.randn(pages, page, G, 64, generator=gen).to(torch.float8_e4m3fn)
    gate = (torch.randn(8 * B, H * 64, generator=gen) * 2).to(torch.bfloat16)
    want = _reference(q, k, v, table, seqused, gate, window, page)
    dev = "cuda"
    y = torch.full((8 * B, H * 64), float("nan"), dtype=torch.bfloat16, device=dev)
    paged_attn_norm_gate(y, q.to(dev), k.to(dev), v.to(dev), table.to(dev), seqused.to(dev), gate.to(dev), window)
    got = y.cpu().double()
    assert torch.isfinite(got).all()
    rms = math.sqrt(float(want.square().mean()))
    assert ((got - want).abs() <= 2 ** -5 * (want.abs() + rms / 2)).all()
