"""Visible semantics test for the DeepSeek-V4.1 sparse window + compressed MLA task (FlyDSL tree; no aiter needed).

Checks the contract on small DeepSeek-V4.1 geometries: 584-byte records (448 e4m3 NoPE values with one E8M0
exponent per 64, 64 bf16 rope values) in production's page layout (data rows, then their 8-byte trailers), a window
segment and a compressed segment with -1 entries, the per-head sink, the inverse rope of the last 64 dims, bf16 and
MXFP8 outputs, against an fp64 reference. The scored evaluation adds drawn shapes, seeds, distributions and
production-size pools.
"""

import pytest
import torch

from kernels.attention.mla_sparse_swa import mla_sparse_swa

SCALE = 512 ** -0.5
#: The task's tolerance (task.json: fp8 allclose, atol = rtol = 1e-1; D11's mixed-mla family value), the same
#: bound the scored gate applies: a candidate inside the gate must pass the self-test.
TOLERANCE = 0.1
# rows, heads, window entries, compressed entries, window / compressed page rows, MXFP8 output
CASES = [(6, 32, 128, 512, 256, 128, False), (5, 16, 128, 0, 256, 256, False), (7, 16, 128, 512, 32, 64, True),
         (3, 32, 100, 300, 32, 128, True)]


def _pages(n_pages, rows, gen):
    pb = -(-rows * 584 // 576) * 576
    pool = torch.randint(0, 256, (n_pages, pb), dtype=torch.uint8, generator=gen)
    keys = torch.randn(n_pages * rows, 512, generator=gen) * 3
    nope = keys[:, :448].view(-1, 7, 64)
    bits = (torch.ceil(torch.log2(nope.abs().amax(-1) / 448)) + 127).clamp(0, 254)
    pay = (nope * torch.pow(2.0, 127 - bits)[..., None]).to(torch.float8_e4m3fn).view(-1, 448).view(torch.uint8)
    rope = keys[:, 448:].to(torch.bfloat16).view(torch.uint8)
    for s in range(n_pages * rows):
        page, sip = divmod(s, rows)
        pool[page, sip * 576:sip * 576 + 448] = pay[s]
        pool[page, sip * 576 + 448:sip * 576 + 576] = rope[s]
        pool[page, rows * 576 + sip * 8:rows * 576 + sip * 8 + 7] = bits[s].to(torch.uint8)
    pool[0, 0:576].fill_(0x7F)  # a NaN record no index names
    dec = torch.cat([(pay.view(torch.float8_e4m3fn).double().view(-1, 7, 64)
                      * torch.pow(2.0, bits.double() - 127)[..., None]).view(-1, 448), rope.view(torch.bfloat16).double()], 1)
    return pool, dec


@pytest.mark.parametrize(("N", "H", "W", "E", "A", "B", "MX"), CASES)
def test_mla_sparse_swa_matches_attention(N, H, W, E, A, B, MX):
    gen = torch.Generator().manual_seed(N * 7 + H + E)
    pm, km = _pages(4, A, gen)
    ind_m = 1 + torch.randint(0, 4 * A - 1, (N, W), generator=gen, dtype=torch.int64)
    ind_m[:, W - 9:] = -1
    keys, inds = [km[ind_m.clamp(min=0)]], [ind_m]
    if E:
        pe, ke = _pages(6, B, gen)
        ind_e = 1 + torch.randint(0, 6 * B - 1, (N, E), generator=gen, dtype=torch.int64)
        ind_e[:, E - 33:] = -1
        keys.append(ke[ind_e.clamp(min=0)]); inds.append(ind_e)
    k, ind = torch.cat(keys, 1), torch.cat(inds, 1)
    q = torch.randn(N, H, 512, generator=gen).to(torch.bfloat16)
    sink = torch.randn(H, generator=gen) * 2
    pos = torch.randint(0, 4096, (N,), generator=gen)
    ang = torch.outer(torch.arange(4096, dtype=torch.float64), 1e4 ** (-torch.arange(32, dtype=torch.float64) / 32))
    cs = torch.cat([ang.cos(), ang.sin()], 1).float()
    logits = torch.einsum("nhd,nkd->nhk", q.double(), k) * SCALE
    logits = logits.masked_fill((ind < 0)[:, None, :], float("-inf"))
    p = torch.softmax(torch.cat([logits, sink.double()[None, :, None].expand(N, H, 1)], -1), -1)[..., :-1]
    want = torch.einsum("nhk,nkd->nhd", p, k)
    c, s = cs.double()[pos][:, None, :32], cs.double()[pos][:, None, 32:]
    ev, od = want[..., 448::2].clone(), want[..., 449::2].clone()
    want[..., 448::2], want[..., 449::2] = ev * c + od * s, od * c - ev * s
    dev = "cuda"
    view = lambda pool, rows: pool.to(dev)[:, :rows * 584].view(pool.shape[0], rows, 584)
    args = (q.to(dev), view(pm, A), ind_m.to(torch.int32).to(dev), view(pe, B) if E else None,
            ind_e.to(torch.int32).to(dev) if E else None, sink.to(dev), SCALE, cs.to(dev), pos.to(dev))
    if MX:
        out = torch.zeros(N, H * 512, dtype=torch.float8_e4m3fn, device=dev)
        sc = torch.zeros(N, H * 16, dtype=torch.uint8, device=dev)
        mla_sparse_swa(out, *args, out_scale=sc)
        got = (out.cpu().double().view(N, H, 16, 32) * torch.pow(2.0, sc.cpu().double().view(N, H, 16, 1) - 127)).view(N, H, 512)
    else:
        out = torch.full((N, H, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        mla_sparse_swa(out, *args)
        got = out.cpu().double()
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= TOLERANCE + TOLERANCE * want.abs()).all()
