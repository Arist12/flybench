"""Visible semantics test for the NVFP4 block-sparse GQA prefill task (FlyDSL tree; no aiter needed).

MiniMax-M3.1-Flash geometry (16 query heads : 1 KV head, d 128, 128-token pages): random NVFP4 pages (e2m1 codes,
e4m3 scales per 16 dims, fp32 global scales) packed in the kernel's page layout, top-16 block lists in random order
with -1 padding, causal tails, against an fp64 reference. The scored evaluation adds drawn shapes, seeds,
distributions and production-size pools.
"""

import pytest
import torch

from kernels.aiter.kernels.sparse_pa_nvfp4_prefill import sparse_pa_nvfp4_prefill

HQ, D, BLK = 16, 128, 128
DATA_B, SCALE_B = BLK * D // 2, BLK * D // 16
SIDE_B = DATA_B + SCALE_B
PAGE_B = 2 * SIDE_B
SCALE = 128 ** -0.5
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
CASES = [(96, 96, 30, 512), (5, 5, 1, 512), (40, 20, 17, 512)]
#: The task's tolerance (task.json: nvfp4 allclose, atol = rtol = 1e-1; D11's mixed-mla family value), the same
#: bound the scored gate applies: a candidate inside the gate must pass the self-test.
TOLERANCE = 0.1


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


def _reference(q, K, V, topk, bt, req, pos):
    """K / V [S, 128 tokens, 128] f64 per page; row t attends its listed blocks' tokens at positions <= pos[t]."""
    out = torch.empty(q.shape, dtype=torch.float64, device=q.device)
    tok = torch.arange(128, device=q.device)
    for t in range(q.shape[0]):
        blocks = topk[0, t][topk[0, t] >= 0].long()
        pages = bt[req[t], blocks].long()
        mask = ((blocks[:, None] * 128 + tok) <= pos[t]).reshape(-1)
        k = K[pages].reshape(-1, 128)[mask]
        v = V[pages].reshape(-1, 128)[mask]
        out[t] = torch.softmax((q[t].double() @ k.T) * SCALE, -1) @ v
    return out


def _case(M, R, nblk, S, gen):
    """B = M / R requests of nblk blocks each on distinct pages; rows: the last R positions; blocks: 0, own, others."""
    B = M // R
    seq = (nblk - 1) * 128 + torch.randint(R, 129, (B,), generator=gen)
    bt = (1 + torch.randperm(S - 1, generator=gen)[:B * nblk]).view(B, nblk).int()
    topk = torch.full((1, M, 16), -1, dtype=torch.int32)
    req = torch.arange(M) // R
    pos = seq[req] - R + torch.arange(M) % R
    for t in range(M):
        own = int(pos[t]) // 128
        rest = [b for b in torch.randperm(own, generator=gen).tolist() if b != 0][:14] if own > 0 else []
        sel = torch.tensor(sorted(set([0, own] + rest)))
        sel = sel[torch.randperm(sel.numel(), generator=gen)]
        topk[0, t, :sel.numel()] = sel.int()
    return seq.int(), bt, topk, req, pos


def _values(codes, scales, g):
    mag = torch.tensor(E2M1, dtype=torch.float64)[(codes & 7).long()]
    val = torch.where((codes & 8) > 0, -mag, mag)
    s = scales.view(torch.float8_e4m3fn).double()
    return (val.view(*codes.shape[:-1], 8, 16) * s[..., None]).view(codes.shape) * g


@pytest.mark.parametrize(("M", "R", "nblk", "S"), CASES)
def test_nvfp4_sparse_attention_matches_reference(M, R, nblk, S):
    gen = torch.Generator().manual_seed(M * 131 + nblk)
    seq, bt, topk, req, pos = _case(M, R, nblk, S, gen)
    codes = [torch.randint(0, 16, (S, BLK, D), generator=gen, dtype=torch.uint8) for _ in range(2)]
    scales = [torch.randint(0x30, 0x48, (S, BLK, D // 16), generator=gen, dtype=torch.uint8) for _ in range(2)]
    gk, gv = 0.75, 0.25
    pages = torch.cat([pack(codes[0][i:i + 64].cuda(), scales[0][i:i + 64].cuda(), codes[1][i:i + 64].cuda(),
                            scales[1][i:i + 64].cuda()) for i in range(0, S, 64)])
    K, V = _values(codes[0], scales[0], gk), _values(codes[1], scales[1], gv)
    q = torch.randn(M, HQ, D, generator=gen).to(torch.bfloat16)
    want = _reference(q, K, V, topk, bt, req, pos)
    dev = "cuda"
    out = torch.full((M, HQ, D), float("nan"), dtype=torch.bfloat16, device=dev)
    ks, vs = torch.tensor([gk], device=dev), torch.tensor([gv], device=dev)
    sparse_pa_nvfp4_prefill(q.to(dev), pages, topk.to(dev), bt.to(dev), req.int().to(dev), (pos + 1).int().to(dev),
                            SCALE, out=out, k_scale=ks, v_scale=vs)
    torch.cuda.synchronize()
    got = out.double().cpu()
    assert torch.isfinite(got).all()
    assert ((got - want).abs() <= TOLERANCE + TOLERANCE * want.abs()).all()
