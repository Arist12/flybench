"""Visible semantics test for the QSA indexer logits tasks (FlyDSL tree; no aiter install needed).

Qwen4's indexer geometry (4 index heads of 128, compressed pages of 16 keys, compress ratio 4): rows of requests at
their own positions, pages scattered over the pool, rows that see no key, a call wider than its longest row, and a
call of more than 256 rows, against an fp64 reference over each row's visible keys. The scored evaluation adds drawn
shapes, seeds, distributions and production-size pools.
"""

import math

import pytest
import torch

from kernels.aiter.kernels.mqa_logits.qsa_flydsl_layout import qsa_paged_mqa_logits_flydsl

# rows, rows a request, request token counts, logits width
CASES = [(8, 4, [3000, 70], 1024), (5, 5, [21], 16), (300, 100, [100, 2000, 40000], 10000)]


@pytest.mark.parametrize(("R", "n", "L", "W"), CASES)
def test_qsa_indexer_logits_match_reference(R, n, L, W):
    torch.manual_seed(R * 7 + W)
    dev, pool, page = "cuda", 4096, 16
    counts = [n] * (len(L) - 1) + [R - n * (len(L) - 1)]
    q = torch.randn(R, 4, 128, device=dev).to(torch.bfloat16)
    cache = torch.randn(pool, page, 1, 128, device=dev).to(torch.bfloat16)
    table = torch.zeros(len(L), -(-W // page), dtype=torch.int32, device=dev)
    perm = torch.randperm(pool, device=dev).to(torch.int32)
    used = 0
    for b, length in enumerate(L):
        need = -(-(length // 4) // page)
        table[b, :need] = perm[used:used + need]
        used += need
    req = torch.repeat_interleave(torch.arange(len(L), device=dev), torch.tensor(counts, device=dev)).to(torch.int32)
    pos = torch.cat([torch.arange(length - m, length, device=dev) for length, m in zip(L, counts)]).to(torch.int32)
    ctx = torch.tensor(L, dtype=torch.int32, device=dev)
    logits = torch.full((R, W), float("nan"), dtype=torch.float32, device=dev)
    visible = torch.full((R,), -7, dtype=torch.int32, device=dev)
    qsa_paged_mqa_logits_flydsl(q, cache, table, req, pos, ctx, 4, math.sqrt(128), logits, visible, None)
    torch.cuda.synchronize()
    want_vis = torch.minimum((pos.long() + 1) // 4, ctx[req.long()].long() // 4)
    assert torch.equal(visible.long(), want_vis)
    for r in range(R):
        v = int(want_vis[r])
        if not v:
            continue
        b = int(req[r])
        keys = cache[table[b, : -(-v // page)].long()].reshape(-1, 128)[:v].double()
        want = (q[r].double() @ keys.T).relu().sum(0) / math.sqrt(128)
        tol = 1e-5 * q[r].double().norm(dim=-1).sum() / math.sqrt(128) * keys.norm(dim=-1)
        assert ((logits[r, :v].double() - want).abs() <= tol).all()
