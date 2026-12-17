"""Visible semantics test for the fp8_ds_mla sparse MLA decode task (FlyDSL tree; no aiter needed).

Kimi-K3.1-Pro geometries: per-row top-k lists over a pool of 656-byte records, -1 padding, 12 and 96 heads, the
row LSE, against an fp64 reference, at the task's tolerance (task.json: fp8 allclose, atol = rtol = 1e-1). The
scored evaluation adds drawn shapes, seeds, distributions and production-size pools.
"""

import pytest
import torch

from kernels.attention.mla_sparse_b128_decode import mla_sparse_b128_decode

CASES = [(6, 12, 2048, 2048, 200000), (10, 96, 2048, 256, 100000), (5, 16, 2048, 37, 50000)]
SCALE = 192 ** -0.5
#: The task's tolerance (task.json: fp8 allclose, atol = rtol = 1e-1; D11's mixed-mla family value), the same
#: bound the scored gate applies: a candidate inside the gate must pass the self-test.
TOLERANCE = 0.1


def _records(S):
    x = torch.randn(S, 512, device="cuda")
    amax = x.view(S, 4, 128).abs().amax(-1).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    rec = torch.empty(S, 656, dtype=torch.uint8, device="cuda")
    rec[:, :512] = (x.view(S, 4, 128) / scale[..., None]).to(torch.float8_e4m3fn).view(S, 512).view(torch.uint8)
    rec[:, 512:528] = scale.float().contiguous().view(torch.uint8).view(S, 16)
    rec[:, 528:] = torch.randn(S, 64, device="cuda").to(torch.bfloat16).view(torch.uint8).view(S, 128)
    return rec


def _keys(rec):
    n = rec.shape[0]
    lat = rec[:, :512].contiguous().view(torch.float8_e4m3fn).double().view(n, 4, 128)
    scale = rec[:, 512:528].contiguous().view(torch.float32).double().view(n, 4, 1)
    return torch.cat([(lat * scale).view(n, 512), rec[:, 528:].contiguous().view(torch.bfloat16).double()], 1)


@pytest.mark.parametrize(("M", "H", "K", "N", "S"), CASES)
def test_mla_sparse_b128_decode_matches_attention(M, H, K, N, S):
    torch.manual_seed(M * 7 + H + N)
    rec = _records(S)
    q = torch.randn(M, H, 576, device="cuda").to(torch.bfloat16)
    indices = torch.full((M, K), -1, dtype=torch.int32, device="cuda")
    for t in range(M):
        indices[t, :N] = (1 + torch.randperm(S - 1, device="cuda")[:N]).to(torch.int32)
    out = torch.full((M, H, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    lse = torch.full((M, H), float("nan"), dtype=torch.float32, device="cuda")
    mla_sparse_b128_decode(out, q, rec, indices, SCALE, lse=lse)
    torch.cuda.synchronize()
    for t in range(M):
        k = _keys(rec[indices[t][indices[t] >= 0].long()])
        logits = (q[t].double() @ k.T) * SCALE
        want = torch.softmax(logits, -1) @ k[:, :512]
        assert ((out[t].double() - want).abs() <= TOLERANCE + TOLERANCE * want.abs()).all()
        want_lse = torch.logsumexp(logits, -1)
        assert ((lse[t].double() - want_lse).abs() <= TOLERANCE + TOLERANCE * want_lse.abs()).all()
