"""Visible semantics test for the bf16 sparse-MLA decode starter (FlyDSL tree; no aiter needed).

Hy4-flash geometries: 4 DSA heads with a 2,048-entry top-k list and 8 SWA heads with a 512-entry window, over a
bf16 latent cache with a per-head sink, against a float32 reference.
"""

import pytest
import torch

from kernels.attention.mla_sparse_bf16_decode import mla_sparse_bf16_decode

SCALE = 0.0625
CASES = [(6, 4, 2048, 2048, 8192), (6, 8, 512, 512, 8192), (12, 4, 2048, 1536, 16384), (24, 8, 512, 512, 32768)]


def _reference(q, kv, indices, sink):
    M, H, _ = q.shape
    out = torch.empty(M, H, 512, dtype=torch.float32, device=q.device)
    qf, kf, sf = q.float(), kv.float(), sink.float()
    for t in range(M):
        valid = indices[t]
        k = kf[valid[valid >= 0].long()]
        logits = (qf[t] @ k.T) * SCALE
        m = torch.maximum(logits.amax(-1), sf)
        e = torch.exp(logits - m[:, None])
        den = e.sum(-1) + torch.exp(sf - m)
        out[t] = (e @ k[:, :512]) / den[:, None]
    return out.to(torch.bfloat16)


@pytest.mark.parametrize(("M", "H", "K", "N", "S"), CASES)
def test_mla_sparse_bf16_decode_matches_attention(M, H, K, N, S):
    torch.manual_seed(M * 7 + H + K)
    q = torch.randn(M, H, 576, device="cuda").to(torch.bfloat16)
    kv = torch.randn(S, 576, device="cuda").to(torch.bfloat16)
    indices = torch.full((M, K), -1, dtype=torch.int32, device="cuda")
    for t in range(M):
        indices[t, :N] = (1 + torch.randperm(S - 1, device="cuda")[:N]).to(torch.int32)
    sink = torch.randn(H, device="cuda", dtype=torch.float32)
    out = torch.full((M, H, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    mla_sparse_bf16_decode(out, q, kv, indices, SCALE, sink)
    torch.cuda.synchronize()
    want = _reference(q, kv, indices, sink)
    assert ((out.float() - want.float()).abs() <= 2e-2 + 2e-2 * want.float().abs()).all()
