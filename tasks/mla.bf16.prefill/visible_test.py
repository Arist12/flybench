"""Visible semantics test for the MLA prefill task (FlyDSL tree; no aiter needed).

Checks what the interface promises for one varlen call of vLLM's chunked-context MLA prefill on Kimi-K3's geometry:
192-dim queries and keys whose last 64 dims every head shares, 128-dim values sliced out of a wider tensor, packed
requests (cu_seqlens), a causal call over the new tokens and an unmasked call over a prefix chunk, the log-sum-exp
[H, total_q], against an fp64 reference, with keys planted so the output does not average to about 0. The scored
evaluation adds drawn shapes, seeds and distributions.
"""

import pytest
import torch

from kernels.attention.mla_prefill import mla_prefill_varlen

# requests, new tokens a request, keys a request in the call, causal, heads
CASES = [(1, 300, 300, True, 12), (3, 257, 257, True, 12), (2, 64, 3000, False, 12), (3, 1, 1100, False, 16)]
RTOL, ATOL, LSE_TOL = 2 ** -7, 2 ** -7, 1e-3


def _reference(q, k, v, B, M, N, causal):
    out, lse = [], []
    for b in range(B):
        qb, kb, vb = q[b * M:(b + 1) * M].double(), k[b * N:(b + 1) * N].double(), v[b * N:(b + 1) * N].double()
        logits = torch.einsum("mhd,nhd->hmn", qb, kb) * 192 ** -0.5
        if causal:
            masked = torch.arange(N, device=q.device)[None, :] > (N - M + torch.arange(M, device=q.device))[:, None]
            logits = logits.masked_fill(masked[None], float("-inf"))
        out.append(torch.einsum("hmn,nhd->mhd", logits.softmax(-1), vb))
        lse.append(logits.logsumexp(-1))
    return torch.cat(out), torch.cat(lse, dim=1)


@pytest.mark.parametrize(("B", "M", "N", "causal", "H"), CASES)
def test_mla_prefill_varlen_matches_attention(B, M, N, causal, H):
    torch.manual_seed(B * 31 + M * 7 + N + H)
    dev = "cuda"
    q = torch.randn(B * M, H, 192, device=dev).to(torch.bfloat16)
    kv = torch.randn(B * N, H, 256, device=dev).to(torch.bfloat16)
    rope = torch.randn(B * N, 1, 64, device=dev).to(torch.bfloat16)
    for b in range(B):  # planted keys per request: its first key, the first past the causal limit, its last
        for h in range(H):
            u = torch.randn(192, device=dev)
            u = u / u.norm()
            q[b * M:(b + 1) * M, h] = (q[b * M:(b + 1) * M, h].float() + 3 * u).to(torch.bfloat16)
            for pos in (0, N - M if causal else 0, N - 1):
                kv[b * N + pos, h, :128] = (11 * 192 ** 0.5 / 3 * u[:128]).to(torch.bfloat16)
    k = torch.cat([kv[..., :128], rope.expand(B * N, H, 64)], dim=-1)
    v = kv[..., 128:]
    cu_q = torch.arange(B + 1, device=dev, dtype=torch.int32) * M
    cu_k = torch.arange(B + 1, device=dev, dtype=torch.int32) * N
    out = torch.full((B * M, H, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    lse = torch.full((H, B * M), float("nan"), dtype=torch.float32, device=dev)
    mla_prefill_varlen(out, q, k, v, cu_q, cu_k, M, N, causal=causal, softmax_scale=192 ** -0.5, lse=lse)
    torch.cuda.synchronize()
    want, want_lse = _reference(q, k, v, B, M, N, causal)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    assert ((out.double() - want).abs() <= ATOL + RTOL * want.abs()).all()
    assert ((lse.double() - want_lse).abs() <= LSE_TOL * (1 + want_lse.abs())).all()
