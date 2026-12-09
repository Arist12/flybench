"""Visible semantics test for the FlyDSL bench aiter fp8 MQA logits task (used where aiter's own
op_tests/test_flydsl_fp8_mqa_logits.py is not the task's visible test).

Checks what the interface promises on a few shapes, against an fp64 reference on the exact fp8 codes and scales:
the served 32 x 128 heads over a long causal context, two sequences packed in one call, 64 heads, head size 64, rows
from the middle of a prefill step, GLM-5.3-Flash's k-pooled keys, the -inf outside every row's window where the kernel
masks (clean_logits=True), and the windows alone where the caller does (clean_logits=False). The scored evaluation
adds the timed and drawn shapes and fresh seeds.
"""

import pytest
import torch

from kernels.aiter.fp8_mqa_logits_kernels import flydsl_fp8_mqa_logits

FP8 = torch.float8_e4m3fn
# rows, keys, heads, head size, two sequences, key pool, extend rows after the call's, clean_logits
CASES = [(42, 20042, 32, 128, False, 1, 0, True), (373, 4373, 32, 128, True, 1, 0, True),
         (1, 1, 32, 128, False, 1, 0, True), (130, 777, 64, 128, False, 1, 0, True),
         (61, 1024, 32, 64, True, 1, 0, True), (500, 9000, 32, 128, False, 1, 700, False),
         (1024, 600, 32, 128, False, 4, 0, True), (257, 3001, 32, 128, False, 4, 131, False)]


def _ends(rows, keys, pool, after, dev):
    token = torch.arange(rows, device=dev) + (keys * pool - after - rows)
    return torch.div(token + 1, pool, rounding_mode="floor").clamp(min=0, max=keys)


@pytest.mark.parametrize(("M", "N", "H", "D", "two", "pool", "after", "clean"), CASES)
def test_fp8_mqa_logits_match_the_reference(M, N, H, D, two, pool, after, clean):
    torch.manual_seed(M * 31 + N)
    dev = "cuda"
    q = torch.randn(M, H, D, device=dev).to(FP8)
    k = torch.randn(N, D, device=dev) * torch.exp(torch.randn(N, 1, device=dev))
    scale = (k.abs().amax(dim=1) / 448.0).float()
    kv = (k / scale[:, None]).to(FP8)
    w = torch.randn(M, H, device=dev)
    if two:
        ma, na = M // 2, N // 2
        ks = torch.cat([torch.zeros(ma, device=dev), torch.full((M - ma,), na, device=dev)]).to(torch.int32)
        ke = torch.cat([_ends(ma, na, pool, 0, dev), _ends(M - ma, N - na, pool, after, dev) + na]).to(torch.int32)
    else:
        ks, ke = torch.zeros(M, dtype=torch.int32, device=dev), _ends(M, N, pool, after, dev).to(torch.int32)
    out = flydsl_fp8_mqa_logits(q, kv, scale, w, ks, ke, clean_logits=clean)
    torch.cuda.synchronize()
    assert tuple(out.shape) == (M, N)
    kd = kv.double() * scale.double()[:, None]
    want = torch.einsum("mhn,mh->mn", torch.einsum("mhd,nd->mhn", q.double(), kd).relu(), w.double())
    cols = torch.arange(N, device=dev)
    outside = (cols[None, :] < ks[:, None]) | (cols[None, :] >= ke[:, None])
    if clean:
        assert torch.equal(torch.isneginf(out), outside), "-inf exactly outside the windows"
    limit = 2e-4 * (w.double().abs() * q.double().norm(dim=-1)).sum(1)[:, None] * (scale.double() * kv.double().norm(dim=-1))[None, :]
    assert ((out.double() - want).abs().masked_fill(outside, 0) <= limit).all()
