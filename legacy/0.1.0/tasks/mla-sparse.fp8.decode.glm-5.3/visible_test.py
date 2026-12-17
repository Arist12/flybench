"""Visible semantics test for the sparse MLA decode task (FlyDSL tree; no aiter needed).

Checks what the interface promises on GLM-5.3 and GLM-5.3-Flash geometries: per-row top-k lists scattered over a pool
of cache rows, -1 padding, 8 and 16 heads, 576- and 512-dim records, fp8 and bf16 queries, rows of one request
sharing keys, a NaN-filled row that no index names, against an fp64 reference, with keys planted so the output does
not average to about 0. The scored evaluation adds drawn shapes,
seeds, distributions and production-size pools.
"""

import pytest
import torch

from kernels.attention.mla_sparse_decode import mla_sparse_decode

# rows, heads, rows per request, valid entries per row, pool rows, record dims, query dtype, index width
F8, BF16 = torch.float8_e4m3fn, torch.bfloat16
CASES = [(12, 8, 4, 2048, 200000, 576, F8, 2048), (6, 16, 6, 2048, 100000, 576, F8, 2048),
         (5, 16, 1, 100, 50000, 576, F8, 2048), (7, 8, 6, 1985, 60000, 576, F8, 2048),
         (12, 16, 6, 2051, 300000, 512, BF16, 2112)]
#: The task's tolerance (task.json: fp8 allclose, atol = rtol = 1e-1; D11's mixed-mla family value), the same
#: bound the scored gate applies: a candidate inside the gate must pass the self-test.
TOLERANCE = 0.1
SCALE = 1.0 / 16


def _reference(q, kv, indices):
    out = torch.empty(q.shape[0], q.shape[1], 512, dtype=torch.float64, device=q.device)
    for t in range(q.shape[0]):
        k = kv[indices[t][indices[t] >= 0].long()].double()
        out[t] = torch.softmax((q[t].double() @ k.T) * SCALE, -1) @ k[:, :512]
    return out


@pytest.mark.parametrize(("M", "H", "R", "N", "S", "D", "QT", "K"), CASES)
def test_mla_sparse_decode_matches_attention(M, H, R, N, S, D, QT, K):
    torch.manual_seed(M * 31 + H + N)
    dev = "cuda"
    kv = torch.randn(S, D, device=dev).to(torch.float8_e4m3fn)
    kv[0].view(torch.uint8).fill_(0x7F)    # a NaN row no index names
    q = torch.randn(M, H, D, device=dev).to(QT)
    indices = torch.full((M, K), -1, dtype=torch.int32, device=dev)
    for b in range(-(-M // R)):
        shared = 1 + torch.randperm(S - 1, device=dev)[: int(N * 1.25)]
        mean = q[b * R:(b + 1) * R].float().mean((0, 1))
        kv[shared[:4]] = (4 * 24 * mean / mean.norm()).to(torch.float8_e4m3fn)  # planted keys, shared by the rows
        for t in range(b * R, min(M, (b + 1) * R)):
            rest = 4 + torch.randperm(shared.numel() - 4, device=dev)[:N - 4]
            row = torch.cat([shared[:4], shared[rest]])
            indices[t, :N] = row[torch.randperm(N, device=dev)].to(torch.int32)
    out = torch.full((M, H, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    mla_sparse_decode(out, q, kv, indices, SCALE)
    torch.cuda.synchronize()
    want = _reference(q, kv, indices)
    assert torch.isfinite(out).all()
    assert ((out.double() - want).abs() <= TOLERANCE + TOLERANCE * want.abs()).all()
