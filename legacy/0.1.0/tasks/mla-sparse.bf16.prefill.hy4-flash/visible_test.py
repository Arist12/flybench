"""Visible semantics test for the sparse bf16 MLA prefill task (FlyDSL tree; no aiter needed).

Checks what the interface promises on Hy4-flash geometries: CSR index lists scattered over a bf16 pool, a per-head
attention sink, 4 and 8 heads, 512- and 2,048-wide index lists, rows whose list is shorter than the width, rows whose
top-k of a longer causal context is non-contiguous, and a NaN cache row no index names, against an fp64 reference.
"""

import pytest
import torch

from kernels.attention.mla_sparse_bf16_prefill import mla_sparse_bf16_prefill

SCALE = 1.0 / 16
#: The task's tolerance (task.json: bf16 allclose, atol = rtol = 2e-2; D11's bf16-KV attention family value), the
#: same bound the scored gate applies: a candidate inside the gate must pass the self-test.
TOLERANCE = 0.02
# (rows, heads, index width, pool rows)
CASES = [(64, 8, 512, 4096), (128, 4, 2048, 8192), (512, 4, 128, 4096)]


def _csr(rows, width, pool, device):
    """Row t's list: a random subset of the positions 1 .. t + 1 (slot 0 is the pool's NaN row); once a row has more
    than `width` earlier positions its subset is scattered, as production's DSA top-k indices are."""
    gen = torch.Generator().manual_seed(rows * 31 + width)
    lists, lengths = [], []
    for t in range(rows):
        n = min(t + 1, width)
        lists.append(1 + torch.randperm(t + 1, generator=gen)[:n])
        lengths.append(n)
    indptr = torch.zeros(rows + 1, dtype=torch.int32, device=device)
    indptr[1:] = torch.tensor(lengths, dtype=torch.int32, device=device).cumsum(0)
    return indptr, torch.cat(lists).to(torch.int32).to(device)


def _reference(q, kv, indptr, indices, sink):
    out = torch.empty(q.shape[0], q.shape[1], 512, dtype=torch.float64, device=q.device)
    for t in range(q.shape[0]):
        k = kv[indices[indptr[t]:indptr[t + 1]].long()].double()
        logits = (q[t].double() @ k.T) * SCALE
        s = torch.cat([logits, sink.double()[:, None]], 1)
        out[t] = torch.softmax(s, 1)[:, :-1] @ k[:, :512]
    return out


@pytest.mark.parametrize(("rows", "heads", "width", "pool"), CASES)
def test_mla_sparse_bf16_prefill_matches_attention(rows, heads, width, pool):
    torch.manual_seed(rows * 17 + heads)
    dev = "cuda"
    kv = torch.randn(pool, 576, device=dev).to(torch.bfloat16)
    kv[0] = float("nan")  # no index names it
    q = torch.randn(rows, heads, 576, device=dev).to(torch.bfloat16)
    sink = torch.randn(heads, device=dev) * 2
    indptr, indices = _csr(rows, width, pool, dev)
    out = torch.full((rows, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    mla_sparse_bf16_prefill(out, q, kv, indptr, indices, sink, SCALE)
    torch.cuda.synchronize()
    want = _reference(q, kv, indptr, indices, sink)
    assert torch.isfinite(out).all()
    assert ((out.double() - want).abs() <= TOLERANCE + TOLERANCE * want.abs()).all()
