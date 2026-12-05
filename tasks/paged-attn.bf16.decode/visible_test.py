"""Visible semantics test for the ragged paged-attention decode task (FlyDSL tree; no aiter needed).

Checks what the interface promises on Qwen geometries with a bf16 token-granular cache: sequences scattered over a
pool of slots with free ones between them, GQA groups, causal verify rows, varlen batches, against an fp64 reference,
with keys planted so the output does not average to about 0. The scored evaluation adds drawn shapes, seeds and
distributions.
"""

import pytest
import torch

from kernels.attention.pa_decode_ragged import pa_decode_ragged

# batch, context, query rows, query heads, KV heads, head size, varlen: Qwen3.8-2.4T TP8 decode, a verify-width case
# with two KV heads, one long context, a varlen head-128 case
CASES = [(2, 4099, 1, 8, 1, 256, False), (3, 65, 4, 16, 2, 256, False), (1, 32768, 1, 8, 1, 256, False),
         (4, 1027, 2, 8, 1, 128, True)]
RTOL, ATOL = 2 ** -7, 2 ** -7


def _reference(query, keys, values, indptr, indices, q_rows, group):
    D = query.shape[-1]
    out = torch.empty(query.shape, dtype=torch.float64, device=query.device)
    bounds = indptr.tolist()
    for b in range(len(bounds) - 1):
        rows = indices[bounds[b]:bounds[b + 1]].long()
        n = rows.numel()
        k, v = keys[rows].double(), values[rows].double()
        q = query[b * q_rows:(b + 1) * q_rows].double()
        masked = torch.arange(n, device=q.device)[None, :] > (n - q_rows + torch.arange(q_rows, device=q.device))[:, None]
        for g in range(k.shape[1]):
            logits = torch.einsum("qjd,kd->qjk", q[:, g * group:(g + 1) * group], k[:, g]) * D ** -0.5
            logits = logits.masked_fill(masked[:, None, :], float("-inf"))
            out[b * q_rows:(b + 1) * q_rows, g * group:(g + 1) * group] = torch.einsum("qjk,kd->qjd", logits.softmax(-1), v[:, g])
    return out


@pytest.mark.parametrize(("B", "N", "Q", "H", "G", "D", "varlen"), CASES)
def test_pa_decode_ragged_matches_attention(B, N, Q, H, G, D, varlen):
    torch.manual_seed(B * 7 + N + H)
    dev, group = "cuda", H // G
    lengths = torch.randint(Q, N + 1, (B,)) if varlen else torch.full((B,), N)
    indptr = torch.zeros(B + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(lengths, 0)
    used = int(indptr[-1])
    pool = used + used // 8 + 1
    indices = torch.randperm(pool)[:used].to(torch.int32).to(dev)
    indptr = indptr.to(dev)
    query = torch.randn(B * Q, H, D, device=dev).to(torch.bfloat16)
    keys = torch.randn(pool, G, D, device=dev).to(torch.bfloat16)
    values = torch.randn(pool, G, D, device=dev).to(torch.bfloat16)
    for b in range(B):                     # planted keys: first, last (last query row only), one in the middle
        n, first = int(lengths[b]), int(indptr[b])
        for pos in (0, n - 1, n // 3):
            for g in range(G):
                mean = query[b * Q:(b + 1) * Q, g * group:(g + 1) * group].float().mean((0, 1))
                keys[indices[first + pos].long(), g] = (4 * D ** 0.5 * mean / mean.norm()).to(torch.bfloat16)
    out = torch.full((B * Q, H, D), float("nan"), dtype=torch.bfloat16, device=dev)
    pa_decode_ragged(out, query, keys, values, indptr, indices, D ** -0.5)
    torch.cuda.synchronize()
    want = _reference(query, keys, values, indptr, indices, Q, group)
    assert torch.isfinite(out).all()
    assert ((out.double() - want).abs() <= ATOL + RTOL * want.abs()).all()
