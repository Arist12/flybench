"""Visible semantics test for the Hy4-flash indexer scorer (fp8 MQA logits, 16 heads x 128, per-key scales).

Small shapes only: rows of one request with different windows, a row that sees one key, and a row that sees all keys,
against an fp32 reference over the dequantized fp8 operands.
"""

import torch

from kernels.aiter.fp8_mqa_logits_kernels import flydsl_fp8_mqa_logits

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
HEADS, DIM = 16, 128


def _e8m0(x):
    return torch.exp2(torch.ceil(torch.log2(x.abs().amax(dim=-1).clamp_min(1e-4) / FP8_MAX)))


def _case(rows, keys, ends):
    dev = "cuda"
    torch.manual_seed(rows * 37 + keys + sum(ends))
    qf = torch.randn(rows, HEADS, DIM, device=dev)
    q_scale = _e8m0(qf)
    q = (qf / q_scale[:, :, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    kf = torch.randn(keys, DIM, device=dev)
    k_scale = _e8m0(kf)
    kv = (kf / k_scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    hw = torch.randn(rows, HEADS, device=dev)
    weights = (hw * (HEADS ** -0.5 * DIM ** -0.5) * q_scale).float().contiguous()
    ks = torch.zeros(rows, dtype=torch.int32, device=dev)
    ke = torch.tensor(ends, dtype=torch.int32, device=dev)
    got = flydsl_fp8_mqa_logits(q, kv, k_scale.float().contiguous(), weights, ks, ke, clean_logits=True)
    torch.cuda.synchronize()
    want = torch.full((rows, keys), float("-inf"), device=dev)
    for r in range(rows):
        s = (q[r].float() @ kv.float().T).relu()
        want[r, : int(ke[r])] = (weights[r] @ s[:, : int(ke[r])]) * k_scale.float()[: int(ke[r])]
    live = torch.isfinite(want)
    diff = (got - want).abs()
    assert (diff[live] <= 1e-2 * want[live].abs() + 1e-2).all(), float(diff[live].max())
    assert (got[~live] == float("-inf")).all()


def test_three_windows():
    _case(3, 512, [1, 64, 512])


def test_single_key_and_full_width():
    _case(2, 2048, [1, 2048])
