"""Visible semantics test for the fp8-KV sparse GQA prefill task (K/V float8 e4m3fn, unit scale) (FlyDSL tree; no aiter install needed).

Prefill rows of Qwen4's sparse attention: each row attends its own selection (every whole block while it sees at most
512, then the open block's causal tail, -1 after; positions mapped to pool slots by req_to_token), rows of a fresh
prompt and of a chunk after a prefix, group sizes 8 and 12, against an fp64 reference, at the task's tolerance
(task.json: fp8 allclose, atol = rtol = 1e-1). The scored evaluation adds drawn shapes, seeds, distributions and
production-size pools.
"""

import pytest
import torch

from kernels.aiter.qsa_sparse_decode import flydsl_qsa_sparse_decode, recommended_num_splits

# rows, request token counts (rows split evenly, the last request taking the rest), query heads, KV heads
CASES = [(64, [64], 16, 2), (300, [150, 9000], 24, 2), (130, [65, 2100], 8, 1)]
SCALE = 256 ** -0.5
#: The task's tolerance (task.json: fp8 allclose, atol = rtol = 1e-1; D11's mixed-mla family value), the same
#: bound the scored gate applies: a candidate inside the gate must pass the self-test.
TOLERANCE = 0.1


def _selection(seen, K=2051):
    """Every whole block (up to 512, the most recent ones beyond that), then the open block's tail, then -1."""
    row = torch.full((K,), -1, dtype=torch.int32)
    whole = seen // 4
    blocks = torch.arange(max(0, whole - 512), whole)
    listed = torch.cat([(blocks[:, None] * 4 + torch.arange(4)).reshape(-1), torch.arange(whole * 4, seen)])
    row[:listed.numel()] = listed.to(torch.int32)
    return row


@pytest.mark.parametrize(("M", "L", "H", "G"), CASES)
def test_gqa_sparse_fp8_prefill_matches_attention(M, L, H, G):
    torch.manual_seed(M + H)
    dev, S = "cuda", 200000
    n = -(-M // len(L))
    counts = [n] * (len(L) - 1) + [M - n * (len(L) - 1)]
    req_to_token = torch.stack([torch.randperm(S, device=dev)[:max(L)] for _ in L]).to(torch.int32)
    kc = torch.randn(S, G, 256, device=dev).to(torch.float8_e4m3fn)
    vc = torch.randn(S, G, 256, device=dev).to(torch.float8_e4m3fn)
    q = torch.randn(M, H, 256, device=dev).to(torch.bfloat16)
    rows_req = torch.repeat_interleave(torch.arange(len(L)), torch.tensor(counts)).to(torch.int32).to(dev)
    seq_lens = torch.cat([torch.arange(x - m + 1, x + 1) for x, m in zip(L, counts)]).to(torch.int32)
    indices = torch.stack([_selection(int(s)) for s in seq_lens]).to(dev)
    seq_lens = seq_lens.to(dev)
    out = torch.full((M, H, 256), float("nan"), dtype=torch.bfloat16, device=dev)
    splits = recommended_num_splits(M, G, 2051, q.device)
    flydsl_qsa_sparse_decode(q, kc, vc, req_to_token, rows_req, indices, seq_lens, SCALE, num_splits=splits, out=out)
    torch.cuda.synchronize()
    group = H // G
    for r in range(M):
        pos = indices[r].long()
        pos = pos[pos >= 0]
        slots = req_to_token[rows_req[r], pos].long()
        for g in range(G):
            logits = (q[r, g * group:(g + 1) * group].double() @ kc.view(torch.uint8)[slots, g].view(torch.float8_e4m3fn).double().T) * SCALE
            want = torch.softmax(logits, -1) @ vc.view(torch.uint8)[slots, g].view(torch.float8_e4m3fn).double()
            got = out[r, g * group:(g + 1) * group].double()
            assert ((got - want).abs() <= TOLERANCE + TOLERANCE * want.abs()).all()
