"""Visible semantics test for the fp8-KV sparse GQA decode task (K/V float8 e4m3fn, unit scale) (FlyDSL tree; no aiter install needed).

Qwen4 geometries: query rows over their own selected request positions (mapped to pool slots by req_to_token),
-1 padding and positions at or past a row's seq_len skipped, group sizes 8 and 12, against an fp64 reference, at the
task's tolerance (task.json: fp8 allclose, atol = rtol = 1e-1). The scored evaluation adds drawn shapes, seeds,
distributions and production-size pools.
"""

import pytest
import torch

from kernels.aiter.qsa_sparse_decode import flydsl_qsa_sparse_decode, recommended_num_splits

# rows, rows a request, query heads, KV heads, valid entries a row
CASES = [(8, 4, 16, 2, 2051), (3, 1, 24, 2, 700), (5, 5, 8, 1, 33)]
SCALE = 256 ** -0.5
#: The task's tolerance (task.json: fp8 allclose, atol = rtol = 1e-1; D11's mixed-mla family value), the same
#: bound the scored gate applies: a candidate inside the gate must pass the self-test.
TOLERANCE = 0.1


@pytest.mark.parametrize(("M", "R", "H", "G", "N"), CASES)
def test_gqa_sparse_fp8_decode_matches_attention(M, R, H, G, N):
    torch.manual_seed(M * 13 + H + N)
    dev, S, K, ctx = "cuda", 200000, 2051, 60000
    B = -(-M // R)
    req_to_token = torch.stack([torch.randperm(S, device=dev)[:ctx] for _ in range(B)]).to(torch.int32)
    kc = torch.randn(S, G, 256, device=dev).to(torch.float8_e4m3fn)
    vc = torch.randn(S, G, 256, device=dev).to(torch.float8_e4m3fn)
    q = torch.randn(M, H, 256, device=dev).to(torch.bfloat16)
    rows_req = (torch.arange(M, device=dev) // R).to(torch.int32)
    seq_lens = torch.full((M,), ctx - 3, dtype=torch.int32, device=dev)
    indices = torch.full((M, K), -1, dtype=torch.int32, device=dev)
    for r in range(M):
        indices[r, :N] = torch.randperm(ctx, device=dev)[:N].to(torch.int32)  # some at/past seq_len: skipped
    out = torch.full((M, H, 256), float("nan"), dtype=torch.bfloat16, device=dev)
    splits = recommended_num_splits(M, G, K, q.device)
    flydsl_qsa_sparse_decode(q, kc, vc, req_to_token, rows_req, indices, seq_lens, SCALE, num_splits=splits, out=out)
    torch.cuda.synchronize()
    group = H // G
    for r in range(M):
        pos = indices[r].long()
        pos = pos[(pos >= 0) & (pos < int(seq_lens[r]))]
        slots = req_to_token[rows_req[r], pos].long()
        for g in range(G):
            logits = (q[r, g * group:(g + 1) * group].double() @ kc.view(torch.uint8)[slots, g].view(torch.float8_e4m3fn).double().T) * SCALE
            want = torch.softmax(logits, -1) @ vc.view(torch.uint8)[slots, g].view(torch.float8_e4m3fn).double()
            got = out[r, g * group:(g + 1) * group].double()
            assert ((got - want).abs() <= TOLERANCE + TOLERANCE * want.abs()).all()
