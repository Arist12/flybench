"""Visible semantics test for GLM-5.3-Flash's k-pool top-k (FlyDSL tree; no SGLang needed).

Per row: the 512 best pooled scores of its window, each pool expanded to its 4 token ids, then the open pool's tail
tokens, -1 elsewhere, in any order; checked as sets against a torch selection (ties at the 512th may go either way).
"""

import pytest
import torch

from kernels.attention.kpool_topk import kpool_topk

KPOOL, TOPK = 4, 2048
# rows, score width, row token counts (decode verify rows of one request, or a prefill chunk), row_starts given
CASES = [(6, 262272, [144123 + j for j in range(6)], False), (4, 4096, [999, 1000, 2050, 2051], False),
         (300, 1024, list(range(3000, 3300)), True)]


@pytest.mark.parametrize(("R", "W", "seq", "prefill"), CASES)
def test_kpool_topk_matches_selection(R, W, seq, prefill):
    torch.manual_seed(R + W)
    seq_lens = torch.tensor(seq, dtype=torch.int32, device="cuda")
    lengths = (seq_lens // KPOOL).to(torch.int32)
    score = torch.randn(R, W, device="cuda").mul_(4).round_().mul_(0.25)   # many ties
    score.masked_fill_(torch.arange(W, device="cuda")[None, :] >= lengths[:, None], 3.0e38)
    out = torch.full((R, TOPK + KPOOL - 1), -7, dtype=torch.int32, device="cuda")
    starts = torch.zeros(R, dtype=torch.int32, device="cuda") if prefill else None
    kpool_topk(out, score, lengths, seq_lens, starts, KPOOL, TOPK)
    torch.cuda.synchronize()
    for r in range(R):
        n, tail = int(lengths[r]), int(seq_lens[r]) % KPOOL
        got = out[r][out[r] >= 0].tolist()
        assert len(got) == len(set(got)) == min(n, TOPK // KPOOL) * KPOOL + tail
        assert (out[r][out[r] < 0] == -1).all()
        assert set(range(n * KPOOL, n * KPOOL + tail)) <= set(got)
        pools = sorted({t // KPOOL for t in got if t < n * KPOOL})
        assert all(set(range(g * KPOOL, g * KPOOL + KPOOL)) <= set(got) for g in pools)
        have = score[r, pools].sort(descending=True).values
        want = score[r, :n].topk(min(n, TOPK // KPOOL)).values
        assert torch.equal(have, want)
