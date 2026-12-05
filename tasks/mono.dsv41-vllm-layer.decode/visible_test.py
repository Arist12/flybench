"""Visible semantics test for the FlyDSL bench DeepSeek-V4.1 mono decode layer task (vLLM's dsv41_mono K1 + K2).

Checks what the interface promises at one TP2 rank, the other rank played through its peer regions, on small decode
steps: a call repeated on the same inputs is bit-identical; the MoE's TP sum adds the played rank's partial to this
rank's in fp32 and rounds once; the KV insert writes the step's records and nothing else of the cache. The scored
evaluation adds the fp64 reference, the timed and drawn shapes, fresh seeds and the production-set bound.
Self-contained: it imports the tree's mono layer runner (kernels/monokernel/dsv41/) and aiter's uncached peer heap
(kernels/aiter/).
"""

import pytest
import torch
from kernels.aiter.quick_allreduce_int4_ipc import UncachedIpcHeap
from kernels.monokernel.dsv41 import runner
from kernels.monokernel.dsv41.common import peer_memory

HIDDEN, Q_RANK, HEAD_DIM, N_HEADS, O_GROUPS, O_RANK = 5120, 1280, 512, 64, 8, 1024
RECORD, DATA, SWA_BLOCK, MAX_ROWS = 584, 576, 32, 48
TP = 2


DEV = torch.device("cuda")


class _Bytes:
    def __init__(self, ptr, n):
        self.__cuda_array_interface__ = {"shape": (n,), "typestr": "|u1", "data": (ptr, False), "version": 3}


class _Peers:
    """Every rank's peer buffer on this GPU: this rank's is `local`, the played rank's is a sink."""

    def __init__(self, nbytes, group, rank, npes, device):
        self.bufs = [UncachedIpcHeap.alloc_uncached(nbytes) for _ in range(npes)]
        self.local = self.bufs[rank]
        self.bytes = torch.as_tensor(_Bytes(self.local, nbytes), device=device)
        self.addresses = torch.tensor(self.bufs, dtype=torch.int64, device=device)


def _mx(n, k, g):
    w = torch.randn(n, k, generator=g, device=DEV).clamp(-6, 6).to(torch.float8_e4m3fn)
    return w, torch.randint(118, 123, (n // 32, k // 32), generator=g, device=DEV, dtype=torch.uint8)


def _layer(ratio, rank, g):
    peer_memory.PeerBuffer = _Peers
    op = runner.DSV41MonoLayer(TP, rank, None, DEV)
    H, G = N_HEADS // TP, O_GROUPS // TP
    inter = sh = 2304 // TP
    f = lambda *s, sc=1.0: torch.randn(*s, generator=g, device=DEV) * sc  # noqa: E731
    wqkv, wqkv_s = _mx(1792, HIDDEN, g)
    wq_b, wq_b_s = _mx(H * HEAD_DIM, Q_RANK, g)
    wo_a, wo_a_s = _mx(G * O_RANK, H // G * HEAD_DIM, g)
    wo_b, wo_b_s = _mx(HIDDEN, G * O_RANK, g)
    ang = torch.arange(8192, device=DEV, dtype=torch.float64)[:, None] / 10000 ** (
        torch.arange(0, 64, 2, device=DEV, dtype=torch.float64) / 64)
    cos_sin = torch.cat([ang.cos(), ang.sin()], 1).float().contiguous()
    attn = runner.AttnWeights(0, wqkv, wqkv_s, (1 + f(Q_RANK, sc=0.1)).bfloat16(), (1 + f(512, sc=0.1)).bfloat16(),
                              wq_b, wq_b_s, wo_a, wo_a_s, wo_b, wo_b_s, f(H), cos_sin, ratio)
    u8 = torch.uint8
    sgu, sgu_s = _mx(2 * sh, HIDDEN, g)
    sw2, sw2_s = _mx(HIDDEN, sh, g)
    seam = [f(24, 4 * HIDDEN, sc=0.01), f(3, sc=0.5).abs() + 0.5, f(24, sc=0.1), (1 + f(HIDDEN, sc=0.1)).bfloat16()]
    w = runner.MonoLayerWeights(
        attn, *seam, *seam, f(384, HIDDEN, sc=0.02).bfloat16(), f(384, sc=0.02),
        torch.randint(0, 256, (384, 2 * inter, HIDDEN // 2), generator=g, device=DEV, dtype=u8).view(
            torch.float4_e2m1fn_x2),
        torch.randint(118, 122, (384 * 2 * inter, HIDDEN // 32), generator=g, device=DEV, dtype=u8),
        torch.randint(0, 256, (384, HIDDEN, inter // 2), generator=g, device=DEV, dtype=u8).view(
            torch.float4_e2m1fn_x2),
        torch.randint(118, 122, (384 * HIDDEN, -(-(inter // 32) // 8) * 8), generator=g, device=DEV, dtype=u8),
        sgu, sgu_s, sw2, sw2_s)
    return op, w


def _records(n, g):
    """n valid fp8_ds_mla records: e4m3 bytes of moderate values, bf16 RoPE dims, UE8M0 scales near 2^-7."""
    rec = torch.zeros(n, RECORD, dtype=torch.uint8, device=DEV)
    rec[:, :448] = (torch.randn(n, 448, generator=g, device=DEV) * 8).to(torch.float8_e4m3fn).view(torch.uint8)
    rec[:, 448:DATA] = torch.randn(n, 64, generator=g, device=DEV).bfloat16().view(torch.uint8)
    rec[:, DATA:DATA + 7] = torch.randint(118, 122, (n, 7), generator=g, device=DEV, dtype=torch.uint8)
    return rec


def _step(ratio, requests, g):
    """`requests` requests of 6 rows each at positions 3000 + 1000 r ..: their window and (ratio > 0) top-512
    compressed rows in paged caches of random valid records."""
    M = 6 * requests
    pos = [3000 + 1000 * r + j for r in range(requests) for j in range(6)]
    blocks = 1 + 8 * requests
    page = -(-SWA_BLOCK * RECORD // DATA) * DATA
    raw = torch.zeros(blocks * page, dtype=torch.uint8, device=DEV)
    swa = torch.as_strided(raw, (blocks, SWA_BLOCK, RECORD), (page, RECORD, 1))
    base = {r: 1 + 8 * r for r in range(requests)}

    def slot(r, q):
        return (base[r] + (q - (2800 + 1000 * r)) // SWA_BLOCK) * SWA_BLOCK + (q - (2800 + 1000 * r)) % SWA_BLOCK

    for r in range(requests):
        qs = range(2800 + 1000 * r, 2800 + 1000 * r + 8 * SWA_BLOCK)
        rec = _records(len(qs), g)
        for i, q in enumerate(qs):
            s = slot(r, q)
            b, o = s // SWA_BLOCK, s % SWA_BLOCK
            raw[b * page + o * DATA:b * page + (o + 1) * DATA] = rec[i, :DATA]
            raw[b * page + SWA_BLOCK * DATA + o * 8:b * page + SWA_BLOCK * DATA + o * 8 + 8] = rec[i, DATA:]
    idx = torch.full((M, 1, 128), -1, dtype=torch.int32)
    lens = torch.zeros(M, dtype=torch.int32)
    for i, q in enumerate(pos):
        r = i // 6
        keys = range(q - 127, q + 1)
        idx[i, 0] = torch.tensor([slot(r, k) for k in keys], dtype=torch.int32)
        lens[i] = len(keys)
    out = {"positions": torch.tensor(pos, dtype=torch.int64, device=DEV),
           "slot_mapping": torch.tensor([slot(i // 6, q) for i, q in enumerate(pos)], dtype=torch.int64, device=DEV),
           "token_to_req": torch.tensor([i // 6 for i in range(M)], dtype=torch.int32, device=DEV),
           "swa_indices": idx.to(DEV), "swa_lens": lens.to(DEV), "swa_cache": swa, "raw": raw, "page": page}
    if ratio:
        e = 128 // ratio
        ncomp = 4096 // e
        craw = torch.zeros((1 + ncomp) * (-(-e * RECORD // DATA) * DATA), dtype=torch.uint8, device=DEV)
        cpage = -(-e * RECORD // DATA) * DATA
        comp = torch.as_strided(craw, (1 + ncomp, e, RECORD), (cpage, RECORD, 1))
        rec = _records(ncomp * e, g)
        for b in range(ncomp):
            craw[(1 + b) * cpage:(1 + b) * cpage + e * DATA] = rec[b * e:(b + 1) * e, :DATA].reshape(-1)
            craw[(1 + b) * cpage + e * DATA:(1 + b) * cpage + e * DATA + 8 * e] = rec[b * e:(b + 1) * e, DATA:].reshape(-1)
        bt = torch.zeros(requests, 8192, dtype=torch.int32, device=DEV)
        bt[:, :ncomp] = torch.arange(1, ncomp + 1, dtype=torch.int32, device=DEV)
        topk = torch.stack([torch.randperm(min((q + 1) // ratio, ncomp * e), generator=g, device=DEV)[:512]
                            for q in pos]).to(torch.int32)
        out.update(topk_indices=topk.contiguous(), comp_cache=comp, comp_block_table=bt)
    return out


def _inputs(M, g):
    res = torch.randn(M, 4, HIDDEN, generator=g, device=DEV)
    comb = torch.rand(M, 4, 4, generator=g, device=DEV) + 0.1
    for _ in range(20):
        comb = comb / comb.sum(-1, keepdim=True)
        comb = comb / comb.sum(-2, keepdim=True)
    return [(torch.randn(M, HIDDEN, generator=g, device=DEV) * 0.5).bfloat16(),
            (res * torch.rsqrt(res.pow(2).mean(-1, keepdim=True))).bfloat16(),
            (torch.sigmoid(torch.randn(M, 4, 1, generator=g, device=DEV)) * 2).contiguous(), comb.contiguous(),
            (torch.sigmoid(torch.randn(M, 4, generator=g, device=DEV)) + 1e-6).contiguous()]


def _play(op, rank, M, attn, ffn):
    """The played rank's pushes for the coming launch pair: its partials and K2's tag (2 e + 2) in this rank's
    regions of the epoch's parity (layer.peer_half_bytes; ATTN then FFN, [src][token][hidden / 2] pairs)."""
    torch.cuda.synchronize()
    ep = int(op.epoch[0].item())
    half = 2 * TP * MAX_ROWS * (HIDDEN // 2) * 8
    words = torch.as_tensor(_Bytes(op.peer.local, 2 * half), device=DEV).view(torch.int32)
    region = words[(ep & 1) * half // 4:(ep & 1) * half // 4 + 2 * TP * M * HIDDEN].view(2, TP, M, HIDDEN // 2, 2)
    src = 1 - rank
    region[0, src, :, :, 0] = attn.contiguous().view(torch.int32)
    region[1, src, :, :, 0] = ffn.contiguous().view(torch.int32)
    region[:, src, :, :, 1] = 2 * ep + 2


def _run(op, w, step, ins, fold=True):
    outs = op._outs(ins[0].shape[0], ins[1])
    op.forward(w, *ins, step["positions"], step["slot_mapping"], step["swa_cache"], step["swa_indices"],
               step["swa_lens"], step["token_to_req"], topk_indices=step.get("topk_indices"),
               comp_cache=step.get("comp_cache"), comp_block_table=step.get("comp_block_table"), outs=outs, fold=fold)
    torch.cuda.synchronize()
    return [t.clone() for t in outs]


@pytest.mark.parametrize("ratio", [0, 2])
def test_repeat_is_bit_identical(ratio):
    g = torch.Generator(device=DEV).manual_seed(11 + ratio)
    op, w = _layer(ratio, 0, g)
    step, ins = _step(ratio, 2, g), _inputs(12, g)
    attn = (torch.randn(12, HIDDEN, generator=g, device=DEV) * 0.05).bfloat16()
    ffn = (torch.randn(12, HIDDEN, generator=g, device=DEV) * 0.05).bfloat16()
    raw = step["raw"].clone()
    _play(op, 0, 12, attn, ffn)
    first = _run(op, w, step, ins)
    step["raw"].copy_(raw)
    _play(op, 0, 12, attn, ffn)
    again = _run(op, w, step, ins)
    for a, b in zip(first, again):
        assert torch.isfinite(a.float()).all()
        assert torch.equal(a, b)


@pytest.mark.parametrize("rank", [0, 1])
def test_moe_tp_sum_adds_the_played_partial_once(rank):
    g = torch.Generator(device=DEV).manual_seed(23 + rank)
    op, w = _layer(1, rank, g)
    step, ins = _step(1, 1, g), _inputs(6, g)
    attn = (torch.randn(6, HIDDEN, generator=g, device=DEV) * 0.05).bfloat16()
    zero = torch.zeros(6, HIDDEN, dtype=torch.bfloat16, device=DEV)
    ffn = (torch.randn(6, HIDDEN, generator=g, device=DEV) * 0.5).bfloat16()
    raw = step["raw"].clone()
    _play(op, rank, 6, attn, zero)
    alone = _run(op, w, step, ins)
    step["raw"].copy_(raw)
    _play(op, rank, 6, attn, ffn)
    summed = _run(op, w, step, ins)
    assert torch.equal(summed[0], (alone[0].float() + ffn.float()).bfloat16())
    for a, b in zip(alone[1:], summed[1:]):
        assert torch.equal(a, b), "the MoE's peer partial reached the residual or the mixes"
    # the step's KV records are written where slot_mapping says, and no other byte of the cache moved
    moved = (step["raw"] != raw).nonzero().flatten()
    page = step["page"]
    slots = step["slot_mapping"].long()
    blocks, offs = slots // SWA_BLOCK, slots % SWA_BLOCK
    allowed = torch.cat([(blocks * page + offs * DATA)[:, None] + torch.arange(DATA, device=DEV),
                         (blocks * page + SWA_BLOCK * DATA + offs * 8)[:, None] + torch.arange(8, device=DEV)], 1)
    assert torch.isin(moved, allowed.flatten()).all(), "the insert wrote outside the step's records"
    assert len(moved) > 0
