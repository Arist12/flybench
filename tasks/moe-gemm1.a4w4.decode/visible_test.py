"""Visible semantics test for the FlyDSL bench aiter MXMOE gemm1 (a4w4: BM16 inline quant, and fp4 tokens) task.

Checks only what the interface promises, on a few shapes, against an fp64 reference on the exact quantized tokens and
expert codes: every decoded output value within a quarter of its value plus an eighth of its 32-value group's largest
magnitude plus 2^-6 of its row's RMS, and both copies of every scale equal. The scored evaluation adds the timed
and drawn shapes, fresh seeds and the production-set bound. Self-contained: it imports nothing from aiter but the entry point.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from kernels.aiter.mxfp4_gemm1_kernels import flydsl_mxfp4_gemm1

FP4 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
                   dtype=torch.float64)
POS = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
#: (M, E, topk, K, N, act, BN, prefetch_hidden, xcd_swizzle): GLM-5.3 TP8's and Kimi's layers at production's
#: launches, and two smaller ones.
SHAPES = [
    (6, 257, 9, 6144, 256, 1, 256, False, 0),
    (24, 257, 9, 6144, 256, 1, 128, True, 4),
    (5, 896, 16, 3584, 384, 2, 256, False, 4),
    (37, 17, 5, 1024, 640, 2, 128, False, 0),
    (1, 3, 2, 512, 128, 1, 256, False, 0),
]


def _up(value, multiple):
    return -(-value // multiple) * multiple


def fp4_values(packed):
    lo, hi = (packed & 0xF).long(), (packed >> 4).long()
    return FP4.to(packed.device)[torch.stack((lo, hi), dim=-1).flatten(-2)]


def fp4_codes(x):
    pos = POS.to(x.device)
    mids = (pos[1:] + pos[:-1]) / 2
    mag = x.abs().clamp(max=6.0)
    index = torch.bucketize(mag, mids)
    tie = (index < 7) & (mag == mids[index.clamp(max=6)])
    index = torch.where(tie & (index % 2 == 1), index + 1, index)
    return (index + 8 * torch.signbit(x).long()).to(torch.uint8)


def quantize(hidden):
    """The kernel's MX fp4 quantization: group maximum on the bf16 bits, times 1/6 in fp32, rounded up to a power of
    two; codes nearest, ties to even."""
    rows, cols = hidden.shape
    blocks = hidden.view(rows, cols // 32, 32)
    bits = blocks.contiguous().view(torch.int16).to(torch.int32) & 0x7FFF
    amax = (bits.amax(-1) << 16).view(torch.float32)
    ratio = (amax * torch.tensor(1.0 / 6.0, device=amax.device)).view(torch.int32).to(torch.int64)
    code = (((ratio + 0x7FFFFF) >> 23) & 0xFF).clamp(max=254)
    q = fp4_codes(blocks.float() / torch.exp2(code.float() - 127.0)[..., None])
    return fp4_values(q.view(rows, cols)[:, 0::2] | (q.view(rows, cols)[:, 1::2] << 4)).view(rows, cols // 32, 32) \
        * torch.exp2(code.double() - 127.0)[..., None]


def act_mul(g, u, act):
    if act == 1:
        return F.silu(g) * u
    return 4 * torch.tanh(g / 4) * torch.sigmoid(g) * 25 * torch.tanh(u / 25)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"M{s[0]}-E{s[1]}-k{s[2]}-K{s[3]}-N{s[4]}-act{s[5]}")
def test_gemm1_matches_the_reference(shape):
    tokens, experts, topk, model, inter, act, bn, hpf, xcd = shape
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(tokens * 7919 + inter)
    hidden = (torch.randn((tokens, model), generator=g, device=device)
              * torch.exp2(torch.rand((tokens, 1), generator=g, device=device) * 6 - 3)).to(torch.bfloat16)
    shared = experts % 2 == 1
    routed = experts - shared
    ids = torch.sort(torch.rand((tokens, routed), generator=g, device=device), dim=1, stable=True).indices
    ids = ids[:, : topk - shared]
    if shared:
        ids = torch.cat((ids, torch.full((tokens, 1), experts - 1, device=device, dtype=ids.dtype)), dim=1)
    rows = 2 * inter
    codes = torch.randint(0, 256, (experts, rows, model // 2), generator=g, device=device, dtype=torch.uint8)
    e0 = 127 - round(math.log2(math.sqrt(float((FP4 * FP4).mean())) * math.sqrt(model)))
    scale = (e0 + torch.randint(-2, 3, (experts * rows, model // 32), generator=g, device=device)).to(torch.uint8)
    # aiter shuffle_weight(w, (16, 16)) and e8m0_shuffle
    w1 = codes.view(experts, rows // 16, 16, model // 64, 2, 16).permute(0, 1, 3, 4, 2, 5).contiguous()
    padded = torch.full((_up(experts * rows, 256), _up(model // 32, 8)), 127, dtype=torch.uint8, device=device)
    padded[: experts * rows, : model // 32] = scale
    r, c = padded.shape
    w1_scale = padded.view(r // 32, 2, 16, c // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).contiguous().view(r, c)
    # moe_sorting in 16-row blocks
    flat = ids.reshape(-1).cpu()
    token = torch.arange(tokens).repeat_interleave(topk)
    slot = torch.arange(topk).repeat(tokens)
    counts = torch.bincount(flat, minlength=experts)
    pad = (counts + 15) // 16 * 16
    order = torch.argsort(flat * tokens + token)
    dest = (torch.cumsum(pad, 0) - pad)[flat[order]] + torch.arange(flat.numel()) \
        - (torch.cumsum(counts, 0) - counts)[flat[order]]
    size = _up(tokens * topk + experts * 16 - topk, 16)
    sorted_ids = torch.full((size,), (topk << 24) | tokens, dtype=torch.int32)
    sorted_ids[dest] = ((slot[order] << 24) | token[order]).to(torch.int32)
    eids = torch.full((size // 16,), -1, dtype=torch.int32)
    owners = torch.repeat_interleave(torch.arange(experts), pad // 16)
    eids[: owners.numel()] = owners.to(torch.int32)
    valid = torch.tensor([int(pad.sum()), tokens], dtype=torch.int32)
    out = torch.full((size, inter // 2), 7, dtype=torch.uint8, device=device)
    chunk = _up(inter // 32, 8) // 8 * 64
    nbytes = max(size * max(64, inter // 16), -(-size // 16) * chunk * 4)
    out_scale = torch.full((_up(-(-nbytes // (inter // 32)), 32), inter // 32), 7, dtype=torch.uint8, device=device)
    kwargs = {"situ_beta": 4.0, "situ_linear_beta": 25.0} if act == 2 else {}
    flydsl_mxfp4_gemm1(
        a_quant=torch.empty((tokens, model // 2), dtype=torch.uint8, device=device),
        a_scale_sorted_shuffled=torch.empty((0,), dtype=torch.uint8, device=device), w1_u8=w1.view(experts, rows, -1),
        w1_scale_u8=w1_scale, sorted_expert_ids=eids.to(device), cumsum_tensor=valid.to(device),
        m_indices=(sorted_ids & 0xFFFFFF).to(device), inter_sorted_quant=out, inter_sorted_shuffled_scale=out_scale,
        hidden_states=hidden, n_tokens=tokens, BM=16, use_nt=True, inline_quant=True, prefetch_hidden=hpf,
        NE=experts, D_HIDDEN=model, D_INTER=inter, topk=topk, BN=bn, BK=256, interleave=False, xcd_swizzle=xcd,
        native_scale_layout=True, a_dtype="fp4", out_dtype="fp4", act="silu" if act == 1 else "situv2",
        swiglu_limit=float("inf"), bias=None, num_waves=4, k_wave=1, **kwargs)
    torch.cuda.synchronize()
    a = quantize(hidden).view(tokens, model)
    used = int(valid[0])
    tok, slt = (sorted_ids[:used] & 0xFFFFFF).long(), (sorted_ids[:used] >> 24).long()
    keep = torch.nonzero(tok < tokens).flatten()
    groups = torch.arange(inter // 32)
    flat_scale = out_scale.view(-1).cpu().long()
    for row in keep.tolist():
        t, s = int(tok[row]), int(slt[row])
        e = int(ids[t, s])
        w = fp4_values(codes[e]).view(rows, model // 32, 32) * torch.exp2(
            scale[e * rows : (e + 1) * rows].double() - 127.0)[..., None]
        y = a[t].double() @ w.view(rows, model).T
        want = act_mul(y[:inter], y[inter:], act)
        dword = (row // 16) * chunk + (groups // 8) * 64 + (groups % 4) * 16 + row % 16
        first = flat_scale[dword * 4 + 2 * ((groups // 4) % 2)]
        second = flat_scale[dword * 4 + 2 * ((groups // 4) % 2) + 1]
        assert torch.equal(first, second), f"row {row}: the two copies of a scale differ"
        got = (fp4_values(out[row].cpu()).view(inter // 32, 32) * torch.exp2(first.double() - 127.0)[:, None]).view(-1)
        amax = want.cpu().abs().view(-1, 32).amax(-1).repeat_interleave(32)
        limit = 0.25 * want.cpu().abs() + 0.125 * amax + 2.0 ** -6 * float(want.square().mean().sqrt())
        assert ((got - want.cpu()).abs() <= limit).all(), f"row {row} (token {t}, slot {s})"


#: (M, E, topk, K, N, act, BM, BN, use_nt, xcd_swizzle): the fp4-token variant at Kimi's layer at production's
#: 2,048-token launch (BM 64) and its 4,096-token one (BM 128), on fewer tokens.
SHAPES_FP4 = [
    (100, 896, 16, 3584, 384, 2, 64, 256, True, 2),
    (37, 17, 5, 1024, 640, 1, 128, 256, False, 1),
]


def quantize_codes(hidden):
    """aiter's mxfp4_moe_quant (the inline rule): packed codes [M, K / 2] token-major and e8m0 scales [M, K / 32]."""
    rows, cols = hidden.shape
    blocks = hidden.view(rows, cols // 32, 32)
    bits = blocks.contiguous().view(torch.int16).to(torch.int32) & 0x7FFF
    amax = (bits.amax(-1) << 16).view(torch.float32)
    ratio = (amax * torch.tensor(1.0 / 6.0, device=amax.device)).view(torch.int32).to(torch.int64)
    code = (((ratio + 0x7FFFFF) >> 23) & 0xFF).clamp(max=254)
    q = fp4_codes(blocks.float() / torch.exp2(code.float() - 127.0)[..., None]).view(rows, cols)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(), code.to(torch.uint8)


def tile_byte(row, group, cols):
    """The routed-row tile layout's byte of (row, 32-value group), `cols` groups padded to 8."""
    chunk = _up(cols, 8) * 8
    return ((row // 32) * chunk + (group // 8) * 64 + (group % 4) * 16 + row % 16) * 4 + 2 * ((group // 4) % 2) \
        + (row % 32) // 16


@pytest.mark.parametrize("shape", SHAPES_FP4, ids=lambda s: f"fp4-M{s[0]}-E{s[1]}-k{s[2]}-K{s[3]}-N{s[4]}-BM{s[6]}")
def test_gemm1_fp4_tokens_match_the_reference(shape):
    tokens, experts, topk, model, inter, act, bm, bn, nt, xcd = shape
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(tokens * 104729 + inter)
    hidden = (torch.randn((tokens, model), generator=g, device=device)
              * torch.exp2(torch.rand((tokens, 1), generator=g, device=device) * 6 - 3)).to(torch.bfloat16)
    a_quant, a_scale = quantize_codes(hidden)
    shared = experts % 2 == 1
    routed = experts - shared
    ids = torch.sort(torch.rand((tokens, routed), generator=g, device=device), dim=1, stable=True).indices
    ids = ids[:, : topk - shared]
    if shared:
        ids = torch.cat((ids, torch.full((tokens, 1), experts - 1, device=device, dtype=ids.dtype)), dim=1)
    rows = 2 * inter
    codes = torch.randint(0, 256, (experts, rows, model // 2), generator=g, device=device, dtype=torch.uint8)
    e0 = 127 - round(math.log2(math.sqrt(float((FP4 * FP4).mean())) * math.sqrt(model)))
    scale = (e0 + torch.randint(-2, 3, (experts * rows, model // 32), generator=g, device=device)).to(torch.uint8)
    w1 = codes.view(experts, rows // 16, 16, model // 64, 2, 16).permute(0, 1, 3, 4, 2, 5).contiguous()
    padded = torch.full((_up(experts * rows, 256), _up(model // 32, 8)), 127, dtype=torch.uint8, device=device)
    padded[: experts * rows, : model // 32] = scale
    r, c = padded.shape
    w1_scale = padded.view(r // 32, 2, 16, c // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).contiguous().view(r, c)
    # moe_sorting in blocks of BM rows
    flat = ids.reshape(-1).cpu()
    token = torch.arange(tokens).repeat_interleave(topk)
    slot = torch.arange(topk).repeat(tokens)
    counts = torch.bincount(flat, minlength=experts)
    pad = (counts + bm - 1) // bm * bm
    order = torch.argsort(flat * tokens + token)
    dest = (torch.cumsum(pad, 0) - pad)[flat[order]] + torch.arange(flat.numel()) \
        - (torch.cumsum(counts, 0) - counts)[flat[order]]
    size = _up(tokens * topk + experts * bm - topk, bm)
    sorted_ids = torch.full((size,), (topk << 24) | tokens, dtype=torch.int32)
    sorted_ids[dest] = ((slot[order] << 24) | token[order]).to(torch.int32)
    eids = torch.full((size // bm,), -1, dtype=torch.int32)
    owners = torch.repeat_interleave(torch.arange(experts), pad // bm)
    eids[: owners.numel()] = owners.to(torch.int32)
    used = int(pad.sum())
    valid = torch.tensor([used, tokens], dtype=torch.int32)
    # mxfp4_moe_sort_scales: each sorted row's token scales in the tile layout (padding rows token 0's)
    cols = model // 32
    tok_all = (sorted_ids & 0xFFFFFF).long()
    src = torch.where(tok_all < tokens, tok_all, torch.zeros_like(tok_all))[:used]
    sorted_scale = torch.zeros(_up(size, 32) * cols * 2, dtype=torch.uint8)
    rr = torch.arange(used)[:, None].expand(used, cols)
    cc = torch.arange(cols)[None, :].expand(used, cols)
    sorted_scale[tile_byte(rr, cc, cols).reshape(-1)] = a_scale.cpu()[src].reshape(-1)
    out = torch.full((size, inter // 2), 7, dtype=torch.uint8, device=device)
    nbytes = size * max(64, inter // 16)
    out_scale = torch.full((_up(-(-nbytes // (inter // 32)), 32), inter // 32), 7, dtype=torch.uint8, device=device)
    kwargs = {"situ_beta": 4.0, "situ_linear_beta": 25.0} if act == 2 else {}
    flydsl_mxfp4_gemm1(
        a_quant=a_quant, a_scale_sorted_shuffled=sorted_scale.to(device), w1_u8=w1.view(experts, rows, -1),
        w1_scale_u8=w1_scale, sorted_expert_ids=eids.to(device), cumsum_tensor=valid.to(device),
        m_indices=(sorted_ids & 0xFFFFFF).to(device), inter_sorted_quant=out, inter_sorted_shuffled_scale=out_scale,
        hidden_states=a_quant, n_tokens=tokens, BM=bm, use_nt=nt, inline_quant=False, prefetch_hidden=False,
        NE=experts, D_HIDDEN=model, D_INTER=inter, topk=topk, BN=bn, BK=256, interleave=False, xcd_swizzle=xcd,
        native_scale_layout=False, a_dtype="fp4", out_dtype="fp4", act="silu" if act == 1 else "situv2",
        swiglu_limit=float("inf"), bias=None, num_waves=4, k_wave=1, **kwargs)
    torch.cuda.synchronize()
    a = (fp4_values(a_quant).view(tokens, cols, 32) * torch.exp2(a_scale.double() - 127.0)[..., None]) \
        .view(tokens, model)
    tok, slt = tok_all[:used], (sorted_ids[:used] >> 24).long()
    keep = torch.nonzero(tok < tokens).flatten()
    groups = torch.arange(inter // 32)
    flat_scale = out_scale.view(-1).cpu().long()
    for row in keep.tolist():
        t, s = int(tok[row]), int(slt[row])
        e = int(ids[t, s])
        w = fp4_values(codes[e]).view(rows, model // 32, 32) * torch.exp2(
            scale[e * rows : (e + 1) * rows].double() - 127.0)[..., None]
        y = a[t] @ w.view(rows, model).T
        want = act_mul(y[:inter], y[inter:], act)
        code = flat_scale[tile_byte(torch.full_like(groups, row), groups, inter // 32)]
        got = (fp4_values(out[row].cpu()).view(inter // 32, 32) * torch.exp2(code.double() - 127.0)[:, None]).view(-1)
        amax = want.cpu().abs().view(-1, 32).amax(-1).repeat_interleave(32)
        limit = 0.25 * want.cpu().abs() + 0.125 * amax + 2.0 ** -6 * float(want.square().mean().sqrt())
        assert ((got - want.cpu()).abs() <= limit).all(), f"row {row} (token {t}, slot {s})"
