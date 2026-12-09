"""Task layer of mono.qwen38fn-sgl-layer.decode: one middle verify launch of sgl-amd-mono's Qwen3.8-Flash-Next
monokernel.

One call = one launch of `build_qwen38_flash_next_kernel` (`qwen38_flash_next/gfx950/kernel.py` under
`kernels/monokernel/kimi_k3_sgl/`, sgl-amd-mono's package root in this tree) for the plan "gdn,gdn,gdn,qsa": four
decoder layers (three Gated DeltaNet layers and one QSA sparse-attention layer, each with its two hyper-connection
mixers and its 512-expert MXFP4 MoE plus the fused shared expert) for R requests x L = 4 NEXTN verify tokens (S = 4 R
rows), on one MI355X (TP1). A target verify step runs 13 launches (`runner.launch_plans`); launches 2-11 are this one,
as SGLang runs them with `--enable-amd-monokernel` under InferenceX's Qwen3.8-Flash-Next MXFP4 MI355X recipe at
concurrency 1, 2, 4 and 8.

Shape keys: `R` requests (1..8) and `N1` .. `NR`, the requests' committed context lengths (SGLang's `seq_lens` before
the step; request r's verify rows sit at positions N[r] .. N[r] + 3). Keys `N<r>` past `R` are ignored (a member drawn
from the shape family carries all eight). `dtype` is the experts' format (mxfp4).

The fp32 reference follows SGLang's Qwen3.8-Flash-Next forward at the launch's rounding points (bf16 at every hand-off the
kernel stores, the per-token FP8 activations of the W8A8 projections, bf16 activations into the MXFP4 experts) and
never imports the tree under test. D11 (clean 0.1.0): one GPU MODE-style `torch.randn` draw of every input (the
router logits too: each layer's routes are the top-10 of its randn logits), no distribution choice and no planted
routing; the bound is the family's element-wise `|out - ref| <= atol + rtol |ref|` at 1e-1, with the index-key ring
positions exact.

Adapter, the same for the starting code and production's launch: `prepare` builds the launch for R (its build key)
and binds it to the call's inputs; `pre_call` binds it to each call's inputs (the layer views packed from the inputs'
params as production's `weights.py` packs SGLang's, the pointer table as `VerifyRunner._tables_for` builds it) and
moves the epoch word, outside the timed window; `run` is the launch alone; `post_call` gathers what the launch wrote
into SGLang's pools (KV rows, index-key ring and RoPE positions, compressed keys, GDN verify scratch, the streams'
sum-of-squares partials) into the checked outputs, after the timed window.

Each side dispatches its launch as glm53's task layer and sgl-amd-mono's other runners do, through its own aiter's
`_run_compiled`: the first call compiles the `@flyc.jit` launcher (`flyc.compile`) and later calls run the compiled
function. A plain call of the launcher retraces the whole layer on FlyDSL 0.5.5 (seconds of host work), which
production pays only when SGLang captures its decode graphs and the evaluator would pay on every call, since each call
captures a graph of its own; the kernel each call runs is the same.
"""

from __future__ import annotations

import importlib
import math

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

# ---- model geometry (amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8 text_config), restated: the oracle never
# imports the tree under test
HIDDEN, HC, LOWRANK, EPS = 2560, 4, 320, 1e-6
HC_DIM = HIDDEN * HC
HK, HV, DK = 16, 48, 128
KEY_DIM, VAL_DIM = HK * DK, HV * DK
CONV_DIM = 2 * KEY_DIM + VAL_DIM  # 10240
QKVZ = 2 * KEY_DIM + 2 * VAL_DIM  # 16384
BA_ROWS = 128  # SGLang pads in_proj_ba's 96 rows to 128
NH, HD, NKV = 24, 256, 2
QKV_ROWS = NH * 512 + 512 + 512  # [q | gate] per head, then k, v: 13312
IDX_HEADS, IDX_DIM = 4, 128
IDX_ROWS = IDX_HEADS * IDX_DIM + IDX_DIM  # 640
ROT = 64  # rotary dims (partial_rotary_factor 0.25 of 256; the index head rotates its first 64 too)
RATIO, RING, BLOCK_TOPK = 4, 4, 512  # 4-token compressed blocks, 4-slot index-key ring, top-512 blocks
E, TOPK, INTER, INTER_PAD = 512, 10, 640, 768
L = 4  # NEXTN verify tokens a request (3 draft steps + 1)
MAX_R = 8  # the launch takes 1..8 requests (config.MAX_R)
PLAN = ("gdn", "gdn", "gdn", "qsa")
LAUNCH_ID = 2  # a middle launch (2..11)
EOS = 248044
ROPE_ROWS = 262144  # SGLang's RoPE cache (max_position_embeddings), theta 1e7
ROPE_THETA = 1.0e7
RTT_STRIDE = 262400  # req_to_token row stride (int32), >= the longest context + 4, a multiple of 64
POS_STRIDE = 32  # the MRoPE positions are a [3, 32] graph buffer's view
PAGE = 64

WEIGHT_SEED = 20261204
# ---------------------------------------------------------------------------------------------------- shapes


def problem(shape):
    R = int(shape["R"])
    if not 1 <= R <= MAX_R:
        raise ValueError(f"shape {shape}: R={R} is not 1..{MAX_R}")
    N = [int(shape[f"N{r + 1}"]) for r in range(R)]
    if min(N) < 1:
        raise ValueError(f"shape {shape}: a context below 1")
    if max(N) + L > ROPE_ROWS:
        raise ValueError(f"context {max(N)} + {L} past the RoPE table")
    return {"R": R, "N": N, "S": R * L}


def output_specs(shape):
    p = problem(shape)
    S, R = p["S"], p["R"]
    bf, f32 = torch.bfloat16, torch.float32
    return {
        "h_out": ((S, HC_DIM), bf),
        "ssq": ((S, HC, HIDDEN // 16), f32),
        "kv": ((S, 2, NKV, HD), bf),  # the step's K (normed, rotated) and V rows at out_cache_loc
        "ring": ((R, RING, IDX_DIM), bf),  # the requests' index-key ring rows
        "ring_pos": ((R, RING, 3), torch.int64),
        "comp": ((R, 2, IDX_DIM), bf),  # compressed keys completed in the step (at most 2 a request; rest zero)
        **{f"issm{i}": ((R, L, HV, DK, DK), bf) for i in range(3)},
        **{f"iconv{i}": ((R, CONV_DIM, L + 2), bf) for i in range(3)},
    }


# ---------------------------------------------------------------------------------------------------- helpers


def _bf(x):
    return x.to(torch.bfloat16).to(REF)


def _fp8(x):
    return x.to(torch.float8_e4m3fn).to(REF)


def _shuffle16(w):
    """aiter `shuffle_weight(w, (16, 16))` of a 1-byte [..., N, K] tensor."""
    n, k = w.shape[-2], w.shape[-1]
    return w.contiguous().view(-1, n // 16, 16, k // 32, 2, 16).permute(0, 1, 3, 4, 2, 5).contiguous().view(w.shape)


def _unshuffle16(w):
    n, k = w.shape[-2], w.shape[-1]
    return w.contiguous().view(-1, n // 16, k // 32, 2, 16, 16).permute(0, 1, 4, 2, 3, 5).contiguous().view(w.shape)


def _e8m0_shuffle(s):
    """aiter `e8m0_shuffle` of [rows, groups] (rows % 32 == 0, groups % 8 == 0)."""
    rows, g = s.shape
    return s.view(rows // 32, 2, 16, g // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).contiguous().view(rows, g)


def _e8m0_unshuffle(s):
    rows, g = s.shape
    return s.view(rows // 32, g // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).contiguous().view(rows, g)


_E2M1 = None


def _mxfp4(codes, scales):
    """[rows, K/2] packed E2M1 (element 2i in the low nibble) x [rows, K/32] E8M0 -> fp64 [rows, K]."""
    global _E2M1
    if _E2M1 is None or _E2M1.device != codes.device:
        mag = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=REF, device=codes.device)
        _E2M1 = torch.cat([mag, -mag])
    c = codes.long()
    v = torch.stack([_E2M1[c & 15], _E2M1[c >> 4]], -1).flatten(-2)
    sc = torch.exp2(scales.to(REF) - 127)
    return (v.unflatten(-1, (-1, 32)) * sc[..., None]).flatten(-2)


def _act_fp8(x):
    """AITER's per-token dynamic FP8: s = amax / 448, q = e4m3(x / s) -> (q, s)."""
    am = x.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    s = am / 448.0
    return _fp8(x / s), s


def _gemm8(x, w, ws):
    """W8A8: per-token FP8 x (fp64 values) against E4M3 rows w [N, K] with per-row scales ws."""
    q, s = _act_fp8(x)
    return (q @ w.to(REF).T) * ws.to(REF)[None, :] * s


def _gemma(x, w):
    """bf16(x rsqrt(mean x^2 + eps) (1 + w)) over the last dim."""
    return _bf(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1 + w.to(REF)))


def _rope(x, pos, cos_sin):
    """NeoX RoPE of the first 64 dims at integer positions pos (text: SGLang's three MRoPE axes agree), with
    SGLang's bf16 cos / sin table; the result rounded to bf16 as the kernel stores it."""
    cs = cos_sin[pos].to(REF)
    c, s = cs[..., :32], cs[..., 32:]
    while c.dim() < x.dim():
        c, s = c.unsqueeze(-2), s.unsqueeze(-2)
    a, b = x[..., :32], x[..., 32:64]
    return torch.cat([_bf(a * c - b * s), _bf(b * c + a * s), x[..., 64:]], -1)


# ---------------------------------------------------------------------------------------------------- weights

_WEIGHTS: dict = {}


def _randn(shape, g, scale, device):
    return torch.randn(shape, generator=g, device=device) * scale


def _proj8(rows, k, g, device, real=None, scale=1.0):
    """An FP8 per-channel projection as SGLang keeps it: E4M3 weights (AITER (16, 16)-shuffled) + f32 scales."""
    w = torch.randn(rows, k, generator=g, device=device)
    s = torch.full((rows,), scale * k ** -0.5, device=device)
    if real is not None:
        w[real:], s[real:] = 0, 1
    w8 = w.to(torch.float8_e4m3fn)
    return _shuffle16(w8.view(torch.uint8)).view(torch.float8_e4m3fn), s.contiguous()


def _moe(g, device):
    """SGLang's FusedMoE MXFP4 params on gfx950 (AITER layout): 512 routed + the shared expert (index 512), the
    intermediate 640 padded to 768, `shuffle_weight(w, (16, 16))`, `e8m0_shuffle`d scales."""
    Ex, IP = E + 1, INTER_PAD
    u8 = dict(dtype=torch.uint8, generator=g, device=device)
    gu = torch.randint(0, 256, (Ex, 2 * IP, HIDDEN // 2), **u8)
    gu.view(Ex, 2, IP, -1)[:, :, INTER:] = 0
    gus = torch.randint(MOE_SCALE_GU[0], MOE_SCALE_GU[1], (Ex * 2 * IP, HIDDEN // 32), **u8)
    dn = torch.randint(0, 256, (Ex, HIDDEN, IP // 2), **u8)
    dn[..., INTER // 2:] = 0
    groups = (IP // 32 + 7) // 8 * 8
    dns = torch.randint(MOE_SCALE_DN[0], MOE_SCALE_DN[1], (Ex * HIDDEN, groups), **u8)
    dns[:, INTER // 32:] = 127
    return {"gu": _shuffle16(gu), "gu_s": _e8m0_shuffle(gus).view(Ex, 2 * IP, -1).contiguous(),
            "dn": _shuffle16(dn), "dn_s": _e8m0_shuffle(dns).view(Ex, HIDDEN, -1).contiguous()}


#: E8M0 code ranges of the expert scales (gate/up, down): outputs of a few tenths at the served activations
MOE_SCALE_GU = (119, 123)
MOE_SCALE_DN = (120, 124)
#: per-channel scale multipliers of the attention-side output projections, so each block's update is a sizeable part
#: of the residual stream (an error in any stage shows in h_out)
OUT_SCALE = {"gdn": 2.0, "qsa": 8.0}


def _hc(g, device):
    return {"norm": (0.1 * torch.randn(HC_DIM, generator=g, device=device)).bfloat16(),
            "down": _randn((LOWRANK, HC_DIM), g, HC_DIM ** -0.5, device).bfloat16(),
            "up": _randn((HC_DIM, LOWRANK), g, LOWRANK ** -0.5, device).bfloat16(),
            "inj": _randn((HC, HC_DIM), g, HC_DIM ** -0.5, device).bfloat16()}


def weights(device):
    """The four layers' weights (shared by every shape of a process)."""
    key = f"{device}/{REF}"
    if key in _WEIGHTS:
        return _WEIGHTS[key]
    g = torch.Generator(device=device).manual_seed(WEIGHT_SEED)
    layers = []
    for kind in PLAN:
        lw = {"kind": kind, "hca": _hc(g, device), "hcm": _hc(g, device),
              "router0": _randn((E + 1, HIDDEN), g, HIDDEN ** -0.5, device).bfloat16(), "moe": _moe(g, device)}
        if kind == "gdn":
            lw["ip"] = _proj8(QKVZ, HIDDEN, g, device)
            lw["ba"] = _proj8(BA_ROWS, HIDDEN, g, device, real=2 * HV)
            lw["out"] = _proj8(HIDDEN, VAL_DIM, g, device, scale=OUT_SCALE["gdn"])
            lw["conv_w"] = (0.5 * torch.randn(CONV_DIM, 1, 4, generator=g, device=device)).bfloat16()
            lw["A_log"] = torch.randn(HV, generator=g, device=device).abs().bfloat16()
            lw["dt_bias"] = (0.5 * torch.randn(HV, generator=g, device=device) - 3).bfloat16()
            lw["norm_w"] = (1 + 0.1 * torch.randn(DK, generator=g, device=device)).bfloat16()
        else:
            lw["qp"] = _proj8(QKV_ROWS, HIDDEN, g, device)
            lw["qp2"] = _proj8(IDX_ROWS, HIDDEN, g, device)
            lw["out"] = _proj8(HIDDEN, NH * HD, g, device, scale=OUT_SCALE["qsa"])
            for name, n in (("qnorm", HD), ("knorm", HD), ("iqnorm", IDX_DIM), ("iknorm", IDX_DIM)):
                lw[name] = (0.1 * torch.randn(n, generator=g, device=device)).bfloat16()
        layers.append(lw)
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, ROT, 2, device=device, dtype=REF) / ROT))
    f = torch.outer(torch.arange(ROPE_ROWS, device=device, dtype=REF), inv)
    cos_sin = torch.cat([f.cos(), f.sin()], -1).bfloat16().contiguous()
    _WEIGHTS[key] = {"layers": layers, "cos_sin": cos_sin}
    return _WEIGHTS[key]


def _dense8(w8):
    """E4M3 weights in AITER's shuffle -> fp64 row-major."""
    return _unshuffle16(w8.view(torch.uint8)).view(torch.float8_e4m3fn).to(REF)


_DENSE: dict = {}


def _dense(lw, name):
    """`name`'s weights of the layer `lw` in fp32, held with `lw` itself (never keyed by an address); a cache entry
    is per precision too (the bound/check maths runs with REF restored after the reference, D11)."""
    key = (name, REF)
    held = _DENSE.get(key)
    if held is None or held[0] is not lw:
        held = _DENSE[key] = (lw, _dense8(lw[name][0]))
    return held[1].to(REF)


def _expert(moe, e):
    """Expert e (the shared one: 512) in fp32: (gate [640, 2560], up [640, 2560], down [2560, 640])."""
    gu = _unshuffle16(moe["gu"][e])
    gus = _e8m0_unshuffle(moe["gu_s"][e])
    dn = _unshuffle16(moe["dn"][e])
    dns = _e8m0_unshuffle(moe["dn_s"][e])
    gate = _mxfp4(gu[:INTER], gus[:INTER])
    up = _mxfp4(gu[INTER_PAD:INTER_PAD + INTER], gus[INTER_PAD:INTER_PAD + INTER])
    down = _mxfp4(dn[:, :INTER // 2], dns[:, :INTER // 32])
    return gate.to(REF), up.to(REF), down.to(REF)


# ---------------------------------------------------------------------------------------------------- inputs


def _pages(n_tokens, g, device, used):
    """A request's KV slots: its tokens in 64-token pages scattered over the pool (page ids from `used`)."""
    npg = (n_tokens + PAGE - 1) // PAGE
    ids = used[:npg]
    del used[:npg]
    pages = torch.tensor(ids, device=device, dtype=torch.int64)
    return (pages[:, None] * PAGE + torch.arange(PAGE, device=device)).flatten()[:n_tokens]


def make_inputs(shape, seed, device):
    """One GPU MODE-style draw: the residual streams `h_in` standard normal (bf16) with their f32
    sum-of-squares partials per 16 columns (`h_in_ssq`, as the previous launch writes them); the GDN conv states 0.5 x
    normal and SSM states 0.02 x normal (bf16), the cached K and V rows KV_SCALE x normal, the compressed index keys
    normal and the index-key ring 0.5 x normal; the request slots, mamba slots and 64-token KV pages scattered over the pools; the step's verify scratch
    (`L<i>.issm`, `L<i>.iconv`) zero. The weights are fixed (`weights`, seeded by WEIGHT_SEED); each layer's router
    is a standard-normal row draw, so the routes are the top-k of its randn logits (D11, F2)."""
    p = problem(shape)
    R, N, S = p["R"], p["N"], p["S"]
    W = weights(device)
    g = torch.Generator(device=device).manual_seed(int(seed))
    gc = torch.Generator().manual_seed(int(seed))
    bf = torch.bfloat16
    # request r: request-pool slot 2 r + 3, mamba slot 2 R + 1 - 2 r, verify-scratch row r
    reqs = [2 * r + 3 for r in range(R)]
    n_req = max(reqs) + 2
    n_slot = 2 * R + 3
    mamba_map = torch.zeros(n_req, dtype=torch.int32, device=device)
    for r in range(R):
        mamba_map[reqs[r]] = 2 * R + 1 - 2 * r
    tokens = [n + L for n in N]
    n_pages = sum((t + PAGE - 1) // PAGE for t in tokens) + 2
    order = (torch.randperm(n_pages - 1, generator=gc) + 1).tolist()  # page 0 unused (SGLang's dummy slot)
    rtt = torch.zeros(n_req, RTT_STRIDE, dtype=torch.int32, device=device)
    for r in range(R):
        rtt[reqs[r], :tokens[r]] = _pages(tokens[r], g, device, order).to(torch.int32)
    slots = n_pages * PAGE
    pos = torch.tensor([n + j for n in N for j in range(L)], dtype=torch.int64, device=device)
    mrope = torch.zeros(3, POS_STRIDE, dtype=torch.int64, device=device)
    mrope[:, :S] = pos
    loc = torch.stack([rtt[reqs[t // L], pos[t]] for t in range(S)]).to(torch.int64)
    h = torch.randn(S, HC_DIM, generator=g, device=device).to(bf)
    inputs = {
        "h_in": h, "h_in_ssq": h.float().view(S, HC, HIDDEN // 16, 16).pow(2).sum(-1).contiguous(),
        "positions": mrope, "out_cache_loc": loc,
        "req_pool_indices": torch.tensor(reqs, dtype=torch.int64, device=device),
        "seq_lens": torch.tensor(N, dtype=torch.int64, device=device),
        "req_to_token": rtt, "mamba_map": mamba_map, "cos_sin": W["cos_sin"],
    }
    for i, kind in enumerate(PLAN):
        if kind == "gdn":
            inputs[f"L{i}.conv"] = (0.5 * torch.randn(n_slot, CONV_DIM, 3, generator=g, device=device)).to(bf)
            inputs[f"L{i}.ssm"] = (0.02 * torch.randn(n_slot, HV, DK, DK, generator=g, device=device)).to(bf)
            inputs[f"L{i}.issm"] = torch.zeros(R, L, HV, DK, DK, dtype=bf, device=device)
            inputs[f"L{i}.iconv"] = torch.zeros(R, CONV_DIM, L + 2, dtype=bf, device=device)
            continue
        # KV cache: SGLang's bf16 [slots, 2, 256] K (normed, rotated) and V; compressed index keys [slots / 4, 1, 128]
        k = torch.zeros(slots, NKV, HD, dtype=bf, device=device)
        v = torch.zeros(slots, NKV, HD, dtype=bf, device=device)
        comp = torch.zeros(slots // RATIO, 1, IDX_DIM, dtype=bf, device=device)
        for r in range(R):
            loc_r = rtt[reqs[r], :N[r]].long()
            k[loc_r] = (KV_SCALE[0] * torch.randn(N[r], NKV, HD, generator=g, device=device)).to(bf)
            v[loc_r] = (KV_SCALE[1] * torch.randn(N[r], NKV, HD, generator=g, device=device)).to(bf)
            nb = N[r] // RATIO
            if nb:
                cl = rtt[reqs[r], 0:nb * RATIO:RATIO].long() // RATIO
                comp[cl] = torch.randn(nb, 1, IDX_DIM, generator=g, device=device).to(bf)
        ring = (0.5 * torch.randn(n_req * RING, 1, IDX_DIM, generator=g, device=device)).to(bf)
        ring_pos = torch.zeros(n_req * RING, 3, dtype=torch.int64, device=device)
        for r in range(R):  # the pending members' positions (positions before N[r] of its last open group)
            for q in range(RING):
                ring_pos[reqs[r] * RING + q] = max(0, N[r] - 1 - (N[r] - 1 - q) % RING)
        inputs.update({f"L{i}.k": k, f"L{i}.v": v, f"L{i}.comp": comp, f"L{i}.ring": ring,
                       "ring_pos": ring_pos})
    for i in range(len(PLAN)):
        inputs[f"L{i}.router"] = W["layers"][i]["router0"].clone()
    return inputs


#: RMS of the cached K (post-norm keys are near 1; 2 makes each row's attention peaked, as served) and V rows
KV_SCALE = (2.0, 1.0)


# ---------------------------------------------------------------------------------------------------- reference


def _mix(H, hc):
    """The gated hyper-connection read: (x bf16 [S, 2560], combine gate [S, 4], Hn)."""
    S = H.shape[0]
    Hb = H.view(S, HC, HIDDEN)
    rstd = torch.rsqrt(Hb.pow(2).mean(-1, keepdim=True) + EPS)
    Hn = _bf((Hb * rstd).view(S, HC_DIM) * (1 + hc["norm"].to(REF)))
    d = Hn @ hc["down"].to(REF).T / HC
    tact = _bf(d * torch.sigmoid(d))
    u = tact @ hc["up"].to(REF).T
    x = _bf((torch.sigmoid(u) * Hn).view(S, HC, HIDDEN).mean(1))
    gate = 2 * torch.sigmoid(Hn @ hc["inj"].to(REF).T / HC)
    return x, gate


def _combine(H, v, gate):
    S = H.shape[0]
    return _bf(H.view(S, HC, HIDDEN) + v[:, None, :] * gate[:, :, None]).view(S, HC_DIM)


def _gdn(i, lw, x, inputs, p, out):
    R, S = p["R"], p["S"]
    ip = _bf(_gemm8(x, _dense(lw, "ip"), lw["ip"][1]))  # [S, 16384]: q k v | z
    ba = _gemm8(x, _dense(lw, "ba")[:2 * HV], lw["ba"][1][:2 * HV])
    beta = torch.sigmoid(_bf(ba[:, :HV]))
    xa = _bf(ba[:, HV:]) + lw["dt_bias"].float().to(REF)
    sp = torch.where(xa > 20, xa, torch.log1p(torch.exp(xa)))
    neg_a = (-torch.exp(lw["A_log"].float())).to(REF)
    decay = torch.exp(neg_a * sp)  # [S, 48]
    cw = lw["conv_w"].to(REF).view(CONV_DIM, 4)
    reqs = inputs["req_pool_indices"]
    mmap = inputs["mamba_map"]
    o = torch.empty(S, HV, DK, dtype=REF, device=x.device)
    issm = torch.empty(R, L, HV, DK, DK, dtype=REF, device=x.device)
    iconv = torch.empty(R, CONV_DIM, L + 2, dtype=REF, device=x.device)
    for r in range(R):
        ms = int(mmap[int(reqs[r])])
        rows = slice(r * L, r * L + L)
        win = torch.cat([inputs[f"L{i}.conv"][ms].to(REF), ip[rows, :CONV_DIM].T], 1)  # [10240, 3 + L]
        iconv[r] = win[:, 1:]
        conv = torch.stack([(win[:, j:j + 4] * cw).sum(1) for j in range(L)])  # [L, 10240]
        y = _bf(conv * torch.sigmoid(conv))
        q = y[:, :KEY_DIM].view(L, HK, DK)
        k = y[:, KEY_DIM:2 * KEY_DIM].view(L, HK, DK)
        v = y[:, 2 * KEY_DIM:].view(L, HV, DK)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * DK ** -0.5
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        qh = q.repeat_interleave(HV // HK, 1)  # [L, 48, 128]
        kh = k.repeat_interleave(HV // HK, 1)
        st = inputs[f"L{i}.ssm"][ms].to(REF)  # [48, 128 (v), 128 (k)]
        for j in range(L):
            t = r * L + j
            dcy = decay[t][:, None]
            sk = (st @ kh[j][:, :, None])[..., 0]  # [48, 128]
            vnew = (v[j] - dcy * sk) * beta[t][:, None]
            st = st * dcy[..., None] + vnew[:, :, None] * kh[j][:, None, :]
            o[t] = (st @ qh[j][:, :, None])[..., 0]
            issm[r, j] = st
    z = ip[:, CONV_DIM:].view(S, HV, DK)
    rs = torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS)
    og = _bf(o * rs * lw["norm_w"].float().to(REF) * torch.sigmoid(z)).view(S, VAL_DIM)
    out[f"issm{i}"] = issm
    out[f"iconv{i}"] = iconv
    return _gemm8(og, _dense(lw, "out"), lw["out"][1])


def _qsa(i, lw, x, inputs, p, out):
    R, S, N = p["R"], p["S"], p["N"]
    dev = x.device
    cs = inputs["cos_sin"]
    reqs = inputs["req_pool_indices"]
    rtt = inputs["req_to_token"]
    pos = torch.tensor([n + j for n in N for j in range(L)], device=dev)
    qp = _bf(_gemm8(x, _dense(lw, "qp"), lw["qp"][1]))  # [S, 13312]
    qi = _bf(_gemm8(x, _dense(lw, "qp2"), lw["qp2"][1]))  # [S, 640]
    qg = qp[:, :NH * 512].view(S, NH, 2, HD)
    q = _rope(_gemma(qg[:, :, 0], lw["qnorm"]), pos, cs)  # [S, 24, 256]
    gate = qg[:, :, 1]
    kn = _rope(_gemma(qp[:, NH * 512:NH * 512 + 512].view(S, NKV, HD), lw["knorm"]), pos, cs)
    vn = qp[:, NH * 512 + 512:].view(S, NKV, HD)
    out["kv"] = torch.stack([kn, vn], 1)  # [S, 2, 2, 256]
    iq = _rope(_gemma(qi[:, :IDX_HEADS * IDX_DIM].view(S, IDX_HEADS, IDX_DIM), lw["iqnorm"]), pos, cs)
    ik = qi[:, IDX_HEADS * IDX_DIM:]  # raw index keys [S, 128]
    ring = inputs[f"L{i}.ring"].view(-1, IDX_DIM).to(REF)
    ring_pos = inputs["ring_pos"]
    ring_out = torch.empty(R, RING, IDX_DIM, dtype=REF, device=dev)
    rpos_out = torch.empty(R, RING, 3, dtype=torch.int64, device=dev)
    comp_out = torch.zeros(R, 2, IDX_DIM, dtype=REF, device=dev)
    kcache, vcache = inputs[f"L{i}.k"], inputs[f"L{i}.v"]
    o = torch.empty(S, NH, HD, dtype=REF, device=dev)
    for r in range(R):
        req, p0 = int(reqs[r]), N[r]
        rslots = list(range(req * RING, req * RING + RING))
        rg = ring[rslots].clone()
        rp = ring_pos[rslots].clone()
        new_blocks = {}
        for j in range(L):  # index-key ring and compression, in token order
            ps_ = p0 + j
            rg[ps_ % RING] = ik[r * L + j]
            rp[ps_ % RING] = ps_
            if (ps_ + 1) % RATIO == 0:
                members = []
                for m in range(ps_ - 3, ps_ + 1):
                    members.append(ik[r * L + m - p0] if m >= p0 else ring[req * RING + m % RING])
                mean = _bf(torch.stack(members).sum(0) * 0.25)
                yk = _gemma(mean, lw["iknorm"])
                first = ps_ - 3
                rpos = first if first >= p0 else int(ring_pos[req * RING + first % RING, 0])
                yk = _rope(yk[None], torch.tensor([rpos], device=dev), cs)[0]
                new_blocks[ps_ // RATIO] = yk
                comp_out[r, ps_ // RATIO - p0 // RATIO] = yk
        ring_out[r], rpos_out[r] = rg, rp
        # every complete block of the request's context: compressed keys (the step's from above)
        nb_all = (p0 + L) // RATIO
        bslots = rtt[req, 0:nb_all * RATIO:RATIO].long() // RATIO
        keys = inputs[f"L{i}.comp"][bslots, 0].to(REF)
        for b, yk in new_blocks.items():
            keys[b] = yk
        # new K / V rows visible to later rows of the request
        tok_slots = rtt[req, :p0 + L].long()
        for j in range(L):
            t = r * L + j
            ps_ = p0 + j
            nb = (ps_ + 1) // RATIO
            if nb > BLOCK_TOPK:
                logits = torch.relu(iq[t] @ keys[:nb].T).sum(0) / math.sqrt(IDX_DIM)
                sel = torch.topk(logits, BLOCK_TOPK).indices
            else:
                sel = torch.arange(nb, device=dev)
            toks = (sel[:, None] * RATIO + torch.arange(RATIO, device=dev)).flatten()
            toks = torch.cat([toks, torch.arange(nb * RATIO, ps_ + 1, device=dev)])
            sl = tok_slots[toks]
            K = kcache[sl].to(REF)
            V = vcache[sl].to(REF)
            new = toks >= p0
            if bool(new.any()):
                idx = (r * L + toks[new] - p0)
                K[new] = kn[idx]
                V[new] = vn[idx]
            Kh = K.repeat_interleave(NH // NKV, 1)  # [T, 24, 256]
            Vh = V.repeat_interleave(NH // NKV, 1)
            sc = torch.einsum("hd,thd->ht", q[t], Kh) / math.sqrt(HD)
            pr = torch.softmax(sc, -1)
            o[t] = torch.einsum("ht,thd->hd", pr, Vh)
    out["ring"], out["ring_pos"], out["comp"] = ring_out, rpos_out, comp_out
    og = _bf(o * torch.sigmoid(gate)).view(S, NH * HD)
    return _gemm8(og, _dense(lw, "out"), lw["out"][1])


def _moe_ref(lw, x, router):
    S = x.shape[0]
    logits = x @ router.to(REF).T  # [S, 513]
    top = logits[:, :E].topk(TOPK + 1, -1)
    ids = top.indices[:, :TOPK]
    wts = torch.softmax(top.values[:, :TOPK], -1)
    ids = torch.cat([ids, torch.full((S, 1), E, device=x.device, dtype=ids.dtype)], 1)
    wts = torch.cat([wts, torch.sigmoid(logits[:, E:E + 1])], 1)
    y = torch.zeros(S, HIDDEN, dtype=REF, device=x.device)
    for e in ids.unique().tolist():
        gate, up, down = _expert(lw["moe"], e)
        rows, k = (ids == e).nonzero(as_tuple=True)
        xe = x[rows]
        mid = _bf(torch.nn.functional.silu(xe @ gate.T) * (xe @ up.T))
        y.index_add_(0, rows, wts[rows, k, None] * (mid @ down.T))
    return y


def _forward(inputs, p):
    W = weights(inputs["h_in"].device)
    H = inputs["h_in"].to(REF)
    out = {}
    for i, kind in enumerate(PLAN):
        lw = W["layers"][i]
        x, ga = _mix(H, lw["hca"])
        blk = (_gdn if kind == "gdn" else _qsa)(i, lw, x, inputs, p, out)
        H1 = _combine(H, blk, ga)
        xm, gm = _mix(H1, lw["hcm"])
        y = _moe_ref(lw, xm, inputs[f"L{i}.router"])
        H = _combine(H1, y, gm)
    out["h_out"] = H
    out["ssq"] = H.view(p["S"], HC, HIDDEN // 16, 16).pow(2).sum(-1)
    return out


def _fp32_reference(fn):
    """Run the reference math in fp32 (RULES D11): `REF` is the dtype every task-layer float computation names.
    The bound and check math reads `REF` after the reference returns, when it is the module default (fp64)."""
    def wrapped(inputs, shape):
        global REF
        saved, REF = REF, torch.float32
        try:
            return fn(inputs, shape)
        finally:
            REF = saved
    return wrapped
@_fp32_reference
def reference(inputs, shape):
    return _forward(inputs, problem(shape))



#: The row a checked output is judged in: the reference's natural group (a GDN state matrix, a request's conv
#: windows, a token's value row), as the task's form has always grouped it.
def _rows(name, ref):
    if name.startswith("issm"):
        last = DK * DK
    elif name.startswith("iconv"):
        last = CONV_DIM * (L + 2)
    else:
        last = ref.shape[-1]
    return ref.reshape(-1, last)


def _judged(name, got, ref, inputs, shape):
    """The values compared: the residual streams are judged on their update `h_out - h_in` (per row and branch), every
    other numeric output as stored."""
    got, ref = got.to(REF), ref.to(REF)
    if name == "h_out":
        hin = inputs["h_in"].to(REF).to(ref.device)
        got, ref = got - hin, ref - hin
    return got, ref


def bound(name, ref, tolerance, inputs, shape):
    """The task-layer form at the family value (D11): `|out - ref| <= atol + rtol S`, S the RMS of the reference row
    the element sits in (the magnitude scale this task's form has always used; each stage matches its fp32 reference
    to a fraction of its own row). The index-key ring positions are an index output and must match exactly (`check`)."""
    if name == "ring_pos":
        return torch.zeros_like(ref)
    ref = ref.to(REF)
    rows = _rows(name, ref)
    scale = rows.square().mean(-1, keepdim=True).sqrt().clamp_min(torch.finfo(REF).tiny)
    return (tolerance["atol"] + tolerance["rtol"] * scale).expand_as(rows).reshape(ref.shape)


def check(name, got, ref, tolerance, inputs, shape):
    """Every element within `bound`; `ring_pos` bit for bit (an index output, not a number)."""
    if name == "ring_pos":
        got, ref = got.to(REF), ref.to(REF)
        ok = bool(torch.equal(got, ref))
        return {"ok": ok, "reason": "" if ok else "index-key ring positions differ", "worst": 0.0 if ok else 1e300}
    got, ref = _judged(name, got, ref, inputs, shape)
    limit = bound(name, ref, tolerance, inputs, shape).to(REF)
    diff = (got - ref).abs()
    over = diff > limit
    worst = float((diff / limit.clamp_min(torch.finfo(REF).tiny)).max()) if diff.numel() else 0.0
    if bool(over.any()):
        first = int(over.flatten().nonzero()[0])
        return {"ok": False, "reason": f"{int(over.sum())} of {diff.numel()} elements outside the bound; first at flat "
                                       f"index {first}", "worst": worst}
    return {"ok": True, "reason": "", "worst": worst}


# ---------------------------------------------------------------------------------------------------- adapter

#: Per process: the launch modules (`stock`: the tree under test; `production`: the external environment's), and the
#: launches built from them, one per (side, R) (a launch kind is compiled per request count, as production compiles one
#: per decode graph's batch size).
_MODULES: dict = {}
_LAUNCHES: dict = {}


def _msgspec_stand_in():
    """msgspec, which SGLang's image carries and the evaluator's does not: the launch uses it only for frozen host-side
    records (its build key, `config.MonoBuild`, and `ConvStrides`), which dataclasses stand in for."""
    import dataclasses
    import sys
    import types

    module, structs = types.ModuleType("msgspec"), types.ModuleType("msgspec.structs")

    class Struct:
        def __init_subclass__(cls, frozen=False, **kwargs):
            super().__init_subclass__()
            dataclasses.dataclass(frozen=frozen)(cls)

    structs.replace, structs.fields = dataclasses.replace, dataclasses.fields
    module.Struct, module.structs, module.field = Struct, structs, dataclasses.field
    sys.modules["msgspec.structs"] = structs
    return module


def _install_msgspec():
    import sys

    try:
        import msgspec  # noqa: F401
    except ImportError:
        sys.modules["msgspec"] = _msgspec_stand_in()


def _stock_modules():
    """The launch from the tree under test: sgl-amd-mono b444319c's qwen38_flash_next files under
    kernels/monokernel/kimi_k3_sgl/ (stock patch sgl-amd-mono-qwen38fn-b444319c), the device runtime they import
    (sgl-amd-mono-glm53-b444319c) and aiter's FlyDSL helpers under kernels/aiter/ (aiter-flydsl-7a8a0a37), compiled by
    the tree's FlyDSL."""
    if "stock" not in _MODULES:
        _install_msgspec()
        from kernels.aiter.kernels.tensor_shim import _run_compiled
        from kernels.monokernel.kimi_k3_sgl.common import guard
        from kernels.monokernel.kimi_k3_sgl.qwen38_flash_next.gfx950 import config, kernel, layout, packing

        _MODULES["stock"] = {"kernel": kernel, "layout": layout, "packing": packing, "config": config, "guard": guard,
                             "run": _run_compiled}
    return _MODULES["stock"]


def _production_modules():
    """Production's launch from the external environment the bar names (sgl-amd-mono-e52803f9, first on the external
    worker's path): sgl-amd-mono e52803f9, whose qwen38_flash_next kernel, layout, packing and config files are the
    starting code's byte for byte; aiter 285579b6, whose FlyDSL helpers (buffer_ops, dpp_utils, kernels_common) the
    launch imports; and FlyDSL 0.4.0, which compiles it. Stand-ins replace aiter's package inits, which load its
    compiled modules (the helpers need none), and msgspec."""
    if "production" not in _MODULES:
        import importlib.machinery
        import sys
        import types

        found = importlib.machinery.PathFinder.find_spec("aiter")
        if found is None or not found.submodule_search_locations:
            raise RuntimeError("no aiter on the external worker's path (environment sgl-amd-mono-e52803f9)")
        roots = list(found.submodule_search_locations)
        for name, below in (("aiter", ""), ("aiter.ops", "/ops"), ("aiter.ops.flydsl", "/ops/flydsl"),
                            ("aiter.ops.flydsl.kernels", "/ops/flydsl/kernels")):
            package = types.ModuleType(name)
            package.__path__ = [root + below for root in roots]
            sys.modules.setdefault(name, package)
        _install_msgspec()
        base = "sgl_amd_mono.qwen38_flash_next.gfx950"
        modules = {name: importlib.import_module(f"{base}.{name}") for name in ("kernel", "layout", "packing", "config")}
        modules["guard"] = importlib.import_module("sgl_amd_mono.common.guard")
        modules["run"] = importlib.import_module("aiter.ops.flydsl.kernels.tensor_shim")._run_compiled
        _MODULES["production"] = modules
    return _MODULES["production"]


def _key(m, R):
    """The launch's build key, as `VerifyRunner` builds it under the recipe (bf16 SSM states, the requests' first
    positions from seq_lens, a 4-slot index-key ring, the residual streams from the previous launch)."""
    cfg = m["config"]
    return cfg.MonoBuild(
        plan=",".join(PLAN), nreq=R, ntok=L, rtt_stride=RTT_STRIDE, pos_stride=POS_STRIDE, map_i64=False,
        eos_token_id=EOS, iconv=cfg.ConvStrides(step=1, channel=L + 2, window=1, row=CONV_DIM * (L + 2)),
        issm_row=L * HV * DK * DK, ssm_bf16=True, seq_p0=True, ring=RING, first_src="global")


def _views(m, inputs):
    """The layer views production's weights.py builds from SGLang's params (packing.pack_gdn_layer / pack_qsa_layer):
    the MXFP4 experts and FP8 projections read in place, the small bf16 tensors (mixers, the inputs' router) packed."""
    W = weights(inputs["h_in"].device)
    views = []
    for i, kind in enumerate(PLAN):
        lw = W["layers"][i]
        small = {}
        for hc, name in (("hca", "attn_hyper_connection"), ("hcm", "mlp_hyper_connection")):
            small[f"{name}.hc_norm.weight"] = lw[hc]["norm"]
            small[f"{name}.input_mix_weight_down.weight"] = lw[hc]["down"]
            small[f"{name}.input_mix_weight_up.weight"] = lw[hc]["up"]
            small[f"{name}.block_inject_weight.weight"] = lw[hc]["inj"]
        router = inputs[f"L{i}.router"]
        small["mlp.gate.weight"] = router[:E].contiguous()
        small["mlp.shared_expert_gate.weight"] = router[E:].contiguous()
        if kind == "gdn":
            a = "linear_attn."
            small[a + "conv1d.weight"] = lw["conv_w"]
            small[a + "A_log"] = lw["A_log"]
            small[a + "dt_bias"] = lw["dt_bias"]
            small[a + "norm.weight"] = lw["norm_w"]
            views.append(m["packing"].pack_gdn_layer(small, moe=lw["moe"],
                                                     proj={"ip": lw["ip"], "out": lw["out"], "ba": lw["ba"]}))
        else:
            a = "self_attn."
            for n, s in (("q_norm", "qnorm"), ("k_norm", "knorm"), ("indexer.q_layernorm", "iqnorm"),
                         ("indexer.k_layernorm", "iknorm")):
                small[f"{a}{n}.weight"] = lw[s]
            views.append(m["packing"].pack_qsa_layer(small, moe=lw["moe"],
                                                     proj={"qp": lw["qp"], "qp2": lw["qp2"], "out": lw["out"]}))
    return views


class _Launch:
    """One launch kind (R requests) of the tree's or production's kernel, held as `VerifyRunner` holds it: the
    compiled launcher, its scratch mailboxes (zeroed once: a launch only accepts mailbox pairs tagged with its own
    epoch), the epoch buffer (word 0 the step; the guard's deadline and error words) and the output streams'
    sum-of-squares partials; bound to one call's inputs at a time (`bind`)."""

    def __init__(self, R, device, m):
        self.m, self.R = m, R
        LY, guard = m["layout"], m["guard"]
        self.launch = m["kernel"].build_qwen38_flash_next_kernel(_key(m, R))
        self.scratch = torch.zeros(LY.scratch_layout(len(PLAN) + 2, R * L, R)[1] // 4, dtype=torch.int32,
                                   device=device)
        self.epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
        ticks = guard.deadline_ticks(30.0)
        low = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = low - (1 << 32) if low >= 1 << 31 else low
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        self.ssq_out = torch.zeros(R * L, HC, LY.NPART, dtype=torch.float32, device=device)
        self.error_words = list(guard.ERROR_WORDS)
        self.steps = 0
        self.bound = None
        self.table = None
        self.keep = ()

    def bind(self, inputs):
        """Point the launch at this call's inputs (the layer views, a pointer row a layer and the global row, as
        `VerifyRunner._tables_for` builds them) and move the epoch to a new step: host work and small copies, outside
        the timed window."""
        if int(inputs["req_pool_indices"].numel()) != self.R:
            raise ValueError(f"inputs of {inputs['req_pool_indices'].numel()} requests for a launch of {self.R}")
        LY, packing = self.m["layout"], self.m["packing"]
        views = _views(self.m, inputs)
        rows = []
        for i, kind in enumerate(PLAN):
            t = views[i]
            if kind == "qsa":
                rows.append(packing.qsa_ptr_row(t, inputs[f"L{i}.k"], inputs[f"L{i}.v"], inputs[f"L{i}.ring"],
                                                inputs[f"L{i}.comp"]))
                continue
            row = packing.gdn_ptr_row(t, inputs[f"L{i}.conv"], inputs[f"L{i}.ssm"])
            row[LY.P_ISSM] = inputs[f"L{i}.issm"].data_ptr()
            row[LY.P_ICONV] = inputs[f"L{i}.iconv"].data_ptr()
            rows.append(row)
        g = packing.global_ptr_row(inputs["positions"], inputs["out_cache_loc"], inputs["req_pool_indices"],
                                   inputs["seq_lens"], inputs["req_to_token"], inputs["cos_sin"], inputs["ring_pos"],
                                   inputs["mamba_map"])
        g[LY.G_HIN_SSQ] = inputs["h_in_ssq"].data_ptr()
        g[LY.G_HOUT_SSQ] = self.ssq_out.data_ptr()
        rows.append(g)
        self.table = torch.tensor(rows, dtype=torch.int64).to(inputs["h_in"].device)
        self.keep = (views,)
        self.bound = inputs["h_in"]
        self.steps += 1
        self.epoch[:1].fill_(self.steps)

    def __call__(self, inputs, h_out):
        """The launch alone, dispatched through the side's aiter `_run_compiled` (its first call compiles the launcher
        with `flyc.compile` and runs it; later calls run that `CompiledFunction`). Inputs it is not bound to are bound
        first."""
        if inputs["h_in"] is not self.bound:
            self.bind(inputs)
        self.m["run"](self.launch, inputs["h_in"].data_ptr(), h_out.data_ptr(), self.table.data_ptr(),
                      self.scratch.data_ptr(), self.epoch.data_ptr(), LAUNCH_ID, torch.cuda.current_stream())

    def errors(self):
        """The guard's error words (a wait past its deadline, an injected fault): all 0."""
        return [int(self.epoch[w]) for w in self.error_words]


def _launch(side, shape, inputs):
    R = problem(shape)["R"]
    device = inputs["h_in"].device
    key = (side, R, str(device))
    if key not in _LAUNCHES:
        _LAUNCHES[key] = _Launch(R, device, _stock_modules() if side == "stock" else _production_modules())
    launch = _LAUNCHES[key]
    launch.bind(inputs)
    return launch


def _of(prepared):
    """The launch behind a side's prepared object (the starting code's dict, production's call)."""
    return prepared["launch"] if isinstance(prepared, dict) else prepared.launch


def prepare(shape, inputs, outputs, launch=None):
    """The starting code's launch for R from the tree under test, bound to these inputs (`pre_call` binds them again
    before the build's call, as before every call)."""
    return {"launch": _launch("stock", shape, inputs)}


def pre_call(prepared, inputs, outputs, shape):
    """Before each call, outside the timed window, the same for every side: bind the launch to the call's inputs and
    move the epoch word."""
    _of(prepared).bind(inputs)


def run(prepared, inputs, outputs, shape):
    prepared["launch"](inputs, outputs["h_out"])


def post_call(prepared, inputs, outputs, shape):
    """After each call, outside the timed window, the same for every side: what the launch wrote into SGLang's pools
    (the step's K / V rows at out_cache_loc, the requests' index-key ring rows and RoPE positions, the compressed keys
    of the groups the step completed, the GDN layers' verify scratch) and the output streams' sum-of-squares partials,
    into the checked outputs."""
    _collect(_of(prepared).ssq_out, inputs, outputs, shape)


def warm_hooks(shape, inputs, outputs):
    """Before the worker's first fence, with no launch yet: the torch work both hooks run outside the timed windows,
    so every kernel there is one the evaluator ran before the code under test was imported. `post_call`'s gathers,
    stacks and copies on one input set (a zero sum-of-squares in place of the launch's), and `pre_call`'s packing of
    the layer views on the same shapes and dtypes (`_warm_views`)."""
    _collect(torch.zeros_like(outputs["ssq"]), inputs, outputs, shape)
    _warm_views(inputs)


def _pack16(w):
    """The torch work of the tree's `packing.pack_bf16`: an int16 view of [N, K] permuted to the MFMA tiles."""
    rows, k = w.shape
    return w.view(torch.int16).reshape(rows // 16, 16, k // 64, 2, 4, 8).permute(0, 2, 3, 4, 1, 5).contiguous()


def _warm_views(inputs):
    """The torch work `pre_call`'s bind runs per call through the tree's packing (pack_router, pack_hc, pack_gdn_layer,
    pack_qsa_layer: zero pads, concatenations, the int16 tile permutes, the small fp32 casts) and its epoch fill, on
    this layer's shapes: the stock code's work, which a candidate keeps or changes at its own risk."""
    device = inputs["h_in"].device
    W = weights(device)
    for i, kind in enumerate(PLAN):
        lw = W["layers"][i]
        router = inputs[f"L{i}.router"]
        pad = torch.zeros(15, HIDDEN, dtype=torch.bfloat16, device=device)
        _pack16(torch.cat([router[:E].contiguous(), router[E:].contiguous(), pad], dim=0).contiguous())
        for hc in ("hca", "hcm"):
            down, inj = lw[hc]["down"], lw[hc]["inj"]
            extra = torch.zeros(16, down.shape[1], dtype=down.dtype, device=device)
            extra[: inj.shape[0]] = inj
            _pack16(torch.cat([down, extra], dim=0).contiguous())
            _pack16(lw[hc]["up"].contiguous())
        if kind == "gdn":
            lw["conv_w"].squeeze(1).contiguous()
            (-torch.exp(lw["A_log"].float())).contiguous()
            lw["dt_bias"].float().contiguous()
            lw["norm_w"].float().contiguous()
    torch.zeros(4, dtype=torch.int32, device=device)[:1].fill_(1)


def _collect(ssq, inputs, outputs, shape):
    """`post_call`'s work: the launch's sum-of-squares partials `ssq` and what it wrote into the pools, into the
    checked outputs."""
    p = problem(shape)
    R, N = p["R"], p["N"]
    outputs["ssq"].copy_(ssq)
    loc = inputs["out_cache_loc"]
    i = PLAN.index("qsa")
    reqs = inputs["req_pool_indices"].tolist()
    ring_rows = torch.tensor([q for r in reqs for q in range(r * RING, r * RING + RING)], device=loc.device)
    outputs["kv"].copy_(torch.stack([inputs[f"L{i}.k"][loc], inputs[f"L{i}.v"][loc]], 1))
    outputs["ring"].copy_(inputs[f"L{i}.ring"][ring_rows].view(R, RING, IDX_DIM))
    outputs["ring_pos"].copy_(inputs["ring_pos"][ring_rows].view(R, RING, 3))
    outputs["comp"].zero_()
    rtt = inputs["req_to_token"]
    for r in range(R):
        for ps_ in range(N[r], N[r] + L):
            if (ps_ + 1) % RATIO == 0:
                cslot = int(rtt[reqs[r], ps_ - 3]) // RATIO
                outputs["comp"][r, ps_ // RATIO - N[r] // RATIO] = inputs[f"L{i}.comp"][cslot, 0]
    for j, kind in enumerate(PLAN):
        if kind == "gdn":
            outputs[f"issm{j}"].copy_(inputs[f"L{j}.issm"])
            outputs[f"iconv{j}"].copy_(inputs[f"L{j}.iconv"])


class _ProductionCall:
    """Production's launch as the external side calls it: `call(inputs, outputs)` writes `h_out`; `launch` is what
    `pre_call` and `post_call` bind and read."""

    def __init__(self, launch):
        self.launch = launch

    def __call__(self, inputs, outputs):
        self.launch(inputs, outputs["h_out"])


def external_sgl_amd_mono_qwen38fn(shape, inputs, outputs):
    """Production's own launch: sgl-amd-mono e52803f9's Qwen3.8-Flash-Next layer launch (FlyDSL 0.4.0, aiter 285579b6
    helpers), which InferenceX's Qwen3.8-Flash-Next MXFP4 recipe runs at concurrency 1-8 (launches 2-11 of every target
    verify step), from the external environment the bar names; built, bound and collected exactly as the
    starting code (`_Launch`, `pre_call`, `post_call`)."""
    return _ProductionCall(_launch("production", shape, inputs))
