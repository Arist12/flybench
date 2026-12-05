"""FlyDSL bench task: one DeepSeek-V4.1-Flash TP rank's decode layer as vLLM runs it on MI355X (the mono decode layer).

The task layer (calibrated 2026-12-02):

- The stock is vLLM 9c1d45c2's mono layer, the vLLM InferenceX's MI355X recipes pin since 2026-11-19
  (vllm-openai-rocm nightly-9c1d45c2, `--monokernel` at TP2, TP4 and TP8): stock patch vllm-dsv41-mono-9c1d45c2, the
  same files and place as 4fab5a07's, with TP4/TP8's tuned K1 and K2 FFN seam. TP8's merged K2(l) + K1(l + 1) launch
  (vLLM PR 65461, `merge_widths`) spans two layers, which one call of this task does not: the task times TP8 as
  K1 + K2 of one layer (the runner without `merge_widths`).
- The checked `pushes` output is uncached device memory, as production's IPC peer buffers and the played ranks'
  stand-ins are (`uncached_output`: a pool of uncached mirrors filled as the worker fills a fresh output, outside the
  calls).
- The attention sinks are drawn about `SINK_SHIFT` (logits N(5.5, 1)), so a kernel that ignores the sink fails the
  bound by 2x or more at every timed kind (a calibration test); at N(0, 1) it moved the outputs by
  0.25-0.43x the bound and passed.
- vLLM 9c1d45c2's K1 writes its normed input and qr into the runner's K1 buffer set (`_k1_sets`), which the adapter
  points at the call's outputs.

Stock: vLLM's in-tree FlyDSL kernels `vllm/models/deepseek_v41/amd/mono/` at vLLM 9c1d45c2 (byte for byte the same
at vLLM main c74eab17), in FlyDSL's tree as `kernels/monokernel/dsv41/` (stock patch vllm-dsv41-mono-9c1d45c2, on
aiter-flydsl-7a8a0a37 for the aiter helpers they import, `kernels/aiter/`: production's files, imports rewritten):
`runner.py::DSV41MonoLayer` and the two
persistent launches it makes per layer, K1 (`dsv41_mono_k1`: the attention seam, the attention front) and K2
(`dsv41_mono_k2`: the attention back, the attention all-reduce, the FFN seam, the MoE and its all-reduce). One call
is one rank's whole decoder layer for S query rows at TP 2 or 4: the mHC attention seam (fold, collapse, the 24 mixes
with Sinkhorn, RMSNorm, vLLM's MXFP8), wqkv, the q / kv norms, the KV insert into vLLM's fp8_ds_mla records, wq_b and
RoPE, sparse attention over the sliding window and (compress ratio 1 or 2) the top-512 compressed rows with the
attention sink, the inverse RoPE, wo_a and wo_b, the TP sum of the wo_b partials, the FFN seam, the router
(sqrt-softplus plus bias, top-6, renormalized x 1.5), the MXFP8 shared expert, the MXFP4 x MXFP8 routed experts and
the TP sum of the MoE partials. The DSpark draft's layers (128 experts, top-3, 192-wide non-causal SWA rows) run the
same launches on a runner of their own (`draft` 1).

The task runs one rank at a time: the other ranks' halves of the two in-kernel all-reduces are played by their
partials, written with the launch pair's tag into this rank's peer regions before the call (`play_peers`), as the
other ranks' pushes would land; this rank's own pushes go to stand-ins for the peers' buffers: the first played
rank's is the call's `pushes` output (ordinary device memory the evaluator allocates, so those system-scope stores
land in cached memory, unlike production's uncached IPC buffers), the others uncached memory. A win must keep the
cross-rank protocol (`interface.md`); multi-GPU runs must keep working.

Trusted task layer: inputs, the reference, the element-wise bound, the PyTorch eager baseline and the adapter. Shape
keys: `S` query rows (whole requests of `T` rows: 6 for the target's DSpark verify step, 5 for the draft; a last
request may be partial), `TP` 2, 4 or 8, `K` the layer kind (`KINDS`: the compress ratio, 0 for the sliding window
only, 1 or 2 for the top-512 rows of a compressed cache besides; whether K1 folds the previous layer's output into the
residual or takes it settled; whether the layer is an index source, whose K1 hands its normed input and qr to vLLM's
indexer, whose top-512 is an input here, and whose K2 builds the key table; or a DSpark draft layer), `N` the context
before the step of the step's longest request (requests draw theirs in [N/2, N]), `dtype` mxfp4 (the checkpoint's
MXFP4 routed experts; MXFP8 32x32 blocks for every dense weight); a timed serving shape also names `routing`, the
served verify step whose per-expert rows its routing follows (`served-routing.json`: DeepSeek-V4.1-Flash's vLLM
profiles, fitted to production's captures' MoE load); without it each row's experts are drawn
uniformly.
"""

import json
import math
import os
import types
from pathlib import Path

import torch
import torch.nn.functional as F

# vllm/models/deepseek_v41/amd/mono/{attention/plan.py, stages/dims.py, stages/moe.py, stages/seam.py} at 4fab5a07,
# restated: the oracle never imports the tree under test.
HIDDEN, Q_RANK, KV_DIM, HEAD_DIM, NOPE, ROPE = 5120, 1280, 512, 512, 448, 64
N_HEADS, O_GROUPS, O_RANK = 64, 8, 1024
WINDOW, TOPK = 128, 512
SWA_BLOCK, CACHE_BLOCK = 32, 128
RECORD, DATA, ALIGN = 584, 576, 576
HC, MIX, K_MIX = 4, 24, 4 * 5120
EPS, HC_EPS, SINKHORN, POST_MULT = 1e-20, 1e-6, 20, 2.0
MOE_INTER, SHARED_INTER, MOE_PAD = 2304, 2304, 128
LIMIT, ROUTE_SCALE = 10.0, 1.5
FP8_MAX, FLT_MIN = 448.0, 1.1754943508222875e-38
MAX_ROWS = 48
#: The attention sink logits' mean (calibrated): at N(0, 1) the sink weighed too little in a 640-key softmax for the
#: bound to see it ignored (0.25-0.43x); at N(5.5, 1) ignoring it moves the pushes by 2x the bound or more at every
#: layer kind.
SINK_SHIFT = 5.5
#: (experts, top-k, SWA index width, ug groups, rows a request) of the target's layers and the DSpark draft's.
TARGET = (384, 6, 128, 2, 6)
DRAFT = (128, 3, 192, 1, 5)
#: vLLM's DeepSeek-V4.1 RoPE bases: compress_rope_theta for the compressed layers' tables, rope_theta for the rest.
ROPE_THETA = {0: 10000.0, 1: 160000.0, 2: 160000.0}
MAX_POSITION = 1 << 20
WEIGHT_SEED = 4171
#: The served verify steps a timed shape's `routing` names (DeepSeek-V4.1-Flash's vLLM profiles, fitted to
#: production's captures' MoE load: the entries this task's timed shapes name).
SERVED = Path(__file__).with_name("served-routing.json")
#: Router logits the draw plants per row (`_plant`): its top-k experts' in the first range, the rest in the second,
#: so its k-th and (k+1)-th routing keys (sqrt(softplus(logit)) + bias) lie far apart.
ROUTE_LOGITS = ((2.0, 4.0), (-4.0, 0.0))
#: A draw whose reference routing has a row with less than this between its k-th and (k+1)-th key draws again.
ROUTE_MARGIN = 0.1
#: The played ranks' MoE partials' RMS over this rank's shared-expert output's: a draw does not compute its own
#: MoE partial, whose RMS is 2.8 to 3.2 times the shared expert's on the target's layers (4.3 to 4.8 on the
#: draft's) in the calibration's draws, so the played partials come out about as large as this rank's.
PEER_MOE_RMS = 3.0
PLANT_STEPS = 4
REDRAWS = 8
DRAWS = [0]

#: Whether this process calls the kernel (`prepare` ran here): only then does a draw allocate its peer buffer (the
#: oracle reads none).
_CALLER: list = []
_WEIGHTS: dict = {}
_DENSE: dict = {}
_TABLES: dict = {}
_SINKS: dict = {}
_FREE: dict = {}
_SERVED_TABLES: dict = {}


def _dev(device):
    """A cache key for a device: "cuda" and "cuda:0" alike."""
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return str(d)


#: The layer kinds (shape key `K`) as DeepSeek-V4.1-Flash's config lays out its 40 target layers and 3 DSpark draft
#: layers: (compress ratio, fold, index source, draft) and how many layers of a step are of the kind.
KINDS = {
    1: ((0, 0, 0, 0), 2),    # layers 0 and 1: the sliding window only; the embedding, then the Engram, settled
    2: ((2, 1, 1, 0), 2),    # layers 2 and 8: ratio 2, an index source (with its compressor)
    3: ((2, 0, 1, 0), 1),    # layer 14: ratio 2, an index source after the Engram (settled)
    4: ((2, 1, 0, 0), 15),   # layers 3-19 but 8 and 14: ratio 2, the index sources' consumers
    5: ((1, 1, 1, 0), 5),    # layers 20, 24, 28, 32, 36: ratio 1, an index source
    6: ((1, 1, 0, 0), 15),   # the other ratio-1 layers 21-39
    7: ((0, 1, 0, 1), 2),    # the DSpark draft's layers 2 and 3 (128 experts, top-3, 192-wide non-causal rows)
    8: ((0, 0, 0, 1), 1),    # the draft's first layer: the embedding settled
}


def _tp(value):
    """`TP` 2, 4 or 8 (a family member between them rounds down to one)."""
    value = int(value)
    return 8 if value >= 8 else 4 if value >= 4 else 2


def problem(shape):
    if "K" in shape:
        ratio, fold, index, draft = KINDS[min(max(int(shape["K"]), 1), len(KINDS))][0]
    else:
        ratio, fold, index, draft = (int(shape.get(name, d)) for name, d in
                                     (("ratio", 0), ("fold", 1), ("index", 0), ("draft", 0)))
    draft = draft == 1
    experts, topk, swa_width, ug_groups, T = DRAFT if draft else TARGET
    S = min(max(int(shape["S"]), 1), MAX_ROWS)
    ratio = 0 if draft else ratio
    return {"S": S, "tp": _tp(shape.get("TP", 2)), "ratio": ratio, "fold": fold == 1, "index": ratio > 0 and index == 1,
            "draft": draft, "N": max(int(shape.get("N", 1)), 1), "experts": experts, "topk": topk,
            "swa_width": swa_width, "ug_groups": ug_groups, "T": T, "R": -(-S // T), "routing": shape.get("routing")}


def output_specs(shape):
    p = problem(shape)
    S = p["S"]
    out = {"out": ((S, HIDDEN), torch.bfloat16), "residual": ((S, HC, HIDDEN), torch.bfloat16),
           "post_mix": ((S, HC, 1), torch.float32), "res_mix": ((S, HC, HC), torch.float32),
           "pre_mix": ((S, HC), torch.float32)}
    if p["index"]:
        out["normed"] = ((S, HIDDEN), torch.bfloat16)
        out["qr"] = ((S, Q_RANK), torch.bfloat16)
    # a played rank's peer buffer: what this rank pushes to the others (its attention and MoE partials)
    out["pushes"] = ((2 * peer_layout(p)[0] // 4,), torch.int32)
    return out


#: The pushes this rank makes to a played rank's buffer, checked whole: `canonical` reads its pairs.
WHOLE_OUTPUTS = ("pushes",)
CANONICAL_OUTPUTS = ("pushes",)


def canonical(outputs, shape):
    """A played rank's buffer (`pushes`, int32 words) -> the partials this rank pushed into it, [2 S, 5120] fp32
    (the attention's wo_b partial rows, then the MoE's): the one (parity, source rank) slot of the ATTN and FFN
    regions whose every pair carries a tag (a positive word; the bench fills outputs with negative sentinels), all
    pairs one push's tag (a pair left from another push is an error). The reference states them so already."""
    raw = outputs.get("pushes")
    if raw is None or raw.dtype != torch.int32 or raw.dim() != 1:
        return outputs
    p = problem(shape)
    tp, S = p["tp"], p["S"]
    half = peer_layout(p)[0] // 4
    found = []
    for par in range(2):
        region = raw[par * half:par * half + 2 * tp * S * (HIDDEN // 2) * 2].view(2, tp, S, HIDDEN // 2, 2)
        for src in range(tp):
            tags = region[:, src, :, :, 1]
            if bool((tags > 0).all()):
                kinds = torch.unique(tags)
                if kinds.numel() != 1:
                    raise ValueError(f"the push in slot (parity {par}, rank {src}) mixes pairs of {kinds.numel()} "
                                     f"tags ({kinds[:4].tolist()}...): pairs of another push in it")
                found.append(region[:, src, :, :, 0].contiguous().view(torch.bfloat16).float().reshape(2 * S, HIDDEN))
    if len(found) != 1:
        raise ValueError(f"{len(found)} slots of the played rank's buffer hold a whole push, not 1")
    return {**outputs, "pushes": found[0]}


# ---- per-rank widths (attention/plan.py Dims, stages/dims.py Dims) -------------------------------------------------

def dims(tp):
    inter_real = MOE_INTER // tp
    inter = -(-inter_real // MOE_PAD) * MOE_PAD
    return {"H": N_HEADS // tp, "G": O_GROUPS // tp, "inter_real": inter_real, "inter": inter,
            "sh": SHARED_INTER // tp, "down_cols": -(-(inter // 32) // 8) * 8}


# ---- weights: one layer per (TP, target or draft, ratio), drawn as vLLM's numerics test draws them -----------------

def _mxfp8_weight(n, k, gen, device):
    """An MXFP8 weight [n, k] e4m3 and its E8M0 32 x 32 block scales (tests/models/test_dsv41_mono_numerics.py)."""
    w = torch.randn(n, k, generator=gen, device=device).clamp(-6, 6).to(torch.float8_e4m3fn)
    s = torch.randint(118, 123, (n // 32, k // 32), generator=gen, device=device, dtype=torch.uint8)
    return w, s


def rope_table(ratio, device):
    """[MAX_POSITION, 64] fp32: cos of the 32 pair frequencies, then their sin (GPT-J pairs)."""
    key = (ROPE_THETA[ratio], _dev(device))
    if key not in _TABLES:
        inv = 1.0 / ROPE_THETA[ratio] ** (torch.arange(0, ROPE, 2, device=device, dtype=torch.float64) / ROPE)
        angle = torch.arange(MAX_POSITION, device=device, dtype=torch.float64)[:, None] * inv[None]
        _TABLES[key] = torch.cat([angle.cos(), angle.sin()], 1).float().contiguous()
    return _TABLES[key]


def weights(p, device):
    """The layer's tensors in vLLM's loaded layout (runner.py's AttnWeights and MonoLayerWeights): MXFP8 dense weights
    with 32 x 32 E8M0 blocks, the routed experts' MXFP4 in aiter's (16, 16) shuffle with their E8M0 in aiter's
    shuffle_scale order (gate and up interleaved a 16-row tile; the rank's intermediate past its real width zero, as
    the loader pads it), the shared expert's MXFP8 row-major. Drawn once per process from fixed seeds."""
    key = (p["tp"], p["draft"], _dev(device))
    if key not in _WEIGHTS:
        d = dims(p["tp"])
        H, G, inter = d["H"], d["G"], d["inter"]
        E = p["experts"]
        gen = torch.Generator(device=device).manual_seed(WEIGHT_SEED + 17 * p["tp"] + p["draft"])

        def f32(*shape, s=1.0):
            return torch.randn(*shape, generator=gen, device=device) * s

        t = {}
        t["wqkv"], t["wqkv_s"] = _mxfp8_weight(Q_RANK + KV_DIM, HIDDEN, gen, device)
        t["wq_b"], t["wq_b_s"] = _mxfp8_weight(H * HEAD_DIM, Q_RANK, gen, device)
        t["wo_a"], t["wo_a_s"] = _mxfp8_weight(G * O_RANK, H // G * HEAD_DIM, gen, device)
        t["wo_b"], t["wo_b_s"] = _mxfp8_weight(HIDDEN, G * O_RANK, gen, device)
        t["q_norm"] = (1 + f32(Q_RANK, s=0.1)).to(torch.bfloat16)
        t["kv_norm"] = (1 + f32(KV_DIM, s=0.1)).to(torch.bfloat16)
        t["attn_sink"] = f32(H) + SINK_SHIFT
        for sub in ("attn", "ffn"):
            t[f"hc_{sub}_fn"] = f32(MIX, K_MIX, s=0.01)
            t[f"hc_{sub}_scale"] = f32(3, s=0.5).abs() + 0.5
            t[f"hc_{sub}_base"] = f32(MIX, s=0.1)
            t[f"{sub}_norm"] = (1 + f32(HIDDEN, s=0.1)).to(torch.bfloat16)
        t["gate_w"] = f32(E, HIDDEN, s=0.02).to(torch.bfloat16)
        t["bias"] = f32(E, s=0.02)
        u8 = torch.uint8
        w13 = torch.randint(0, 256, (E, 2 * inter, HIDDEN // 2), generator=gen, device=device, dtype=u8)
        w2 = torch.randint(0, 256, (E, HIDDEN, inter // 2), generator=gen, device=device, dtype=u8)
        if inter > d["inter_real"]:
            # the loader's zero padding: gate and up rows past the real width (whole 32-row blocks of 16 gate + 16 up
            # rows: 16-row groups 2 inter_real / 16 ..), and the down projection's K past it
            w13.view(E, 2 * inter // 16, -1)[:, 2 * d["inter_real"] // 16:] = 0
            shuffled_w2_k_zero(w2, d["inter_real"], inter)
        t["w13"] = w13.view(torch.float4_e2m1fn_x2)
        t["w2"] = w2.view(torch.float4_e2m1fn_x2)
        t["w13_s"] = torch.randint(118, 122, (E * 2 * inter, HIDDEN // 32), generator=gen, device=device, dtype=u8)
        t["w2_s"] = torch.randint(118, 122, (E * HIDDEN, d["down_cols"]), generator=gen, device=device, dtype=u8)
        t["sgu"], t["sgu_s"] = _mxfp8_weight(2 * d["sh"], HIDDEN, gen, device)
        t["sw2"], t["sw2_s"] = _mxfp8_weight(HIDDEN, d["sh"], gen, device)
        _WEIGHTS[key] = t
    return _WEIGHTS[key]


def shuffled_w2_k_zero(w2, k_real, k):
    """Zero K >= k_real of every row of a (16, 16)-shuffled FP4 weight [E, N, k / 2] (in place)."""
    E, N = w2.shape[0], w2.shape[1]
    v = w2.view(E, N // 16, k // 128, 4, 16, 16)
    for kk in range(k_real, k, 32):
        v[:, :, kk // 128, (kk % 128) // 32] = 0


# ---- layouts: aiter's (16, 16) FP4 shuffle and shuffle_scale, inverted ---------------------------------------------

_FP4 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def unshuffle_fp4(w, n, k):
    """One expert's (16, 16)-shuffled FP4 bytes [n, k / 2] -> row-major bytes: a 16-row group's 128-K step is 4 K
    blocks of 32 x 16 rows x 16 bytes (common/mx.py::fp4_tile_load)."""
    return w.view(torch.uint8).reshape(n // 16, k // 128, 4, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k // 2)


def unshuffle_scale(s, rows, cols):
    """E8M0 bytes of `rows` rows (a multiple of 32) in aiter's shuffle_scale order -> [rows, cols]:
    view(rows/32, 2, 16, cols/8, 2, 4).permute(0, 3, 5, 2, 4, 1) inverted (common/mx.py::scale_index)."""
    return s.reshape(rows // 32, cols // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).reshape(rows, cols)


def fp4_values(codes, device):
    """Row-major FP4 bytes [n, k / 2] -> fp64 values [n, k] (low nibble the even element)."""
    table = torch.tensor(_FP4, dtype=torch.float64, device=device)
    lo, hi = (codes & 0xF).long(), (codes >> 4).long()
    return torch.stack([table[lo], table[hi]], -1).reshape(codes.shape[0], -1)


def e8m0(s):
    return torch.pow(2.0, s.to(torch.float64) - 127)


def mxfp8_dense(w, s):
    """An MXFP8 weight with 32 x 32 E8M0 blocks -> fp64 values (exact)."""
    return w.to(torch.float64) * e8m0(s).repeat_interleave(32, 0).repeat_interleave(32, 1)[:w.shape[0], :w.shape[1]]


def dense(p, t):
    key = (id(t), p["tp"])
    if key not in _DENSE:
        _DENSE[key] = {name: mxfp8_dense(t[name], t[name + "_s"]) for name in ("wqkv", "wq_b", "wo_a", "wo_b", "sgu",
                                                                             "sw2")}
    return _DENSE[key]


_EXPERTS: dict = {}


def expert(p, t, e):
    """Routed expert e: (gate [inter_real, 5120], up [inter_real, 5120], down [5120, inter_real]) as fp32 values
    (exact: FP4 times a power of two), kept once computed: the references reuse them."""
    key = (id(t), e)
    if key not in _EXPERTS:
        _EXPERTS[key] = tuple(w.float().contiguous() for w in _expert(p, t, e))
    return _EXPERTS[key]


def _expert(p, t, e):
    d = dims(p["tp"])
    inter, real = d["inter"], d["inter_real"]
    dev = t["w13"].device
    codes = unshuffle_fp4(t["w13"][e], 2 * inter, HIDDEN)
    sc = unshuffle_scale(t["w13_s"].view(-1)[e * 2 * inter * (HIDDEN // 32):(e + 1) * 2 * inter * (HIDDEN // 32)],
                         2 * inter, HIDDEN // 32)
    w13 = fp4_values(codes, dev) * e8m0(sc).repeat_interleave(32, 1)
    blocks = w13.view(2 * inter // 32, 2, 16, HIDDEN)
    gate = blocks[:, 0].reshape(inter, HIDDEN)[:real]
    up = blocks[:, 1].reshape(inter, HIDDEN)[:real]
    codes = unshuffle_fp4(t["w2"][e], HIDDEN, inter)
    cols = d["down_cols"]
    sc = unshuffle_scale(t["w2_s"].view(-1)[e * HIDDEN * cols:(e + 1) * HIDDEN * cols], HIDDEN, cols)
    down = fp4_values(codes, dev) * e8m0(sc[:, :inter // 32]).repeat_interleave(32, 1)
    return gate, up, down[:, :real]


# ---- numerics of the vLLM path (README "Numerics"), in fp64 --------------------------------------------------------

def bf(x):
    return x.to(torch.bfloat16).to(x.dtype)


def e4m3(x):
    return x.to(torch.float8_e4m3fn).to(x.dtype)


def _f32(x):
    return x.to(torch.float32).to(x.dtype)


def _ceil_code(q32):
    """Biased exponent of the smallest power of two >= q (fp32 q > 0): bits' exponent + (mantissa != 0)."""
    bits = q32.to(torch.float32).view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    sub = (bits > 0x400000).to(torch.int32)
    return torch.where(bits < 0x800000, sub, e)


def vllm_mx(x):
    """vLLM's mxfp8_e4m3_quantize of the last dim in groups of 32, dequantized: code = the ceil exponent of
    RN(max(amax, FLT_MIN) / 448) (fp32), clamped to [0, 254]; x * 2^(127 - code) clamped and rounded to e4m3."""
    g = x.reshape(*x.shape[:-1], -1, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(FLT_MIN)
    code = _ceil_code(amax.float() / FP8_MAX).clamp(0, 254).to(x.dtype)
    q = e4m3((g * torch.pow(2.0, 127 - code)).clamp(-FP8_MAX, FP8_MAX))
    return (q * torch.pow(2.0, code - 127)).reshape(x.shape)


def ceil_mx(x, floor):
    """aiter's fused_mx_quant_moe_sort (the routed experts' activations and their stage-2 input): amax floored at
    `floor`, code = the ceil exponent of amax * (1 / 448) (fp32), clamped to [1, 254]."""
    g = x.reshape(*x.shape[:-1], -1, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(floor)
    code = _ceil_code(amax.float() * torch.tensor(1.0 / FP8_MAX, dtype=torch.float32)).clamp(1, 254).to(x.dtype)
    q = e4m3((g * torch.pow(2.0, 127 - code)).clamp(-FP8_MAX, FP8_MAX))
    return (q * torch.pow(2.0, code - 127)).reshape(x.shape)


def rope(x, cs, sn, inverse=False):
    """GPT-J RoPE of the last 64 dims (pairs 448 + 2 j, 449 + 2 j): cs, sn [rows, 32]."""
    out = x.clone()
    e, o = x[..., NOPE::2], x[..., NOPE + 1::2]
    if inverse:
        out[..., NOPE::2], out[..., NOPE + 1::2] = e * cs + o * sn, o * cs - e * sn
    else:
        out[..., NOPE::2], out[..., NOPE + 1::2] = e * cs - o * sn, e * sn + o * cs
    return out


def record_values(raw):
    """fp8_ds_mla records -> fp64 [rows, 512]: dims 0..447 e4m3 times the UE8M0 of each 64, dims 448.. bf16."""
    data = raw[:, :DATA]
    nope = data[:, :NOPE].contiguous().view(torch.float8_e4m3fn).to(torch.float64)
    pe = data[:, NOPE:DATA].contiguous().view(torch.bfloat16).to(torch.float64)
    scale = torch.pow(2.0, raw[:, DATA:DATA + 7].to(torch.float64) - 127).repeat_interleave(64, 1)
    return torch.cat([nope * scale, pe], 1)


def encode_records(kv):
    """Rows of 512 values (bf16 values after the kv norm and RoPE) -> fp8_ds_mla bytes [rows, 584] (data, then the
    row's 7 UE8M0 and a pad byte): stage_qkv's quant, vLLM's insert."""
    rows = kv.shape[0]
    nope = kv[:, :NOPE].to(torch.float64).view(rows, 7, 64)
    x = (nope.abs().amax(-1).clamp_min(1e-4) / FP8_MAX).float()
    code = _ceil_code(x).to(torch.float64)
    q = (nope * torch.pow(2.0, 127 - code)[..., None]).clamp(-FP8_MAX, FP8_MAX).reshape(rows, NOPE)
    out = torch.zeros(rows, RECORD, dtype=torch.uint8, device=kv.device)
    out[:, :NOPE] = q.to(torch.float8_e4m3fn).view(torch.uint8)
    out[:, NOPE:DATA] = kv[:, NOPE:].to(torch.bfloat16).contiguous().view(torch.uint8)
    out[:, DATA:DATA + 7] = code.to(torch.uint8)
    return out


def paged(blocks, block, device):
    """[blocks, block, 584] bytes over pages of round_up(block * 584, 576) bytes, as vLLM binds a packed V4 cache;
    returns (cache view, raw)."""
    page = -(-block * RECORD // ALIGN) * ALIGN
    raw = torch.zeros(blocks * page, dtype=torch.uint8, device=device)
    return torch.as_strided(raw, (blocks, block, RECORD), (page, RECORD, 1)), raw


def _slots(cache, raw, block, slots):
    """Byte offsets of the records at `slots`: (data rows [n, 576], scale rows [n, 8])."""
    page = cache.stride(0)
    b, o = slots // block, slots % block
    return b * page + o * DATA, b * page + block * DATA + o * 8


def write_records(cache, raw, block, slots, rec):
    d0, s0 = _slots(cache, raw, block, slots)
    raw[(d0[:, None] + torch.arange(DATA, device=raw.device)).reshape(-1)] = rec[:, :DATA].reshape(-1)
    raw[(s0[:, None] + torch.arange(8, device=raw.device)).reshape(-1)] = rec[:, DATA:].reshape(-1)


def read_records(cache, raw, block, slots):
    d0, s0 = _slots(cache, raw, block, slots)
    data = raw[(d0[:, None] + torch.arange(DATA, device=raw.device)).reshape(-1)].view(-1, DATA)
    sc = raw[(s0[:, None] + torch.arange(8, device=raw.device)).reshape(-1)].view(-1, 8)
    return torch.cat([data, sc], 1)


def _rms_scale(x, eps):
    return torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def seam(t, sub, res, x, post, comb, pre, fold, mixes=True, mixed=None):
    """aiter's mhc_fused_post_pre_delayed_rmsnorm (stages/seam.py): R_new (bf16) = post x + sum_h comb[h][o] R[h]
    (or R settled), the layer input (bf16) = sum_h pre[h] R_new[h] (the incoming pre), the 24 mixes of R_new
    (fn as bf16 hi + lo) -> pre / post / comb (Sinkhorn 20), the RMSNorm -> bf16. `mixes` False: only the normed
    input (the draw's planting needs no more); `mixed`, sum_h comb[h][o] R[h] when the caller has it."""
    if fold:
        mixed = torch.einsum("thd,tho->tod", res, comb) if mixed is None else mixed
        r_new = bf(post * x[:, None, :] + mixed)
    else:
        r_new = res
    x_in = bf((pre[..., None] * r_new).sum(1))
    if not mixes:
        return r_new, bf(x_in * _rms_scale(x_in, EPS) * t[f"{sub}_norm"].double()), None, None, None
    key = (id(t), "fn", sub)
    if key not in _DENSE:  # the mixing weights as bf16 hi + lo, once per weight set
        fn = t[f"hc_{sub}_fn"].double()
        hi = bf(fn)
        _DENSE[key] = hi + bf(fn - hi)
    fn = _DENSE[key]
    flat = r_new.reshape(r_new.shape[0], -1)
    mix = flat @ fn.T
    v = mix * torch.rsqrt(flat.square().sum(-1, keepdim=True) / K_MIX + EPS)
    sc = t[f"hc_{sub}_scale"].double()
    base = t[f"hc_{sub}_base"].double()
    pre_out = torch.sigmoid(v[:, :HC] * sc[0] + base[:HC]) + HC_EPS
    post_out = torch.sigmoid(v[:, HC:2 * HC] * sc[1] + base[HC:2 * HC]) * POST_MULT
    cv = (v[:, 2 * HC:] * sc[2] + base[2 * HC:]).view(-1, HC, HC)
    cv = torch.exp(cv - cv.amax(-1, keepdim=True))
    cv = cv / cv.sum(-1, keepdim=True) + HC_EPS
    cv = cv / (cv.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(SINKHORN - 1):
        cv = cv / (cv.sum(-1, keepdim=True) + HC_EPS)
        cv = cv / (cv.sum(-2, keepdim=True) + HC_EPS)
    normed = bf(x_in * _rms_scale(x_in, EPS) * t[f"{sub}_norm"].double())
    return r_new, normed, post_out[..., None], cv, pre_out


def _records_at(raw, page, block, slots):
    """The fp8_ds_mla records at `slots` (any shape) of a paged cache's raw bytes -> fp64 values [..., 512]."""
    flat = slots.reshape(-1).clamp_min(0)
    b, o = flat // block, flat % block
    data = raw[((b * page + o * DATA)[:, None] + torch.arange(DATA, device=raw.device)).reshape(-1)].view(-1, DATA)
    sc = raw[((b * page + block * DATA + o * 8)[:, None] + torch.arange(8, device=raw.device)).reshape(-1)].view(-1, 8)
    return record_values(torch.cat([data, sc], 1)).view(*slots.shape, KV_DIM)


def attention(p, t, inputs, normed):
    """K1's front and K2's back for this rank: -> (wo_b's bf16 partial [S, 5120], qr bf16 [S, 1280]). Each row's keys
    are its top-512 compressed rows (the first min((pos + 1) // ratio, 512) of `topk_indices` that are not -1,
    through the request's block table) and its window rows; the step's KV records as K1 inserts them stand in for
    the cache's at their slots."""
    d = dims(p["tp"])
    H, G = d["H"], d["G"]
    S = p["S"]
    w = dense(p, t)
    qkv = vllm_mx(normed) @ w["wqkv"].T
    qr_raw, kv_raw = bf(qkv[:, :Q_RANK]), bf(qkv[:, Q_RANK:])
    qr = bf(qr_raw * _rms_scale(qr_raw, EPS) * t["q_norm"].double())
    kn = bf(kv_raw * _rms_scale(kv_raw, EPS) * t["kv_norm"].double())
    pos = inputs["positions"].long()
    tab = inputs["cos_sin"]
    cs, sn = tab[pos, :ROPE // 2].double(), tab[pos, ROPE // 2:].double()
    new_vals = record_values(encode_records(bf(rope(kn, cs, sn))))
    q = bf(vllm_mx(qr) @ w["wq_b"].T).view(S, H, HEAD_DIM)
    q = bf(rope(q, cs[:, None], sn[:, None]))
    dev = normed.device
    swa = inputs["swa_cache"]
    width = inputs["swa_indices"].shape[-1]
    ws = inputs["swa_indices"][:S, 0, :].long()
    live = torch.arange(width, device=dev)[None] < inputs["swa_lens"][:S, None].long()
    kv = _records_at(inputs["swa_raw"], swa.stride(0), SWA_BLOCK, ws)
    # the rows this step inserts stand in for the cache's, as K1 writes them before K2 reads
    hit = ws[:, :, None] == inputs["slot_mapping"][None, None, :]
    kv = torch.where(hit.any(-1, keepdim=True), new_vals[hit.long().argmax(-1)], kv)
    if p["ratio"]:
        e = CACHE_BLOCK // p["ratio"]
        ntopk = ((pos + 1) // p["ratio"]).clamp(max=TOPK)
        local = inputs["topk_indices"][:S].long()
        comp_live = (torch.arange(TOPK, device=dev)[None] < ntopk[:, None]) & (local >= 0)
        lc = local.clamp_min(0)
        req = inputs["token_to_req"][:S].long()
        blk = inputs["comp_block_table"][req[:, None], lc // e].long()
        comp = inputs["comp_cache"]
        kv = torch.cat([_records_at(inputs["comp_raw"], comp.stride(0), e, blk * e + lc % e), kv], 1)
        live = torch.cat([comp_live, live], 1)
    sink = t["attn_sink"].double() * (1 / math.log(2))
    scores = torch.einsum("shd,skd->shk", q, kv) * (HEAD_DIM ** -0.5 / math.log(2))
    scores = scores.masked_fill(~live[:, None, :], -math.inf)
    m = torch.maximum(scores.amax(-1), sink[None])
    e2 = torch.pow(2.0, scores - m[..., None])
    o = bf(torch.einsum("shk,skd->shd", e2, kv) / (e2.sum(-1) + torch.pow(2.0, sink[None] - m))[..., None])
    xo = vllm_mx(rope(o, cs[:, None], sn[:, None], inverse=True).reshape(S, H * HEAD_DIM))
    z = torch.cat([xo.view(S, G, -1)[:, g] @ w["wo_a"][g * O_RANK:(g + 1) * O_RANK].T for g in range(G)], 1)
    part = bf(vllm_mx(bf(z)) @ w["wo_b"].T)
    return part, qr


def route(p, t, normed):
    """vLLM's router: f32 logits of the bf16 gate, sqrt(softplus) + bias, top-k by key (a lower id first on a tie),
    weights the picks' scores renormalized x 1.5; and each row's gap between its k-th and (k+1)-th key."""
    logits = normed @ t["gate_w"].double().T
    score = torch.sqrt(F.softplus(logits))
    key = score + t["bias"].double()
    order = torch.argsort(key, dim=-1, descending=True, stable=True)
    k = p["topk"]
    ids = order[:, :k]
    picked = torch.gather(score, -1, ids)
    wts = picked / picked.sum(-1, keepdim=True) * ROUTE_SCALE
    ranked = torch.gather(key, -1, order)
    return logits, ids, wts, ranked[:, k - 1] - ranked[:, k]


def shared_expert(p, t, normed):
    """The shared expert's bf16 output: vLLM's MXFP8 linears and silu_and_mul_with_clamp."""
    sh = dims(p["tp"])["sh"]
    w = dense(p, t)
    gu = vllm_mx(normed) @ w["sgu"].T
    g = bf(bf(gu[:, :sh]).clamp(max=LIMIT))
    u = bf(gu[:, sh:]).clamp(-LIMIT, LIMIT)
    return bf(vllm_mx(bf(bf(g / (1 + torch.exp(-g))) * u)) @ w["sw2"].T)


def moe(p, t, normed):
    """This rank's MoE partial (bf16): the shared expert (vLLM's MXFP8 linears, silu_and_mul_with_clamp) and the
    routed experts (aiter a8w4: MXFP8 rows (amax floored 1e-10, ceil code), MXFP4 gate / up, clamp, silu x up,
    bf16, MXFP8 again, MXFP4 down, x the routing weight, bf16 sums in top-k order), routed + shared -> bf16. The
    routed GEMVs multiply exact fp32 operands (MXFP8 and MXFP4 values with power-of-two scales) and accumulate in
    fp32 (a relative error near 1e-6, far below the bound); everything else is fp64."""
    S, k = p["S"], p["topk"]
    shared = shared_expert(p, t, normed)
    _, ids, wts, _ = route(p, t, normed)
    x8 = ceil_mx(normed, 1e-10)
    # each expert's (row, slot) pairs in row-major order, the experts ascending: one sort, one copy to the host
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
    groups, start = [], 0
    for e, n in zip(experts.tolist(), counts.tolist()):
        groups.append((e, order[start:start + n]))
        start += n
    mid = torch.empty(S * k, dims(p["tp"])["inter_real"], dtype=torch.float64, device=normed.device)
    for e, sel in groups:
        gate, up, _ = expert(p, t, e)
        xe = x8[sel // k].float()
        gc = (xe @ gate.T).double().clamp(max=LIMIT)
        uc = (xe @ up.T).double().clamp(-LIMIT, LIMIT)
        mid[sel] = bf(gc * torch.sigmoid(gc) * uc)
    mid = ceil_mx(mid, 1e-10)  # per 32-value group of a row: all routes at once
    contrib = torch.zeros(S * k, HIDDEN, dtype=torch.float64, device=normed.device)
    w = wts.reshape(-1)
    for e, sel in groups:
        down = expert(p, t, e)[2]
        contrib[sel] = bf((mid[sel].float() @ down.T).double() * w[sel][:, None])
    contrib = contrib.view(S, k, HIDDEN)
    routed = torch.zeros(S, HIDDEN, dtype=torch.float64, device=normed.device)
    for k in range(p["topk"]):
        routed = bf(routed + contrib[:, k])
    return bf(routed + shared)


def peer_sum(p, inputs, mine, name):
    """The TP sum in rank order, fp32 -> bf16: this rank's partial at its rank, the played ranks' at theirs."""
    acc = torch.zeros_like(mine)
    for src in range(p["tp"]):
        acc = acc + (mine if src == int(inputs["rank"]) else inputs[name][src].double())
    return bf(acc)


def front(p, inputs):
    """K1 and the attention: the attention seam's outputs and this rank's wo_b partial (none of it reads the other
    ranks)."""
    t = _t(inputs, p)
    f64 = torch.float64
    res, x = inputs["residual"].to(f64), inputs["x"].to(f64)
    post, comb, pre = inputs["post_mix"].to(f64), inputs["res_mix"].to(f64), inputs["pre_mix"].to(f64)
    r_mid, normed_a, post_a, comb_a, pre_a = seam(t, "attn", res, x, post, comb, pre, p["fold"])
    part, qr = attention(p, t, inputs, normed_a)
    return {"r_mid": r_mid, "normed_a": normed_a, "post_a": post_a, "comb_a": comb_a, "pre_a": pre_a, "part": part,
            "qr": qr}


def ffn_seam(p, inputs, k1, mixes=True):
    """The attention's TP sum and the FFN seam: (R_out, the MoE input, post, comb, pre); `mixes` False: the MoE input
    alone, as the draw's planting reads it (the mixes' Sinkhorn is most of the seam's kernels)."""
    attn = peer_sum(p, inputs, k1["part"], "peer_attn")
    if "mixed" not in k1:  # sum_h comb[h][o] R_mid[h]: the same for every attention sum this draw tries
        k1["mixed"] = torch.einsum("thd,tho->tod", k1["r_mid"], k1["comb_a"])
    return seam(_t(inputs, p), "ffn", k1["r_mid"], attn, k1["post_a"], k1["comb_a"], k1["pre_a"], True, mixes,
                k1["mixed"])


def layer(p, inputs, k1=None):
    t = _t(inputs, p)
    k1 = k1 or front(p, inputs)
    r_out, normed_f, post_f, comb_f, pre_f = ffn_seam(p, inputs, k1)
    mpart = moe(p, t, normed_f)
    out = {"out": peer_sum(p, inputs, mpart, "peer_ffn"), "residual": r_out, "post_mix": post_f, "res_mix": comb_f,
           "pre_mix": pre_f, "pushes": torch.cat([k1["part"], mpart])}
    if p["index"]:
        out["normed"] = k1["normed_a"]
        out["qr"] = k1["qr"]
    return out


def _t(inputs, p):
    t = weights(p, inputs["x"].device)
    if inputs["w.gate_w"].data_ptr() != t["gate_w"].data_ptr():
        raise RuntimeError("the inputs carry other weights than this process drew")
    return t


# ---- the draw ------------------------------------------------------------------------------------------------------

def _kv_rows(n, gen, kv_norm, device):
    x = torch.randn(n, KV_DIM, generator=gen, device=device, dtype=torch.float64)
    return bf(x * torch.rsqrt(x.square().mean(-1, keepdim=True)) * kv_norm.double())


def _step(p, gen, device, tab):
    """The step's metadata as vLLM's builders lay it out, its sliding-window rows (and, ratio > 0, the compressed
    rows its top-512 reads) written as fp8_ds_mla records of normed, roped random KV; the slots the step inserts at
    hold other records, which a skipped insert would leave. (The generator is drawn from in a fixed order; the
    bookkeeping around its draws is tensor arithmetic.)"""
    S, T, R, N = p["S"], p["T"], p["R"], p["N"]
    width = p["swa_width"]
    lo = max(N // 2, 1)
    ctx = torch.randint(lo, N + 1, (R,), generator=gen, device=device).cpu()
    t2r_cpu = torch.arange(S) // T  # row i: request i // T, position ctx[r] + i % T
    pos_cpu = ctx[t2r_cpu] + torch.arange(S) % T
    span = WINDOW + T
    first = (ctx - span).clamp_min(0) // SWA_BLOCK
    last = (ctx + T - 1) // SWA_BLOCK
    counts = last - first + 1
    nblk = int(counts.sum())
    perm = torch.randperm(nblk, generator=gen, device=device).cpu() + 1
    # block table: request r's logical blocks first[r] .. last[r] take perm's entries from the end, in order
    base = torch.cumsum(counts, 0) - counts  # each request's first index into the reversed perm
    rev = perm.flip(0)
    swa, swa_raw = paged(nblk + 1, SWA_BLOCK, device)

    def slots(r, q):  # physical slot of request r's position q (tensors, broadcast)
        return rev[base[r] + q // SWA_BLOCK - first[r]] * SWA_BLOCK + q % SWA_BLOCK

    idx = torch.full((S, 1, width), -1, dtype=torch.int32)
    col = torch.arange(width)
    if p["draft"]:
        # the DSpark draft's non-causal rows: the window before the block and every row of the block
        start = (ctx[t2r_cpu] - WINDOW).clamp_min(0)
        stop = ctx[t2r_cpu] + T
    else:
        start = (pos_cpu - WINDOW + 1).clamp_min(0)
        stop = pos_cpu + 1
    lens = (stop - start).to(torch.int32)
    keys = start[:, None] + col[None, :]
    valid = col[None, :] < lens[:, None]
    rr = t2r_cpu[:, None].expand(S, width)
    idx[:, 0] = torch.where(valid, slots(rr, torch.where(valid, keys, start[:, None])), -1).to(torch.int32)
    hist_r = torch.repeat_interleave(torch.arange(R), (ctx + T) - (ctx - span).clamp_min(0))
    hist_q = torch.cat([torch.arange(int(max(0, int(c) - span)), int(c) + T) for c in ctx])
    hp = hist_q.to(device)
    kv = _kv_rows(len(hist_q), gen, tab["kv_norm"], device)
    cos_sin = tab["cos_sin"]
    kv = bf(rope(kv, cos_sin[hp, :ROPE // 2].double(), cos_sin[hp, ROPE // 2:].double()))
    write_records(swa, swa_raw, SWA_BLOCK, slots(hist_r, hist_q).to(device), encode_records(kv))
    step = {"positions": pos_cpu.to(device=device, dtype=torch.int64),
            "slot_mapping": slots(t2r_cpu, pos_cpu).to(device=device, dtype=torch.int64),
            "token_to_req": t2r_cpu.to(device=device, dtype=torch.int32),
            "swa_indices": idx.to(device), "swa_lens": lens.to(device), "swa_cache": swa, "swa_raw": swa_raw}
    if p["ratio"]:
        ratio = p["ratio"]
        e = CACHE_BLOCK // ratio
        topk = torch.full((S, TOPK), -1, dtype=torch.int32)
        picks = []  # each row's draw stays on the device until one copy to the host
        for i in range(S):
            cand = int(pos_cpu[i] + 1) // ratio
            n = min(cand, TOPK)
            if n:
                picks.append((i, n, torch.randperm(cand, generator=gen, device=device)[:n].to(torch.int32)))
        if picks:
            host = torch.cat([pick for _, _, pick in picks]).cpu()
            at = 0
            for i, n, _ in picks:
                topk[i, :n] = host[at:at + n]
                at += n
        used = topk >= 0
        req = t2r_cpu[:, None].expand(S, TOPK)[used].long()
        rows_ = topk[used].long()
        width_bt = max(MAX_POSITION // CACHE_BLOCK, int((rows_ // e).max()) + 1 if rows_.numel() else 1)
        need = torch.unique(req * width_bt + rows_ // e)  # sorted (request, logical block) pairs
        cbt = torch.zeros(R, width_bt, dtype=torch.int32)
        phys = torch.randperm(len(need), generator=gen, device=device).cpu() + 1
        cbt.view(-1)[need] = phys.to(torch.int32)
        comp, comp_raw = paged(len(need) + 1, e, device)
        span_r = int(rows_.max()) + 1 if rows_.numel() else 1
        refs = torch.unique(req * span_r + rows_)  # sorted (request, compressed row) pairs
        if refs.numel():
            ref_r, ref_v = refs // span_r, refs % span_r
            loc = ref_v.to(device)
            kv = _kv_rows(len(refs), gen, tab["kv_norm"], device)
            kv = bf(rope(kv, cos_sin[loc * ratio, :ROPE // 2].double(), cos_sin[loc * ratio, ROPE // 2:].double()))
            sl = cbt[ref_r, ref_v // e].long() * e + ref_v % e
            write_records(comp, comp_raw, e, sl.to(device), encode_records(kv))
        step.update(topk_indices=topk.to(device), comp_cache=comp, comp_raw=comp_raw, comp_block_table=cbt.to(device))
    return step


def served_entry(spec, tokens, experts, topk):
    """The measured step profile, and whether the shape fuses a shared expert: the profile a shape's `routing`
    names, "<model>/decode/<requests>" or "<model>/prefill" (the entry whose token bucket holds the shape's tokens).
    A profile is the mean expert-row count of one MoE launch by expert rank, busiest first, over the mean expert's,
    averaged over the passes and MoE layers of real serving runs. A shape of one expert and one route more than the
    profile's model fuses its shared expert, as SGLang's ROCm MoE does: the last expert, in every token's last slot."""
    model, phase, *rest = spec.split("/")
    if SERVED not in _SERVED_TABLES:  # read once a process: every draw of a routed shape asks
        _SERVED_TABLES[SERVED] = json.loads(SERVED.read_text())
    table = _SERVED_TABLES[SERVED]["models"][model]
    if (experts, topk) not in ((table["experts"], table["topk"]), (table["experts"] + 1, table["topk"] + 1)):
        raise ValueError(f"routing {spec!r} is {table['experts']} experts top-{table['topk']}, the shape "
                         f"{experts} top-{topk}")
    entries = table[phase]
    if phase == "decode":
        found = [entry for entry in entries if entry["requests"] == int(rest[0])]
    else:
        found = [entry for entry in entries if entry["tokens"][0] <= tokens <= entry["tokens"][1]] or entries[-1:]
    if len(found) != 1:
        raise ValueError(f"routing {spec!r} names no single measured profile")
    return found[0], int(topk == table["topk"] + 1)


def served_counts(profile, tokens, experts, topk, offset):
    """Rows per expert rank: the profile scaled to tokens * topk rows, capped at one row per token (a token takes
    an expert once), then rounded systematically from `offset` in [0, 1), so each rank gets the floor or the ceiling
    of its expected rows and the total is exact."""
    total = tokens * topk
    expected = torch.zeros(experts, dtype=torch.float64)
    expected[: len(profile)] = torch.tensor(profile, dtype=torch.float64)
    expected *= total / expected.sum()
    for _ in range(experts):
        over = expected > tokens
        if not over.any():
            break
        excess = (expected[over] - tokens).sum()
        expected[over] = float(tokens)
        free = (expected < tokens) & (expected > 0)
        if not free.any():
            raise ValueError(f"a profile of {int((expected > 0).sum())} experts cannot hold {tokens} tokens")
        expected[free] += excess * expected[free] / expected[free].sum()
    cumulative = torch.cumsum(expected, 0).clamp(max=total)
    cumulative[-1] = total
    counts = torch.diff(torch.floor(cumulative + offset).long(), prepend=torch.zeros(1, dtype=torch.long))
    for rank in range(experts):  # float error only: move a row past the cap to the next rank with room
        while counts[rank] > tokens:
            room = int(torch.nonzero(counts < tokens)[0])
            counts[rank] -= 1
            counts[room] += 1
    return counts


def served_experts(p, gen, device):
    """Each row's top-k experts [S, k] (CPU) as the served step `p["routing"]` names spreads them, as
    the stage-1 task's served_routing draws them: the profile's rows per expert rank, the ranks given to the routed
    experts in a random order, and each expert's rows given to distinct rows, so every row has k distinct experts."""
    S, E, k = p["S"], p["experts"], p["topk"]
    entry, shared = served_entry(p["routing"], S, E, k)
    if shared:
        raise ValueError(f"routing {p['routing']!r}: the mono layer runs its shared expert apart")
    offset = float(torch.rand(1, generator=gen, device=device).item())
    owner = torch.sort(torch.rand(E, generator=gen, device=device).cpu(), stable=True).indices
    order = torch.sort(torch.rand(S, generator=gen, device=device).cpu(), stable=True).indices
    counts = served_counts(entry["profile"], S, E, k, offset)
    return torch.repeat_interleave(owner, counts).view(k, S).t()[order].contiguous()


def _plant(p, inputs, gen, k1, chosen_rows=None):
    """Move this step's attention TP sum (through one played rank's partial: the FFN seam's layer input is linear in
    it) so that each row's router logits come out at drawn targets: its top-k experts (`chosen_rows`, the served
    step's, else drawn uniformly) at `ROUTE_LOGITS[0]`, the rest at `ROUTE_LOGITS[1]`; a few Newton steps through the
    RMSNorm."""
    t = _t(inputs, p)
    src = next(s for s in range(p["tp"]) if s != int(inputs["rank"]))
    key = (id(t), "pinv")
    if key not in _DENSE:  # the router's right inverse through the norm weight, once per weight set
        gw = t["gate_w"].double() * t["ffn_norm"].double()
        _DENSE[key] = gw.T @ torch.linalg.inv(gw @ gw.T)
    pinv = _DENSE[key]
    E, k, S = p["experts"], p["topk"], p["S"]
    dev = pinv.device
    (lo, hi), (low, high) = ROUTE_LOGITS
    target = torch.rand(S, E, generator=gen, device=dev, dtype=torch.float64) * (high - low) + low
    for i in range(S):
        chosen = torch.randperm(E, generator=gen, device=dev)[:k] if chosen_rows is None else chosen_rows[i].to(dev)
        target[i, chosen] = torch.rand(k, generator=gen, device=dev, dtype=torch.float64) * (hi - lo) + lo
    # x_ffn = sum_h pre_a[h] R_out[h], R_out[h] = post_a[h] attn + ...: d x / d attn = sum_h pre_a[h] post_a[h]
    c = (k1["pre_a"] * k1["post_a"][..., 0]).sum(-1, keepdim=True)
    for _ in range(PLANT_STEPS):
        normed = ffn_seam(p, inputs, k1, mixes=False)[1]
        x_in = normed / t["ffn_norm"].double()
        rstd = _rms_scale(x_in, EPS)  # the normed row is x_in * rstd * w: x_in up to the bf16 rounding
        logits = normed @ t["gate_w"].double().T
        delta = ((target - logits) @ pinv.T) / rstd
        peer = inputs["peer_attn"][src].double() + delta / c
        inputs["peer_attn"][src] = peer.to(torch.bfloat16)


def make_inputs(shape, distribution, seed, device):
    """`normal` (vLLM's numerics test's draw): the residual's streams at unit RMS, x at 0.5, a doubly stochastic
    comb (Sinkhorn of U(0.1, 1.1)), post 2 sigmoid(N), pre sigmoid(N); the KV caches of R requests of contexts in
    [N/2, N] and their top-512 (random rows of the compressed cache); this rank drawn among the TP ranks, the played
    ranks' attention partials at its own partial's RMS and their MoE partials at `PEER_MOE_RMS` times its shared
    expert's output RMS; then each row's routing planted (`_plant`: the served step's experts where the shape names
    `routing`, `served_experts`, drawn once per input set). A draw whose reference still has a row's k-th and (k+1)-th routing key within
    `ROUTE_MARGIN` draws again (at most `REDRAWS` times)."""
    if distribution != "normal":
        raise ValueError(f"unknown distribution {distribution!r}")
    p = problem(shape)
    S, tp = p["S"], p["tp"]
    gen = torch.Generator(device=device).manual_seed(seed)
    t = weights(p, device)
    cos_sin = rope_table(p["ratio"], device)
    inputs = {f"w.{name}": value for name, value in t.items()}
    inputs["cos_sin"] = cos_sin
    inputs.update(_step(p, gen, device, {"kv_norm": t["kv_norm"], "cos_sin": cos_sin}))
    inputs["rank"] = torch.randint(0, tp, (1,), generator=gen, device=device).cpu()
    chosen = served_experts(p, gen, device) if p["routing"] else None
    for attempt in range(REDRAWS):
        DRAWS[0] = attempt + 1
        res = torch.randn(S, HC, HIDDEN, generator=gen, device=device)
        inputs["residual"] = (res * torch.rsqrt(res.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
        inputs["x"] = (torch.randn(S, HIDDEN, generator=gen, device=device) * 0.5).to(torch.bfloat16)
        comb = torch.rand(S, HC, HC, generator=gen, device=device) + 0.1
        for _ in range(20):
            comb = comb / comb.sum(-1, keepdim=True)
            comb = comb / comb.sum(-2, keepdim=True)
        inputs["res_mix"] = comb.contiguous()
        inputs["post_mix"] = (torch.sigmoid(torch.randn(S, HC, 1, generator=gen, device=device)) * 2).contiguous()
        inputs["pre_mix"] = (torch.sigmoid(torch.randn(S, HC, generator=gen, device=device)) + 1e-6).contiguous()
        k1 = front(p, inputs)
        rms = k1["part"].square().mean(-1, keepdim=True).sqrt()
        inputs["peer_attn"] = (torch.randn(tp, S, HIDDEN, generator=gen, device=device, dtype=torch.float64)
                               * rms).to(torch.bfloat16)
        _plant(p, inputs, gen, k1, chosen)
        normed = ffn_seam(p, inputs, k1, mixes=False)[1]
        margin = route(p, t, normed)[3]
        if float(margin.min()) >= ROUTE_MARGIN:
            break
    rms = shared_expert(p, t, normed).square().mean(-1, keepdim=True).sqrt() * PEER_MOE_RMS
    inputs["peer_ffn"] = (torch.randn(tp, S, HIDDEN, generator=gen, device=device, dtype=torch.float64)
                          * rms).to(torch.bfloat16)
    if _CALLER:  # the process that calls the kernel (`prepare` ran): this input set's peer buffer
        inputs.update(peer_buffers(p, inputs))
    return inputs


def reference(inputs, shape):
    return layer(problem(shape), inputs)


def bound(name, ref, tolerance, inputs, shape):
    """Every element within t x the RMS of its reference row (a token's values of that output), t the task's
    tolerance times the output's share (`T_OUT`; the pushes' attention rows and MoE rows each their own): the
    kernel's MXFP8 / MXFP4 activations put up to a quarter of the row's RMS on single elements of the MoE's
    output, while a wrong expert, a lost key, a stale record or a wrong peer sum moves some element of the row by a
    larger share of it."""
    rows = ref.double().reshape(ref.shape[0], -1)
    rms = rows.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-30)
    share = torch.full_like(rms, T_OUT[name] if name != "pushes" else 0.0)
    if name == "pushes":
        share[:rows.shape[0] // 2], share[rows.shape[0] // 2:] = T_PUSH
    return (float(tolerance) * share * rms).expand_as(rows).reshape(ref.shape)


#: Each output's share of the task's tolerance: twice the stock's largest |out - ref| / row RMS of that output over
#: the calibration (task.json: production, family and edge draws), over the task's t (twice the layer output's),
#: rounded up to a tenth.
T_OUT = {"out": 1.0, "residual": 0.5, "post_mix": 0.4, "res_mix": 0.2, "pre_mix": 0.2, "normed": 0.2, "qr": 0.2}
#: The pushes' attention partial rows and MoE partial rows (their own row RMS: no played rank's partial in them).
T_PUSH = (0.9, 1.2)


def torch_eager(inputs, outputs, shape):
    for name, value in layer(problem(shape), inputs).items():
        if name != "pushes":
            outputs[name].copy_(value.view(outputs[name].shape))


# ---- the played ranks' peer regions --------------------------------------------------------------------------------

def _hip():
    import ctypes

    if "hip" not in _SINKS:
        for name in ("libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"):
            try:
                lib = ctypes.CDLL(name, mode=os.RTLD_NOLOAD) if name != "libamdhip64.so" else ctypes.CDLL(name)
                break
            except OSError:
                continue
        lib.hipExtMallocWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        lib.hipFree.argtypes = [ctypes.c_void_p]
        lib.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        lib.hipDeviceSynchronize.argtypes = []
        _SINKS["hip"] = lib
    return _SINKS["hip"]


class _Bytes:
    def __init__(self, ptr, n):
        self.__cuda_array_interface__ = {"shape": (n,), "typestr": "|u1", "data": (ptr, False), "version": 3}


def uncached(nbytes, device):
    """`nbytes` of uncached device memory (hipExtMallocWithFlags, hipDeviceMallocUncached: the memory aiter's
    UncachedIpcHeap gives the mono layer's peer buffers), zeroed, as a uint8 tensor. Never freed: a buffer goes back
    to this process's pool when its tensor is collected and the next input set takes it (zeroed again by a fill as
    that set is drawn), so a process allocates as few as it ever holds at once, as production allocates its peer
    buffers once, not one per input set."""
    import weakref

    size = -(-nbytes // 4096) * 4096
    free = _FREE.setdefault((size, _dev(device)), [])
    base = free.pop() if free else _uncached_new(size, device)
    base.zero_()
    out = base.view(-1)
    weakref.finalize(out, free.append, base)
    return out


def _uncached_new(size, device):
    import ctypes

    hip = _hip()
    buf = ctypes.c_void_p()
    if hip.hipExtMallocWithFlags(ctypes.byref(buf), ctypes.c_size_t(size), ctypes.c_uint(3)) != 0:
        raise RuntimeError("hipExtMallocWithFlags (uncached) failed")
    hip.hipMemset(buf, 0, ctypes.c_size_t(size))
    hip.hipDeviceSynchronize()
    return torch.as_tensor(_Bytes(int(buf.value), size), device=device)


#: The worker's fill of a fresh int32 output (the type's minimum + 7), which a recycled
#: uncached mirror gets back when the output it stood for is dropped.
OUTPUT_FILL = torch.iinfo(torch.int32).min + 7
#: Mirrors a shape's prepare makes ahead (filled outside the timed calls), more than a batched window's outputs.
MIRRORS_AHEAD = 8
_MIRRORS: dict = {}


def _mirror_pool(nbytes, device):
    return _MIRRORS.setdefault((nbytes, _dev(device)), [])


def prewarm_mirrors(nbytes, device, count=MIRRORS_AHEAD):
    """`count` uncached mirrors of `nbytes`, filled as the worker fills a fresh output, ready before the calls."""
    pool = _mirror_pool(nbytes, device)
    while len(pool) < count:
        raw = _uncached_new(-(-nbytes // 4096) * 4096, device)
        raw[:nbytes].view(torch.int32).fill_(OUTPUT_FILL)
        pool.append(raw)


def _recycle(pool, raw, nbytes):
    raw[:nbytes].view(torch.int32).fill_(OUTPUT_FILL)
    pool.append(raw)


def uncached_output(outputs, name):
    """`outputs[name]` (an int32 output the worker filled) as uncached device memory: an uncached mirror holding the
    worker's fill takes its place in `outputs`, which the worker reads back after the call. A mirror comes from a pool
    `prewarm_mirrors` filled before the calls and goes back to it, filled again, when the worker drops the output; one
    made inside a call (an empty pool) copies the worker's tensor."""
    import weakref

    held = outputs[name]
    if getattr(held, "_uncached_mirror", False):
        return held
    nbytes = held.numel() * held.element_size()
    pool = _mirror_pool(nbytes, held.device)
    if pool:
        raw = pool.pop()
        mirror = raw[:nbytes].view(held.dtype).view(held.shape)
    else:
        raw = _uncached_new(-(-nbytes // 4096) * 4096, held.device)
        mirror = raw[:nbytes].view(held.dtype).view(held.shape)
        mirror.copy_(held)
    mirror._uncached_mirror = True
    weakref.finalize(mirror, _recycle, pool, raw, nbytes)
    outputs[name] = mirror
    return mirror


def peer_layout(p):
    """layer.py::peer_half_bytes and the regions' places (stages/seam.py, stages/moe.py): a parity's half holds ATTN
    [src][token][hidden / 2] then FFN [src][token][hidden / 2] pairs of 8 B (a word, the tag), sized for 48 rows; the
    step's FFN region starts right past its ATTN region."""
    half = 2 * p["tp"] * MAX_ROWS * (HIDDEN // 2) * 8
    return half, p["tp"] * p["S"] * (HIDDEN // 2) * 8


def peer_buffers(p, inputs):
    """This rank's peer buffer with the played ranks' partials in both parity halves (their tags written per call),
    and the table of every rank's buffer: the played ranks' are sinks this rank's pushes land in."""
    tp, S = p["tp"], p["S"]
    dev = inputs["x"].device
    half, _ = peer_layout(p)
    own = uncached(2 * half, dev)
    words = own.view(torch.int32)
    rank = int(inputs["rank"])
    for par in range(2):
        region = words[par * half // 4:par * half // 4 + 2 * tp * S * (HIDDEN // 2) * 2].view(2, tp, S, HIDDEN // 2, 2)
        for src in range(tp):
            if src != rank:
                region[0, src, :, :, 0] = inputs["peer_attn"][src].contiguous().view(torch.int32)
                region[1, src, :, :, 0] = inputs["peer_ffn"][src].contiguous().view(torch.int32)
    key = ("sinks", tp, _dev(dev))
    if key not in _SINKS:
        _SINKS[key] = [uncached(2 * half, dev) for _ in range(tp)]
    table = [int(s.data_ptr()) for s in _SINKS[key]]
    table[rank] = int(own.data_ptr())
    return {"peer": own, "peer_table": torch.tensor(table, dtype=torch.int64, device=dev)}


def play_peers(p, inputs, epoch):
    """The played ranks' pushes for the launch pair at `epoch`: their pairs' tags (2 epoch + 2, K2's) in this rank's
    regions of the epoch's parity, by fills (the evaluator admits fills in a call). This rank's own slots are left as
    they are: its own pushes tag them."""
    tp, S = p["tp"], p["S"]
    half, _ = peer_layout(p)
    par = epoch & 1
    words = inputs["peer"].view(torch.int32)
    region = words[par * half // 4:par * half // 4 + 2 * tp * S * (HIDDEN // 2) * 2].view(2, tp, S, HIDDEN // 2, 2)
    rank = int(inputs["rank"])
    if rank > 0:
        region[:, :rank, :, :, 1].fill_(2 * epoch + 2)
    if rank + 1 < tp:
        region[:, rank + 1:, :, :, 1].fill_(2 * epoch + 2)


# ---- the adapter -------------------------------------------------------------------------------------------------

def _modules():
    """The tree's mono layer: vLLM's files under kernels/monokernel/dsv41/, aiter's helpers under kernels/aiter/."""
    from kernels.monokernel.dsv41 import runner
    from kernels.monokernel.dsv41.common import peer_memory

    return runner, peer_memory


class _NoPeers:
    """Stands for the TP group's peer buffer while the runner is built: the adapter gives each call its inputs' own
    (`run`)."""

    def __init__(self, nbytes, group, rank, npes, device):
        self.local, self.addresses = 0, None
        self.bytes = torch.zeros(1, dtype=torch.uint8, device=device)


def prepare(shape, inputs, outputs, launch=None):
    """One runner per shape (its row count, routing, SWA width and builds are compile-time), on the layer's weights
    (production holds one runner a process for every layer and width). `launch` {"generic": true} builds the generic
    code where production's build is tuned (`layer.MonoBuild.tuned`, TP2 ratio-2 target layers): the launch space."""
    runner, peer_memory = _modules()
    # vLLM's runner moves FlyDSL's on-disk cache to $HOME/.flydsl when the named directory does not exist yet
    # (`runner._ensure_writable_flydsl_cache`): create it, so a side's workers share the cache the evaluator names
    cache = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cache:
        os.makedirs(cache, exist_ok=True)
    p = problem(shape)
    t = _t(inputs, p)
    _CALLER[:] = [True]
    if "peer" not in inputs:
        inputs.update(peer_buffers(p, inputs))
    built, peer_memory.PeerBuffer = peer_memory.PeerBuffer, _NoPeers
    try:
        op = runner.DSV41MonoLayer(p["tp"], 0, None, inputs["x"].device, experts=p["experts"], topk=p["topk"],
                                   ug_groups=p["ug_groups"], swa_width=p["swa_width"],
                                   generic=bool((launch or {}).get("generic", False)))
    finally:
        peer_memory.PeerBuffer = built
    attn = runner.AttnWeights(
        layer_id=0, wqkv=t["wqkv"], wqkv_scale=t["wqkv_s"], q_norm=t["q_norm"], kv_norm=t["kv_norm"],
        wq_b=t["wq_b"], wq_b_scale=t["wq_b_s"], wo_a=t["wo_a"], wo_a_scale=t["wo_a_s"], wo_b=t["wo_b"],
        wo_b_scale=t["wo_b_s"], attn_sink=t["attn_sink"], cos_sin=inputs["cos_sin"], ratio=p["ratio"])
    w = runner.MonoLayerWeights(
        attn=attn, hc_attn_fn=t["hc_attn_fn"], hc_attn_scale=t["hc_attn_scale"], hc_attn_base=t["hc_attn_base"],
        attn_norm=t["attn_norm"], hc_ffn_fn=t["hc_ffn_fn"], hc_ffn_scale=t["hc_ffn_scale"],
        hc_ffn_base=t["hc_ffn_base"], ffn_norm=t["ffn_norm"], gate_w=t["gate_w"], bias=t["bias"], w13=t["w13"],
        w13_s=t["w13_s"], w2=t["w2"], w2_s=t["w2_s"], sgu=t["sgu"], sgu_s=t["sgu_s"], sw2=t["sw2"], sw2_s=t["sw2_s"])
    prewarm_mirrors(2 * peer_layout(p)[0], inputs["x"].device)
    return {"op": op, "w": w, "p": p, "epoch": 0}


def run(prepared, inputs, outputs, shape):
    """One layer at a fresh launch-pair epoch: the epoch word is written by a fill from the host's count (K2 moves it
    on by one, so every call's tags are new), the played ranks' tags for it by fills (`play_peers`), and the runner
    takes this call's rank, peer buffer and output buffers by attribute."""
    op, w, p = prepared["op"], prepared["w"], prepared["p"]
    epoch = prepared["epoch"]
    prepared["epoch"] = epoch + 1
    op.epoch[:1].fill_(epoch)
    play_peers(p, inputs, epoch)
    rank = int(inputs["rank"])
    op.rank = rank
    # the first played rank's buffer is this call's `pushes` output (a fill writes its address into the table)
    inputs["peer_table"][1 if rank == 0 else 0].fill_(int(uncached_output(outputs, "pushes").data_ptr()))
    op.peer = types.SimpleNamespace(local=int(inputs["peer"].data_ptr()), addresses=inputs["peer_table"])
    select = None
    if p["index"]:
        op.normed, op.qr = outputs["normed"], outputs["qr"]
        # vLLM 9c1d45c2: K1 writes into the runner's K1 buffer set(s), not its attributes
        for kb in getattr(op, "_k1_sets", ()):
            kb["normed"], kb["qr"] = outputs["normed"], outputs["qr"]

        def select(normed, qr):  # vLLM's indexer ran before the step: its top-512 is an input
            return None

    outs = (outputs["out"], outputs["residual"], outputs["post_mix"], outputs["res_mix"], outputs["pre_mix"])
    op.forward(w, inputs["x"], inputs["residual"], inputs["post_mix"], inputs["res_mix"], inputs["pre_mix"],
               inputs["positions"], inputs["slot_mapping"], inputs["swa_cache"], inputs["swa_indices"],
               inputs["swa_lens"], inputs["token_to_req"], topk_indices=inputs.get("topk_indices"),
               comp_cache=inputs.get("comp_cache"), comp_block_table=inputs.get("comp_block_table"), outs=outs,
               fold=p["fold"], select=select)
