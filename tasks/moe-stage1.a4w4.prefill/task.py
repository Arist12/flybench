"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): MXFP4 MoE stage 1, MX fp4 tokens x MX fp4 gate/up experts.

`out[t, s, :] = act(g, u)` with `[g | u] = dequant(a[t]) @ dequant(W1[e])^T`, `e` the expert of route `(t, s)`,
the gate rows of W1 first and the up rows second (aiter's `gate_mode="separated"`, the order Quark checkpoints
store). `act` is SiLU, `silu(g) * u`, unless the shape states `act` 2: Kimi's SiTUv2, `4 tanh(g / 4) sigmoid(g) *
25 tanh(u / 25)`.

The stock is aiter's `aiter/ops/flydsl/moe_kernels.py::flydsl_moe_stage1` (kernel `kernels/mixed_moe_gemm_2stage.py`)
with `a_dtype="fp4"`, in FlyDSL's tree as `kernels/aiter/moe_kernels.py` (stock patch aiter-flydsl-7a8a0a37), which
serves stage 1 of every MoE layer of GLM-5.3 MXFP4 at TP4 EP4, Qwen3.5-397B MXFP4 at TP2 and TP4 and
Qwen3.8-Flash-Next MXFP4 under SGLang (InferenceX's MI355X AgentX recipes; captures: 948K, 2.21M, 131K and 248K calls,
target and draft model), and GLM-5.3 MXFP4 TP8's prefill (aiter's glm5 a4w4 table; its decode runs the MXMOE gemm1),
and Kimi-K3 / Kimi-K3.1-Pro under vLLM (aiter's kimik3_a4w4 table, the same rows at amd-aiter 0.1.28.post1,
0.1.29.post1 and 98237ce4: 896 routed experts and no shared one, top 16, K 3584, N 384 on a TP8 rank, SiTUv2, sorted
fp4, at 65-1,024 tokens; the Kimi-K3.1-Pro vLLM AgentX capture's calls). Inputs are made in the layouts production
feeds it, in plain torch, so neither the oracle nor the reference imports the tree under test: tokens are MX fp4
(e2m1, two codes a byte, one e8m0 scale per 32 values) in token order, their scales sorted into the routed-row tile
layout `fused_dynamic_mxfp4_quant_moe_sort` writes; experts are MX fp4 shuffled as SGLang's Quark MoE loader shuffles
them on gfx950 (`shuffle_weight(w, (16, 16))`, scales `e8m0_shuffle`); routes are sorted in `moe_sorting`'s format,
with an expert mask on an EP rank. The reference dequantizes exactly those codes and scales and computes in fp64.

A shape without a served routing profile routes every token's last slot to a shared expert, the last; a shape
whose profile is of a model without one (Kimi: `served_entry`) routes all its slots to the routed experts.

EP (`ep` > 1): the shape is one rank's view. Each token picks `topk - 1` of the `(E - 1) * ep` routed experts of
the whole model plus the shared expert; this rank (rank 0) holds routed experts `0 .. E - 2` and the shared expert
as its expert `E - 1`, and runs only the routes that land on them, as SGLang's GLM-5.3 TP4 EP4 does (EP4: 65 local
experts of 257, top 9, about 3 local routes a token). The rows of the other routes are left as they are: production
never reads them, and the scored output starts as NaN there, as the evaluator fills every output.

The epilogue is the shape's `dtype`, production's at that launch (the captures' `out_dtype` and
`v2_output_layout`): `bf16` in token order `[M, topk, N]` (GLM-5.3's verify steps of 72 rows and more and its prefill
graphs of 1-4 tokens, every stage-1 call of Qwen3.5 TP4 and Qwen3.8-Flash-Next); `fp4`, the MX fp4 quantization
production fuses into the epilogue (packed e2m1 codes `[M, topk, N / 2]` in token order, one e8m0 scale per 32 values,
the scales in the routed-row tile layout by sorted row, the buffer `flydsl_moe_stage1` allocates and returns; GLM-5.3's
steps of 5-64 rows); `fp4-sorted`, the same with the codes in sorted-row order `[rows, N / 2]`
(`v2_output_layout`: GLM-5.3's eager prefill, every Qwen3.5 TP2 call, GLM-5.3 TP8's prefill). The oracle decodes
codes and scales (`decode`) and compares the values with the reference; the bound adds the format's rounding to the
accumulation's. On an EP rank a route another rank owns has no row: its codes must stay as the evaluator filled them.

The stock copies the A tile asynchronously, as production does (fused_moe passes `use_async_copy=True`): at aiter
7a8a0a37 the kernel waits for the A copy before the barrier that hands its LDS buffer to the other waves, and every
compile-time key the task reaches compiles free of the stage-1 race's pattern (`ASYNC_UNSAFE`, empty). A key found
to leave an A copy in flight at a barrier goes in `ASYNC_UNSAFE` and copies synchronously.

Trusted task layer: shapes and inputs, the fp64 reference, the PyTorch-eager baseline, the adapter that calls
the entry point of the tree under test and the element-wise bound. Loaded by path by the worker and the oracle.

Shape keys: `M` tokens, `E` this rank's experts (the shared expert, the last, included), `topk` slots a token routes
(the shared slot, the last, included), `ep` EP ranks (1: every expert is local), `K` model dim (a multiple of 512:
two K waves of 256-wide steps), `N` inter dim (a multiple of 128), `dtype` (the epilogue: `bf16`, `fp4` or
`fp4-sorted`), and `act` where it is not SiLU (2: SiTUv2; absent: 1).
A timed shape may name a served routing profile (`routing`, in `served-routing.json`: `<capture>/prefill/<index>` or
`<capture>.w<rows>/decode/<requests>`): its tokens' routed experts then carry the profile's loads over the model's
`(E - 1) * ep` routed experts, the shared expert last (`served_routing`).
"""

import importlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

#: Served routing profiles, fitted to production's captures' MoE load: the entries the task's timed shapes name
#: (`routing`), as the stage-1 tasks and the a8w4 stages read them.
SERVED = Path(__file__).with_name("served-routing.json")

#: SiTUv2's betas (Kimi-K3 / K3.1-Pro, as aiter.moe-stage1-fp8xfp4 and aiter.moe-gemm1-mxmoe-a4w4 run them).
SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0
ACTS = {1: "silu", 2: "situv2"}

#: Each epilogue (the shape's `dtype`): production's `out_dtype` and whether the codes are in sorted-row order
#: (`v2_output_layout`).
EPILOGUES = {"bf16": ("bf16", False), "fp4": ("fp4", False), "fp4-sorted": ("fp4", True)}
#: The MX fp4 epilogue's scale: the e8m0 code of the 32 values' absolute maximum rounded to a power of two (a mantissa
#: of 1.5 or more rounds up), less this headroom, so the largest code stays below 1.5 x 2^2 = 6 (no value clips).
FP4_HEADROOM = 2
#: The fp4 rounding the bound allows beside the accumulation's: half an e2m1 step, at most a quarter of the value
#: above 2 and a quarter of the scale below it, the scale at most half the 32 values' largest magnitude.
QUANT_REL, QUANT_ABS = 0.25, 0.125
#: The byte the evaluator fills a uint8 output with (the type's minimum + 7).
SENTINEL = 7
#: Bytes of fp4 expert weights a drawn shape may hold (E x 2N x K / 2); a drawn shape past it runs with fewer
#: experts. The served layers stay below it (Qwen3.5-397B TP2: 1.08e9).
WEIGHT_BYTES_MAX = 4_000_000_000
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_RMS = math.sqrt(sum(v * v for v in _FP4_VALUES) / 16)
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def dims(shape):
    """(M, E, topk, ep, K, N) as the kernel runs them."""
    model = max(512, _up(shape["K"], 512))
    inter = max(128, _up(shape["N"], 128))
    ep = max(1, int(shape.get("ep", 1)))
    experts = max(2, int(shape["E"]))
    topk = max(2, min(int(shape["topk"]), (experts - 1) * ep + 1))
    while experts > 2 and experts * 2 * inter * model // 2 > WEIGHT_BYTES_MAX:
        experts -= 1
    topk = min(topk, (experts - 1) * ep + 1)
    return int(shape["M"]), experts, topk, ep, model, inter


def act_of(shape):
    """The shape's activation: 1 SiLU (no `act`), 2 SiTUv2."""
    act = int(shape.get("act", 1))
    if act not in ACTS:
        raise ValueError(f"unknown activation {act}")
    return act


#: Production's launch at a model's layer (the captures' flydsl_moe_stage1 calls, aiter 285579b6 and acf8fdf9
#: dispatch, or the tuned table it reads), by aiter's padded token count (`get_padded_M`): (largest padded M, block_m,
#: tile_n, k_wave, waves_per_eu, b_nt, xcd_swizzle). Keyed by (K, N, E, topk, ep); any other layer takes `_DEFAULT`,
#: the tiles the dispatcher picks where it has no tuned row (what Qwen3.5 TP4 and Qwen3.8-Flash-Next ran in every
#: bucket).
_LAUNCHES = {
    (6144, 2048, 65, 9, 4): (  # GLM-5.3 MXFP4 TP4 EP4: verify graphs, prefill graphs, eager prefill
        (1024, 32, 128, 1, 2, 2, 0), (2048, 64, 128, 1, 3, 0, 0), (8192, 128, 128, 1, 2, 0, 0),
        (16384, 64, 128, 1, 3, 0, 0), (1 << 30, 128, 128, 1, 1, 0, 0)),
    (4096, 512, 513, 11, 1): (  # Qwen3.5-397B MXFP4 TP2: tuned rows in every bucket
        (4, 32, 64, 1, 2, 2, 0), (8, 32, 64, 1, 4, 2, 0), (32, 32, 64, 2, 4, 2, 4), (64, 32, 64, 2, 4, 2, 0),
        (512, 32, 64, 1, 3, 2, 0), (1024, 32, 64, 2, 3, 2, 0), (2048, 64, 64, 1, 4, 2, 0),
        (4096, 128, 64, 1, 4, 2, 0), (8192, 64, 64, 1, 4, 0, 0), (1 << 30, 64, 128, 1, 2, 0, 0)),
    # GLM-5.3 MXFP4 TP8 (InferenceX, derived; no capture): aiter's configs/model_configs/glm5_fp4_tuned_fmoe.csv,
    # identical at 285579b6 and 98237ce4, every row with the fp4 epilogue in sorted-row order. Padded M 4-128 run the
    # MXMOE gemm1 (flydsl_mxmoe_g1_a4w4_*), not this kernel; the stock takes the 2-token row there.
    (6144, 256, 257, 9, 1): (
        (1, 32, 32, 4, 1, 2, 0), (128, 32, 32, 4, 2, 0, 0), (256, 32, 64, 2, 3, 2, 0), (512, 32, 64, 2, 4, 2, 0),
        (1024, 64, 64, 1, 3, 2, 0), (2048, 64, 128, 1, 4, 0, 4), (8192, 64, 128, 1, 3, 0, 4),
        (16384, 64, 128, 1, 2, 0, 4), (1 << 30, 128, 128, 1, 2, 0, 0)),
    # Kimi-K3 / Kimi-K3.1-Pro MXFP4 TP8 under vLLM (SiTUv2): aiter's configs/model_configs/kimik3_a4w4_tuned_fmoe.csv,
    # identical at 98237ce4, amd-aiter 0.1.28.post1 (InferenceX's image) and 0.1.29.post1 (vLLM nightly), every row
    # with the fp4 epilogue in sorted-row order behind a layout stage 2; the Kimi-K3.1-Pro vLLM AgentX capture ran
    # these at 128, 256 and 1,024. Padded M 1-64, 512 and from 2,048 run the MXMOE gemm1 (aiter.moe-gemm1-mxmoe-a4w4),
    # not this kernel; the stock takes the nearest row there.
    (3584, 384, 896, 16, 1): (
        (128, 32, 64, 2, 4, 2, 0), (256, 32, 64, 2, 3, 2, 0), (1 << 30, 32, 128, 1, 4, 2, 0)),
    # Qwen3.8-2.4T-A95B MXFP4 TP8 under SGLang (the cookbook cell; no capture): aiter 285579b6's
    # configs/model_configs/qwen3_8_2400b_fp4_tuned_fmoe.csv (E 513, top 11), every row from 32 tokens with the fp4
    # epilogue in sorted-row order behind a layout stage 2. Padded M 1-16 run aiter's asm one-stage kernel
    # (fmoe_bf16_pertokenMXfp4_g1u1), not this kernel; the stock takes the 32-token row there.
    (8192, 256, 513, 11, 1): (
        (512, 32, 32, 2, 3, 2, 0), (1024, 32, 32, 2, 4, 2, 0), (2048, 64, 64, 1, 3, 2, 0),
        (4096, 128, 128, 1, 3, 2, 0), (8192, 64, 128, 1, 2, 0, 4), (16384, 128, 128, 1, 3, 0, 4),
        (1 << 30, 64, 128, 1, 3, 0, 4)),
}
_DEFAULT = ((1024, 32, 128, 1, 2, 2, 0), (2048, 64, 128, 1, 3, 0, 0), (8192, 128, 128, 1, 2, 0, 0),
            (1 << 30, 64, 128, 1, 4, 0, 0))


#: The compile-time keys, (K, N, E, topk, act, dtype, block_m, tile_n, k_wave, waves_per_eu, b_nt, xcd_swizzle) with
#: tile_k 256 and gate_mode separated, whose compiled K loop leaves an A copy (an LDS DMA) in flight at a barrier, the
#: pattern of the stage-1 race: the stock copies A synchronously there and a launch may not ask for the asynchronous
#: copy. None at aiter 7a8a0a37 on the pinned FlyDSL release (gfx950): its K loop waits for the copy before the
#: half-step barrier, and the ISA of every key the task reaches (each timed and held-out shape at the stock's launch,
#: each baseline launch, 33 keys) has no barrier with an A copy in flight, where aiter 98237ce4's had it in 9.
ASYNC_UNSAFE = frozenset()


def padded_m(tokens):
    """aiter's `get_padded_M` below 32,768 tokens: the next power of two."""
    return 1 << max(0, math.ceil(math.log2(max(1, tokens))))


def launch(shape):
    """The launch parameters production picks at this size, and the routing block the routes are sorted in. The
    adapter's launch; `block_m` fixes the sorted layout."""
    tokens, experts, topk, ep, model, inter = dims(shape)
    table = _LAUNCHES.get((model, inter, experts, topk, ep), _DEFAULT)
    bucket = padded_m(tokens)
    for top, block, tile_n, k_wave, wpe, b_nt, xcd in table:
        if bucket <= top:
            break
    if inter % tile_n:
        tile_n = 64 if inter % 128 else 128
    cfg = {"block_m": block, "tile_n": tile_n, "tile_k": 256, "k_wave": k_wave, "waves_per_eu": wpe, "b_nt": b_nt,
           "xcd_swizzle": xcd}
    if xcd_lost(shape, cfg):  # the XCD swizzle only where no tile a routing can fill is lost to the stock's remap
        cfg["xcd_swizzle"] = 0
    return cfg


launch_for = launch


def async_key(shape, cfg=None):
    """The compile-time key ASYNC_UNSAFE is keyed on, of a launch `cfg` (`launch`'s keys; the stock's by default)."""
    _, experts, topk, _, model, inter = dims(shape)
    cfg = cfg or launch(shape)
    return (model, inter, experts, topk, act_of(shape), shape["dtype"], cfg["block_m"], cfg["tile_n"], cfg["k_wave"],
            cfg["waves_per_eu"], cfg["b_nt"], cfg["xcd_swizzle"])


def async_copy(shape):
    """Whether the stock copies A asynchronously at this shape: everywhere but a schedule in ASYNC_UNSAFE."""
    return async_key(shape) not in ASYNC_UNSAFE


# ---- MX formats -------------------------------------------------------------------------------------------------


def e8m0_value(code, dtype=torch.float64):
    """2^(code - 127) of e8m0 bytes (code 255, NaN, is never made here)."""
    return torch.exp2(code.to(torch.int32).to(dtype) - 127.0)


def rceil_e8m0(amax, max_pos):
    """The e8m0 code of ceil_pow2(amax / max_pos) (RCEIL: no value clips); 127 for amax 0."""
    ratio = (amax.to(torch.float32) / max_pos).clamp_min(2.0 ** -126)
    mantissa, exponent = torch.frexp(ratio)
    exponent = exponent - (mantissa == 0.5).to(exponent.dtype)
    code = (exponent + 127).clamp(1, 254)
    return torch.where(amax > 0, code, torch.full_like(code, 127)).to(torch.uint8)


def fp4_values(packed, dtype=torch.float64):
    """e2m1 codes, two per byte (low nibble first), as values: [..., C / 2] -> [..., C]."""
    table = torch.tensor(_FP4_VALUES, dtype=dtype, device=packed.device)
    lo, hi = (packed & 0xF).long(), (packed >> 4).long()
    return table[torch.stack((lo, hi), dim=-1).flatten(-2)]


def fp4_codes(x):
    """The nearest e2m1 code of each fp32 value (|x| <= 6 after its scale), ties to the even code."""
    pos = torch.tensor(_E2M1_POS, dtype=torch.float32, device=x.device)
    mids = (pos[1:] + pos[:-1]) / 2
    mag = x.abs().clamp(max=6.0)
    index = torch.bucketize(mag, mids)
    tie = (index < 7) & (mag == mids[index.clamp(max=6)])
    index = torch.where(tie & (index % 2 == 1), index + 1, index)
    return (index + 8 * torch.signbit(x).long()).to(torch.uint8)


def quantize_mxfp4(x):
    """MX fp4 of fp32 rows [R, C] (C a multiple of 32): packed e2m1 codes [R, C / 2] and e8m0 scales [R, C / 32]."""
    rows, cols = x.shape
    blocks = x.reshape(rows, cols // 32, 32)
    code = rceil_e8m0(blocks.abs().amax(dim=-1), 6.0)
    q = fp4_codes(blocks / e8m0_value(code, torch.float32)[..., None]).reshape(rows, cols)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(), code.contiguous()


# ---- aiter layouts --------------------------------------------------------------------------------------------


def shuffle_weight(w):
    """aiter `shuffle_weight(w, layout=(16, 16))` on fp4 bytes [E, R, K / 2]: 16-row x 32-byte tiles, each stored
    as two 16 x 16 byte halves."""
    experts, rows, cols = w.shape
    return w.view(experts, rows // 16, 16, cols // 32, 2, 16).permute(0, 1, 3, 4, 2, 5).contiguous().view(experts, rows, cols)


def unshuffle_weight(w):
    """The inverse of `shuffle_weight` on [E', R, K / 2] (any leading count of experts)."""
    experts, rows, cols = w.shape
    return w.view(experts, rows // 16, cols // 32, 2, 16, 16).permute(0, 1, 4, 2, 3, 5).contiguous().view(experts, rows, cols)


def tile_scales(dense):
    """The routed-row tile layout of e8m0 scales [R, C] (R a multiple of 32, C of 8): byte (r, c) at
    aiter::mx_scale_shuffle_idx(C, r, c), as `e8m0_shuffle`, `mxfp4_moe_sort_fwd` and the stage-1 epilogue write it."""
    rows, cols = dense.shape
    return dense.view(rows // 32, 2, 16, cols // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).contiguous().view(rows, cols)


def untile_scales(tiled):
    rows, cols = tiled.shape
    return tiled.view(rows // 32, cols // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).contiguous().view(rows, cols)


def e8m0_shuffle(scale):
    """aiter `e8m0_shuffle` on e8m0 bytes [R, C]: rows padded to 256 and columns to 8 with 127 (x1), tiled."""
    rows, cols = scale.shape
    padded = torch.full((_up(rows, 256), _up(cols, 8)), 127, dtype=torch.uint8, device=scale.device)
    padded[:rows, :cols] = scale
    return tile_scales(padded)


def local_experts(global_ids, experts, ep):
    """Each route's expert on this rank (rank 0), -1 where another rank owns it."""
    routed = (experts - 1) * ep
    ids = global_ids.long()
    local = torch.where(ids < experts - 1, ids, torch.full_like(ids, -1))
    return torch.where(ids == routed, torch.full_like(ids, experts - 1), local)


def sort_routes(global_ids, topk_weights, experts, ep, block):
    """moe_sorting's buffers on this rank (aiter's layout, with `expert_mask` when ep > 1): the routes of each local
    expert in token order, padded to whole blocks; ids pack `slot << 24 | token`, padding `topk << 24 | M`; one local
    expert id per block (-1 past the used ones); `num_valid` = [rows in used blocks, M]. The buffers are sized for
    the whole model's expert count, as production sizes them."""
    tokens, topk = global_ids.shape
    device = global_ids.device
    local = local_experts(global_ids, experts, ep).reshape(-1)
    token = torch.arange(tokens, device=device).repeat_interleave(topk)
    slot = torch.arange(topk, device=device).repeat(tokens)
    keep = local >= 0
    local, token, slot, weight = local[keep], token[keep], slot[keep], topk_weights.reshape(-1)[keep]
    counts = torch.bincount(local, minlength=experts)
    padded = (counts + block - 1) // block * block
    start = torch.cumsum(padded, 0) - padded
    order = torch.argsort(local * tokens + token)
    expert = local[order]
    dest = start[expert] + torch.arange(expert.numel(), device=device) - (torch.cumsum(counts, 0) - counts)[expert]
    model_experts = (experts - 1) * ep + 1
    size = _up(tokens * topk + model_experts * block - topk, block)
    ids = torch.full((size,), (topk << 24) | tokens, dtype=torch.int32, device=device)
    ids[dest] = ((slot[order] << 24) | token[order]).to(torch.int32)
    weights = torch.zeros(size, dtype=torch.float32, device=device)
    weights[dest] = weight[order].float()
    expert_ids = torch.full((size // block,), -1, dtype=torch.int32, device=device)
    owners = torch.repeat_interleave(torch.arange(experts, device=device), padded // block)
    expert_ids[: owners.numel()] = owners.to(torch.int32)
    valid = torch.tensor([int(padded.sum()), tokens], dtype=torch.int32, device=device)
    return ids, weights, expert_ids, valid


def sorted_scales(per_row, ids, valid, tokens, topk_rows, rows_to=32):
    """The e8m0 scales of each valid sorted row (of its token, or of its (token, slot) when the scales are per
    route), zero elsewhere, in the routed-row tile layout; rows padded to `rows_to`, columns to 8."""
    rows = _up(ids.numel(), rows_to)
    cols = _up(per_row.shape[1], 8)
    dense = torch.zeros((rows, cols), dtype=torch.uint8, device=per_row.device)
    used = int(valid[0])
    info = ids[:used].long()
    token, slot = info & 0xFFFFFF, info >> 24
    keep = token < tokens
    src = token * topk_rows + slot if topk_rows > 1 else token
    dense[torch.arange(used, device=ids.device)[keep], : per_row.shape[1]] = per_row[src[keep]]
    return tile_scales(dense)


# ---- inputs -----------------------------------------------------------------------------------------------------


def _values(size, distribution, generator, device):
    """Token activations: `signed_spread` (zero-mean, each row scaled by 2^U(-3, 3), so rows differ up to 64x) or
    `structured` (standard normal; the routing is skewed instead)."""
    values = torch.randn(size, generator=generator, device=device, dtype=torch.float32)
    if distribution == "signed_spread":
        return values * torch.exp2(torch.rand((size[0], 1), generator=generator, device=device) * 6 - 3)
    if distribution == "structured":
        return values
    raise ValueError(f"unknown distribution {distribution!r}")


def routing(tokens, experts, topk, ep, distribution, generator, device):
    """Each token's `topk - 1` distinct routed experts of the model's `(E - 1) * ep`, uniform (`signed_spread`) or
    skewed toward a few (`structured`: popularity 1 / rank over a random order), and the shared expert in its last
    slot with weight 1; ids in the model's numbering (the shared expert is `(E - 1) * ep`). The routed weights are
    positive and sum to 1. A stable sort, not torch.topk: the worker and the oracle draw the inputs in separate
    processes, and topk on the GPU orders tied scores differently from call to call."""
    routed = (experts - 1) * ep
    score = torch.rand((tokens, routed), generator=generator, device=device)
    if distribution == "structured":
        popularity = 1.0 / torch.arange(1, routed + 1, device=device, dtype=torch.float32)
        popularity = popularity[torch.randperm(routed, generator=generator, device=device)]
        score = score.log() / popularity  # Efraimidis-Spirakis keys: top-k is a weighted draw without replacement
    ids = torch.sort(score, dim=1, descending=True, stable=True).indices[:, : topk - 1].contiguous()
    weights = torch.softmax(torch.rand((tokens, topk - 1), generator=generator, device=device), dim=1)
    ids = torch.cat((ids, torch.full((tokens, 1), routed, dtype=ids.dtype, device=device)), dim=1)
    weights = torch.cat((weights, torch.ones((tokens, 1), device=device)), dim=1)
    return ids.to(torch.int32), weights.float()


def served_entry(spec, tokens, experts, topk):
    """The measured step profile, and whether the shape fuses a shared expert: the profile a shape's `routing` names,
    "<model>/decode/<requests>" or "<model>/prefill" (the entry whose token bucket holds the shape's tokens). A
    profile is the mean expert-row count of one MoE launch by expert rank, busiest first, over the mean expert's,
    averaged over the passes and MoE layers of real serving runs. A shape of one expert and one route more than the
    profile's model fuses its shared expert: the last expert, in every token's last slot."""
    model, phase, *rest = spec.split("/")
    table = json.loads(SERVED.read_text())["models"][model]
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


def served_routing(spec, tokens, experts, topk, generator, device):
    """Top-k experts per token with the per-expert loads of a measured serving step (`served_entry`), as
    the stage-1 task draws them: the profile's rows per expert rank, the ranks given to the routed experts in a random
    order (which experts are hot differs from layer to layer), and each expert's rows given to distinct tokens, so
    every token has distinct experts; with a fused shared expert, expert E-1 takes every token's last slot with
    weight 1, as `routing` does. The routed weights are positive and sum to 1. Drawn from `generator` on `device` and
    built on the CPU: the worker and the oracle get the same routing."""
    entry, shared = served_entry(spec, tokens, experts, topk)
    routed, pick = experts - shared, topk - shared
    offset = float(torch.rand(1, generator=generator, device=device).item())
    owner = torch.sort(torch.rand(routed, generator=generator, device=device).cpu(), stable=True).indices
    order = torch.sort(torch.rand(tokens, generator=generator, device=device).cpu(), stable=True).indices
    counts = served_counts(entry["profile"], tokens, routed, pick, offset)
    ids = torch.repeat_interleave(owner, counts).view(pick, tokens).t()[order].to(device)
    weights = torch.softmax(torch.rand((tokens, pick), generator=generator, device=device), dim=1)
    if shared:
        ids = torch.cat((ids, torch.full((tokens, 1), experts - 1, dtype=ids.dtype, device=device)), dim=1)
        weights = torch.cat((weights, torch.ones((tokens, 1), device=device)), dim=1)
    return ids.to(torch.int32).contiguous(), weights.float()


def experts_mxfp4(experts, rows, cols, generator, device):
    """MX fp4 expert weights [E, rows, cols]: uniform e2m1 codes and e8m0 scales per (row, 32 values) at
    2^(e0 + r + j), e0 so a row's dot product with unit tokens is about 1, r ~ U{-3..3} per row (rows differ up
    to 64x), j ~ U{-1, 0, 1} per block. Made directly as codes, never as floats."""
    codes = torch.randint(0, 256, (experts, rows, cols // 2), generator=generator, device=device, dtype=torch.uint8)
    e0 = 127 - round(math.log2(_E2M1_RMS * math.sqrt(cols)))
    row = torch.randint(-3, 4, (experts, rows, 1), generator=generator, device=device, dtype=torch.int16)
    jitter = torch.randint(-1, 2, (experts, rows, cols // 32), generator=generator, device=device, dtype=torch.int16)
    scale = (e0 + row + jitter).clamp(1, 254).to(torch.uint8)
    return codes, scale.view(experts * rows, cols // 32)


def epilogue(shape):
    """(production's `out_dtype`, whether the codes are in sorted-row order) of the shape's `dtype`."""
    if shape["dtype"] not in EPILOGUES:
        raise ValueError(f"unknown epilogue {shape['dtype']!r}")
    return EPILOGUES[shape["dtype"]]


def sorted_rows(shape):
    """Rows of the sorted buffers (`sort_routes`), sized for the whole model's expert count."""
    tokens, experts, topk, ep, _, _ = dims(shape)
    block = launch(shape)["block_m"]
    return _up(tokens * topk + ((experts - 1) * ep + 1) * block - topk, block)


#: The XCDs aiter's stage-1 remap (kernels/mixed_moe_gemm_2stage_common.py, `xcd_swizzle > 0`) spreads workgroups
#: over, and the most M blocks grid.y takes before persist_m grows (moe_kernels.resolve_flydsl_grid_y_persist_m).
XCDS, GRID_Y_MAX = 8, 65535


def xcd_grid(shape, cfg):
    """(grid_x, grid_y, persist_m) the stock kernel launches with `cfg` at `shape`, as aiter's flydsl_moe_stage1
    sizes it (moe_kernels: grid_y = min(dense M blocks, the sorted buffer's blocks), persist_m keeping grid_y under
    HIP's limit; the kernel: grid_x from the gate/up width and tile_n)."""
    tokens, experts, topk = dims(shape)[:3]
    inter = dims(shape)[5]
    block = cfg["block_m"]
    rows = _up(tokens * topk + ((experts - 1) * dims(shape)[3] + 1) * block - topk, block)  # sorted_rows(shape)
    grid_y = min(min(tokens * topk * block, rows) // block, rows // block)
    persist_m = max(1, -(-grid_y // GRID_Y_MAX))
    tile_n = cfg["tile_n"]
    grid_x = (2 * inter + 2 * tile_n - 1) // tile_n // 2  # gate and up separated: the kernel's grid_x
    return grid_x, -(-grid_y // persist_m), persist_m


def xcd_lost(shape, cfg):
    """The M blocks whose tiles the stock's XCD remap never runs at `shape` under `cfg`, that a routing can fill:
    the remap (`workgroup_id = (lin % 8) * (n // 8) + lin // 8`) is a bijection only when the grid's n workgroups
    are a whole number of rounds over the 8 XCDs, else the last n % 8 workgroup ids never run (below 8 workgroups,
    every one but the first; aiter#7567). A
    skipped workgroup is harmless only past the most sorted blocks a routing can fill,
    (M x topk + min(E, M x topk) x (block - 1)) // block. Empty where the swizzle is off or nothing is lost."""
    swizzle = int(cfg.get("xcd_swizzle") or 0)
    if not swizzle:
        return []
    grid_x, grid_y, persist_m = xcd_grid(shape, cfg)
    total = grid_x * grid_y
    whole = max(1, total // XCDS * XCDS) if total % XCDS else total
    tokens, experts, topk = dims(shape)[:3]
    routes, block = tokens * topk, cfg["block_m"]
    reach = (routes + min(experts, routes) * (block - 1)) // block
    lost = set()
    for skipped in range(whole, total):
        first = skipped // (swizzle * grid_x) * swizzle
        size = min(grid_y - first, swizzle)
        m_block = first + skipped % (swizzle * grid_x) % size
        lost.update(block_id for block_id in range(m_block * persist_m, (m_block + 1) * persist_m)
                    if block_id < reach)
    return sorted(lost)


def output_specs(shape):
    tokens, _, topk, _, _, inter = dims(shape)
    quant, by_row = epilogue(shape)
    if quant == "bf16":
        return {"out": ((tokens, topk, inter), torch.bfloat16)}
    rows = sorted_rows(shape)
    lead = (rows,) if by_row else (tokens, topk)
    # The scales are the buffer flydsl_moe_stage1 allocates: rows padded to 256, the N/32 groups to 8.
    return {"out": ((*lead, inter // 2), torch.uint8),
            "out_scale": ((_up(rows, 256), _up(inter // 32, 8)), torch.uint8)}


#: The host threads make_inputs runs its route sort and gathers on: the process's default (one per core, 128 on
#: MI355X's hosts) spends more on the thread pool than on these small CPU ops (a 16,384-token route sort took 0.45 s,
#: 0.04 s on 8 threads, the same values), and every timed call builds its inputs twice (the worker and the oracle).
HOST_THREADS = 8


def make_inputs(shape, distribution, seed, device):
    """`_make_inputs` on at most `HOST_THREADS` host threads, the process's count restored after."""
    held = torch.get_num_threads()
    torch.set_num_threads(min(held, HOST_THREADS))
    try:
        return _make_inputs(shape, distribution, seed, device)
    finally:
        torch.set_num_threads(held)


def _make_inputs(shape, distribution, seed, device):
    tokens, experts, topk, ep, model, inter = dims(shape)
    block = launch(shape)["block_m"]
    generator = torch.Generator(device=device).manual_seed(seed)
    if shape.get("routing"):  # a served profile's loads over the model's routed experts, the shared expert last
        topk_ids, topk_weights = served_routing(shape["routing"], tokens, (experts - 1) * ep + 1, topk, generator,
                                                device)
    else:
        topk_ids, topk_weights = routing(tokens, experts, topk, ep, distribution, generator, device)
    a, a_scale = quantize_mxfp4(_values((tokens, model), distribution, generator, device))
    w1, w1_scale = experts_mxfp4(experts, 2 * inter, model, generator, device)
    # The sort and every gather by route run on the host: on an EP rank the count of local routes changes with the
    # seed, and torch picks a GPU index kernel by index size, so a call's inputs could launch a kernel the evaluator
    # never ran before its fence (a foreign kernel outside every call window).
    ids, _, expert_ids, valid = sort_routes(topk_ids.cpu(), topk_weights.cpu(), experts, ep, block)
    return {
        "a": a,
        "a1_scale": sorted_scales(a_scale.cpu(), ids, valid, tokens, 1).to(device),
        "w1": shuffle_weight(w1),
        "w1_scale": e8m0_shuffle(w1_scale),
        "sorted_token_ids": ids.to(device),
        "sorted_expert_ids": expert_ids.to(device),
        "num_valid_ids": valid.to(device),
        "a_scale_tokens": a_scale,
        "topk_ids": topk_ids,
    }


# ---- reference ---------------------------------------------------------------------------------------------------


def _tokens(inputs, shape, dtype):
    tokens, _, _, _, model, _ = dims(shape)
    a = fp4_values(inputs["a"], dtype).view(tokens, model // 32, 32)
    return (a * e8m0_value(inputs["a_scale_tokens"], dtype)[..., None]).view(tokens, model)


#: The fp64 expert weights the reference dequantizes at once, in bytes (a host sync and some twenty launches per
#: expert were most of a timed call's cost).
REFERENCE_BYTES = 1 << 30


#: The streams the reference's per-expert products run on at once: each is the same fp64 GEMM on
#: the same operands as one after another, and a small one leaves most of the GPU idle (MI355X: 36-72 workgroups).
REFERENCE_STREAMS = 8
_STREAMS = []


def _concurrently(calls, device):
    """Run `calls` (each writes its own output) on `REFERENCE_STREAMS` streams, after the work queued so far on the
    current stream and before the work queued on it next."""
    if device.type != "cuda":
        for call in calls:
            call()
        return
    main = torch.cuda.current_stream(device)
    while len(_STREAMS) < REFERENCE_STREAMS:
        _STREAMS.append(torch.cuda.Stream(device))
    for stream in _STREAMS:
        stream.wait_stream(main)
    for index, call in enumerate(calls):
        with torch.cuda.stream(_STREAMS[index % REFERENCE_STREAMS]):
            call()
    for stream in _STREAMS:
        main.wait_stream(stream)


def _experts_w1(inputs, shape, chosen, dtype):
    """Dequantized W1 [len(chosen), 2N, K] of experts `chosen` (gate rows, then up rows), from the shuffled codes
    and scales."""
    _, _, _, _, model, inter = dims(shape)
    rows, count = 2 * inter, len(chosen)
    index = torch.tensor(chosen, dtype=torch.long, device=inputs["w1"].device)
    codes = unshuffle_weight(inputs["w1"].index_select(0, index))
    scale_rows = (index[:, None] * rows + torch.arange(rows, device=index.device)).flatten()
    scale = untile_scales(inputs["w1_scale"].index_select(0, scale_rows))[:, : model // 32]
    values = fp4_values(codes, dtype).view(count, rows, model // 32, 32)
    return (values * e8m0_value(scale, dtype).view(count, rows, model // 32, 1)).view(count, rows, model)


def _by_expert(ids):
    """The routes of `ids` [M, topk] (-1: none) grouped by expert, each expert's in the order `torch.where(ids ==
    expert)` lists them: `(expert, start, count)` per routed expert, ascending, over the routes' `tokens` and `slots`
    in that order (one host sync, the counts)."""
    order = torch.argsort(ids.flatten(), stable=True)
    counts = torch.bincount(ids.flatten() + 1).tolist()
    groups, start = [], counts[0]
    for expert, count in enumerate(counts[1:]):
        if count:
            groups.append((expert, start, count))
            start += count
    return groups, order // ids.shape[1], order % ids.shape[1]


def activation(g, u, act):
    """SiLU's `silu(g) * u` (1) or SiTUv2's `4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)` (2)."""
    if act == 1:
        return F.silu(g) * u
    linear = SITU_LINEAR_BETA * torch.tanh(u / SITU_LINEAR_BETA)
    return SITU_BETA * torch.tanh(g / SITU_BETA) * torch.sigmoid(g) * linear


def _activation_slopes(g, u, act):
    """|d act / d g| and |d act / d u|."""
    if act == 1:
        sig = torch.sigmoid(g)
        return (sig * (1 + g * (1 - sig)) * u).abs(), F.silu(g).abs()
    sig, tg = torch.sigmoid(g), torch.tanh(g / SITU_BETA)
    left = SITU_BETA * tg * sig
    right = SITU_LINEAR_BETA * torch.tanh(u / SITU_LINEAR_BETA)
    dg = ((1 - tg * tg) * sig + SITU_BETA * tg * sig * (1 - sig)) * right
    du = left * (1 - torch.tanh(u / SITU_LINEAR_BETA) ** 2)
    return dg.abs(), du.abs()


def _stage1(inputs, shape, dtype, scales=False):
    """The routes this rank runs, NaN at the others (never written): per local expert, ascending, the products
    `a[token] @ W1[expert].T` (and with `scales` their RMS sizes); the activation and its slopes run on a group of
    experts' routes at once, element by element, the same values."""
    tokens, experts, topk, ep, model, inter = dims(shape)
    act = act_of(shape)
    a = _tokens(inputs, shape, dtype)
    groups, token, slot = _by_expert(local_experts(inputs["topk_ids"], experts, ep))
    out = torch.full((tokens, topk, inter), float("nan"), dtype=dtype, device=a.device)
    spread = torch.zeros_like(out) if scales else None
    per = max(1, REFERENCE_BYTES // (2 * inter * model * a.element_size()))
    for at in range(0, len(groups), per):
        group = groups[at : at + per]
        w = _experts_w1(inputs, shape, [expert for expert, _, _ in group], dtype)
        ww = w * w if scales else None
        lo, hi = group[0][1], group[-1][1] + group[-1][2]
        t, s = token[lo:hi], slot[lo:hi]
        rows = a[t]
        squares = rows * rows if scales else None
        y = torch.empty((hi - lo, 2 * inter), dtype=dtype, device=a.device)
        r = torch.empty_like(y) if scales else None
        calls = []
        for index, (_, start, count) in enumerate(group):
            part = slice(start - lo, start - lo + count)
            calls.append(lambda part=part, index=index: torch.matmul(rows[part], w[index].T, out=y[part]))
            if scales:
                calls.append(lambda part=part, index=index: torch.matmul(squares[part], ww[index].T, out=r[part]))
        _concurrently(calls, a.device)
        g, u = y[:, :inter], y[:, inter:]
        out[t, s] = activation(g, u, act)
        if scales:
            rms = r.sqrt()
            dg, du = _activation_slopes(g, u, act)
            spread[t, s] = ((dg * rms[:, :inter]) ** 2 + (du * rms[:, inter:]) ** 2).sqrt()
    return (out, spread) if scales else out


def _route_rows(inputs, shape):
    """Each sorted row's route `token * topk + slot`, -1 where the row is padding."""
    tokens, _, topk, _, _, _ = dims(shape)
    ids = inputs["sorted_token_ids"].long()
    token, slot = ids & 0xFFFFFF, ids >> 24
    valid = (token < tokens) & (torch.arange(ids.numel(), device=ids.device) < int(inputs["num_valid_ids"][0]))
    return torch.where(valid, token * topk + slot, torch.full_like(ids, -1))


def _row_of_route(inputs, shape):
    """Each route's sorted row (the row its scales are stored at), -1 where no row holds it (another rank's)."""
    tokens, _, topk, _, _, _ = dims(shape)
    rows = _route_rows(inputs, shape)
    keep = rows >= 0
    out = torch.full((tokens * topk,), -1, dtype=torch.long, device=rows.device)
    out[rows[keep]] = torch.arange(rows.numel(), device=rows.device)[keep]
    return out


def _laid_out(values, inputs, shape):
    """Token-order values `[M, topk, N]` in the epilogue's layout: `[rows, N]` by sorted row for `fp4-sorted`, NaN at
    the padding rows; unchanged otherwise."""
    if not epilogue(shape)[1]:
        return values
    rows = _route_rows(inputs, shape)
    keep = rows >= 0
    out = torch.full((rows.numel(), values.shape[-1]), float("nan"), dtype=values.dtype, device=values.device)
    out[keep] = values.reshape(-1, values.shape[-1])[rows[keep]]
    return out


#: The last reference's error scales, keyed by its inputs: the oracle asks for `bound` right after `reference`.
_SPREAD = {}


def reference(inputs, shape):
    out, spread = _stage1(inputs, shape, torch.float64, scales=True)
    _SPREAD.clear()
    _SPREAD[id(inputs["a"])] = _laid_out(spread, inputs, shape)
    return {"out": _laid_out(out, inputs, shape)}


def scale(name, ref, inputs, shape):
    """Each output element's error scale: the RMS sizes sqrt(sum_k (a_k w_k)^2) of its gate and up dot products,
    carried through the activation's slopes; what an fp32 accumulation's error grows with."""
    spread = _SPREAD.get(id(inputs["a"]))
    return spread if spread is not None else _laid_out(_stage1(inputs, shape, torch.float64, scales=True)[1], inputs,
                                                       shape)


#: The error scale's weight beside |out| in the bound (an output ulp of 2^-7 against an fp32 accumulation's error).
SCALE_WEIGHT = 2.0 ** -5.3


def _group_amax(values):
    """Each element's 32-value group's largest magnitude (NaN as 0), the size an MX scale is made from."""
    inter = values.shape[-1]
    amax = values.abs().nan_to_num(0.0).reshape(-1, inter // 32, 32).amax(-1, keepdim=True)
    return amax.expand(-1, -1, 32).reshape(values.shape)


def bound(name, ref, tolerance, inputs, shape):
    """t (|out| + SCALE_WEIGHT scale) + 2^-24 RMS(out), t the production-set task.json `tolerance`,
    plus the output format's own rounding: the bf16 smallest subnormal, or for an MX fp4 epilogue q times its
    rounding (QUANT_REL |out| + QUANT_ABS times the 32 values' largest magnitude), `tolerance` then {"t", "q"}.
    1 where the reference is NaN (a route this rank does not run, or a padding row of the sorted layout, which the
    comparison requires to stay NaN). The RMS floor admits the activation's tails an fp32 epilogue rounds to zero."""
    quant, _ = epilogue(shape)
    t, q = (float(tolerance["t"]), float(tolerance["q"])) if isinstance(tolerance, dict) else (float(tolerance), 0.0)
    owned = ~torch.isnan(ref)
    floor = 2.0 ** -24 * float(ref[owned].square().mean().sqrt()) if bool(owned.any()) else 0.0
    limit = t * (ref.abs() + SCALE_WEIGHT * scale(name, ref, inputs, shape)) + floor
    if quant == "bf16":
        out = torch.finfo(torch.bfloat16)
        limit = limit + out.tiny * out.eps
    else:
        limit = limit + q * (QUANT_REL * ref.abs() + QUANT_ABS * _group_amax(ref))
    return torch.where(owned, limit, torch.ones_like(limit))


# ---- the MX fp4 epilogue ---------------------------------------------------------------------------------------


#: The outputs `decode` turns into values, and the scales it reads beside them (dumped whole even when the codes are
#: sampled).
DECODED_OUTPUTS = ("out",)
WHOLE_OUTPUTS = ("out_scale",)


def decode(name, stored, index, outputs, inputs, shape):
    """The values an MX fp4 epilogue wrote: each e2m1 code (two a byte, the low nibble first) times the e8m0 scale of
    its sorted row and 32-value group (`out_scale`, the routed-row tile layout), as production's stage 2 reads them;
    whole (`index` None, in the reference's shape) or at the sampled flat byte positions, two values each. A padding
    row of the sorted layout decodes to NaN, as the reference states it; so does a route another rank owns in token
    order whose byte still holds the evaluator's fill, and any other byte there decodes to 0, which the comparison
    rejects. A bf16 epilogue's output is its values."""
    quant, by_row = epilogue(shape)
    if quant == "bf16":
        return stored, index
    tokens, _, topk, _, _, inter = dims(shape)
    device = inputs["sorted_token_ids"].device
    scales = outputs.get("out_scale")
    if scales is None or isinstance(scales, dict):
        raise ValueError("the scales are missing or were sampled")
    scales = untile_scales(scales.to(device).view(torch.uint8))
    if by_row:
        row = torch.arange(sorted_rows(shape), device=device)
        has = _route_rows(inputs, shape) >= 0
    else:
        row = _row_of_route(inputs, shape)
        has = row >= 0
    nan = torch.tensor(float("nan"), dtype=torch.float64, device=device)
    zero = torch.zeros((), dtype=torch.float64, device=device)
    raw = stored.to(device).view(torch.uint8)
    if index is None:
        raw = raw.reshape(-1, inter // 2)
        code = scales[row.clamp(min=0)][:, : inter // 32]
        values = (fp4_values(raw).view(-1, inter // 32, 32) * e8m0_value(code)[..., None]).view(-1, inter)
        untouched = torch.where((raw == SENTINEL).repeat_interleave(2, dim=1), nan, zero)
        values = torch.where(has[:, None], values, nan if by_row else untouched)
        shape_out = (sorted_rows(shape), inter) if by_row else (tokens, topk, inter)
        return values.view(shape_out), None
    flat = index.to(device).long()
    lead, byte = flat // (inter // 2), flat % (inter // 2)
    values = fp4_values(raw).view(-1, 2)  # the byte's two values, low nibble first
    group = (2 * byte) // 32
    values = values * e8m0_value(scales[row[lead].clamp(min=0), group])[:, None]
    untouched = torch.where(raw == SENTINEL, nan, zero)[:, None].expand(-1, 2)
    values = torch.where(has[lead][:, None], values, nan if by_row else untouched)
    at = torch.stack((2 * flat, 2 * flat + 1), dim=1)
    return values.flatten(), at.flatten()


def mx_scale_code(amax, headroom):
    """The epilogue's e8m0 code of 32 values' largest magnitude: its float32 exponent after rounding the mantissa to
    a power of two (1.5 and up rounds up), less `headroom`, at least 0."""
    bits = amax.to(torch.float32).contiguous().view(torch.int32)
    exponent = ((bits + 0x400000) & 0x7F800000) >> 23
    return (exponent - headroom).clamp(min=0).to(torch.uint8)


def torch_eager(inputs, outputs, shape):
    tokens, experts, _, ep, _, inter = dims(shape)
    quant, by_row = epilogue(shape)
    got = _stage1(inputs, shape, torch.float32)
    owned = local_experts(inputs["topk_ids"], experts, ep) >= 0
    if quant == "bf16":
        outputs["out"][owned] = got[owned].to(outputs["out"].dtype)
        return
    laid = _laid_out(got, inputs, shape).reshape(-1, inter // 32, 32)
    has = (_route_rows(inputs, shape) >= 0) if by_row else owned.reshape(-1)
    row = torch.arange(laid.shape[0], device=laid.device) if by_row else _row_of_route(inputs, shape)
    code = mx_scale_code(laid.abs().nan_to_num(0.0).amax(-1), FP4_HEADROOM)
    q = fp4_codes((laid.nan_to_num(0.0) * torch.exp2(127.0 - code.float())[..., None]).reshape(-1, inter))
    packed = q[:, 0::2] | (q[:, 1::2] << 4)
    outputs["out"].view(-1, inter // 2)[has] = packed[has]
    dense = torch.zeros(tuple(outputs["out_scale"].shape), dtype=torch.uint8, device=laid.device)
    dense[row[has], : inter // 32] = code[has]
    outputs["out_scale"].copy_(tile_scales(dense))


# ---- adapter -----------------------------------------------------------------------------------------------------


#: The launch keywords a production baseline may set: every launch keyword but the routing block, which fixes the
#: sorted layout the inputs are made in, plus the copy mode.
LAUNCH_KEYS = ("tile_n", "tile_k", "k_wave", "waves_per_eu", "b_nt", "xcd_swizzle", "use_async_copy")


#: Where the stock's entry is: aiter's file ported into FlyDSL's tree (stock patch aiter-flydsl-7a8a0a37), and where
#: production's own copy is in an external environment at a configuration's pin (the own-pin external).
STOCK, PRODUCTION = "kernels.aiter", "aiter.ops.flydsl"


def prepare(shape, inputs, outputs, launch=None, package=STOCK):
    """The stock entry (`package`'s: the tree's, or production's own for the own-pin external) with the launch
    `launch(shape)` picks, or with a production baseline's `launch` (its keys in LAUNCH_KEYS; `block_m`, when given,
    must be the stock's). The A copy is asynchronous, as production's, but on a schedule in ASYNC_UNSAFE, where it is
    synchronous and a launch's `use_async_copy` may not be true."""
    flydsl_moe_stage1 = importlib.import_module(f"{package}.moe_kernels").flydsl_moe_stage1

    _, _, topk, _, _, _ = dims(shape)
    quant, by_row = epilogue(shape)
    cfg = launch_for(shape)
    override = dict(launch or {})
    if override.pop("block_m", cfg["block_m"]) != cfg["block_m"]:
        raise ValueError(f"a launch's block_m must be the routing block the inputs are sorted in ({cfg['block_m']})")
    unknown = sorted(set(override) - set(LAUNCH_KEYS))
    if unknown:
        raise ValueError(f"unknown launch keys {unknown}")
    requested = override.pop("use_async_copy", None)
    cfg.update(override)
    safe = async_key(shape, cfg) not in ASYNC_UNSAFE
    if requested and not safe:
        raise ValueError(f"an asynchronous A copy leaves an A DMA in flight at {async_key(shape, cfg)} (ASYNC_UNSAFE)")
    if xcd_lost(shape, cfg):
        raise ValueError(f"xcd_swizzle {cfg['xcd_swizzle']} loses the tiles of M blocks {xcd_lost(shape, cfg)[:4]} "
                         f"to the stock's XCD remap here (its grid is not whole over 8 XCDs)")
    kwargs = {
        "topk": topk, "tile_m": cfg["block_m"], "tile_n": cfg["tile_n"], "tile_k": cfg["tile_k"], "a_dtype": "fp4",
        "b_dtype": "fp4", "out_dtype": quant, "act": ACTS[act_of(shape)], "swiglu_limit": None,
        "gate_mode": "separated",
        # Production's asynchronous A copy, but where the whole compile-time key compiles to the stage-1 race's
        # pattern (an A DMA in flight at a barrier; ASYNC_UNSAFE, empty at aiter 7a8a0a37).
        "use_async_copy": safe if requested is None else bool(requested), "k_batch": 1,
        "k_wave": cfg["k_wave"], "waves_per_eu": cfg["waves_per_eu"],
        "b_nt": cfg["b_nt"], "xcd_swizzle": cfg["xcd_swizzle"], "v2_output_layout": by_row,
    }
    if act_of(shape) == 2:  # Kimi's SiTUv2, its betas as aiter's fused MoE passes them
        kwargs.update(situ_beta=SITU_BETA, situ_linear_beta=SITU_LINEAR_BETA)
    # torch's views of the MX bytes (aiter.dtypes' own values: torch's dtype where it has one, else bytes)
    views = {"fp4": getattr(torch, "float4_e2m1fn_x2", torch.uint8),
             "e8m0": getattr(torch, "float8_e8m0fnu", torch.uint8)}
    return flydsl_moe_stage1, kwargs, views


def run(launch_, inputs, outputs, shape):
    """One call; an MX epilogue's scales are the buffer the entry allocates and returns beside the codes."""
    entry, kwargs, views = launch_
    out = outputs["out"] if kwargs["out_dtype"] == "bf16" else outputs["out"].view(views["fp4"])
    got = entry(
        inputs["a"].view(views["fp4"]), inputs["w1"].view(views["fp4"]), inputs["sorted_token_ids"],
        inputs["sorted_expert_ids"], inputs["num_valid_ids"], out,
        w1_scale=inputs["w1_scale"].view(views["e8m0"]), a1_scale=inputs["a1_scale"].view(views["e8m0"]), **kwargs,
    )
    if kwargs["out_dtype"] != "bf16":
        outputs["out_scale"] = got[1].view(torch.uint8)


# ---- external: production's own kernel at the configuration's pin -----------------------------------------------


def external_aiter_own_pin(shape, inputs, outputs, launch=None):
    """What production runs where it runs this task's kernel: aiter's `flydsl_moe_stage1` as the configuration's
    own image carries it (the external environment's aiter and FlyDSL, at the configuration's pin; the stock is aiter
    7a8a0a37's copy on the pinned FlyDSL release), through this task's own entry on the same inputs and
    outputs, with production's launch (`launch`, as `prepare` takes it: a dict or its JSON; none: the task's launch
    table) and the A copy asynchronous as production runs it everywhere (fused_moe's `_flydsl_stage1_wrapper`
    passes `use_async_copy=True`, whatever the schedule: production as run, checked like any side)."""
    global ASYNC_UNSAFE
    launch = json.loads(launch) if isinstance(launch, str) else dict(launch or {})
    cfg = launch_for(shape)
    cfg.update({key: value for key, value in launch.items() if key not in ("use_async_copy", "block_m")})
    held = ASYNC_UNSAFE
    ASYNC_UNSAFE = held - {async_key(shape, cfg)}
    try:
        made = prepare(shape, inputs, outputs, launch={**launch, "use_async_copy": True}, package=PRODUCTION)
    finally:
        ASYNC_UNSAFE = held
    return lambda staged, outs: run(made, staged, outs, shape)
