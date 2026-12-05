"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): MXFP4 MoE stage 1, MX fp8 tokens x MX fp4 gate/up experts.

`out[t, s, :] = act(g, u)` with `[g | u] = dequant(a[t]) @ dequant(W1[e])^T`, `e = topk_ids[t, s]`, the
gate rows of W1 first and the up rows second. `act` is a shape parameter: 1 = SiLU with DeepSeek-V4's clamp,
`silu(min(g, 10)) * clamp(u, -10, 10)`; 2 = Kimi's SiTUv2, `4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)`.

The stock is aiter's `aiter/ops/flydsl/moe_kernels.py::flydsl_moe_stage1` (kernel `kernels/mixed_moe_gemm_2stage.py`),
in FlyDSL's tree as `kernels/aiter/moe_kernels.py` (stock patch aiter-flydsl-7a8a0a37: aiter 7a8a0a37's files, imports
rewritten), which DeepSeek-V4.1-Flash and Kimi serve every MoE layer's stage 1 with. Inputs are made in the layouts it reads, in plain torch, so neither the oracle nor the reference imports the
tree under test: tokens are MX fp8 (e4m3, one e8m0 scale per 32 values, RCEIL as aiter's quantizer), the scales sorted
into the routed-row tile layout `mxfp4_moe_sort_fwd` writes; experts are MX fp4 (e2m1) preshuffled as
`shuffle_weight_a16w4(w1, 16, gate_up=True)` and `shuffle_scale_a16w4(scale, E, gate_up=True)` lay them out; routes
are sorted in `moe_sorting`'s format. The reference dequantizes exactly those codes and scales and computes in fp64.

The epilogue is the shape's `dtype`, production's at that launch (its `out_dtype` and `v2_output_layout`): `bf16`
in token order `[M, topk, N]`; `fp8`, the MX fp8 quantization production fuses into the epilogue for decode and
shorter prefill (e4m3 codes in token order, one e8m0 scale per 32 values, the scales in the routed-row tile layout by
sorted row, the buffer `flydsl_moe_stage1` allocates and returns); `fp8-sorted`, the same with the codes in
sorted-row order `[rows, N]` (`v2_output_layout`, what production's layout stage 2 reads). The oracle decodes codes
and scales (`decode`) and compares the values with the reference; the bound adds the format's rounding to the
accumulation's.

Trusted task layer: shapes and inputs, the fp64 reference, the PyTorch-eager baseline, the adapter that calls
the entry point of the tree under test and the element-wise bound. Loaded by path by the worker and the oracle.

Shape keys: `M` tokens, `E` experts (a fused shared expert included: with E odd, expert E-1 takes every token's last
slot, as DeepSeek-V4 serves it), `topk` (at most E), `K` model dim (a multiple of 512: two K waves of 256-wide steps),
`N` inter dim (a multiple of 128, the N tile), `act`, `dtype` (the epilogue: `bf16`, `fp8` or `fp8-sorted`), and
optionally `routing`, the measured serving step whose per-expert loads the routing follows (`served_routing`); without
it the routing is `routing`'s.

This task layer adds two optional shape keys:

- `block_m`, the routing block production sorts the routes in at this shape (its captured or dispatched kernel's tile
  M, e.g. `flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w3_bnt0_gui` sorts in 64): the inputs are sorted in it and `launch`
  takes it before the token rule, which picks the block only where the shape states none (a hidden shape). The other
  launch parameters then follow the token rule's row with that block nearest in tokens (`_launch`).
- `value_transform` (`x3`, `x0.1` or `neg`): the token activations scaled by 3 or 0.1, or negated, before their MX
  fp8 quantization; the reference and the bound are computed on the same inputs. A hidden shape may carry it (the
  generality gate's value-distribution probe); no public shape does.

The inter dim stays padded to 128 (`dims`): production pads the checkpoint's intermediate to a multiple of 128 when it
loads the experts (DeepSeek-V4.1-Flash's 2304 split four ways is 576, run as 640: SGLang's AMD FP4 expert path pads
`w13`/`w2` with `fp4_k_align = 128` and passes `intermediate_pad`; vLLM's TP4 capture feeds stage 2 640-wide rows,
`fused_dynamic_mxfp8_quant_moe_sort` of [6 x tokens, 640]), so a shape's `N` 576 is the 640-wide kernel production
runs (`shapes.production_dims` states it per shape)."""

import importlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

SERVED = Path(__file__).with_name("served-routing.json")
FP8 = torch.float8_e4m3fn
#: Each epilogue (the shape's `dtype`): production's `out_dtype` and whether the codes are in sorted-row order
#: (`v2_output_layout`).
EPILOGUES = {"bf16": ("bf16", False), "fp8": ("fp8", False), "fp8-sorted": ("fp8", True)}
#: The MX fp8 epilogue's scale: the e8m0 code of the 32 values' absolute maximum rounded to a power of two (a mantissa
#: of 1.5 or more rounds up), less this headroom, so the largest code stays below 1.5 x 2^8 < 448 (no value clips).
FP8_HEADROOM = 8
#: The fp8 rounding the bound allows beside the accumulation's: half an e4m3 step, at most 2^-4 of the value, and
#: half the subnormal step, 2^-10 of the scale, which is at most 2^-7 of the 32 values' largest magnitude.
QUANT_REL, QUANT_ABS = 2.0 ** -4, 2.0 ** -17
#: Bytes of fp4 expert weights a drawn shape may hold (E x 2N x K / 2); a drawn shape past it runs with fewer
#: experts. The served layers stay below it (DeepSeek-V4.1-Flash TP2: 2.27e9).
WEIGHT_BYTES_MAX = 4_000_000_000
SWIGLU_LIMIT = 10.0
SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_RMS = math.sqrt(sum(v * v for v in _FP4_VALUES) / 16)


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def dims(shape):
    """(M, E, topk, K, N, act) as the kernel runs them."""
    model = max(512, _up(shape["K"], 512))
    inter = max(128, _up(shape["N"], 128))
    topk = max(1, min(int(shape["topk"]), int(shape["E"])))
    experts = max(int(shape["E"]), topk)
    while experts > topk and experts * inter * model > WEIGHT_BYTES_MAX:
        experts -= 1
    return int(shape["M"]), experts, topk, model, inter, int(shape["act"])


#: Kimi-K3 / Kimi-K3.1-Pro's MoE layer at TP8 (K, N, E, topk), the one layer production runs Kimi's tiles with the
#: XCD swizzle on. The stock's XCD remap (kernels/mixed_moe_gemm_2stage_common.py, the same at aiter 285579b6 and
#: main) is a bijection only when the grid's workgroups are a multiple of 8: top-16 grids always are, and elsewhere
#: the last output tiles are never run (a draw of 8 experts, top 1, 1 token lost half its row on MI355X), so another
#: shape with Kimi's SiTUv2 runs Kimi's tiles without the swizzle.
KIMI_LAYER = (3584, 384, 896, 16)


def launch(shape):
    """The launch parameters production picks at this size (the captures' flydsl_moe_stage1 calls), and the routing
    block the routes are sorted in. The adapter's launch; `block_m` fixes the sorted layout. The XCD swizzle only
    where no tile of a block a routing can fill is lost to the stock's remap (`xcd_lost`)."""
    cfg = _launch(shape)
    if xcd_lost(shape, cfg):
        cfg["xcd_swizzle"] = 0
    return cfg


#: The routing blocks a shape may state (`block_m`): the tile M values aiter's stage-1 kernels sort routes in.
BLOCKS = (16, 32, 64, 128)


def _launch(shape):
    """The token rule (`_rule`), or where the shape states production's routing block (`block_m`), the rule's row
    with that block nearest in tokens (its tile parameters; the block itself is the shape's)."""
    cfg = _rule(shape)
    block = shape.get("block_m")
    if block is None or int(block) == cfg["block_m"]:
        return cfg
    block = int(block)
    if block not in BLOCKS:
        raise ValueError(f"block_m {block} is not one of {BLOCKS}")
    tokens = dims(shape)[0]
    rows = [(abs(probe - tokens), probe, _rule({**shape, "M": probe})) for probe in RULE_PROBES]
    rows = [item for item in rows if item[2]["block_m"] == block]
    if not rows:
        return {**cfg, "block_m": block}
    return dict(min(rows, key=lambda item: (item[0], item[1]))[2])


#: One token count inside each row of the token rule (`_rule`), for `_launch`'s nearest row with a stated block.
RULE_PROBES = (1, 12, 16, 100, 500, 1000, 1500, 3000, 8000, 12000)


def _rule(shape):
    tokens, experts, topk, model, inter, act = dims(shape)
    cfg = {"tile_k": 256, "k_wave": 1, "b_nt": 2, "xcd_swizzle": 0}
    if act == 2:  # Kimi-K3 / K3.1-Pro (verify 12-32 rows; graph-padded prefill)
        if tokens <= 16:
            cfg.update(block_m=32, tile_n=128, waves_per_eu=4,
                       xcd_swizzle=4 if (model, inter, experts, topk) == KIMI_LAYER else 0)
        elif tokens <= 512:
            cfg.update(block_m=32, tile_n=128, waves_per_eu=3)
        elif tokens <= 1024:
            cfg.update(block_m=32, tile_n=128, waves_per_eu=4)
        else:
            cfg.update(block_m=64, tile_n=128, waves_per_eu=2)
        return cfg
    if tokens <= 12:  # DeepSeek-V4.1-Flash (verify 6-96 rows, EXTEND 64-16384)
        cfg.update(block_m=32, tile_n=128, waves_per_eu=2)
    elif tokens <= 128:
        cfg.update(block_m=32, tile_n=64, k_wave=2, waves_per_eu=3)
    elif tokens <= 1024:
        cfg.update(block_m=32, tile_n=128, waves_per_eu=3 if tokens <= 512 else 4)
    elif tokens < 2048:
        cfg.update(block_m=64, tile_n=256, waves_per_eu=3)
    elif tokens < 4096:
        cfg.update(block_m=128, tile_n=256, waves_per_eu=1)
    elif tokens < 10240:
        cfg.update(block_m=128, tile_n=128, waves_per_eu=2, b_nt=0)
    else:
        cfg.update(block_m=64, tile_n=128, waves_per_eu=4, b_nt=0)
    return cfg


launch_for = launch


# ---- MX formats -------------------------------------------------------------------------------------------------


def e8m0_value(code, dtype=torch.float64):
    """2^(code - 127) of e8m0 bytes (code 255, NaN, is never made here)."""
    return torch.exp2(code.to(torch.int32).to(dtype) - 127.0)


def rceil_e8m0(amax, max_pos):
    """aiter's default MX scale rule (RoundUp / RCEIL): the e8m0 code of ceil_pow2(amax / max_pos); 127 for amax 0."""
    ratio = (amax.to(torch.float32) / max_pos).clamp_min(2.0 ** -126)
    mantissa, exponent = torch.frexp(ratio)
    exponent = exponent - (mantissa == 0.5).to(exponent.dtype)
    code = (exponent + 127).clamp(1, 254)
    return torch.where(amax > 0, code, torch.full_like(code, 127)).to(torch.uint8)


def quantize_mxfp8(x):
    """MX fp8 of fp32 rows [R, C] (C a multiple of 32): e4m3 codes and e8m0 scales [R, C / 32]."""
    rows, cols = x.shape
    blocks = x.reshape(rows, cols // 32, 32)
    code = rceil_e8m0(blocks.abs().amax(dim=-1), 448.0)
    scale = e8m0_value(code, torch.float32)
    q = (blocks / scale[..., None]).clamp(-448.0, 448.0).to(FP8)
    return q.reshape(rows, cols).contiguous(), code.contiguous()


def fp4_values(packed, dtype=torch.float64):
    """e2m1 codes, two per byte (low nibble first), as values: [..., C / 2] -> [..., C]."""
    table = torch.tensor(_FP4_VALUES, dtype=dtype, device=packed.device)
    lo, hi = (packed & 0xF).long(), (packed >> 4).long()
    return table[torch.stack((lo, hi), dim=-1).flatten(-2)]


# ---- aiter layouts --------------------------------------------------------------------------------------------


def shuffle_weight(w, gate_up):
    """aiter shuffle_weight(w, layout=(16, 16), is_guinterleave=True, gate_up) on fp4 bytes [E, N, K / 2]."""
    experts, rows, cols = w.shape
    k0 = cols // 64
    if gate_up:
        return w.view(experts, 2, rows // 32, 16, k0, 4, 16).permute(0, 2, 1, 4, 5, 3, 6).contiguous().view(experts, rows, cols)
    return w.view(experts, rows // 16, 16, k0, 4, 16).permute(0, 1, 3, 4, 2, 5).contiguous().view(experts, rows, cols)


def unshuffle_weight(w, gate_up):
    """The inverse of `shuffle_weight` on [E', N, K / 2] (any leading count of experts)."""
    experts, rows, cols = w.shape
    k0 = cols // 64
    if gate_up:
        return w.view(experts, rows // 32, 2, k0, 4, 16, 16).permute(0, 2, 1, 5, 3, 4, 6).contiguous().view(experts, rows, cols)
    return w.view(experts, rows // 16, k0, 4, 16, 16).permute(0, 1, 4, 2, 3, 5).contiguous().view(experts, rows, cols)


def shuffle_scale(scale, experts, gate_up):
    """aiter shuffle_scale(scale, experts, is_guinterleave=True, gate_up) on e8m0 bytes [E * N, K / 32], the K/32
    axis padded to a multiple of 8 with 127 (x1)."""
    rows, cols = scale.shape
    if cols % 8:
        padded = torch.full((rows, _up(cols, 8)), 127, dtype=scale.dtype, device=scale.device)
        padded[:, :cols] = scale
        scale, cols = padded, _up(cols, 8)
    n1 = rows // experts // 32
    k1 = cols // 8
    if gate_up:
        out = scale.view(experts, 2, n1, 16, k1, 2, 4).permute(0, 2, 4, 6, 3, 5, 1)
    else:
        out = scale.view(experts, n1, 2, 16, k1, 2, 4).permute(0, 1, 4, 6, 3, 5, 2)
    return out.contiguous().view(rows, cols)


def unshuffle_scale(scale, experts, gate_up):
    """The inverse of `shuffle_scale` (padding kept) on [E' * N, padded K / 32]."""
    rows, cols = scale.shape
    n1, k1 = rows // experts // 32, cols // 8
    if gate_up:
        out = scale.view(experts, n1, k1, 4, 16, 2, 2).permute(0, 6, 1, 4, 2, 5, 3)
    else:
        out = scale.view(experts, n1, k1, 4, 16, 2, 2).permute(0, 1, 6, 4, 2, 5, 3)
    return out.contiguous().view(rows, cols)


def tile_scales(dense):
    """The routed-row tile layout of e8m0 scales [R, C] (R a multiple of 32, C of 8): byte (r, c) at
    aiter::mx_scale_shuffle_idx(C, r, c), as mxfp4_moe_sort_fwd and the stage-1 epilogue write it."""
    rows, cols = dense.shape
    return dense.view(rows // 32, 2, 16, cols // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).contiguous().view(rows, cols)


def untile_scales(tiled):
    rows, cols = tiled.shape
    return tiled.view(rows // 32, cols // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).contiguous().view(rows, cols)


def sort_routes(topk_ids, topk_weights, experts, block):
    """moe_sorting's buffers (aiter's torch reference, block-aligned capacity): rows of each expert in token order,
    each expert padded to whole blocks; ids pack `slot << 24 | token`, padding `topk << 24 | M`; one expert id per
    block (-1 past the used ones); `num_valid` = [rows in used blocks, M]."""
    tokens, topk = topk_ids.shape
    device = topk_ids.device
    flat = topk_ids.reshape(-1).long()
    token = torch.arange(tokens, device=device).repeat_interleave(topk)
    slot = torch.arange(topk, device=device).repeat(tokens)
    counts = torch.bincount(flat, minlength=experts)
    padded = (counts + block - 1) // block * block
    start = torch.cumsum(padded, 0) - padded
    order = torch.argsort(flat * tokens + token)
    expert = flat[order]
    dest = start[expert] + torch.arange(expert.numel(), device=device) - (torch.cumsum(counts, 0) - counts)[expert]
    size = _up(tokens * topk + experts * block - topk, block)
    ids = torch.full((size,), (topk << 24) | tokens, dtype=torch.int32, device=device)
    ids[dest] = ((slot[order] << 24) | token[order]).to(torch.int32)
    weights = torch.zeros(size, dtype=torch.float32, device=device)
    weights[dest] = topk_weights.reshape(-1)[order].float()
    expert_ids = torch.full((size // block,), -1, dtype=torch.int32, device=device)
    owners = torch.repeat_interleave(torch.arange(experts, device=device), padded // block)
    expert_ids[: owners.numel()] = owners.to(torch.int32)
    valid = torch.tensor([int(padded.sum()), tokens], dtype=torch.int32, device=device)
    return ids, weights, expert_ids, valid


def sorted_scales(per_row, ids, valid, tokens, topk_rows):
    """mxfp4_moe_sort_fwd: the e8m0 scales of each valid sorted row (of its token, or of its (token, slot) when the
    scales are per route), zero elsewhere, in the routed-row tile layout; rows padded to 32, columns to 8."""
    rows = _up(ids.numel(), 32)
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


#: A shape's optional `value_transform`: the activations' factor before quantization (a hidden-shape probe of the
#: value distribution; no public shape states one).
VALUE_TRANSFORMS = {"x3": 3.0, "x0.1": 0.1, "neg": -1.0}


def transformed(values, shape):
    """`values` under the shape's `value_transform` (unchanged without one)."""
    name = shape.get("value_transform")
    if name is None:
        return values
    if name not in VALUE_TRANSFORMS:
        raise ValueError(f"unknown value_transform {name!r}; one of {sorted(VALUE_TRANSFORMS)}")
    return values * VALUE_TRANSFORMS[name]


def routing(tokens, experts, topk, distribution, generator, device):
    """Top-k experts per token: distinct, uniform over the routed experts (`signed_spread`) or skewed toward a few
    (`structured`: popularity 1 / rank over a random order); with E odd and topk > 1 the last slot is the fused
    shared expert E-1 with weight 1. Weights of the routed slots are positive and sum to 1. A stable sort, not
    torch.topk: the worker and the oracle draw the inputs in separate processes, and topk on the GPU orders tied
    scores differently from call to call."""
    shared = experts % 2 == 1 and topk > 1
    routed, pick = experts - shared, topk - shared
    score = torch.rand((tokens, routed), generator=generator, device=device)
    if distribution == "structured":
        popularity = 1.0 / torch.arange(1, routed + 1, device=device, dtype=torch.float32)
        popularity = popularity[torch.randperm(routed, generator=generator, device=device)]
        score = score.log() / popularity  # Efraimidis-Spirakis keys: top-k is a weighted draw without replacement
    ids = torch.sort(score, dim=1, descending=True, stable=True).indices[:, :pick].contiguous()
    weights = torch.softmax(torch.rand((tokens, pick), generator=generator, device=device), dim=1)
    if shared:
        ids = torch.cat((ids, torch.full((tokens, 1), experts - 1, dtype=ids.dtype, device=device)), dim=1)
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
    to 64x), j ~ U{-1, 0, 1} per block. Made directly as codes, never as floats: 4.5 GB of fp32 per call would not
    fit the oracle's budget."""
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
    """Rows of the sorted buffers (`sort_routes`): every route plus each expert's padding to whole blocks."""
    tokens, experts, topk, _, _, _ = dims(shape)
    block = launch(shape)["block_m"]
    return _up(tokens * topk + experts * block - topk, block)


#: The XCDs aiter's stage-1 remap (kernels/mixed_moe_gemm_2stage_common.py, `xcd_swizzle > 0`) spreads workgroups
#: over, and the most M blocks grid.y takes before persist_m grows (moe_kernels.resolve_flydsl_grid_y_persist_m).
XCDS, GRID_Y_MAX = 8, 65535


def xcd_grid(shape, cfg):
    """(grid_x, grid_y, persist_m) the stock kernel launches with `cfg` at `shape`, as aiter's flydsl_moe_stage1
    sizes it (moe_kernels: grid_y = min(dense M blocks, the sorted buffer's blocks), persist_m keeping grid_y under
    HIP's limit; the kernel: grid_x from the gate/up width and tile_n)."""
    tokens, experts, topk = dims(shape)[:3]
    inter = dims(shape)[4]
    block = cfg["block_m"]
    rows = _up(tokens * topk + experts * block - topk, block)  # sorted_rows(shape)
    grid_y = min(min(tokens * topk * block, rows) // block, rows // block)
    persist_m = max(1, -(-grid_y // GRID_Y_MAX))
    tile_n = cfg["tile_n"]
    grid_x = -(-(2 * inter) // tile_n)  # gate and up interleaved: the kernel's grid_x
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
    tokens, _, topk, _, inter, _ = dims(shape)
    quant, by_row = epilogue(shape)
    if quant == "bf16":
        return {"out": ((tokens, topk, inter), torch.bfloat16)}
    rows = sorted_rows(shape)
    lead = (rows,) if by_row else (tokens, topk)
    # The scales are the buffer flydsl_moe_stage1 allocates: rows padded to 256, the N/32 groups to 8.
    return {"out": ((*lead, inter), FP8), "out_scale": ((_up(rows, 256), _up(inter // 32, 8)), torch.uint8)}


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
    tokens, experts, topk, model, inter, _ = dims(shape)
    block = launch(shape)["block_m"]
    generator = torch.Generator(device=device).manual_seed(seed)
    if shape.get("routing"):
        topk_ids, topk_weights = served_routing(shape["routing"], tokens, experts, topk, generator, device)
    else:
        topk_ids, topk_weights = routing(tokens, experts, topk, distribution, generator, device)
    a, a_scale = quantize_mxfp8(transformed(_values((tokens, model), distribution, generator, device), shape))
    w1, w1_scale = experts_mxfp4(experts, 2 * inter, model, generator, device)
    # The sort and every gather by route run on the host, as the a4w4 tasks do: torch picks its GPU index kernel by
    # index size, so a shape's input build could launch a kernel no build before the evaluator's fence ran (a foreign
    # kernel outside every call window: seen on production's side in its first MI355X calibration). Same values.
    ids, _, expert_ids, valid = sort_routes(topk_ids.cpu(), topk_weights.cpu(), experts, block)
    return {
        "a": a,
        "a1_scale": sorted_scales(a_scale.cpu(), ids, valid, tokens, 1).to(device),
        "w1": shuffle_weight(w1, gate_up=True),
        "w1_scale": shuffle_scale(w1_scale, experts, gate_up=True),
        "sorted_token_ids": ids.to(device),
        "sorted_expert_ids": expert_ids.to(device),
        "num_valid_ids": valid.to(device),
        "a_scale_tokens": a_scale,
        "topk_ids": topk_ids,
    }


# ---- reference ---------------------------------------------------------------------------------------------------


def _tokens(inputs, shape, dtype):
    tokens, _, _, model, _, _ = dims(shape)
    a = inputs["a"].to(torch.float32).to(dtype).view(tokens, model // 32, 32)
    return (a * e8m0_value(inputs["a_scale_tokens"], dtype)[..., None]).view(tokens, model)


def activation(g, u, act):
    if act == 1:
        return F.silu(g.clamp(max=SWIGLU_LIMIT)) * u.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    return SITU_BETA * torch.tanh(g / SITU_BETA) * torch.sigmoid(g) * (SITU_LINEAR_BETA * torch.tanh(u / SITU_LINEAR_BETA))


def _activation_slopes(g, u, act):
    """|d act / d g| and |d act / d u|, the clamp's kinks ignored (an upper bound near them)."""
    if act == 1:
        gc, uc = g.clamp(max=SWIGLU_LIMIT), u.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        sig = torch.sigmoid(gc)
        return (sig * (1 + gc * (1 - sig)) * uc).abs(), F.silu(gc).abs()
    sig, tg = torch.sigmoid(g), torch.tanh(g / SITU_BETA)
    left = SITU_BETA * tg * sig
    right = SITU_LINEAR_BETA * torch.tanh(u / SITU_LINEAR_BETA)
    dg = ((1 - tg * tg) * sig + SITU_BETA * tg * sig * (1 - sig)) * right
    du = left * (1 - torch.tanh(u / SITU_LINEAR_BETA) ** 2)
    return dg.abs(), du.abs()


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
    _, _, _, model, inter, _ = dims(shape)
    rows, count = 2 * inter, len(chosen)
    index = torch.tensor(chosen, dtype=torch.long, device=inputs["w1"].device)
    codes = unshuffle_weight(inputs["w1"].index_select(0, index), gate_up=True)
    scale_rows = (index[:, None] * rows + torch.arange(rows, device=index.device)).flatten()
    scale = unshuffle_scale(inputs["w1_scale"].index_select(0, scale_rows), count, gate_up=True)[:, : model // 32]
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


def _stage1(inputs, shape, dtype, scales=False):
    """Per routed expert, ascending, the products `a[token] @ W1[expert].T` (and with `scales` their RMS sizes); the
    activation and its slopes run on a group of experts' routes at once, element by element, the same values."""
    tokens, _, topk, model, inter, act = dims(shape)
    a = _tokens(inputs, shape, dtype)
    groups, token, slot = _by_expert(inputs["topk_ids"].long())
    out = torch.zeros((tokens, topk, inter), dtype=dtype, device=a.device)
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
    """Each route's sorted row (the row its scales are stored at), -1 where no row holds it."""
    tokens, _, topk, _, _, _ = dims(shape)
    rows = _route_rows(inputs, shape)
    keep = rows >= 0
    out = torch.full((tokens * topk,), -1, dtype=torch.long, device=rows.device)
    out[rows[keep]] = torch.arange(rows.numel(), device=rows.device)[keep]
    return out


def _laid_out(values, inputs, shape):
    """Token-order values `[M, topk, N]` in the epilogue's layout: `[rows, N]` by sorted row for `fp8-sorted`, NaN at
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
    plus the output format's own rounding: the bf16 smallest subnormal, or for an MX fp8 epilogue q times its
    rounding (QUANT_REL |out| + QUANT_ABS times the 32 values' largest magnitude), `tolerance` then {"t", "q"}.
    The RMS floor admits the activation's tails an fp32 epilogue rounds to zero (silu(-90) is 1e-37, which no
    fp32 exp reaches), and is far below any element's own scale. 1 where the reference is NaN (a padding row of the
    sorted layout, which the comparison skips)."""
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


# ---- the MX fp8 epilogue ---------------------------------------------------------------------------------------


#: The outputs `decode` turns into values, and the scales it reads beside them (dumped whole even when the codes are
#: sampled).
DECODED_OUTPUTS = ("out",)
WHOLE_OUTPUTS = ("out_scale",)


def decode(name, stored, index, outputs, inputs, shape):
    """The values an MX fp8 epilogue wrote: each e4m3 code times the e8m0 scale of its sorted row and 32-value group
    (`out_scale`, the routed-row tile layout), as production's stage 2 reads them; whole (`index` None, in the
    output's shape) or at the sampled flat positions. A padding row of the sorted layout decodes to NaN, as the
    reference states it. A bf16 epilogue's output is its values."""
    quant, by_row = epilogue(shape)
    if quant == "bf16":
        return stored, index
    inter = dims(shape)[4]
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
    if index is None:
        values = stored.to(device).reshape(-1, inter).to(torch.float64)
        code = scales[row.clamp(min=0)][:, : inter // 32]
        values = (values.view(-1, inter // 32, 32) * e8m0_value(code)[..., None]).view(-1, inter)
        values = torch.where(has[:, None], values, nan)
        return values.view(output_specs(shape)["out"][0]), None
    flat = index.to(device).long()
    lead, col = flat // inter, flat % inter
    values = stored.to(device).to(torch.float64) * e8m0_value(scales[row[lead].clamp(min=0), col // 32])
    return torch.where(has[lead], values, nan), flat


def mx_scale_code(amax, headroom):
    """The epilogue's e8m0 code of 32 values' largest magnitude: its float32 exponent after rounding the mantissa to
    a power of two (1.5 and up rounds up), less `headroom`, at least 0."""
    bits = amax.to(torch.float32).contiguous().view(torch.int32)
    exponent = ((bits + 0x400000) & 0x7F800000) >> 23
    return (exponent - headroom).clamp(min=0).to(torch.uint8)


def torch_eager(inputs, outputs, shape):
    quant, by_row = epilogue(shape)
    got = _stage1(inputs, shape, torch.float32)
    if quant == "bf16":
        outputs["out"].copy_(got)
        return
    inter = got.shape[-1]
    laid = _laid_out(got, inputs, shape).reshape(-1, inter // 32, 32)
    has = (_route_rows(inputs, shape) >= 0) if by_row else torch.ones(laid.shape[0], dtype=torch.bool,
                                                                       device=laid.device)
    row = torch.arange(laid.shape[0], device=laid.device) if by_row else _row_of_route(inputs, shape)
    code = mx_scale_code(laid.abs().nan_to_num(0.0).amax(-1), FP8_HEADROOM)
    codes = (laid.nan_to_num(0.0) * torch.exp2(127.0 - code.float())[..., None]).to(FP8).reshape(-1, inter)
    outputs["out"].view(torch.uint8).view(-1, inter)[has] = codes.view(torch.uint8)[has]
    dense = torch.zeros((outputs["out_scale"].shape[0], outputs["out_scale"].shape[1]), dtype=torch.uint8,
                        device=laid.device)
    dense[row[has], : inter // 32] = code[has]
    outputs["out_scale"].copy_(tile_scales(dense))


# ---- adapter -----------------------------------------------------------------------------------------------------


#: The launch keywords a production baseline may set: every launch keyword but the routing
#: block, which fixes the sorted layout the inputs are made in, plus the copy mode.
LAUNCH_KEYS = ("tile_n", "tile_k", "k_wave", "waves_per_eu", "b_nt", "xcd_swizzle", "use_async_copy")

#: The compile-time keys, (K, N, E, topk, act, dtype, block_m, tile_n, k_wave, waves_per_eu, b_nt, xcd_swizzle) with
#: tile_k 256 and gate_mode interleave, whose compiled K loop leaves an A copy (an LDS DMA) in flight at a barrier, the
#: pattern of the stage-1 race (aiter 98237ce4's kernel raced so in DeepSeek-V4.1-Flash serving): the stock copies A
#: synchronously there and a launch may not ask for the asynchronous copy. None at aiter 7a8a0a37 on the pinned FlyDSL
#: release (gfx950): its K loop waits for the copy before the half-step barrier, and the ISA of every key the task
#: reaches (each timed and held-out shape at the stock's launch, each baseline launch, 72 keys) has no barrier with an
#: A copy in flight, where aiter 98237ce4's had it in 46.
ASYNC_UNSAFE = frozenset()


def async_key(shape, cfg):
    """The compile-time key ASYNC_UNSAFE is keyed on, of a launch `cfg` (`launch`'s keys) at `shape`."""
    _, experts, topk, model, inter, act = dims(shape)
    return (model, inter, experts, topk, act, shape["dtype"], cfg["block_m"], cfg["tile_n"], cfg["k_wave"],
            cfg["waves_per_eu"], cfg["b_nt"], cfg["xcd_swizzle"])


#: Where the stock's entry is: aiter's file ported into FlyDSL's tree (stock patch aiter-flydsl-7a8a0a37), and where
#: production's own copy is in an external environment at a configuration's pin (the own-pin external).
STOCK, PRODUCTION = "kernels.aiter", "aiter.ops.flydsl"


def prepare(shape, inputs, outputs, launch=None, package=STOCK):
    """The stock entry (`package`'s: the tree's, or production's own for the own-pin external) with the launch
    `launch(shape)` picks, or with a production baseline's `launch` (its keys in LAUNCH_KEYS; `block_m`, when given,
    must be the stock's, since the inputs are sorted in it). The A copy is asynchronous, as production's, but on a
    schedule in ASYNC_UNSAFE, where it is synchronous and a baseline's `use_async_copy` may not be true."""
    flydsl_moe_stage1 = importlib.import_module(f"{package}.moe_kernels").flydsl_moe_stage1

    _, _, topk, _, _, act = dims(shape)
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
        "topk": topk, "tile_m": cfg["block_m"], "tile_n": cfg["tile_n"], "tile_k": cfg["tile_k"],
        "a_dtype": "fp8", "b_dtype": "fp4", "out_dtype": quant, "gate_mode": "interleave",
        # Production passes use_async_copy=True everywhere; the stock does too, but where the whole compile-time key
        # compiles to the stage-1 race's pattern (an A DMA in flight at a barrier; ASYNC_UNSAFE, empty at aiter
        # 7a8a0a37).
        "use_async_copy": safe if requested is None else bool(requested), "k_batch": 1, "k_wave": cfg["k_wave"],
        "waves_per_eu": cfg["waves_per_eu"], "b_nt": cfg["b_nt"], "xcd_swizzle": cfg["xcd_swizzle"],
        "v2_output_layout": by_row,
    }
    if act == 1:
        kwargs.update(act="silu", swiglu_limit=SWIGLU_LIMIT)
    else:
        kwargs.update(act="situv2", situ_beta=SITU_BETA, situ_linear_beta=SITU_LINEAR_BETA)
    return flydsl_moe_stage1, kwargs


def run(launch_, inputs, outputs, shape):
    """One call; an MX epilogue's scales are the buffer the entry allocates and returns beside the codes."""
    entry, kwargs = launch_
    got = entry(
        inputs["a"], inputs["w1"], inputs["sorted_token_ids"], inputs["sorted_expert_ids"], inputs["num_valid_ids"],
        outputs["out"], w1_scale=inputs["w1_scale"], a1_scale=inputs["a1_scale"], **kwargs,
    )
    if kwargs["out_dtype"] != "bf16":
        outputs["out_scale"] = got[1].view(torch.uint8)


# ---- external: production's opus stage 1 ------------------------------------------------------------------------


def external_aiter_opus_stage1(shape, inputs, outputs, kernel):
    """What production runs for stage 1 where the configuration's tuned row names an opus a8w4 kernel (`kernel`, the
    row's kernelName1, e.g. `opus_moe1_afp8_wfp4_bf16_t32x384_pair_kw7_m3_fp8`): aiter's `opus_moe_stage1_a8w4_fwd`
    with that name, on the same MX fp8 tokens and routed-row tile scales, MX fp4 experts and sorted routes as the stock,
    writing production's MX fp8 epilogue (token order, or sorted rows where the shape's `dtype` says so) with its
    scales; DeepSeek-V4's clamped SiLU. Its routing block (the name's tile M) must be the task's, in which the inputs
    are sorted. The aiter is the external environment's, at the configuration's pin."""
    import re

    from aiter import ActivationType
    from aiter.ops.opus.moe_stage1_a8w4 import opus_moe_stage1_a8w4_fwd

    tokens, _, topk, _, _, act = dims(shape)
    quant, by_row = epilogue(shape)
    block = int(re.search(r"_t(\d+)x", kernel).group(1))
    if quant != "fp8" or act != 1:
        raise ValueError("the opus a8w4 stage 1 writes MX fp8 after DeepSeek-V4's SiLU")
    if block != launch(shape)["block_m"]:
        raise ValueError(f"{kernel} sorts routes in blocks of {block}; the record's inputs are sorted in "
                         f"{launch(shape)['block_m']}")
    import aiter

    fp4, e8m0 = getattr(aiter.dtypes, "fp4x2", torch.uint8), getattr(aiter.dtypes, "fp8_e8m0", torch.uint8)

    def call(inputs, outputs):
        _, scale = opus_moe_stage1_a8w4_fwd(
            inputs["a"], inputs["w1"].view(fp4), inputs["a1_scale"].view(e8m0), inputs["w1_scale"].view(e8m0),
            inputs["sorted_token_ids"], inputs["sorted_expert_ids"], inputs["num_valid_ids"], topk=topk,
            inter_dim_pad=0, block_m=block, kernelName=kernel, activation=ActivationType.Silu.value,
            out=outputs["out"], output_sorted=by_row, swiglu_limit=SWIGLU_LIMIT)
        outputs["out_scale"] = scale.view(torch.uint8)

    return call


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
