"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): MXFP4 MoE stage 2 (`flydsl_moe_stage2`), MX fp4 routed rows x
MX fp4 down experts (a4w4).

`out[t, :] = sum_s w[t, s] * dequant(a2[t, s]) @ dequant(W2[e])^T` over the routes `(t, s)` this rank runs, `e` the
route's expert, accumulated into the token's row.

The stock is aiter's `aiter/ops/flydsl/moe_kernels.py::flydsl_moe_stage2` (kernel `kernels/mixed_moe_gemm_2stage.py`)
with `a_dtype="fp4"`, in FlyDSL's tree as `kernels/aiter/moe_kernels.py` (stock patch aiter-flydsl-7a8a0a37), which
serves stage 2 of GLM-5.3 MXFP4 at TP4 EP4 in every verify step and prefill graph (893K calls in the capture, target
and draft model), of Qwen3.5-397B MXFP4 at TP4 in prefill and its larger verify steps, and of Qwen3.8-Flash-Next MXFP4
in every step, under SGLang (InferenceX's MI355X AgentX recipes). GLM-5.3's eager prefill and every Qwen3.5 TP2 step
run `mxfp4_moe_gemm2` instead (`aiter.moe-gemm2-a4w4`). Inputs are made in the layouts production feeds it, in plain
torch: the routed rows are MX fp4 (e2m1, two codes a byte, one e8m0 scale per 32 values) in token order `[M, topk, N /
2]`, as the stage-1 epilogue or `fused_dynamic_mxfp4_quant_moe_sort` writes them, with their scales in the routed-row
tile layout (rows padded to 256); experts are MX fp4 shuffled as SGLang's Quark MoE loader shuffles them on gfx950
(`shuffle_weight(w, (16, 16))`, scales `e8m0_shuffle`); routes are sorted in `moe_sorting`'s format with their
weights, with an expert mask on an EP rank. The reference dequantizes exactly those codes and scales and computes in
fp64.

EP (`ep` > 1): one rank's view, as `aiter.moe-stage1-a4w4` states it; the rows of routes another rank runs hold
codes this rank never reads.

The mode is `atomic`, production's: each route adds its weighted row into a zeroed bf16 output, so the order of the
additions is free and each addition rounds (the bound's error scale covers it). The adapter zeroes the output
inside the call (a fill), where production's sort kernel zeroes it.

Trusted task layer: shapes and inputs, the fp64 reference, the PyTorch-eager baseline, the adapter that calls
the entry point of the tree under test and the element-wise bound. Loaded by path by the worker and the oracle.

Shape keys (the layer's, as the stage-1 task states them): `M` tokens, `E` this rank's experts (the shared one, the
last, included), `topk` slots a token routes (the shared slot, the last, included), `ep` EP ranks, `K` model dim (the
output width; a multiple of 128), `N` inter dim (the reduction; a multiple of 256), `dtype` (the output).
A timed shape may name a served routing profile (`routing`, in `served-routing.json`: `<capture>/prefill/<index>` or
`<capture>.w<rows>/decode/<requests>`): its tokens' routed experts then carry the profile's loads over the model's
`(E - 1) * ep` routed experts, the shared expert last (`served_routing`).
"""

import importlib
import json
import math
from pathlib import Path

import torch

#: Served routing profiles, fitted to production's captures' MoE load: the entries the task's timed shapes name
#: (`routing`), as the stage-1 tasks and the a8w4 stages read them.
SERVED = Path(__file__).with_name("served-routing.json")

OUT = {"bf16": torch.bfloat16}
#: Bytes of fp4 expert weights a drawn shape may hold (E x K x N / 2); a drawn shape past it runs with fewer experts.
WEIGHT_BYTES_MAX = 4_000_000_000
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_RMS = math.sqrt(sum(v * v for v in _FP4_VALUES) / 16)
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def dims(shape):
    """(M, E, topk, ep, K, N) as the kernel runs them."""
    model = max(128, _up(shape["K"], 128))
    inter = max(256, _up(shape["N"], 256))
    ep = max(1, int(shape.get("ep", 1)))
    experts = max(2, int(shape["E"]))
    topk = max(2, min(int(shape["topk"]), (experts - 1) * ep + 1))
    while experts > 2 and experts * model * inter // 2 > WEIGHT_BYTES_MAX:
        experts -= 1
    topk = min(topk, (experts - 1) * ep + 1)
    return int(shape["M"]), experts, topk, ep, model, inter


#: The routing block production sorts this layer's routes in (stage 1's tile_m, the captures' flydsl_moe_stage2
#: calls), by aiter's padded token count: (largest padded M, block_m). GLM-5.3 TP4 EP4's own; any other layer takes
#: `_DEFAULT`, what Qwen3.5 TP4 and Qwen3.8-Flash-Next ran in every bucket.
_BLOCKS = {(6144, 2048, 65, 9, 4): ((1024, 32), (2048, 64), (8192, 128), (16384, 64), (1 << 30, 128))}
_DEFAULT = ((1024, 32), (2048, 64), (8192, 128), (1 << 30, 64))


def padded_m(tokens):
    """aiter's `get_padded_M` below 32,768 tokens: the next power of two."""
    return 1 << max(0, math.ceil(math.log2(max(1, tokens))))


def launch(shape):
    """Production's launch parameters at this size: the routing block (which fixes the sorted layout) and the stage-2
    tile, 128 x 256 with b_nt 2 at block 32 and 0 above, as every captured call ran. The adapter's launch; the block
    fixes the sorted layout."""
    tokens, experts, topk, ep, model, inter = dims(shape)
    for top, block in _BLOCKS.get((model, inter, experts, topk, ep), _DEFAULT):
        if padded_m(tokens) <= top:
            break
    return {"block_m": block, "tile_n": 128, "tile_k": 256, "b_nt": 2 if block == 32 else 0}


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


def output_specs(shape):
    tokens, _, _, _, model, _ = dims(shape)
    return {"out": ((tokens, model), OUT[shape["dtype"]])}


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
    a2, a2_scale = quantize_mxfp4(_values((tokens * topk, inter), distribution, generator, device))
    w2, w2_scale = experts_mxfp4(experts, model, inter, generator, device)
    # The sort and every gather by route run on the host: on an EP rank the count of local routes changes with the
    # seed, and torch picks a GPU index kernel by index size, so a call's inputs could launch a kernel the evaluator
    # never ran before its fence (a foreign kernel outside every call window).
    ids, weights, expert_ids, valid = sort_routes(topk_ids.cpu(), topk_weights.cpu(), experts, ep, block)
    return {
        "inter_states": a2.view(tokens, topk, inter // 2),
        "a2_scale": sorted_scales(a2_scale.cpu(), ids, valid, tokens, topk, rows_to=256).to(device),
        "w2": shuffle_weight(w2),
        "w2_scale": e8m0_shuffle(w2_scale),
        "sorted_token_ids": ids.to(device),
        "sorted_weights": weights.to(device),
        "sorted_expert_ids": expert_ids.to(device),
        "num_valid_ids": valid.to(device),
        "a2_scale_routes": a2_scale,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
    }


# ---- reference ---------------------------------------------------------------------------------------------------


def _expert_w2(inputs, shape, expert, dtype):
    """Dequantized W2[expert] [K, N] from the shuffled codes and scales."""
    _, _, _, _, model, inter = dims(shape)
    codes = unshuffle_weight(inputs["w2"][expert : expert + 1])[0]
    scale = untile_scales(inputs["w2_scale"][expert * model : (expert + 1) * model])[:, : inter // 32]
    return (fp4_values(codes, dtype).view(model, inter // 32, 32) * e8m0_value(scale, dtype)[..., None]).view(model, inter)


def _routes(inputs, shape, dtype):
    tokens, _, topk, _, _, inter = dims(shape)
    a2 = fp4_values(inputs["inter_states"].reshape(tokens * topk, inter // 2), dtype).view(tokens * topk, inter // 32, 32)
    return (a2 * e8m0_value(inputs["a2_scale_routes"], dtype)[..., None]).view(tokens, topk, inter)


def _stage2(inputs, shape, dtype, scales=False):
    tokens, experts, _, ep, model, _ = dims(shape)
    a2 = _routes(inputs, shape, dtype)
    local = local_experts(inputs["topk_ids"], experts, ep)
    w = inputs["topk_weights"].to(dtype)
    out = torch.zeros((tokens, model), dtype=dtype, device=a2.device)
    spread = torch.zeros_like(out) if scales else None
    for expert in torch.unique(local[local >= 0]).tolist():
        token, slot = torch.where(local == expert)
        weight = _expert_w2(inputs, shape, expert, dtype)
        rows = a2[token, slot]
        out.index_add_(0, token, (rows @ weight.T) * w[token, slot, None])
        if scales:
            spread.index_add_(0, token, ((rows * rows) @ (weight * weight).T) * w[token, slot, None] ** 2)
    return (out, spread.sqrt()) if scales else out


#: The last reference's error scales, keyed by its inputs: the oracle asks for `bound` right after `reference`.
_SPREAD = {}


def reference(inputs, shape):
    out, spread = _stage2(inputs, shape, torch.float64, scales=True)
    _SPREAD.clear()
    _SPREAD[id(inputs["inter_states"])] = spread
    return {"out": out}


def scale(name, ref, inputs, shape):
    """Each output element's error scale sqrt(sum_s w_s^2 sum_k (a_sk W_k)^2) over its routes: the size of the sum
    for zero-mean operands, and what its accumulation's error grows with, in fp32 or in the output's atomics."""
    spread = _SPREAD.get(id(inputs["inter_states"]))
    return spread if spread is not None else _stage2(inputs, shape, torch.float64, scales=True)[1]


#: The error scale's weight beside |out| in the bound: the bf16 atomics round partial sums at the scale of the routes'
#: products (the stage-2 constant, an output ulp of 2^-7 at that scale).
SCALE_WEIGHT = 7.68


def bound(name, ref, tolerance, inputs, shape):
    """t (|out| + SCALE_WEIGHT scale) + the output dtype's smallest subnormal, t the production-set task.json
    `tolerance`, which covers the bf16 atomics' rounding of the partial sums."""
    out = torch.finfo(output_specs(shape)[name][1])
    return float(tolerance) * (ref.abs() + SCALE_WEIGHT * scale(name, ref, inputs, shape)) + out.tiny * out.eps


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_stage2(inputs, shape, torch.float32))


# ---- adapter -----------------------------------------------------------------------------------------------------


#: Where the stock's entry is: aiter's file ported into FlyDSL's tree (stock patch aiter-flydsl-7a8a0a37), and where
#: production's own copy is in an external environment at a configuration's pin (the own-pin external).
STOCK, PRODUCTION = "kernels.aiter", "aiter.ops.flydsl"


def prepare(shape, inputs, outputs, package=STOCK):
    """The stock entry (`package`'s: the tree's, or production's own for the own-pin external) with the task's
    launch table."""
    flydsl_moe_stage2 = importlib.import_module(f"{package}.moe_kernels").flydsl_moe_stage2

    _, _, topk, _, _, _ = dims(shape)
    cfg = launch(shape)
    kwargs = {
        "topk": topk, "tile_m": cfg["block_m"], "tile_n": cfg["tile_n"], "tile_k": cfg["tile_k"], "a_dtype": "fp4",
        "b_dtype": "fp4", "out_dtype": shape["dtype"], "mode": "atomic", "sort_block_m": 0, "persist": None,
        "waves_per_eu": None, "use_async_copy": False, "cu_num_mul": 1, "b_nt": cfg["b_nt"], "xcd_swizzle": 0,
    }
    # torch's views of the MX bytes (aiter.dtypes' own values: torch's dtype where it has one, else bytes)
    views = {"fp4": getattr(torch, "float4_e2m1fn_x2", torch.uint8),
             "e8m0": getattr(torch, "float8_e8m0fnu", torch.uint8)}
    return flydsl_moe_stage2, kwargs, views


def run(launch_, inputs, outputs, shape):
    entry, kwargs, views = launch_
    outputs["out"].zero_()
    entry(
        inputs["inter_states"].view(views["fp4"]), inputs["w2"].view(views["fp4"]), inputs["sorted_token_ids"],
        inputs["sorted_expert_ids"], inputs["num_valid_ids"], outputs["out"],
        w2_scale=inputs["w2_scale"].view(views["e8m0"]), a2_scale=inputs["a2_scale"].view(views["e8m0"]),
        sorted_weights=inputs["sorted_weights"], **kwargs,
    )


# ---- external: production's own kernel at the configuration's pin -----------------------------------------------


def external_aiter_own_pin(shape, inputs, outputs):
    """What production runs here: aiter's `flydsl_moe_stage2` as the configuration's own image carries it (the external
    environment's aiter and FlyDSL, at the configuration's pin; the stock is aiter 7a8a0a37's copy on the pinned
    FlyDSL release),
    through this task's own entry with its launch table (production's: the task takes no launch) on the same inputs
    and outputs."""
    made = prepare(shape, inputs, outputs, package=PRODUCTION)
    return lambda staged, outs: run(made, staged, outs, shape)
