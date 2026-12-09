"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): MXFP4 MoE stage 2 (`flydsl_moe_stage2`), MX fp4 routed rows x
MX fp4 down experts (a4w4).

`out[t, :] = sum_s w[t, s] * dequant(a2[t, s]) @ dequant(W2[e])^T` over the routes `(t, s)` this rank runs, `e` the
route's expert, accumulated into the token's row.

The stock is aiter's `aiter/ops/flydsl/moe_kernels.py::flydsl_moe_stage2` (kernel `kernels/mixed_moe_gemm_2stage.py`)
with `a_dtype="fp4"`, in FlyDSL's tree as `kernels/aiter/moe_kernels.py` (stock patch aiter-flydsl-7a8a0a37), which
serves stage 2 of GLM-5.3 MXFP4 at TP4 EP4 in every verify step and prefill graph (893K calls in the capture, target
and draft model), of Qwen3.5-397B MXFP4 at TP4 in prefill and its larger verify steps, and of Qwen3.8-Flash-Next MXFP4
in every step, under SGLang (InferenceX's MI355X AgentX recipes), and, for the models added on 12-04 (derived prefill
shapes), of Qwen4-35B-A3B under vLLM at TP1 (prefill chunks up to 16,384 tokens; its padded-8192 bucket runs the layout
stage 2 and a reduction instead), of MiniMax-M3.1-Flash's Quark checkpoint under the vLLM recipe (TP4, from 256 rows)
and of Muse Spark Open under vLLM's expert parallelism (TP8 EP8, each route its own row: `expand`), all at the
dispatcher's FlyDSL fallback tiles, and under SGLang's a4w4 prefill path (TP8 EP8 and TP4 EP4, from 256 rows,
`per_slot`) at its own launch. GLM-5.3's eager prefill and every Qwen3.5 TP2 step
run `mxfp4_moe_gemm2` instead (`aiter.moe-gemm2-a4w4`). Inputs are made in the layouts production feeds it, in plain
torch: the routed rows are MX fp4 (e2m1, two codes a byte, one e8m0 scale per 32 values) in token order `[M, topk, N /
2]`, as the stage-1 epilogue or `fused_dynamic_mxfp4_quant_moe_sort` writes them, with their scales in the routed-row
tile layout (rows padded to 256); experts are MX fp4 shuffled as SGLang's Quark MoE loader shuffles them on gfx950
(`shuffle_weight(w, (16, 16))`, scales `e8m0_shuffle`); routes are sorted in `moe_sorting`'s format with their
weights, with an expert mask on an EP rank. The reference dequantizes exactly those codes and scales and computes in
fp32.

EP (`ep` > 1): one rank's view, as `aiter.moe-stage1-a4w4` states it; the rows of routes another rank runs hold
codes this rank never reads.

The mode is `atomic`, production's: each route adds its weighted row into a zeroed bf16 output, so the order of the
additions is free and each addition rounds (the bound's error scale covers it). The adapter zeroes the output
inside the call (a fill), where production's sort kernel zeroes it.

Trusted task layer: shapes and inputs, the reference, the PyTorch-eager baseline, the adapter that calls
the entry point of the tree under test and the element-wise bound. Loaded by path by the worker and the oracle.

Shape keys (the layer's, as the stage-1 task states them): `M` tokens, `E` this rank's experts (the shared one, the
last, included), `topk` slots a token routes (the shared slot, the last, included), `ep` EP ranks, `K` model dim (the
output width; a multiple of 128), `N` inter dim (the reduction; a multiple of 256), `dtype` (the output), `shared` 0
where no shared expert is fused (every slot routed; absent: 1), and `expand` > 1 for vLLM's Muse expert-parallel rows
(each route its own row, `expand` rows a token, a sentinel expert no rank owns in every row's last slot; absent: 1),
as the stage-1 task states them, and `per_slot` 1 for Muse Spark Open's SGLang call (`return_per_slot=True`, no route
weights: every route's row `dequant(a2[t, s]) @ dequant(W2[e])^T` is written to `out[t, s, :]`, a bf16 `[M, topk, K]`
buffer, and not summed; tile 256 wide, b_nt 0, as rocm_muse_spark/mxfp4_moe.py's run_a4w4 launches it).
D11: the routes are the top-k of standard-normal router logits, never a recorded serving profile.
"""

import importlib
import math

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

OUT = {"bf16": torch.bfloat16}
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_RMS = math.sqrt(sum(v * v for v in _FP4_VALUES) / 16)
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def shared_of(shape):
    """1 where the shape's last expert is a shared expert in every token's last slot (the default), 0 where every
    expert is routed (`shared` 0)."""
    shared = int(shape.get("shared", 1))
    if shared not in (0, 1):
        raise ValueError(f"shared must be 0 or 1, not {shared}")
    return shared


def sentinel_of(shape):
    """(sentinel, expand): with `expand` > 1 (vLLM's Muse expert-parallel call) a token's routes take `expand`
    consecutive rows and every row's last slot is a sentinel expert no rank owns; (0, 1) by default."""
    expand = int(shape.get("expand", 1))
    sentinel = int(expand > 1)
    if expand < 1 or (sentinel and shared_of(shape)):
        raise ValueError(f"expand {expand}: rows with a sentinel slot need `shared` 0")
    return sentinel, expand


def model_experts(experts, ep, shared, sentinel=0):
    """The whole model's expert count: `E - shared` routed experts on each of `ep` ranks, plus the shared one, plus a
    sentinel."""
    return (experts - shared) * ep + shared + sentinel


def dims(shape):
    """(M, E, topk, ep, K, N) as the kernel runs them."""
    model = max(128, _up(shape["K"], 128))
    inter = max(256, _up(shape["N"], 256))
    ep = max(1, int(shape.get("ep", 1)))
    shared = shared_of(shape)
    sentinel, expand = sentinel_of(shape)
    experts = max(2, int(shape["E"]))
    topk = max(1 + shared + sentinel, min(int(shape["topk"]), model_experts(experts, ep, shared) + sentinel))
    topk = min(topk, model_experts(experts, ep, shared) + sentinel)
    if sentinel and (int(shape["M"]) % expand or expand * (topk - 1) > model_experts(experts, ep, shared)):
        raise ValueError(f"M {shape['M']} rows are not whole tokens of {expand} rows, or a token's routes outnumber "
                         f"the experts")
    return int(shape["M"]), experts, topk, ep, model, inter


#: The routing block production sorts this layer's routes in (stage 1's tile_m, the captures' flydsl_moe_stage2
#: calls), by aiter's padded token count: (largest padded M, block_m). GLM-5.3 TP4 EP4's own and Muse Spark Open's
#: SGLang path's; any other layer takes
#: `_DEFAULT`, what Qwen3.5 TP4 and Qwen3.8-Flash-Next ran in every bucket.
_BLOCKS = {(6144, 2048, 65, 9, 4): ((1024, 32), (2048, 64), (8192, 128), (16384, 64), (1 << 30, 128)),
           # Muse Spark Open under SGLang (run_a4w4: block 32 up to 1024 rows, else 64), TP8 EP8 and TP4 EP4
           (4096, 4096, 32, 8, 8): ((1024, 32), (1 << 30, 64)),
           (4096, 4096, 64, 8, 4): ((1024, 32), (1 << 30, 64))}
_DEFAULT = ((1024, 32), (2048, 64), (8192, 128), (1 << 30, 64))


def padded_m(tokens):
    """aiter's `get_padded_M` below 32,768 tokens: the next power of two."""
    return 1 << max(0, math.ceil(math.log2(max(1, tokens))))


def per_slot_of(shape):
    """1 where the call returns each route's row unweighted and unsummed (`return_per_slot`), else 0."""
    per_slot = int(shape.get("per_slot", 0))
    if per_slot not in (0, 1):
        raise ValueError(f"per_slot must be 0 or 1, not {per_slot}")
    return per_slot


def launch(shape):
    """Production's launch parameters at this size: the routing block (which fixes the sorted layout) and the stage-2
    tile, 128 x 256 with b_nt 2 at block 32 and 0 above, as every captured call ran. The adapter's launch; the block
    fixes the sorted layout."""
    tokens, experts, topk, ep, model, inter = dims(shape)
    for top, block in _BLOCKS.get((model, inter, experts, topk, ep), _DEFAULT):
        if padded_m(tokens) <= top:
            break
    if per_slot_of(shape):  # Muse's run_a4w4: tile 256 wide, flydsl_moe_stage2's default b_nt 0
        return {"block_m": block, "tile_n": 256, "tile_k": 256, "b_nt": 0}
    return {"block_m": block, "tile_n": 128, "tile_k": 256, "b_nt": 2 if block == 32 else 0}


# ---- MX formats -------------------------------------------------------------------------------------------------


def e8m0_value(code, dtype=None):
    dtype = REF if dtype is None else dtype
    """2^(code - 127) of e8m0 bytes (code 255, NaN, is never made here)."""
    return torch.exp2(code.to(torch.int32).to(dtype) - 127.0)


def rceil_e8m0(amax, max_pos):
    """The e8m0 code of ceil_pow2(amax / max_pos) (RCEIL: no value clips); 127 for amax 0."""
    ratio = (amax.to(torch.float32) / max_pos).clamp_min(2.0 ** -126)
    mantissa, exponent = torch.frexp(ratio)
    exponent = exponent - (mantissa == 0.5).to(exponent.dtype)
    code = (exponent + 127).clamp(1, 254)
    return torch.where(amax > 0, code, torch.full_like(code, 127)).to(torch.uint8)


def fp4_values(packed, dtype=None):
    dtype = REF if dtype is None else dtype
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


def local_experts(global_ids, experts, ep, shared=1):
    """Each route's expert on this rank (rank 0), -1 where another rank owns it."""
    routed = (experts - shared) * ep
    ids = global_ids.long()
    local = torch.where(ids < experts - shared, ids, torch.full_like(ids, -1))
    if not shared:
        return local
    return torch.where(ids == routed, torch.full_like(ids, experts - 1), local)


def sort_routes(global_ids, topk_weights, experts, ep, block, shared=1, sentinel=0):
    """moe_sorting's buffers on this rank (aiter's layout, with `expert_mask` when ep > 1): the routes of each local
    expert in token order, padded to whole blocks; ids pack `slot << 24 | token`, padding `topk << 24 | M`; one local
    expert id per block (-1 past the used ones); `num_valid` = [rows in used blocks, M]. The buffers are sized for
    the whole model's expert count, as production sizes them."""
    tokens, topk = global_ids.shape
    device = global_ids.device
    local = local_experts(global_ids, experts, ep, shared).reshape(-1)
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
    size = _up(tokens * topk + model_experts(experts, ep, shared, sentinel) * block - topk, block)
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


def _values(size, generator, device):
    """Token activations: one standard-normal draw (D11)."""
    return torch.randn(size, generator=generator, device=device, dtype=torch.float32)


def routing(tokens, experts, topk, ep, generator, device, shared=1, sentinel=0, expand=1):
    """Each token's `topk - 1` distinct routed experts of the model's `(E - 1) * ep`, the top-k of standard-normal
    router logits, and the shared expert in its last slot with weight 1; ids in the model's numbering (the shared
    expert is `(E - 1) * ep`). With `shared` 0, `topk` distinct routed experts of the model's `E * ep` and no shared
    slot; with `sentinel` 1, each token's routes are spread over `expand` consecutive rows of `topk - 1` routed
    experts plus the sentinel expert `E * ep` (weight 1) in the last slot. The routed weights are positive and sum to
    1. A stable sort, not torch.topk: the worker and the oracle draw the inputs in separate processes, and topk on
    the GPU orders tied scores differently from call to call (D11: randn router logits, no recorded profile)."""
    routed = (experts - shared) * ep
    if sentinel:
        owners, picks = tokens // expand, expand * (topk - 1)
        ids, _ = routing(owners, routed + 1, picks + 1, 1, generator, device, shared=1)
        ids = ids[:, :picks].reshape(tokens, topk - 1).long()
        weights = torch.softmax(torch.rand((tokens, topk - 1), generator=generator, device=device), dim=1)
        ids = torch.cat((ids, torch.full((tokens, 1), routed, dtype=ids.dtype, device=device)), dim=1)
        weights = torch.cat((weights, torch.ones((tokens, 1), device=device)), dim=1)
        return ids.to(torch.int32), weights.float()
    score = torch.randn((tokens, routed), generator=generator, device=device)
    ids = torch.sort(score, dim=1, descending=True, stable=True).indices[:, : topk - shared].contiguous()
    weights = torch.softmax(torch.rand((tokens, topk - shared), generator=generator, device=device), dim=1)
    if shared:
        ids = torch.cat((ids, torch.full((tokens, 1), routed, dtype=ids.dtype, device=device)), dim=1)
        weights = torch.cat((weights, torch.ones((tokens, 1), device=device)), dim=1)
    return ids.to(torch.int32), weights.float()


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
    tokens, _, topk, _, model, _ = dims(shape)
    if per_slot_of(shape):
        return {"out": ((tokens, topk, model), OUT[shape["dtype"]])}
    return {"out": ((tokens, model), OUT[shape["dtype"]])}


#: The host threads make_inputs runs its route sort and gathers on: the process's default (one per core, 128 on
#: MI355X's hosts) spends more on the thread pool than on these small CPU ops (a 16,384-token route sort took 0.45 s,
#: 0.04 s on 8 threads, the same values), and every timed call builds its inputs twice (the worker and the oracle).
HOST_THREADS = 8


def make_inputs(shape, seed, device):
    """`_make_inputs` on at most `HOST_THREADS` host threads, the process's count restored after (an implementation
    detail: the values do not depend on the thread count)."""
    held = torch.get_num_threads()
    torch.set_num_threads(min(held, HOST_THREADS))
    try:
        return _make_inputs(shape, seed, device)
    finally:
        torch.set_num_threads(held)


def _make_inputs(shape, seed, device):
    tokens, experts, topk, ep, model, inter = dims(shape)
    block = launch(shape)["block_m"]
    generator = torch.Generator(device=device).manual_seed(seed)
    shared = shared_of(shape)
    topk_ids, topk_weights = routing(tokens, experts, topk, ep, generator, device, shared, *sentinel_of(shape))
    a2, a2_scale = quantize_mxfp4(_values((tokens * topk, inter), generator, device))
    w2, w2_scale = experts_mxfp4(experts, model, inter, generator, device)
    # The sort and every gather by route run on the host: on an EP rank the count of local routes changes with the
    # seed, and torch picks a GPU index kernel by index size, so a call's inputs could launch a kernel the evaluator
    # never ran before its fence (a foreign kernel outside every call window).
    ids, weights, expert_ids, valid = sort_routes(topk_ids.cpu(), topk_weights.cpu(), experts, ep, block, shared,
                                                  sentinel_of(shape)[0])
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


def _stage2(inputs, shape, dtype, scales=False, operands=None):
    """Per routed expert, ascending, its routes' products with W2[expert] added into their tokens' rows, in that
    order (and with `scales` their RMS sizes). `operands` is the dtype of the exact fp4 codes and e8m0 scales (bf16:
    the matmul accumulates in fp32, Reference precision); `dtype` is the accumulator."""
    operands = dtype if operands is None else operands
    tokens, experts, _, ep, model, _ = dims(shape)
    a2 = _routes(inputs, shape, operands)
    local = local_experts(inputs["topk_ids"], experts, ep, shared_of(shape))
    w = inputs["topk_weights"].to(dtype)
    if per_slot_of(shape):  # each route's row, unweighted, NaN where another rank runs the route
        topk = a2.shape[1]
        out = torch.full((tokens, topk, model), float("nan"), dtype=dtype, device=a2.device)
        spread = torch.zeros_like(out) if scales else None
        for expert in torch.unique(local[local >= 0]).tolist():
            token, slot = torch.where(local == expert)
            weight = _expert_w2(inputs, shape, expert, operands)
            rows = a2[token, slot]
            out[token, slot] = (rows @ weight.T).to(dtype)
            if scales:
                spread[token, slot] = ((rows * rows) @ (weight * weight).T).to(dtype).sqrt()
        return (out, spread) if scales else out
    out = torch.zeros((tokens, model), dtype=dtype, device=a2.device)
    spread = torch.zeros_like(out) if scales else None
    for expert in torch.unique(local[local >= 0]).tolist():
        token, slot = torch.where(local == expert)
        weight = _expert_w2(inputs, shape, expert, operands)
        rows = a2[token, slot]
        out.index_add_(0, token, (rows @ weight.T).to(dtype) * w[token, slot, None])
        if scales:
            spread.index_add_(0, token,
                              ((rows * rows) @ (weight * weight).T).to(dtype) * w[token, slot, None] ** 2)
    return (out, spread.sqrt()) if scales else out


#: The last reference's error scales, held with its inputs: the oracle asks for `bound` right after `reference`.
_SPREAD = {}


def _held(cache, tensor):
    """The value cached for `tensor`, held with the tensor itself: an address-keyed cache could hand a later input,
    allocated at a freed one's address, that input's value."""
    entry = cache.get("last")
    return entry[1] if entry is not None and entry[0] is tensor else None




def _fp32_reference(fn):
    """Run the reference math in fp32 (RULES D11): `REF` is the dtype every task-layer float computation names.
    The tolerance and check math reads `REF` after the reference returns, when it is the module default (double)."""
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
    out, spread = _stage2(inputs, shape, REF, scales=True, operands=torch.bfloat16)
    _SPREAD.clear()
    _SPREAD["last"] = (inputs["inter_states"], spread)
    return {"out": out}


def scale(name, ref, inputs, shape):
    """Each output element's error scale sqrt(sum_s w_s^2 sum_k (a_sk W_k)^2) over its routes: the size of the sum
    for zero-mean operands, and what its accumulation's error grows with, in fp32 or in the output's atomics."""
    spread = _held(_SPREAD, inputs["inter_states"])
    return spread if spread is not None else _stage2(inputs, shape, REF, scales=True, operands=torch.bfloat16)[1]


def bound(name, ref, tolerance, inputs, shape):
    """The task-layer form at the family value (F9): t (|ref| + S), S the form's magnitude scale (the sum over routes
    of w^2 sum_k (a W)^2), t = 5e-2 from task.json. No other constant."""
    limit = float(tolerance) * (ref.float().abs() + scale(name, ref, inputs, shape))
    # per_slot: 1 where the reference is NaN (a route another rank runs), which the comparison requires to stay NaN
    return torch.where(torch.isnan(ref), torch.ones_like(limit), limit)


def torch_eager(inputs, outputs, shape):
    got = _stage2(inputs, shape, torch.float32)
    if per_slot_of(shape):
        owned = ~torch.isnan(got)
        outputs["out"][owned] = got[owned].to(outputs["out"].dtype)
        return
    outputs["out"].copy_(got)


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
    if per_slot_of(shape):
        kwargs["return_per_slot"] = True
    # torch's views of the MX bytes (aiter.dtypes' own values: torch's dtype where it has one, else bytes)
    views = {"fp4": getattr(torch, "float4_e2m1fn_x2", torch.uint8),
             "e8m0": getattr(torch, "float8_e8m0fnu", torch.uint8)}
    return flydsl_moe_stage2, kwargs, views


def run(launch_, inputs, outputs, shape):
    entry, kwargs, views = launch_
    per_slot = kwargs.get("return_per_slot", False)
    if not per_slot:  # atomic: production's sort kernel zeroes the output; per-slot rows are written, not added
        outputs["out"].zero_()
    entry(
        inputs["inter_states"].view(views["fp4"]), inputs["w2"].view(views["fp4"]), inputs["sorted_token_ids"],
        inputs["sorted_expert_ids"], inputs["num_valid_ids"], outputs["out"],
        w2_scale=inputs["w2_scale"].view(views["e8m0"]), a2_scale=inputs["a2_scale"].view(views["e8m0"]),
        sorted_weights=None if per_slot else inputs["sorted_weights"], **kwargs,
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
