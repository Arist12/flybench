"""FlyDSL bench task: the bf16 x MXFP4 MoE layer (stage 1 + SiLU + stage 2) from bf16 tokens, bf16 out.

`out[t] = sum_s w[t, s] * (silu(g) * u) @ W2[e]^T` with `[g | u] = x[t] @ W1[e]^T`, `e` the expert of route `(t, s)`.
Qwen3.8-2.4T-A95B's Quark MXFP4 checkpoint keeps each expert's W1 [2N, K] (gate rows, then up rows) and W2 [K, N] in
MX fp4 (e2m1 codes, one e8m0 scale per 32 values of a row); SGLang (main 22df117, the cookbook's TP8 MXFP4 cell with
SGLANG_USE_AITER=1) runs its MoE through aiter's `fused_moe` with `QuantType.per_1x32`. At 1-16 tokens (every decode
step of the cell: no speculative decoding, graph batches 1-16) aiter 285579b6's `qwen3_8_2400b_fp4_tuned_fmoe.csv`
runs an asm one-stage kernel on the bf16 tokens (`run_1stage`, `xbf16`, both stages in one launch):
`fmoe_bf16_pertokenMXfp4_g1u1_flat_vs_silu_16x32` at 1-4 tokens, `..._novs_silu_16x128` at 5-8 and
`..._novs_silu_16x256` at 9-16. aiter's fused_moe says of them that X stays bf16 and is quantized to MXFP4 inside the
kernel; calibration fitted that and the intermediate's quantization (`mx_fp4_round`). FlyDSL's a16wmix stages run the
same problem (bf16 tokens x MXFP4 experts in the same preshuffled layout) without quantizing the tokens or the
intermediate: the stock is those stages one after the other (a stock patch adds `compile_moe_a16w4`, stage 1 into a
bf16 intermediate by sorted row, stage 2 with bf16 atomics). Production's kernel, timed in its own aiter environment
(`external_aiter_fmoe_a16w4`), is the bar where it passes the bound.

Inputs are production's: bf16 tokens [M, K]; W1 and W2 MX fp4 bytes [E, 2N, K / 2] and [E, K, N / 2] in aiter's
`shuffle_weight(w, (16, 16))` layout, their e8m0 scales in `e8m0_shuffle`'s (rows padded to 256, columns to 8), as
SGLang's Quark MoE loader shuffles them on gfx950; routes sorted in moe_sorting's format into blocks of
`block_m(shape)` rows (on the host). The output is every token's row, written whole: zero where a token has no route on
this rank. A fused shared expert (`shared` 1, the default: SGLang fuses it on ROCm, 513 experts top 11) is the last
expert and every token's last slot, weight 1. EP (`ep` > 1) as in moe.fp8-blockscale.

The reference computes in fp64 from the exact bf16 tokens and the dequantized experts. The bound (`bound`) is
`rtol |ref| + atol S + |q - ref|`: `S` each output element's error scale (the root sum of squares of its products,
through stage 1's SiLU and the routed weights), `q` the layer at production's quantization points (`mx_fp4_round` of
the tokens and of the intermediate, exact products). An output within `rtol |ref| + atol S` of the exact layer passes,
and so does one within `atol S` of `q`: the tokens and the intermediate may be kept exact or quantized as production
quantizes them. `rtol` and `atol` are set from production's kernel.

Shape keys: `M` tokens, `E` this rank's experts (the shared expert, the last, included), `topk` slots a token routes
(the shared slot, the last, included), `ep` EP ranks, `K` model dim (a multiple of 256), `N` inter dim per rank (a
multiple of 128), `shared` (default 1), `dtype` (the output, `bf16`). A timed shape may name a served routing profile
(`routing` in `served-routing.json`): its routed loads are then the profile's.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

#: Served routing profiles fitted to production's captures' MoE load.
SERVED = Path(__file__).with_name("served-routing.json")

#: Bytes of MXFP4 expert weights a drawn shape may hold (E x 3N x K / 2); a drawn shape past it runs with fewer
#: experts. The served layer stays below it (Qwen3.8-2.4T-A95B TP8: 513 x 768 x 8192 / 2 = 1.6e9).
WEIGHT_BYTES_MAX = 3_000_000_000
#: The f32 values `experts_mxfp4` holds at once while it quantizes a group of experts.
EXPERT_GROUP_BYTES = 512_000_000
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def dims(shape):
    """(M, E, topk, ep, K, N) as the kernels run them."""
    model = max(256, _up(shape["K"], 256))
    inter = max(128, _up(shape["N"], 128))
    ep = max(1, int(shape.get("ep", 1)))
    shared = shared_of(shape)
    experts = max(2, int(shape["E"]))
    while experts > 2 and experts * 3 * inter * model // 2 > WEIGHT_BYTES_MAX:
        experts -= 1
    topk = max(1 + shared, min(int(shape["topk"]), (experts - shared) * ep + shared))
    return int(shape["M"]), experts, topk, ep, model, inter


def shared_of(shape):
    """1 where the last expert and every token's last slot are a fused shared expert (the default), else 0."""
    return 1 if int(shape.get("shared", 1)) else 0


def model_experts(experts, ep, shared):
    """The whole model's expert count as the routing numbers it: the routed experts of every rank, then the shared."""
    return (experts - shared) * ep + shared


def block_m(shape):
    """The routing block the inputs are sorted in (the stock's tile_m): 16 rows up to 64 tokens, 32 above."""
    return 16 if int(shape["M"]) <= 64 else 32


# ---- MX fp4 (aiter.moe-stage1-a4w4's) ----------------------------------------------------------------------------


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




def mx_fp4_round(values, dtype=torch.float64):
    """`values` [R, C] (C a multiple of 32) rounded to MX fp4 the way production's asm one-stage kernel quantizes the
    tokens and the intermediate inside it, as values in `dtype`: each 32-value group's e8m0 scale ceil_pow2(amax / 6)
    (`rceil_e8m0`, RCEIL: the rule the experts here are quantized by), each value from fp32 to the nearest e2m1 code
    (ties to even, saturating at 6). Calibration (moe.a16w4-layer tolerance) fitted the rule to the kernel's outputs:
    aiter's Triton dynamic_mxfp4_quant's "even" rule, OCP's floor rule, an intermediate rounded to bf16 first or
    weighted by its route before quantization all land further from them."""
    rows, cols = values.shape
    groups = values.to(torch.float32).reshape(rows, cols // 32, 32)
    step = e8m0_value(rceil_e8m0(groups.abs().amax(dim=-1), 6.0), torch.float32)[..., None]
    q = fp4_codes(groups / step)
    table = torch.tensor(_FP4_VALUES, dtype=dtype, device=values.device)
    return (table[q.long()] * step.to(dtype)).reshape(rows, cols)


# ---- aiter layouts (aiter.moe-stage1-a4w4's) ---------------------------------------------------------------------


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



# ---- routing (moe.fp8-blockscale's) ------------------------------------------------------------------------------


def local_experts(global_ids, experts, ep, shared=1):
    """Each route's expert on this rank (rank 0), -1 where another rank owns it."""
    routed = (experts - shared) * ep
    ids = global_ids.long()
    local = torch.where(ids < experts - shared, ids, torch.full_like(ids, -1))
    if shared:
        local = torch.where(ids == routed, torch.full_like(ids, experts - 1), local)
    return local


def sort_routes(global_ids, topk_weights, experts, ep, block, shared=1):
    """moe_sorting's buffers on this rank: the routes of each local expert in token order, padded to whole blocks;
    ids pack `slot << 24 | token`, padding `topk << 24 | M`; one local expert id per block (-1 past the used ones);
    `num_valid` = [rows in used blocks, M]. Sized for the whole model's expert count, as production sizes them."""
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
    size = _up(tokens * topk + model_experts(experts, ep, shared) * block - topk, block)
    ids = torch.full((size,), (topk << 24) | tokens, dtype=torch.int32, device=device)
    ids[dest] = ((slot[order] << 24) | token[order]).to(torch.int32)
    weights = torch.zeros(size, dtype=torch.float32, device=device)
    weights[dest] = weight[order].float()
    expert_ids = torch.full((size // block,), -1, dtype=torch.int32, device=device)
    owners = torch.repeat_interleave(torch.arange(experts, device=device), padded // block)
    expert_ids[: owners.numel()] = owners.to(torch.int32)
    valid = torch.tensor([int(padded.sum()), tokens], dtype=torch.int32, device=device)
    return ids, weights, expert_ids, valid


def served_entry(spec, tokens, routed, topk):
    """The profile a shape's `routing` names, checked against the shape's routed experts (the model's,
    `(E - shared) * ep`) and routed slots: `<capture>.w<rows>/decode/<requests>` the entry of that many requests,
    `<capture>/prefill/<index>` the entry whose token bucket holds the shape's tokens (the last where none does), as
    the stage-1 task's served_entry finds them."""
    name, phase, *rest = spec.split("/")
    models = json.loads(SERVED.read_text())["models"]
    table = models[models[name].get("same_as", name)]
    if (table["experts"], table["topk"]) != (routed, topk):
        raise ValueError(f"routing {spec!r} is {table['experts']} experts top-{table['topk']}, the shape routes "
                         f"{routed} top-{topk}")
    entries = table[phase]
    if phase == "decode":
        found = [entry for entry in entries if entry["requests"] == int(rest[0])]
    else:
        found = [entry for entry in entries if entry["tokens"][0] <= tokens <= entry["tokens"][1]] or entries[-1:]
    if len(found) != 1:
        raise ValueError(f"routing {spec!r} names no single profile")
    return found[0]


def served_counts(profile, tokens, experts, topk, offset):
    """Rows per expert rank: the profile scaled to tokens * topk rows, capped at one row per token (a token takes
    an expert once), then rounded systematically from `offset` in [0, 1), so each rank gets the floor or the ceiling
    of its expected rows and the total is exact (the stage-1 task's rule)."""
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


def served_ids(spec, tokens, routed, topk, generator, device):
    """Each token's `topk` distinct routed experts with the per-expert loads of the served profile: its rows per expert
    rank, the ranks given to experts in a random order (which experts are hot differs from layer to layer), each
    expert's rows given to distinct tokens. Built on the CPU from `generator`: the worker and the oracle agree."""
    entry = served_entry(spec, tokens, routed, topk)
    offset = float(torch.rand(1, generator=generator, device=device).item())
    owner = torch.sort(torch.rand(routed, generator=generator, device=device).cpu(), stable=True).indices
    order = torch.sort(torch.rand(tokens, generator=generator, device=device).cpu(), stable=True).indices
    counts = served_counts(entry["profile"], tokens, routed, topk, offset)
    flat = torch.repeat_interleave(owner, counts)  # an expert's rows are consecutive: at most `tokens` of them
    return flat.view(topk, tokens).t()[order].to(device).contiguous()


def routing(tokens, experts, topk, ep, distribution, generator, device, shared=1, spec=None):
    """Each token's `topk - shared` distinct routed experts of the model's `(E - shared) * ep`, uniform
    (`signed_spread`) or skewed toward a few (`structured`: popularity 1 / rank over a random order), and with `shared`
    the shared expert in its last slot with weight 1; ids in the model's numbering (the shared expert is
    `(E - 1) * ep`). The routed weights are positive and sum to 1. A stable sort, not torch.topk: the worker and the
    oracle draw the inputs in separate processes, and topk on the GPU orders tied scores differently from call to
    call."""
    routed = (experts - shared) * ep
    if spec:  # a served profile's loads (`served_ids`), for either distribution
        ids = served_ids(spec, tokens, routed, topk - shared, generator, device)
    else:
        score = torch.rand((tokens, routed), generator=generator, device=device)
        if distribution == "structured":
            popularity = 1.0 / torch.arange(1, routed + 1, device=device, dtype=torch.float32)
            popularity = popularity[torch.randperm(routed, generator=generator, device=device)]
            score = score.log() / popularity  # Efraimidis-Spirakis keys: top-k is a weighted draw without replacement
        ids = torch.sort(score, dim=1, descending=True, stable=True).indices[:, : topk - shared].contiguous()
    weights = torch.softmax(torch.rand((tokens, topk - shared), generator=generator, device=device), dim=1)
    if shared:
        ids = torch.cat((ids, torch.full((tokens, 1), routed, dtype=ids.dtype, device=device)), dim=1)
        weights = torch.cat((weights, torch.ones((tokens, 1), device=device)), dim=1)
    return ids.to(torch.int32), weights.float()


# ---- inputs ------------------------------------------------------------------------------------------------------


def _tokens(size, distribution, generator, device):
    """bf16 tokens: zero-mean normal values, each row scaled by 2^U(-3, 3) and, for `signed_spread`, each 32-wide
    group of a row by 2^U(-2, 2) more."""
    tokens, model = size
    values = torch.randn(size, generator=generator, device=device, dtype=torch.float32)
    values = values * torch.exp2(torch.rand((tokens, 1), generator=generator, device=device) * 6 - 3)
    if distribution == "signed_spread":
        group = torch.exp2(torch.rand((tokens, model // 32), generator=generator, device=device) * 4 - 2)
        values = values * group.repeat_interleave(32, dim=1)
    elif distribution != "structured":
        raise ValueError(f"unknown distribution {distribution!r}")
    return values.to(torch.bfloat16)


def experts_mxfp4(experts, rows, cols, generator, device):
    """MX fp4 experts: e2m1 codes [E, rows, cols / 2] (two a byte, low nibble first) and e8m0 scales
    [E, rows, cols / 32], quantized from normal values of size 1 / sqrt(cols) (a row's dot product with unit tokens
    about 1) with each 32-value group spread by 2^U(-2, 2); drawn expert by expert in one order and quantized
    `EXPERT_GROUP_BYTES` of f32 at a time (never whole in f32)."""
    q = torch.empty((experts, rows, cols // 2), dtype=torch.uint8, device=device)
    scale = torch.empty((experts, rows, cols // 32), dtype=torch.uint8, device=device)
    group = max(1, min(experts, EXPERT_GROUP_BYTES // (rows * cols * 4)))
    values = torch.empty((group, rows, cols), dtype=torch.float32, device=device)
    spread = torch.empty((group, rows, cols // 32), dtype=torch.float32, device=device)
    for first in range(0, experts, group):
        count = min(group, experts - first)
        for index in range(count):
            torch.randn((rows, cols), generator=generator, device=device, dtype=torch.float32, out=values[index])
            torch.rand((rows, cols // 32), generator=generator, device=device, out=spread[index])
        vals = values[:count].view(count, rows, cols // 32, 32) * (torch.exp2(spread[:count] * 4 - 2)
                                                                   / cols**0.5)[..., None]
        codes, scales = quantize_mxfp4(vals.view(count * rows, cols))
        q[first:first + count] = codes.view(count, rows, cols // 2)
        scale[first:first + count] = scales.view(count, rows, cols // 32)
    return q, scale


def output_specs(shape):
    tokens, _, _, _, model, _ = dims(shape)
    return {"out": ((tokens, model), torch.bfloat16)}


def make_inputs(shape, distribution, seed, device):
    tokens, experts, topk, ep, model, inter = dims(shape)
    shared = shared_of(shape)
    generator = torch.Generator(device=device).manual_seed(seed)
    topk_ids, topk_weights = routing(tokens, experts, topk, ep, distribution, generator, device, shared,
                                     shape.get("routing"))
    x = _tokens((tokens, model), distribution, generator, device)
    w1, w1_scale = experts_mxfp4(experts, 2 * inter, model, generator, device)
    w2, w2_scale = experts_mxfp4(experts, model, inter, generator, device)
    ids, weights, expert_ids, valid = sort_routes(topk_ids.cpu(), topk_weights.cpu(), experts, ep, block_m(shape),
                                                  shared)
    return {
        "x": x,
        "w1": shuffle_weight(w1),
        "w1_scale": e8m0_shuffle(w1_scale.view(experts * 2 * inter, model // 32)),
        "w2": shuffle_weight(w2),
        "w2_scale": e8m0_shuffle(w2_scale.view(experts * model, inter // 32)),
        "w1_dense_scale": w1_scale,
        "w2_dense_scale": w2_scale,
        "sorted_token_ids": ids.to(device),
        "sorted_weights": weights.to(device),
        "sorted_expert_ids": expert_ids.to(device),
        "num_valid_ids": valid.to(device),
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
    }


# ---- reference ---------------------------------------------------------------------------------------------------


def _dequant(w, scale, expert, dtype):
    """W[expert] [rows, cols] in `dtype` from the shuffled MX fp4 codes and the dense e8m0 scales."""
    q = unshuffle_weight(w[expert : expert + 1])[0]
    rows = q.shape[0]
    values = fp4_values(q, dtype).view(rows, -1, 32) * e8m0_value(scale[expert], dtype)[..., None]
    return values.view(rows, -1)


def _layer(inputs, shape, dtype, spread=False, production=False):
    """The exact layer in `dtype` (spread: also each output element's error scale; production: also the layer at
    production's quantization points, `mx_fp4_round` of the bf16 tokens and of the intermediate)."""
    tokens, experts, topk, ep, model, inter = dims(shape)
    x = inputs["x"].to(dtype)
    xq = mx_fp4_round(inputs["x"], dtype) if production else None
    local = local_experts(inputs["topk_ids"], experts, ep, shared_of(shape))
    weights = inputs["topk_weights"].to(dtype)
    out = torch.zeros((tokens, model), dtype=dtype, device=x.device)
    square = torch.zeros_like(out) if spread else None
    quantized = torch.zeros_like(out) if production else None
    for expert in torch.unique(local[local >= 0]).tolist():
        token, slot = torch.where(local == expert)
        w1 = _dequant(inputs["w1"], inputs["w1_dense_scale"], expert, dtype)
        y = x[token] @ w1.T
        g, u = y[:, :inter], y[:, inter:]
        h = F.silu(g) * u
        w2 = _dequant(inputs["w2"], inputs["w2_dense_scale"], expert, dtype)
        route = weights[token, slot][:, None]
        out.index_add_(0, token, route * (h @ w2.T))
        if spread:
            rms = ((x[token] * x[token]) @ (w1 * w1).T).sqrt()
            sig = torch.sigmoid(g)
            dg, du = (sig * (1 + g * (1 - sig)) * u).abs(), F.silu(g).abs()
            sigma = (dg * rms[:, :inter]) ** 2 + (du * rms[:, inter:]) ** 2
            square.index_add_(0, token, route**2 * ((h * h + sigma) @ (w2 * w2).T))
        if production:
            yq = xq[token] @ w1.T
            hq = F.silu(yq[:, :inter]) * yq[:, inter:]
            quantized.index_add_(0, token, route * (mx_fp4_round(hq, dtype) @ w2.T))
    if not spread and not production:
        return out
    return (out,) + ((square.sqrt(),) if spread else ()) + ((quantized,) if production else ())


#: The last reference's error scales and production's numerics, keyed by its inputs: the oracle asks for `bound`
#: right after `reference`.
_SPREAD = {}


def _kept(inputs, shape):
    kept = _SPREAD.get(id(inputs["x"]))
    if kept is None:
        out, spread, quantized = _layer(inputs, shape, torch.float64, spread=True, production=True)
        kept = _SPREAD[id(inputs["x"])] = (spread, (quantized - out).abs())
    return kept


def reference(inputs, shape):
    out, spread, quantized = _layer(inputs, shape, torch.float64, spread=True, production=True)
    _SPREAD.clear()
    _SPREAD[id(inputs["x"])] = (spread, (quantized - out).abs())
    return {"out": out}


def scale(name, ref, inputs, shape):
    """Each output element's error scale S: sqrt(sum_s w_s^2 sum_n (h_n^2 + sigma_n^2) W2[k, n]^2) over its routes,
    h the exact intermediate and sigma its own error scale (the RMS sizes of the gate and up dot products carried
    through SiLU's slopes)."""
    return _kept(inputs, shape)[0]


def production_gap(inputs, shape):
    """Each output element's |q - ref|: how far the layer at production's quantization points (`mx_fp4_round` of the
    bf16 tokens and of the intermediate, exact products) lands from the exact layer there."""
    return _kept(inputs, shape)[1]


def bound(name, ref, tolerance, inputs, shape):
    """rtol |ref| + atol S + |q - ref| + the bf16 smallest subnormal, rtol and atol the calibrated task.json
    `tolerance`. An output within rtol |ref| + atol S of the exact layer passes, and so does one within atol S of the
    layer at production's quantization points `q` (the triangle inequality): the tokens and the intermediate may be kept
    exact or quantized to MX fp4 by production's rule, nothing coarser."""
    out = torch.finfo(torch.bfloat16)
    spread, gap = _kept(inputs, shape)
    return float(tolerance["rtol"]) * ref.abs() + float(tolerance["atol"]) * spread + gap + out.tiny * out.eps


def torch_eager(inputs, outputs, shape):
    """PyTorch in fp32 on the dequantized experts and the exact bf16 tokens (the stock's numerics)."""
    outputs["out"].copy_(_layer(inputs, shape, torch.float32))


def torch_production(inputs, outputs, shape):
    """PyTorch in fp32 at production's quantization points (production's numerics; the calibration's fourth side)."""
    outputs["out"].copy_(_layer(inputs, shape, torch.float32, production=True)[1])


# ---- adapter -----------------------------------------------------------------------------------------------------


#: The launch keywords a baseline may set: none yet (the stock's tiles follow the layer: `compile_moe_a16w4`).
LAUNCH_KEYS = ()


def launch(shape):
    """The stock's launch: tile_m the routing block; the tiles `compile_moe_a16w4` derives from the layer."""
    return {}


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry (`compile_moe_a16w4`) for the shape."""
    from kernels.moe.moe_2stage_a16wmix.a16w4_layer import compile_moe_a16w4

    _, experts, topk, _, model, inter = dims(shape)
    unknown = sorted(set(dict(launch or {})) - set(LAUNCH_KEYS))
    if unknown:
        raise ValueError(f"unknown launch keys {unknown}")
    return compile_moe_a16w4(model_dim=model, inter_dim=inter, experts=experts, topk=topk, block_m=block_m(shape))


def run(launch_, inputs, outputs, shape):
    tokens = dims(shape)[0]
    launch_(outputs["out"], inputs["x"], inputs["w1"], inputs["w1_scale"], inputs["w2"], inputs["w2_scale"],
            inputs["sorted_token_ids"], inputs["sorted_weights"], inputs["sorted_expert_ids"], inputs["num_valid_ids"],
            tokens, stream=torch.cuda.current_stream())


# ---- production's kernel -----------------------------------------------------------------------------------------


def external_aiter_fmoe_a16w4(shape, inputs, outputs, kernel=None):
    """What SGLang runs for Qwen3.8-2.4T-A95B's MXFP4 MoE at 1-16 tokens on gfx950: aiter's `fused_moe` with
    `QuantType.per_1x32` on the bf16 tokens, as its 1-stage path runs it. aiter's own dispatch (`get_2stage_cfgs` at
    the environment's pin: the qwen3_8_2400b_fp4 tuned row) picks an asm FLAT kernel there (`fused_moe_1stage`, xbf16,
    flat: the kernel routes the unsorted top-k itself and quantizes the tokens and the intermediate inside). Its
    routing prep (`moe_sorting(..., flat=True)`: the top-k as int32 and fp32, no kernel) is staged outside the window;
    the call allocates the output as production does (the rows plus the 8 bytes of coordination the FLAT kernels append;
    they zero their own rows) and hands the rows over as the output, as production's fused_moe returns them. `kernel`,
    when the baseline names it, must be the one that dispatch picks."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import get_2stage_cfgs, get_padded_M, moe_sorting

    tokens, experts, topk, ep, model, inter = dims(shape)
    if ep != 1:
        raise ValueError("production's a16w4 one-stage kernel is timed without EP")
    whole = model_experts(experts, ep, shared_of(shape))
    fp4 = getattr(dtypes, "fp4x2", None) or torch.float4_e2m1fn_x2
    metadata = get_2stage_cfgs(get_padded_M(tokens), model, inter, experts, topk, dtypes.bf16, fp4, fp4,
                               QuantType.per_1x32, True, ActivationType.Silu, False, 0, 0, True)
    picked = str((getattr(metadata.stage1, "keywords", None) or {}).get("kernelName") or "")
    if not metadata.run_1stage:
        raise ValueError("aiter runs its 2-stage path here, not the asm one-stage kernel")
    if kernel is not None and kernel not in picked:
        raise ValueError(f"aiter picks {picked!r} here, the baseline names {kernel!r}")
    block = int(metadata.block_m)

    def stage(inputs):
        w1 = inputs["w1"].view(fp4)
        w2 = inputs["w2"].view(fp4)
        w1.is_shuffled = True
        w2.is_shuffled = True
        ids, weights, expert_ids, valid, _ = moe_sorting(inputs["topk_ids"], inputs["topk_weights"], whole, model,
                                                         dtypes.bf16, block, flat=bool(metadata.flat))
        first = {"q_dtype_a": fp4, "q_dtype_w": fp4, "w1_scale": inputs["w1_scale"].view(dtypes.fp8_e8m0),
                 "w2_scale": inputs["w2_scale"].view(dtypes.fp8_e8m0), "a1_scale": None, "a2_scale": None,
                 "num_local_tokens": None, "M": tokens, "device": w1.device, "doweight_stage1": False}
        return {**inputs, "w1q": w1, "w2q": w2, "sorted": (ids, weights, expert_ids, valid), "first": first}

    rows = tokens * model * 2

    def call(staged, outputs):
        ids, weights, expert_ids, valid = staged["sorted"]
        if metadata.flat:
            buffer = torch.empty(rows + 8, dtype=torch.uint8, device=staged["x"].device)
            out = buffer[:rows].view(torch.bfloat16).view(tokens, model)
        else:
            out = outputs["out"]
            out.zero_()
        metadata.stage1(staged["x"], staged["w1q"], staged["w2q"], topk, ids, weights, expert_ids, valid, out, True,
                        block, **staged["first"])
        outputs["out"] = out

    return stage, call
