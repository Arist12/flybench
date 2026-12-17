"""FlyDSL bench task: the MXFP8 x MXFP4 MoE layer (stage 1 + SiLU + stage 2) of MiMo-V2.6-Flash.

`out[t, :] = sum_s w[t, s] * (silu(g) * u) @ W2[e]^T` with `[g | u] = a[t] @ W1[e]^T`, `e` the expert of route
`(t, s)`, `a[t]` the token's MXFP8 codes and `W1[e]`, `W2[e]` its MXFP4 experts.

The stock is aiter's two FlyDSL MoE stages, composed into one layer: `kernels.aiter.moe_kernels.flydsl_moe_stage1`
(`a_dtype="fp8"`, `b_dtype="fp4"`, `out_dtype="fp8"`, the MXFP8 quantization of the intermediate fused into its
epilogue) and `flydsl_moe_stage2` (`a_dtype="fp8"`, `b_dtype="fp4"`, bf16 atomics). MiMo-V2.6-Flash's MOPD
deployment is vLLM TP4 (`vllm-tp4-fp8`): each rank holds 256 experts, top 8, hidden 4096 and intermediate 512, and
the capture shows the same two FlyDSL kernels at every MoE call (stage 1 `tile_m` 32 at 1-32 tokens, 64 at 16,384;
`tile_n` 128, `tile_k` 256; stage 2 the same M tile). The separate aiter quantizer production runs between the
stages is folded into stage 1's fp8 epilogue here, so the call is two FlyDSL kernels and no HIP/Triton kernel.

Inputs are production's: `a` is `[M, K]` MXFP8 (e4m3) codes, `a1_scale` their e8m0 scales in the routed-row tile
layout (`mx_scale_shuffle_idx`), `w1` is `[E, 2N, K / 2]` MXFP4 bytes (gate rows, then up rows) preshuffled as
`shuffle_weight_a16w4(w1, 16, gate_up=True)`, `w2` is `[E, K, N / 2]` preshuffled as
`shuffle_weight_a16w4(w2, 16, gate_up=False)`, their scales in `shuffle_scale_a16w4`'s layout, and routes sorted as
aiter's `moe_sorting` writes them in blocks of `block_m` rows. The reference dequantizes exactly those codes and
scales and computes in fp32.
"""

import math

import torch
import torch.nn.functional as F

REF = torch.float32
FP8 = torch.float8_e4m3fn
#: f32 bytes `experts_mxfp4` holds at once while it quantizes a group of experts.
EXPERT_GROUP_BYTES = 512_000_000
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def dims(shape):
    """(M, E, topk, K, N) as the kernels run them."""
    model = max(512, _up(shape["K"], 512))
    inter = max(128, _up(shape["N"], 128))
    topk = max(1, min(int(shape["topk"]), int(shape["E"])))
    experts = max(int(shape["E"]), topk)
    return int(shape["M"]), experts, topk, model, inter


def block_m(shape):
    """The routing block production sorts the routes in: stage 1's M tile at the token count (32 below 2,048
    tokens, 64 from there)."""
    return 32 if dims(shape)[0] < 2048 else 64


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


def quantize_mxfp8(x):
    """MX fp8 of fp32 rows [R, C] (C a multiple of 32): e4m3 codes and e8m0 scales [R, C / 32]."""
    rows, cols = x.shape
    blocks = x.reshape(rows, cols // 32, 32)
    code = rceil_e8m0(blocks.abs().amax(dim=-1), 448.0)
    scale = e8m0_value(code, torch.float32)
    q = (blocks / scale[..., None]).clamp(-448.0, 448.0).to(FP8)
    return q.reshape(rows, cols).contiguous(), code.contiguous()


# ---- aiter layouts -----------------------------------------------------------------------------------------------


def shuffle_weight(w, gate_up):
    """aiter `shuffle_weight(w, layout=(16, 16), is_guinterleave=True, gate_up)` on fp4 bytes [E, R, C]."""
    experts, rows, cols = w.shape
    k0 = cols // 64
    if gate_up:
        return w.view(experts, 2, rows // 32, 16, k0, 4, 16).permute(0, 2, 1, 4, 5, 3, 6).contiguous().view(experts, rows, cols)
    return w.view(experts, rows // 16, 16, k0, 4, 16).permute(0, 1, 3, 4, 2, 5).contiguous().view(experts, rows, cols)


def unshuffle_weight(w, gate_up):
    """The inverse of `shuffle_weight` on [E', R, C] (any leading count of experts)."""
    experts, rows, cols = w.shape
    k0 = cols // 64
    if gate_up:
        return w.view(experts, rows // 32, 2, k0, 4, 16, 16).permute(0, 2, 1, 5, 3, 4, 6).contiguous().view(experts, rows, cols)
    return w.view(experts, rows // 16, k0, 4, 16, 16).permute(0, 1, 4, 2, 3, 5).contiguous().view(experts, rows, cols)


def shuffle_scale(scale, experts, gate_up):
    """aiter `shuffle_scale(scale, experts, is_guinterleave=True, gate_up)` on e8m0 bytes [E * R, C], C padded to 8."""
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
    """The inverse of `shuffle_scale` (padding kept) on [E' * R, C]."""
    rows, cols = scale.shape
    n1, k1 = rows // experts // 32, cols // 8
    if gate_up:
        out = scale.view(experts, n1, k1, 4, 16, 2, 2).permute(0, 6, 1, 4, 2, 5, 3)
    else:
        out = scale.view(experts, n1, k1, 4, 16, 2, 2).permute(0, 1, 6, 4, 2, 5, 3)
    return out.contiguous().view(rows, cols)


def tile_scales(dense):
    """The routed-row tile layout of e8m0 scales [R, C] (R a multiple of 32, C of 8)."""
    rows, cols = dense.shape
    return dense.view(rows // 32, 2, 16, cols // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).contiguous().view(rows, cols)


def untile_scales(tiled):
    rows, cols = tiled.shape
    return tiled.view(rows // 32, cols // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).contiguous().view(rows, cols)


# ---- routing ----------------------------------------------------------------------------------------------------


def sort_routes(topk_ids, topk_weights, experts, block):
    """moe_sorting's buffers: rows per expert in token order, each expert padded to whole blocks, ids pack
    `slot << 24 | token`, one expert id per block, `num_valid = [rows in used blocks, tokens]`."""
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


def sorted_scales(per_row, ids, valid, tokens):
    """mxfp4_moe_sort_fwd: each valid sorted row's token scales in the routed-row tile layout; rows padded to 32,
    columns to 8."""
    rows = _up(ids.numel(), 32)
    cols = _up(per_row.shape[1], 8)
    dense = torch.zeros((rows, cols), dtype=torch.uint8, device=per_row.device)
    used = int(valid[0])
    info = ids[:used].long()
    token = info & 0xFFFFFF
    keep = token < tokens
    dense[torch.arange(used, device=ids.device)[keep], : per_row.shape[1]] = per_row[token[keep]]
    return tile_scales(dense)


def routing(tokens, experts, topk, generator, device):
    """Top-k experts per token, distinct, from standard-normal router logits; positive weights summing to 1."""
    score = torch.randn((tokens, experts), generator=generator, device=device, dtype=torch.float32)
    ids = torch.sort(score, dim=1, descending=True, stable=True).indices[:, :topk].contiguous().to(torch.int32)
    weights = torch.softmax(torch.randn((tokens, topk), generator=generator, device=device, dtype=torch.float32), dim=1)
    return ids, weights


# ---- inputs -----------------------------------------------------------------------------------------------------


def experts_mxfp4(experts, rows, cols, generator, device):
    """MX fp4 experts: e2m1 codes [E, rows, cols / 2] (two a byte, low nibble first) and e8m0 scales
    [E, rows, cols / 32], quantized from normal values of size 1 / sqrt(cols) with each 32-value group spread by
    2^U(-2, 2), drawn and quantized `EXPERT_GROUP_BYTES` of f32 at a time."""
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
    tokens, _, _, model, _ = dims(shape)
    return {"out": ((tokens, model), torch.bfloat16)}


def make_inputs(shape, seed, device):
    tokens, experts, topk, model, inter = dims(shape)
    generator = torch.Generator(device=device).manual_seed(seed)
    topk_ids, topk_weights = routing(tokens, experts, topk, generator, device)
    x = torch.randn((tokens, model), generator=generator, device=device, dtype=torch.float32)
    a, a_scale = quantize_mxfp8(x)
    w1, w1_scale = experts_mxfp4(experts, 2 * inter, model, generator, device)
    w2, w2_scale = experts_mxfp4(experts, model, inter, generator, device)
    ids, weights, expert_ids, valid = sort_routes(topk_ids.cpu(), topk_weights.cpu(), experts, block_m(shape))
    return {
        "a": a,
        "a1_scale": sorted_scales(a_scale.cpu(), ids, valid, tokens).to(device),
        "w1": shuffle_weight(w1, gate_up=False),
        "w1_scale": shuffle_scale(w1_scale.view(experts * 2 * inter, model // 32), experts, gate_up=False),
        "w2": shuffle_weight(w2, gate_up=False),
        "w2_scale": shuffle_scale(w2_scale.view(experts * model, inter // 32), experts, gate_up=False),
        "sorted_token_ids": ids.to(device),
        "sorted_weights": weights.to(device),
        "sorted_expert_ids": expert_ids.to(device),
        "num_valid_ids": valid.to(device),
        "a_scale_tokens": a_scale,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
    }


# ---- reference --------------------------------------------------------------------------------------------------


def _tokens(inputs, shape, dtype):
    tokens, _, _, model, _ = dims(shape)
    a = inputs["a"].to(dtype).view(tokens, model // 32, 32)
    return (a * e8m0_value(inputs["a_scale_tokens"], dtype)[..., None]).view(tokens, model)


def _dequant(codes, scale, expert, rows, cols, gate_up, dtype):
    """W[expert] [rows, cols] in `dtype` from the shuffled MX fp4 codes and the shuffled e8m0 scales."""
    q = unshuffle_weight(codes[expert:expert + 1], gate_up)[0]
    s = unshuffle_scale(scale[expert * rows:(expert + 1) * rows], 1, gate_up)[:, : cols // 32]
    values = fp4_values(q, dtype).view(rows, cols // 32, 32) * e8m0_value(s, dtype)[..., None]
    return values.view(rows, cols)


def _layer(inputs, shape, dtype, spread=False):
    """The exact layer in `dtype` (spread: also each output element's error scale)."""
    tokens, experts, topk, model, inter = dims(shape)
    a = _tokens(inputs, shape, dtype)
    weights = inputs["topk_weights"].to(dtype)
    ids = inputs["topk_ids"].long()
    out = torch.zeros((tokens, model), dtype=dtype, device=a.device)
    square = torch.zeros_like(out) if spread else None
    for expert in range(experts):
        token, slot = torch.where(ids == expert)
        if token.numel() == 0:
            continue
        w1 = _dequant(inputs["w1"], inputs["w1_scale"], expert, 2 * inter, model, False, dtype)
        y = a[token] @ w1.T
        g, u = y[:, :inter], y[:, inter:]
        h = F.silu(g) * u
        w2 = _dequant(inputs["w2"], inputs["w2_scale"], expert, model, inter, False, dtype)
        route = weights[token, slot][:, None]
        out.index_add_(0, token, route * (h @ w2.T))
        if spread:
            rms = ((a[token] * a[token]) @ (w1 * w1).T).sqrt()
            sig = torch.sigmoid(g)
            dg = (sig * (1 + g * (1 - sig)) * u).abs()
            du = F.silu(g).abs()
            sigma = (dg * rms[:, :inter]) ** 2 + (du * rms[:, inter:]) ** 2
            square.index_add_(0, token, route**2 * ((h * h + sigma) @ (w2 * w2).T))
    return (out, square.sqrt()) if spread else out


#: The last reference's error scales, held with the very activation tensor they were computed for (the oracle asks for
#: `bound` right after `reference`): a later draw can reuse a freed tensor's address.
_SPREAD = {}


def _kept(inputs, shape):
    kept = _SPREAD.get("last")
    if kept is None or kept[0] is not inputs["a"]:
        _, spread = _layer(inputs, shape, REF, spread=True)
        kept = _SPREAD["last"] = (inputs["a"], spread)
    return kept[1]


def reference(inputs, shape):
    out, spread = _layer(inputs, shape, REF, spread=True)
    _SPREAD["last"] = (inputs["a"], spread)
    return {"out": out}


def scale(name, ref, inputs, shape):
    """Each output element's error scale: the RMS sizes of its gate and up dot products carried through SiLU's slopes
    to the down GEMM's terms."""
    return _kept(inputs, shape)


def bound(name, ref, tolerance, inputs, shape):
    """t (|ref| + S), S the element's error scale, at the family value in task.json, plus bf16's smallest subnormal."""
    limit = float(tolerance) * (ref.abs() + scale(name, ref, inputs, shape))
    out = torch.finfo(torch.bfloat16)
    return limit + out.tiny * out.eps


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_layer(inputs, shape, torch.float32).to(outputs["out"].dtype))


# ---- adapter ----------------------------------------------------------------------------------------------------


#: The launch keywords the adapter takes (each stage's tiles, waves per EU, B cache mode and XCD swizzle).
LAUNCH_KEYS = ("tile_m", "tile_n", "tile_k", "waves_per_eu", "b_nt", "xcd_swizzle",
               "tile_n2", "tile_k2", "b_nt2", "xcd_swizzle2")


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry (`compile_moe_a8w4`) for the shape."""
    from kernels.aiter.mimo_moe_a8w4_layer import compile_moe_a8w4

    tokens, experts, topk, model, inter = dims(shape)
    cfg = dict(launch or {})
    unknown = sorted(set(cfg) - set(LAUNCH_KEYS))
    if unknown:
        raise ValueError(f"unknown launch keys {unknown}")
    return compile_moe_a8w4(model_dim=model, inter_dim=inter, experts=experts, topk=topk, block_m=block_m(shape),
                             **cfg)


def run(launch_, inputs, outputs, shape):
    tokens = dims(shape)[0]
    launch_(outputs["out"], inputs["a"], inputs["a1_scale"], inputs["w1"], inputs["w1_scale"], inputs["w2"],
            inputs["w2_scale"], inputs["sorted_token_ids"], inputs["sorted_weights"], inputs["sorted_expert_ids"],
            inputs["num_valid_ids"], tokens, stream=torch.cuda.current_stream())
