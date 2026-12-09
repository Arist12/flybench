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
(`external_aiter_fmoe_a16w4`), is the bar where it passes the bound. Qwen3.8-2.4T held-out rows M 17-48 removed: not
served by this cell (decode batch 1-16); construction error in 0.1.0 preview.

Inputs are production's: bf16 tokens [M, K]; W1 and W2 MX fp4 bytes [E, 2N, K / 2] and [E, K, N / 2] in aiter's
`shuffle_weight(w, (16, 16))` layout, their e8m0 scales in `e8m0_shuffle`'s (rows padded to 256, columns to 8), as
SGLang's Quark MoE loader shuffles them on gfx950; routes sorted in moe_sorting's format into blocks of
`block_m(shape)` rows (on the host). The output is every token's row, written whole: zero where a token has no route on
this rank. A fused shared expert (`shared` 1, the default: SGLang fuses it on ROCm, 513 experts top 11) is the last
expert and every token's last slot, weight 1. EP (`ep` > 1) as in moe.fp8-blockscale.

The reference computes in fp32 from the exact bf16 tokens and the dequantized experts. The bound (`bound`) is
`rtol |ref| + atol S + |q - ref|`: `S` each output element's error scale (the root sum of squares of its products,
through stage 1's SiLU and the routed weights), `q` the layer at production's quantization points (`mx_fp4_round` of
the tokens and of the intermediate, exact products). An output within `rtol |ref| + atol S` of the exact layer passes,
and so does one within `atol S` of `q`: the tokens and the intermediate may be kept exact or quantized as production
quantizes them. `rtol` and `atol` are set from production's kernel.

MiniMax-M3.1-Flash at TP4 (added 12-04, derived shapes): below 256 rows aiter's fused MoE runs its bf16-token path,
aiter's own copy of the same a16wmix stages (`flydsl_moe1_abf16_wfp4_*`, `flydsl_moe2_abf16_wfp4_*`) at the tuned rows
of SGLang's minimax_m31_tp4_mxfp4_tuned_fmoe.csv (InferenceX's SGLang image 2d74f6ea, aiter acf8fdf9) and of aiter's
minimax_m3_a16w4_tuned_fmoe.csv (InferenceX's ATOM image 57c08153, aiter a485545d3), with SwiGLU-OAI (`act` 3) and no
shared expert in the kernel (`shared` 0). The bar there is the stock's stages at production's launch: each deployment's
tuned row (`table`, `_LAUNCHES`) decoded into the two stages' tiles, waves per EU, B cache mode, XCD swizzle and stage
1's K waves; aiter's a16w4 stage 2 does not pass its rows' `_persist` on, so neither does the bar. The vLLM recipe's
image (ae868121, amd-aiter 0.1.26) runs the same rows on CK-Tile (`cktile_moe_stage1` with split-K,
`cktile_moe_stage2`), timed in its own environment (`external_aiter_fmoe_2stage_a16w4`).

Muse Spark Open (added 12-05, derived shapes): the vLLM recipe's plain-TP strategy (TP8 EP1, image 1fe0f5f2) makes each
route an aiter token (topk 1 over all 256 experts, N 512, unit weights) and its muse_spark_mxfp4_tuned_fmoe.csv runs the
same asm FLAT one-stage kernels at 8-64 rows (`external_aiter_fmoe_a16w4` in amd-aiter 0.1.24.post1's environment).
SGLang's Muse MoE with `MUSE_MOE_BACKEND=flydsl` (the cookbook's MXFP4 cell, TP4 EP4, every step; InferenceX's TP8
cells' prefill chunks below 256 tokens) runs its image's FlyDSL `muse_moe_gemm` (gate/up with SiLU, then down) on the
checkpoint's row-major MXFP4 experts into one unweighted row per route (`per_slot` 1); its per-expert norm and weighted
sum are a separate op (moe-finalize-norm). Its bar is that kernel in the image's aiter on FlyDSL 0.3.2
(`external_muse_flydsl_a16w4`, the task's experts laid back out row-major outside the timing) or the stock, the faster.

Shape keys: `M` tokens, `E` this rank's experts (the shared expert, the last, included), `topk` slots a token routes
(the shared slot, the last, included), `ep` EP ranks, `K` model dim (a multiple of 256), `N` inter dim per rank (a
multiple of 128), `shared` (default 1), `dtype` (the output, `bf16`), `act` 3 for SwiGLU-OAI (`g' sigmoid(1.702 g') (u'
+ 1)`, `g' = min(g, 7)`, `u' = clamp(u, -7, 7)`; absent: SiLU), `per_slot` 1 for each route's row unweighted (`out` [M,
topk, K], NaN in the reference where another rank runs the route, which the output must leave unwritten), and `table` (a
deployment's launch table). D11: the routes are the top-k of standard-normal router logits, never a recorded serving
profile.
"""


import torch
import torch.nn.functional as F


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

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
    topk = max(1 + shared, min(int(shape["topk"]), (experts - shared) * ep + shared))
    return int(shape["M"]), experts, topk, ep, model, inter


def shared_of(shape):
    """1 where the last expert and every token's last slot are a fused shared expert (the default), else 0."""
    return 1 if int(shape.get("shared", 1)) else 0


def model_experts(experts, ep, shared):
    """The whole model's expert count as the routing numbers it: the routed experts of every rank, then the shared."""
    return (experts - shared) * ep + shared


#: SwiGLU-OAI's sigmoid slope and clamp (MiniMax-M3.1-Flash: swiglu_alpha 1.702, swiglu_limit 7).
SWIGLU_ALPHA, SWIGLU_LIMIT = 1.702, 7.0


def act_of(shape):
    """1 SiLU (no `act`), 3 SwiGLU-OAI."""
    act = int(shape.get("act", 1))
    if act not in (1, 3):
        raise ValueError(f"unknown activation {act}")
    return act


def per_slot_of(shape):
    """1 where the layer returns each route's row unweighted and unsummed (`out` [M, topk, K]), else 0."""
    per_slot = int(shape.get("per_slot", 0))
    if per_slot not in (0, 1):
        raise ValueError(f"per_slot must be 0 or 1, not {per_slot}")
    return per_slot


def _stage1_act(g, u, act):
    """Stage 1's activation and its slopes |d/dg|, |d/du| (SwiGLU-OAI: the unclamped slopes at the clamped point)."""
    if act == 1:
        sig = torch.sigmoid(g)
        return F.silu(g) * u, (sig * (1 + g * (1 - sig)) * u).abs(), F.silu(g).abs()
    gc, uc = g.clamp(max=SWIGLU_LIMIT), u.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    sig = torch.sigmoid(SWIGLU_ALPHA * gc)
    return gc * sig * (uc + 1), (sig * (1 + SWIGLU_ALPHA * gc * (1 - sig)) * (uc + 1)).abs(), (gc * sig).abs()


#: Production's launch where a deployment's tuned rows set it (`table`), by aiter's padded token count: (largest
#: padded M, block_m, stage 1 (tile_n, tile_k, k_wave, waves_per_eu, b_nt, xcd_swizzle), stage 2 (tile_n, tile_k,
#: b_nt, xcd_swizzle)), decoded from the rows' kernel names (aiter moe_kernels.get_flydsl_kernel_params: stage 1's
#: b_nt 2 and 1 wave per EU unless named, stage 2's b_nt 0 unless named; stage 2 takes no waves-per-EU key).
_LAUNCHES = {
    # MiniMax-M3.1-Flash TP4, SGLang (InferenceX image 2d74f6ea): minimax_m31_tp4_mxfp4_tuned_fmoe.csv's bf16 rows
    (6144, 768, 128, 4, 1, "sgl"): (
        (4, 16, (32, 256, 4, 3, 2, 1), (128, 256, 0, 0)), (8, 16, (32, 128, 4, 2, 2, 1), (256, 256, 0, 0)),
        (16, 16, (32, 128, 4, 2, 2, 1), (256, 128, 2, 0)), (32, 16, (128, 256, 1, 2, 2, 4), (256, 256, 2, 0)),
        (64, 16, (128, 128, 1, 3, 2, 4), (256, 256, 2, 0)), (128, 16, (128, 128, 1, 3, 2, 4), (256, 256, 2, 4)),
        (1 << 30, 16, (128, 256, 1, 2, 2, 4), (256, 256, 2, 4))),
    # MiniMax-M3.1-Flash TP4, ATOM (InferenceX image 57c08153): aiter's minimax_m3_a16w4_tuned_fmoe.csv at the
    # power-of-two token counts aiter's padded lookup reaches (its _sh shared-expert tiles apply only when the call
    # passes shared weights, which ATOM does not)
    (6144, 768, 128, 4, 1, "atom"): (
        (1, 16, (32, 256, 4, 2, 2, 1), (128, 256, 0, 4)), (2, 16, (32, 256, 4, 1, 2, 1), (256, 256, 0, 4)),
        (4, 16, (32, 256, 4, 1, 0, 1), (128, 256, 0, 0)), (8, 16, (32, 128, 4, 2, 2, 1), (128, 256, 2, 0)),
        (16, 16, (32, 128, 4, 2, 2, 1), (256, 128, 2, 0)), (32, 16, (32, 128, 2, 4, 2, 1), (256, 256, 2, 0)),
        (64, 16, (32, 128, 4, 2, 2, 1), (256, 256, 2, 4)), (128, 16, (32, 128, 4, 2, 2, 0), (256, 256, 2, 4)),
        (1 << 30, 16, (32, 128, 4, 2, 2, 1), (256, 128, 2, 0))),
}


def padded_m(tokens):
    """aiter's `get_padded_M` below 32,768 tokens: the next power of two."""
    return 1 << max(0, (int(tokens) - 1).bit_length())


def _row(shape):
    """The shape's deployment table row (`table`), or None."""
    if not shape.get("table"):
        return None
    _, experts, topk, ep, model, inter = dims(shape)
    key = (model, inter, experts, topk, ep, shape["table"])
    if key not in _LAUNCHES:
        raise ValueError(f"no launch table {shape['table']!r} for layer {key[:5]}")
    bucket = padded_m(shape["M"])
    for row in _LAUNCHES[key]:
        if bucket <= row[0]:
            return row
    return _LAUNCHES[key][-1]


def block_m(shape):
    """The routing block the inputs are sorted in (the stock's tile_m): a deployment table's, else 16 rows up to 64
    tokens and 32 above."""
    row = _row(shape)
    if row is not None:
        return row[1]
    return 16 if int(shape["M"]) <= 64 else 32


# ---- MX fp4 (aiter.moe-stage1-a4w4's) ----------------------------------------------------------------------------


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




def mx_fp4_round(values, dtype=None):
    dtype = REF if dtype is None else dtype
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


def routing(tokens, experts, topk, ep, generator, device, shared=1):
    """Each token's `topk - shared` distinct routed experts of the model's `(E - shared) * ep`, the top-k of
    standard-normal router logits, and with `shared` the shared expert in its last slot with weight 1; ids in the
    model's numbering (the shared expert is `(E - 1) * ep`). The routed weights are positive and sum to 1. A stable
    sort, not torch.topk: the worker and the oracle draw the inputs in separate processes, and topk on the GPU orders
    tied scores differently from call to call (D11: randn router logits, no recorded profile)."""
    routed = (experts - shared) * ep
    score = torch.randn((tokens, routed), generator=generator, device=device)
    ids = torch.sort(score, dim=1, descending=True, stable=True).indices[:, : topk - shared].contiguous()
    weights = torch.softmax(torch.rand((tokens, topk - shared), generator=generator, device=device), dim=1)
    if shared:
        ids = torch.cat((ids, torch.full((tokens, 1), routed, dtype=ids.dtype, device=device)), dim=1)
        weights = torch.cat((weights, torch.ones((tokens, 1), device=device)), dim=1)
    return ids.to(torch.int32), weights.float()


# ---- inputs ------------------------------------------------------------------------------------------------------


def _tokens(size, generator, device):
    """bf16 tokens: one standard-normal draw (D11)."""
    return torch.randn(size, generator=generator, device=device, dtype=torch.float32).to(torch.bfloat16)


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
    tokens, _, topk, _, model, _ = dims(shape)
    if per_slot_of(shape):
        return {"out": ((tokens, topk, model), torch.bfloat16)}
    return {"out": ((tokens, model), torch.bfloat16)}


def make_inputs(shape, seed, device):
    tokens, experts, topk, ep, model, inter = dims(shape)
    shared = shared_of(shape)
    generator = torch.Generator(device=device).manual_seed(seed)
    topk_ids, topk_weights = routing(tokens, experts, topk, ep, generator, device, shared)
    x = _tokens((tokens, model), generator, device)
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
    per_slot = per_slot_of(shape)
    if per_slot:  # each route's row unweighted at [token, slot]; NaN where another rank runs the route
        weights = torch.ones_like(weights)
        out = torch.full((tokens, topk, model), float("nan"), dtype=dtype, device=x.device)
    else:
        out = torch.zeros((tokens, model), dtype=dtype, device=x.device)
    square = torch.zeros_like(out) if spread else None
    quantized = (out.clone() if per_slot else torch.zeros_like(out)) if production else None

    def add(target, token, slot, rows):
        if per_slot:
            target[token, slot] = rows
        else:
            target.index_add_(0, token, rows)

    for expert in torch.unique(local[local >= 0]).tolist():
        token, slot = torch.where(local == expert)
        w1 = _dequant(inputs["w1"], inputs["w1_dense_scale"], expert, dtype)
        y = x[token] @ w1.T
        g, u = y[:, :inter], y[:, inter:]
        h, dg, du = _stage1_act(g, u, act_of(shape))
        w2 = _dequant(inputs["w2"], inputs["w2_dense_scale"], expert, dtype)
        route = weights[token, slot][:, None]
        add(out, token, slot, route * (h @ w2.T))
        if spread:
            rms = ((x[token] * x[token]) @ (w1 * w1).T).sqrt()
            sigma = (dg * rms[:, :inter]) ** 2 + (du * rms[:, inter:]) ** 2
            add(square, token, slot, route**2 * ((h * h + sigma) @ (w2 * w2).T))
        if production:
            yq = xq[token] @ w1.T
            hq = _stage1_act(yq[:, :inter], yq[:, inter:], act_of(shape))[0]
            add(quantized, token, slot, route * (mx_fp4_round(hq, dtype) @ w2.T))
    if not spread and not production:
        return out
    return (out,) + ((square.sqrt(),) if spread else ()) + ((quantized,) if production else ())


#: The last reference's error scales and production's numerics, held with the very token tensor they were computed
#: for (not its id: a later draw can reuse a freed tensor's address): the oracle asks for `bound` right after
#: `reference`.
_SPREAD = {}


def _kept(inputs, shape):
    kept = _SPREAD.get("last")
    if kept is None or kept[0] is not inputs["x"]:
        out, spread = _layer(inputs, shape, REF, spread=True)
        kept = _SPREAD["last"] = (inputs["x"], spread)
    return kept[1]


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
    out, spread = _layer(inputs, shape, REF, spread=True)
    _SPREAD["last"] = (inputs["x"], spread)
    return {"out": out}


def scale(name, ref, inputs, shape):
    """Each output element's error scale S: sqrt(sum_s w_s^2 sum_n (h_n^2 + sigma_n^2) W2[k, n]^2) over its routes,
    h the exact intermediate and sigma its own error scale (the RMS sizes of the gate and up dot products carried
    through SiLU's slopes)."""
    return _kept(inputs, shape)


def bound(name, ref, tolerance, inputs, shape):
    """The task-layer form at the family value (F9): t (|ref| + S), S the element's error scale, t = 5e-2 from
    task.json. 1 where the reference is NaN (a route another rank runs), which the comparison requires to stay NaN."""
    limit = float(tolerance) * (ref.abs() + scale(name, ref, inputs, shape))
    return torch.where(torch.isnan(ref), torch.ones_like(limit), limit)


def _write(outputs, got):
    """`got` into the output: every element, or with `per_slot` the routes this rank runs (NaN elsewhere in `got`)."""
    owned = ~torch.isnan(got)
    outputs["out"][owned] = got[owned].to(outputs["out"].dtype)


def torch_eager(inputs, outputs, shape):
    """PyTorch in fp32 on the dequantized experts and the exact bf16 tokens (the stock's numerics)."""
    _write(outputs, _layer(inputs, shape, torch.float32))


def torch_production(inputs, outputs, shape):
    """PyTorch in fp32 at production's quantization points (production's numerics; the calibration's fourth side)."""
    _write(outputs, _layer(inputs, shape, torch.float32, production=True)[1])


# ---- adapter -----------------------------------------------------------------------------------------------------


#: The launch keywords a baseline may set (`compile_moe_a16w4`'s per-stage launch).
LAUNCH_KEYS = ("tile_n1", "tile_k1", "k_wave1", "waves_per_eu1", "b_nt1", "xcd_swizzle1", "tile_n2", "tile_k2",
               "b_nt2", "xcd_swizzle2")


def launch(shape):
    """The stock's launch: tile_m the routing block; production's tuned row where the shape names a deployment
    (`table`), else the tiles `compile_moe_a16w4` derives from the layer."""
    row = _row(shape)
    if row is None:
        return {}
    (tn1, tk1, kw1, wpe1, bnt1, xcd1), (tn2, tk2, bnt2, xcd2) = row[2], row[3]
    return {"tile_n1": tn1, "tile_k1": tk1, "k_wave1": kw1, "waves_per_eu1": wpe1, "b_nt1": bnt1, "xcd_swizzle1": xcd1,
            "tile_n2": tn2, "tile_k2": tk2, "b_nt2": bnt2, "xcd_swizzle2": xcd2}


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry (`compile_moe_a16w4`) for the shape."""
    from kernels.moe.moe_2stage_a16wmix.a16w4_layer import compile_moe_a16w4

    _, experts, topk, _, model, inter = dims(shape)
    cfg = {**globals()["launch"](shape), **dict(launch or {})}
    unknown = sorted(set(cfg) - set(LAUNCH_KEYS))
    if unknown:
        raise ValueError(f"unknown launch keys {unknown}")
    act = {"act": "swiglu", "swiglu_limit": SWIGLU_LIMIT} if act_of(shape) == 3 else {}
    return compile_moe_a16w4(model_dim=model, inter_dim=inter, experts=experts, topk=topk, block_m=block_m(shape),
                             per_slot=bool(per_slot_of(shape)), **act, **cfg)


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


def external_aiter_fmoe_2stage_a16w4(shape, inputs, outputs, kernel=None):
    """What aiter's fused MoE runs for bf16 tokens over MXFP4 experts where its dispatch at the environment's pin takes
    a 2-stage path (MiniMax-M3.1-Flash's vLLM recipe below 256 rows, amd-aiter 0.1.26: CK-Tile stage 1 with split-K and
    stage 2, aiter/fused_moe.py:4371-4406): `get_2stage_cfgs` with the arguments fused_moe passes for vLLM's shuffled
    Quark MXFP4 experts (SwiGLU-OAI with its limit 7 for `act` 3), aiter's own `moe_sorting` staged outside the window
    (the task's contract starts from sorted routes), then `fused_moe_2stages` on that metadata into the zeroed output,
    as fused_moe calls it. `kernel`, when the baseline names it, must name the stage-1 function the dispatch picks."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_moe_2stages, get_2stage_cfgs, get_padded_M, moe_sorting

    tokens, experts, topk, ep, model, inter = dims(shape)
    if ep != 1:
        raise ValueError("production's a16w4 2-stage path is timed without EP")
    act = ActivationType.Swiglu if act_of(shape) == 3 else ActivationType.Silu
    limit = SWIGLU_LIMIT if act_of(shape) == 3 else None
    fp4 = getattr(dtypes, "fp4x2", None) or torch.float4_e2m1fn_x2
    whole = model_experts(experts, ep, shared_of(shape))
    metadata = get_2stage_cfgs(get_padded_M(tokens), model, inter, experts, topk, dtypes.bf16, dtypes.bf16, fp4,
                               QuantType.per_1x32, True, act, False, 0, 0, True, "separated", is_ep=False,
                               swiglu_limit=limit, opus_weights_shuffled=True, input_dtype=dtypes.bf16)
    if metadata.run_1stage:
        raise ValueError("aiter runs its one-stage path here, not a 2-stage one")
    picked = getattr(metadata.stage1, "func", metadata.stage1).__name__
    if kernel is not None and kernel not in picked:
        raise ValueError(f"aiter picks {picked!r} here, the baseline names {kernel!r}")
    block = int(metadata.block_m)

    def stage(inputs):
        w1 = inputs["w1"].view(fp4)
        w2 = inputs["w2"].view(fp4)
        w1.is_shuffled = True
        w2.is_shuffled = True
        sorting = moe_sorting(inputs["topk_ids"], inputs["topk_weights"], whole, model, dtypes.bf16, block)
        ids, weights, expert_ids, valid = sorting[:4]
        return {**inputs, "w1q": w1, "w2q": w2, "sorted": (ids, weights, expert_ids, valid)}

    def call(staged, outputs):
        ids, weights, expert_ids, valid = staged["sorted"]
        out = outputs["out"]
        out.zero_()
        fused_moe_2stages(staged["x"], staged["w1q"], staged["w2q"], topk, ids, weights, expert_ids, valid, out, True,
                          block, activation=act, quant_type=QuantType.per_1x32, doweight_stage1=False,
                          q_dtype_a=dtypes.bf16, q_dtype_w=fp4, w1_scale=staged["w1_scale"].view(dtypes.fp8_e8m0),
                          w2_scale=staged["w2_scale"].view(dtypes.fp8_e8m0), a1_scale=None, a2_scale=None,
                          topk_ids=staged["topk_ids"], topk_weights=staged["topk_weights"], swiglu_limit=limit,
                          gate_mode="separated", _metadata_transform=lambda _: metadata, output=out)
        outputs["out"] = out

    return stage, call


#: Muse Spark Open's SGLang FlyDSL MoE tiles for MXFP4 experts, as its images' rocm_muse_spark/muse_moe_flydsl.py pick
#: them (`_pick_flydsl_config(M, topk, E, mxfp4=True)`, lines 16-122; InferenceX's d231181d and the cookbook's 72065dfc
#: agree on every MXFP4 branch): the tile by routed rows, then its M overrides.
_MUSE_SMALL = dict(BLOCK_M=16, BLOCK_N=64, BLOCK_K=128, GROUP_M=1, num_warps=4, num_stages=2)
_MUSE_MID = dict(BLOCK_M=16, BLOCK_N=128, BLOCK_K=128, GROUP_M=4, num_warps=4, num_stages=2)
_MUSE_LARGE = dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=128, GROUP_M=8, num_warps=8, num_stages=2)


def muse_flydsl_config(tokens, topk):
    """`_pick_flydsl_config(M, topk, E, mxfp4=True)` of Muse's SGLang images, verbatim in effect."""
    rows = tokens * topk
    cfg = dict(_MUSE_SMALL if rows <= 64 else _MUSE_MID if rows <= 1024 else _MUSE_LARGE)
    if tokens <= 4:
        cfg["BLOCK_N"] = 32
    if rows > 1024:
        cfg["num_warps"] = 4
        cfg["BLOCK_M"] = 32 if tokens <= 1024 else 64
        cfg["FLYDSL_K_UNROLL"] = 2 if tokens >= 4096 else 4
    if tokens <= 1024:
        cfg["BLOCK_M"] = 32 if tokens > 512 else 16
        cfg["BLOCK_N"] = 32 if tokens <= 4 else (64 if tokens <= 16 else 128)
        cfg["num_warps"] = 2
        cfg["FLYDSL_K_UNROLL"] = 16
        if tokens > 128:
            cfg["GEMM2_BLOCK_N"] = 256
    return cfg


def muse_align(topk_ids, experts, local_start, block):
    """Muse's SGLang alignment, `moe_align_block_size_torch` of its images' rocm_muse_spark/muse_moe_triton.py
    (lines 331-384; the sgl_kernel variant it dispatches to returns the same buffers): each local expert's routes
    `t * topk + s` in route order padded to whole blocks with `M * topk`, a local expert per block, and the padded row
    count. Staged outside the window (the task's contract starts from sorted routes)."""
    tokens, topk = topk_ids.shape
    n = tokens * topk
    device = topk_ids.device
    local = topk_ids.reshape(-1).to(torch.int64) - local_start
    key = torch.where((local >= 0) & (local < experts), local, torch.full_like(local, experts))
    counts = torch.zeros(experts + 1, dtype=torch.int64, device=device).scatter_add_(0, key, torch.ones_like(key))
    padded = (counts[:experts] + block - 1) // block * block
    cum_padded = torch.cumsum(padded, 0)
    num_post = cum_padded[-1:].to(torch.int32)
    order = torch.argsort(key, stable=True)
    sorted_key = key[order]
    rank = torch.arange(n, device=device) - (torch.cumsum(counts, 0) - counts)[sorted_key]
    cap = (n + experts * (block - 1) + block - 1) // block * block
    dest = torch.cat([cum_padded - padded, torch.full((1,), cap, device=device, dtype=torch.int64)])[sorted_key] + rank
    dest = torch.where(sorted_key < experts, dest, torch.full_like(dest, cap))
    sorted_ids = torch.full((cap + 1,), n, dtype=torch.int32, device=device)
    sorted_ids.scatter_(0, dest, order.to(torch.int32))
    starts = torch.arange(cap // block, device=device) * block
    expert_ids = torch.clamp(torch.searchsorted(cum_padded, starts, right=True).to(torch.int32), max=experts - 1)
    return sorted_ids[:cap], expert_ids, num_post


def external_muse_flydsl_a16w4(shape, inputs, outputs):
    """What SGLang runs for Muse Spark Open's MXFP4 experts with `MUSE_MOE_BACKEND=flydsl` on gfx950 (the cookbook's
    MXFP4 cell, image 72065dfc; InferenceX's d231181d below 256 prefill rows): `muse_moe_flydsl`
    (rocm_muse_spark/muse_moe_flydsl.py:197-415) up to its finalize: its alignment (staged outside the window), FlyDSL
    `muse_moe_gemm` for gate/up with SiLU into the bf16 intermediate and again for the down projection into one bf16 row
    per route, on the checkpoint's row-major MXFP4 experts and e8m0 scales (the task's preshuffled ones laid back out in
    the staging, as SGLang keeps them from load), the images' aiter (ops/flydsl/muse_moe_gemm.py) on FlyDSL 0.3.2. The
    per-expert norm and weighted sum that follow are another op. Each route's row lands at `out[t, s]`; rows of routes
    another rank runs are not written."""
    from aiter.ops.flydsl.muse_moe_gemm import launch_muse_moe_gemm

    per_slot = bool(per_slot_of(shape))
    if shared_of(shape) or act_of(shape) != 1:
        raise ValueError("Muse's FlyDSL MoE is SiLU, no shared expert: `shared` 0")
    if not per_slot and dims(shape)[2] != 1:
        raise ValueError("Muse's FlyDSL MoE writes one unweighted row per route; summed output needs topk 1")
    tokens, experts, topk, _, model, inter = dims(shape)
    cfg = muse_flydsl_config(tokens, topk)

    def stage_cfg(prefix):
        out = dict(cfg)
        for key, value in cfg.items():
            if key.startswith(prefix):
                out[key[len(prefix):]] = value
        return out

    def stage(inputs):
        w13 = torch.cat([unshuffle_weight(inputs["w1"][e:e + 1]) for e in range(experts)]).contiguous()
        w2 = torch.cat([unshuffle_weight(inputs["w2"][e:e + 1]) for e in range(experts)]).contiguous()
        device = inputs["x"].device
        aligned = muse_align(inputs["topk_ids"].to(device), experts, 0, int(cfg["BLOCK_M"]))
        cap = max(tokens * topk, int(aligned[2][0]))
        y = torch.zeros((cap, model), dtype=torch.bfloat16, device=device)
        inter_out = torch.empty((cap, inter), dtype=torch.bfloat16, device=device)
        staged = {**inputs, "w13": w13, "w2n": w2, "w13_scale": inputs["w1_dense_scale"].to(device).contiguous(),
                  "w2n_scale": inputs["w2_dense_scale"].to(device).contiguous(), "aligned": aligned,
                  "y": y, "inter_out": inter_out}
        # Compile/allocate the image's launch outside the timed call: a decode call is captured in a HIP graph, and
        # the first launch's JIT/allocations are not permitted while a stream is capturing.
        sorted_ids, expert_ids, num_post = aligned
        launch_muse_moe_gemm(inputs["x"], w13, staged["w13_scale"], inter_out, sorted_ids, expert_ids, num_post, inter,
                             model, tokens * topk, topk, True, True, True, stage_cfg("GEMM1_"))
        launch_muse_moe_gemm(inter_out, w2, staged["w2n_scale"], y, sorted_ids, expert_ids, num_post, model,
                             inter, tokens * topk, topk, False, False, True, stage_cfg("GEMM2_"))
        y.zero_()
        if per_slot:
            # The scatter index is data-dependent, and `call` is captured in a HIP graph on decode shapes: a host
            # read of `num_post` (or an allocation) inside the capture is refused by HIP. The GEMM writes each
            # route's row at `slot = sorted_ids[position]`; keep the slots this rank runs and a staging buffer here.
            route = sorted_ids[: int(num_post[0])].to(torch.int64)
            idx = route[route < tokens * topk].contiguous()
            staged["idx"] = idx
            staged["selected"] = torch.empty((idx.numel(), model), dtype=torch.bfloat16, device=device)
        return staged

    def call(staged, outputs):
        sorted_ids, expert_ids, num_post = staged["aligned"]
        x = staged["x"]
        num_valid = tokens * topk
        y = staged["y"]
        y.zero_()
        inter_out = staged["inter_out"]
        launch_muse_moe_gemm(x, staged["w13"], staged["w13_scale"], inter_out, sorted_ids, expert_ids, num_post, inter,
                             model, num_valid, topk, True, True, True, stage_cfg("GEMM1_"))
        launch_muse_moe_gemm(inter_out, staged["w2n"], staged["w2n_scale"], y, sorted_ids, expert_ids, num_post, model,
                             inter, num_valid, topk, False, False, True, stage_cfg("GEMM2_"))
        out = outputs["out"].view(num_valid, model)
        if per_slot:  # each route's row at [token, slot]; rows of other ranks stay unwritten (NaN)
            idx = staged["idx"]
            torch.index_select(y, 0, idx, out=staged["selected"])
            out.index_copy_(0, idx, staged["selected"])
        else:  # one route a token, weight 1: this rank's routes, zero elsewhere
            out.copy_(y[:num_valid])

    return stage, call
