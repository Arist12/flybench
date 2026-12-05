"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): the gate/up GEMM of aiter's MXMOE pipeline at a4w4, MX fp4
experts, MX fp4 output by sorted row: bf16 tokens quantized to MX fp4 inside the kernel with the BM16 native scale
layout out (the shape's `dtype` bf16), or MX fp4 tokens another aiter kernel quantized, their scales sorted by route,
with the regular scale layout out (`dtype` fp4, the fp4-token variant).

`out[r, :] = act(g, u)` for each sorted route row `r = (t, s)`, `[g | u] = dequant(q(x[t])) @ dequant(W1[e])^T`,
`e` the route's expert, `q` the kernel's own MX fp4 quantization of the bf16 token (one e8m0 scale per 32 values, the
32 values' largest magnitude times 1/6 in fp32 rounded up to a power of two; each value divided by it and rounded to
the nearest e2m1 code), the gate rows of W1 first and the up rows second (`gate_mode` separated). `act` is a shape
parameter: 1 = SiLU, `silu(g) * u` (GLM-5.3); 2 = Kimi's SiTUv2, `4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)`.

The stock is aiter's `aiter/ops/flydsl/mxfp4_gemm1_kernels.py::flydsl_mxfp4_gemm1` (kernel `kernels/mxfp4_gemm1.py`;
in FlyDSL's tree `kernels/aiter/mxfp4_gemm1_kernels.py`, stock patch aiter-flydsl-7a8a0a37) in its BM16 inline-quant
variant (`flydsl_mxmoe_g1_a4w4_16x<BN>x256_f16in[_hpf]_nt[_situv2][_xcd<n>]`), which aiter's fused MoE runs
(`_mxfp4_a4w4_stage1`, aiter 285579b6 `fused_moe.py`) where the tuned table's row names it: GLM-5.3 MXFP4 TP8's decode
(`glm5_fp4_tuned_fmoe.csv`, padded M 4-128; InferenceX's SGLang image, aiter 285579b6) and Kimi-K3 / Kimi-K3.1-Pro
MXFP4 under vLLM (`kimik3_a4w4_tuned_fmoe.csv`, padded M 1-64 and 512; the Kimi-K3.1-Pro vLLM AgentX capture: 987,804
verify-graph calls). The kernel files are the same at aiter 98237ce4, 285579b6 and amd-aiter 0.1.28.post1 but for the
pinned FlyDSL release's spellings; amd-aiter 0.1.29.post1 (vLLM nightly) changes only its fp8 paths, a barrier of BM128
tiles narrower than 256 and store offsets past 2 GiB. The tree under test is aiter main 7a8a0a37's copy, which adds to
those: the entry's optional `hidden_row_stride_bytes` (the bf16 tokens' row pitch, by default the tensor's own, which
the adapter leaves), the payload stored through a buffer based at each block's first sorted row, the expert weights
re-based per expert past 4 GiB (never reached here: the task's weights stay below), a BM128 two-slot ring barrier, the
fp8 paths' compile hints, and its launch factory under aiter's AOT cache decorator (off in this tree: the JIT path).

The same entry's fp4-token variant (`flydsl_mxmoe_g1_a4w4_<64|128>x256x256[_nt]_situv2_xcd<n>`, `inline_quant`
off) runs Kimi-K3 / Kimi-K3.1-Pro's prefill under vLLM from 2,048 tokens (kimik3_a4w4_tuned_fmoe.csv, the same rows
at all three pins; the capture's prefill calls): aiter's fused MoE, which forces its prequantized path for MXMOE
blocks other than 16, first quantizes the bf16 tokens to MX fp4 under the inline variant's rule and sorts their scales
by route in one HIP kernel (`fused_dynamic_mxfp4_quant_moe_sort`; its scales are the exact layout the separate
`mxfp4_moe_quant` + `mxfp4_moe_sort_scales` pair writes, aiter's `_mxfp4_a4w4_stage1` says, padding rows aside); the
GEMM reads the codes token-major through `m_indices` and the sorted scales, and writes its MX fp4 output by sorted row
with the scales in the routed-row tile layout (32-row chunks) its layout stage 2 reads. Only the GEMM is FlyDSL; the
task times it on those inputs (`dtype` fp4), routes sorted in blocks of the row's BM (64 or 128).

Inputs are made in the layouts production feeds it, in plain torch, so neither the oracle nor the reference imports
the tree under test: tokens are bf16 `[M, K]`; experts are MX fp4 shuffled as aiter's `shuffle_weight(w, (16, 16))`
(scales `e8m0_shuffle`), as both engines load them; routes are sorted in `moe_sorting`'s format in 16-row blocks, and
`m_indices` holds each sorted row's token (`sorted_token_ids & 0xFFFFFF`, as aiter passes it). The output is
production's: e2m1 codes `[rows, N / 2]` by sorted row (two a byte, low nibble first) and their e8m0 scales in the
native BM16 layout aiter's GEMM2 reads (one padded chunk per 16-row block, each scale written twice), in the buffer
aiter's `_mxfp4_a4w4_stage1` allocates. The oracle decodes codes and scales (`decode`) and compares the values with
the fp64 reference on the exact quantized tokens and expert codes; padding rows are not read.

Trusted task layer: shapes and inputs, the fp64 reference, the PyTorch-eager baseline, the adapter that calls
the entry point of the tree under test and the element-wise bound. Loaded by path by the worker and the oracle.

Shape keys: `M` tokens, `E` experts (with E odd the last is a fused shared expert in every token's last slot, as
GLM-5.3's 257 at TP8 run it), `topk` slots a token routes (the shared slot included), `K` model dim (a multiple of
256 from 512 to 8,192: the kernel's K loop runs at least two 256-wide tiles, and its B-scale addressing covers 32),
`N` inter dim (a multiple of 128), `act`, `dtype` (the tokens' format: `bf16`, quantized inside the kernel, or `fp4`;
the output is always MX fp4) and optionally `routing`, the measured serving step whose per-expert loads the routing
follows (`served_entry`); without it the routing is `routing`'s.
"""

import importlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

SERVED = Path(__file__).with_name("served-routing.json")
#: The block of 16 sorted rows the BM16 inline variant runs and the routes are sorted in.
BLOCK_M = 16
#: The tokens' formats (the shape's `dtype`): bf16 quantized inside the kernel (the BM16 inline variant), or MX fp4
#: quantized and scale-sorted before it (the fp4-token variant).
TOKENS = ("bf16", "fp4")
#: The fp4 rounding the bound allows beside the accumulation's: half an e2m1 step, at most a quarter of the value
#: above 2 and a quarter of the scale below it, the scale at most a third of the 32 values' largest magnitude.
QUANT_REL, QUANT_ABS = 0.25, 0.125
SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0
#: The byte the evaluator fills a uint8 output with (the type's minimum + 7).
SENTINEL = 7
#: Bytes of fp4 expert weights a drawn shape may hold (E x 2N x K / 2); a drawn shape past it runs with fewer
#: experts. The served layers stay below it (Kimi-K3.1-Pro TP8: 1.23e9).
WEIGHT_BYTES_MAX = 4_000_000_000
ACTS = {1: "silu", 2: "situv2"}
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_RMS = math.sqrt(sum(v * v for v in _FP4_VALUES) / 16)
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def dims(shape):
    """(M, E, topk, K, N, act) as the kernel runs them."""
    model = min(8192, max(512, _up(shape["K"], 256)))
    inter = max(128, _up(shape["N"], 128))
    experts = max(2, int(shape["E"]))
    topk = max(1, min(int(shape["topk"]), experts))
    while experts > topk and experts * 2 * inter * model // 2 > WEIGHT_BYTES_MAX:
        experts -= 1
    return int(shape["M"]), experts, topk, model, inter, int(shape.get("act", 1))


#: Production's launch at a model's layer: the tuned table row (aiter 285579b6, identical at amd-aiter 0.1.28.post1
#: and 0.1.29.post1) by aiter's padded token count (`get_padded_M`): {padded M: (BN, prefetch_hidden, xcd_swizzle)},
#: keyed by (K, N, E, topk, act). Every row is BM16, inline quant, non-temporal B loads. A bucket production runs on
#: another kernel (flydsl_moe_stage1 at GLM-5.3's 1-2 tokens, Kimi's 128, 256 and 1,024; the fp4-token MXMOE
#: variant from 2,048 tokens) takes the nearest bucket's row; any other layer takes `_DEFAULT`. (Kimi's table has a
#: 3-token row too, which aiter never reads: get_padded_M(3) is 4.)
_LAUNCHES = {
    (6144, 256, 257, 9, 1): {  # GLM-5.3 MXFP4 TP8: glm5_fp4_tuned_fmoe.csv
        4: (128, True, 4), 8: (256, False, 0), 16: (256, False, 0), 32: (128, True, 4), 64: (256, False, 0),
        128: (128, True, 4)},
    (3584, 384, 896, 16, 2): {  # Kimi-K3 / Kimi-K3.1-Pro MXFP4 (vLLM): kimik3_a4w4_tuned_fmoe.csv
        1: (128, True, 4), 2: (128, True, 0), 4: (256, False, 4), 8: (256, False, 4), 16: (256, False, 0),
        32: (256, False, 4), 64: (256, False, 4), 512: (128, False, 2)},
}


#: The fp4-token variant's tuned rows (kimik3_a4w4_tuned_fmoe.csv, the same at 98237ce4, amd-aiter 0.1.28.post1 and
#: 0.1.29.post1; the capture's prefill launches agree) by padded token count: {padded M: (BM, BN, use_nt,
#: xcd_swizzle)}, keyed by (K, N, E, topk, act). Every row is BK 256, no inline quantization, the regular output scale
#: layout. A bucket production runs on another kernel takes the nearest row; any other layer takes aiter's heuristic
#: MXMOE fallback (`get_2stage_cfgs` with no row: 64-row blocks below 512 tokens, 128 from it, BN 256, the XCD group
#: the per-expert rows give, capped at 6; `fp4_default`).
_FP4_LAUNCHES = {
    (3584, 384, 896, 16, 2): {
        2048: (64, 256, True, 2), 4096: (128, 256, False, 1), 8192: (64, 256, False, 2), 16384: (64, 256, False, 2),
        32768: (128, 256, False, 2)},
}


def padded_m(tokens):
    """aiter's `get_padded_M` below 32,768 tokens: the next power of two."""
    return 1 << max(0, math.ceil(math.log2(max(1, tokens))))


def tokens_of(shape):
    """The shape's token format (`dtype`): `bf16` (the BM16 inline variant) or `fp4` (the fp4-token variant)."""
    found = shape.get("dtype", "bf16")
    if found not in TOKENS:
        raise ValueError(f"unknown token format {found!r}")
    return found


def fp4_default(tokens, experts, topk):
    """aiter's heuristic MXMOE fallback launch (`moe_default`): (BM, BN, use_nt, xcd_swizzle)."""
    bucket = padded_m(tokens)
    block = 64 if bucket < 512 else 128
    per_expert = -(-bucket * topk // experts)
    swizzle = min(6, max(1, -(-per_expert // block)))
    return block, 256, False, swizzle if swizzle > 1 else 0


def launch(shape):
    """Production's launch at this size: the routing block (`block_m`, the variant's BM: 16 inline, 64 or 128 for fp4
    tokens), BN (the N tile over gate and up), the hidden-state prefetch (inline only), the non-temporal B loads (on for
    BM16; the fp4 row's) and the XCD swizzle group. The adapter's launch; the routing block fixes the order the inputs
    are sorted in."""
    tokens, experts, topk, model, inter, act = dims(shape)
    bucket = padded_m(tokens)

    def nearest(table):
        return table[min(table, key=lambda m: (abs(math.log2(m) - math.log2(bucket)), m))]

    if tokens_of(shape) == "fp4":
        table = _FP4_LAUNCHES.get((model, inter, experts, topk, act))
        bm, bn, use_nt, xcd = nearest(table) if table else fp4_default(tokens, experts, topk)
        return {"block_m": bm, "BN": bn, "prefetch_hidden": False, "use_nt": use_nt, "xcd_swizzle": xcd}
    table = _LAUNCHES.get((model, inter, experts, topk, act))
    if table:
        bn, hpf, xcd = nearest(table)
    else:
        bn, hpf, xcd = 256 if (2 * inter) % 256 == 0 else 128, False, 0
    return {"block_m": BLOCK_M, "BN": bn, "prefetch_hidden": hpf, "use_nt": True, "xcd_swizzle": xcd}


launch_for = launch


# ---- MX formats -------------------------------------------------------------------------------------------------


def e8m0_value(code, dtype=torch.float64):
    """2^(code - 127) of e8m0 bytes."""
    return torch.exp2(code.to(torch.int32).to(dtype) - 127.0)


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


def e8m0_roundup(amax):
    """The kernel's e8m0 code of 32 values' largest magnitude (fp32 `amax`): `amax * (1/6)` in fp32, its exponent
    rounded up unless the mantissa is exactly 1, at most 254 (aiter `_e8m0_roundup`, max_norm 6)."""
    ratio = amax.to(torch.float32) * torch.tensor(1.0 / 6.0, dtype=torch.float32, device=amax.device)
    bits = ratio.contiguous().view(torch.int32).to(torch.int64)
    return (((bits + 0x7FFFFF) >> 23) & 0xFF).clamp(max=254).to(torch.uint8)


def inline_quant(hidden):
    """The kernel's MX fp4 quantization of bf16 tokens [M, K]: packed e2m1 codes [M, K / 2] and e8m0 scales
    [M, K / 32]. The group maximum is taken on the bf16 bits (sign cleared), the scale is `e8m0_roundup` of it, each
    value is divided by the scale (a power of two, exact) and rounded to the nearest e2m1 code, ties to even."""
    tokens, model = hidden.shape
    blocks = hidden.view(tokens, model // 32, 32)
    bits = blocks.contiguous().view(torch.int16).to(torch.int32) & 0x7FFF
    amax = (bits.amax(dim=-1) << 16).view(torch.float32)
    code = e8m0_roundup(amax)
    q = fp4_codes(blocks.to(torch.float32) / e8m0_value(code, torch.float32)[..., None]).reshape(tokens, model)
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
    """The routed-row tile layout of e8m0 scales [R, C] (R a multiple of 32, C of 8), as `e8m0_shuffle` writes it."""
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


def chunk_dwords(inter):
    """Dwords of one 16-row chunk of the native output scale layout: the N / 32 groups padded to 8, 64 per 8
    (`kas_per_chunk_dw_for`)."""
    return _up(inter // 32, 8) // 8 * 64


def tile_scale_byte(row, group, inter):
    """The byte holding sorted row `row`'s scale of 32-value group `group` in the routed-row tile layout (32-row
    chunks of `chunk_dwords` dwords, `mx_scale_shuffle_idx`), which the fp4-token variant writes and its layout stage 2
    reads: dword `(row // 32) * chunk_dwords + (group // 8) * 64 + (group % 4) * 16 + row % 16`, byte
    `2 * ((group // 4) % 2) + (row % 32) // 16`."""
    dword = (row // 32) * chunk_dwords(inter) + (group // 8) * 64 + (group % 4) * 16 + row % 16
    return dword * 4 + 2 * ((group // 4) % 2) + (row % 32) // 16


def native_scale_bytes(row, group, inter):
    """The two bytes holding sorted row `row`'s scale of 32-value group `group` in the native BM16 layout aiter's
    GEMM1 writes and its GEMM2 reads: dword `(row // 16) * chunk_dwords + (group // 8) * 64 + (group % 4) * 16 +
    row % 16`, bytes `2 * ((group // 4) % 2)` and the next (the scale written twice, one per GEMM2 MFMA selector)."""
    dword = (row // 16) * chunk_dwords(inter) + (group // 8) * 64 + (group % 4) * 16 + row % 16
    first = dword * 4 + 2 * ((group // 4) % 2)
    return first, first + 1


def sort_routes(ids, topk_weights, experts, block):
    """moe_sorting's buffers: the routes of each expert in token order, padded to whole blocks; ids pack
    `slot << 24 | token`, padding `topk << 24 | M`; one expert id per block (-1 past the used ones); `num_valid` =
    [rows in used blocks, M]; sized `M * topk + E * block - topk` rounded up to the block, as aiter sizes them."""
    tokens, topk = ids.shape
    device = ids.device
    flat = ids.reshape(-1).long()
    token = torch.arange(tokens, device=device).repeat_interleave(topk)
    slot = torch.arange(topk, device=device).repeat(tokens)
    counts = torch.bincount(flat, minlength=experts)
    padded = (counts + block - 1) // block * block
    start = torch.cumsum(padded, 0) - padded
    order = torch.argsort(flat * tokens + token)
    expert = flat[order]
    dest = start[expert] + torch.arange(expert.numel(), device=device) - (torch.cumsum(counts, 0) - counts)[expert]
    size = _up(tokens * topk + experts * block - topk, block)
    sorted_ids = torch.full((size,), (topk << 24) | tokens, dtype=torch.int32, device=device)
    sorted_ids[dest] = ((slot[order] << 24) | token[order]).to(torch.int32)
    expert_ids = torch.full((size // block,), -1, dtype=torch.int32, device=device)
    owners = torch.repeat_interleave(torch.arange(experts, device=device), padded // block)
    expert_ids[: owners.numel()] = owners.to(torch.int32)
    valid = torch.tensor([int(padded.sum()), tokens], dtype=torch.int32, device=device)
    return sorted_ids, expert_ids, valid


def sorted_rows(shape):
    tokens, experts, topk, _, _, _ = dims(shape)
    block = launch(shape)["block_m"]
    return _up(tokens * topk + experts * block - topk, block)


def scale_buffer_shape(shape):
    """The output scale buffer aiter's `_mxfp4_a4w4_stage1` (98237ce4) allocates: [rows, N / 32] uint8, rows covering
    rows x max(64, N / 16) bytes (and for the native layout one padded chunk per 16-row block), rounded up to 32. It
    holds every byte the stock (7a8a0a37) writes: N / 32 rounded up to 8 bytes a row in the routed-row tile layout,
    twice that in the native one."""
    _, _, _, _, inter, _ = dims(shape)
    rows = sorted_rows(shape)
    cols = inter // 32
    size = rows * max(64, cols * 2)
    if tokens_of(shape) == "bf16":
        size = max(size, -(-rows // BLOCK_M) * chunk_dwords(inter) * 4)
    return _up(-(-size // cols), 32), cols


def sorted_token_scales(scale, ids, valid, tokens, block):
    """The fp4-token variant's A scales by sorted row in the layout the GEMM reads (production's
    `fused_dynamic_mxfp4_quant_moe_sort` writes it; so does `mxfp4_moe_sort_scales`): the routed-row tile layout of
    each row's token scales, a padding row (or a row past the valid ones in a used block) taking token 0's (padding
    rows are not read back), blocks past the used ones zero; flat bytes, the buffer `_mxfp4_a4w4_stage1` allocates (rows rounded up to 32,
    twice the K / 32 columns)."""
    rows, cols = ids.numel(), scale.shape[1]
    used = -(-int(valid[0]) // block) * block
    token = ids.long() & 0xFFFFFF
    token = torch.where((token < tokens) & (torch.arange(rows) < int(valid[0])), token, torch.zeros_like(token))
    dense = torch.zeros((_up(rows, 32), _up(cols, 8)), dtype=torch.uint8)
    dense[:used, :cols] = scale[token[:used]]
    out = torch.zeros(_up(rows, 32) * cols * 2, dtype=torch.uint8)
    tiled = tile_scales(dense).reshape(-1)
    out[: tiled.numel()] = tiled
    return out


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


def routing(tokens, experts, topk, distribution, generator, device):
    """Each token's `topk` distinct experts, uniform (`signed_spread`) or skewed toward a few (`structured`:
    popularity 1 / rank over a random order); with E odd the last expert is the fused shared expert, in every token's
    last slot. A stable sort, not torch.topk: the worker and the oracle draw the inputs in separate processes."""
    shared = int(experts % 2 == 1 and topk > 1)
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
    """The measured step profile a shape's `routing` names ("<model>/decode/<requests>" or "<model>/prefill"), and
    whether the shape fuses a shared expert (one expert and one route more than the profile's model): the mean
    expert-row count of one MoE launch by expert rank, busiest first (a served routing profile)."""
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
    """Rows per expert rank: the profile scaled to tokens * topk rows, capped at one row per token, then rounded
    systematically from `offset` in [0, 1), so each rank gets the floor or the ceiling of its expected rows."""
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
    for rank in range(experts):
        while counts[rank] > tokens:
            room = int(torch.nonzero(counts < tokens)[0])
            counts[rank] -= 1
            counts[room] += 1
    return counts


def served_routing(spec, tokens, experts, topk, generator, device):
    """Top-k experts per token with the per-expert loads of a measured serving step (`served_entry`), as
    aiter.moe-stage1-fp8xfp4 draws them; built on the CPU, so the worker and the oracle get the same routing."""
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
    _, _, _, _, inter, _ = dims(shape)
    tokens_of(shape)
    return {"out": ((sorted_rows(shape), inter // 2), torch.uint8),
            "out_scale": (scale_buffer_shape(shape), torch.uint8)}


#: The host threads make_inputs runs its route sort and scale gathers on (as the a4w4 stage tasks: a 16,384-token
#: sort on the process's default of one thread per core spends more on the pool than on the work).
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
    hidden = _values((tokens, model), distribution, generator, device).to(torch.bfloat16)
    w1, w1_scale = experts_mxfp4(experts, 2 * inter, model, generator, device)
    # The sort runs on the host: torch picks a GPU index kernel by index size, and a call's inputs must not launch a
    # kernel the evaluator never ran before its fence.
    ids, expert_ids, valid = sort_routes(topk_ids.cpu(), topk_weights.cpu(), experts, block)
    inputs = {
        "w1": shuffle_weight(w1),
        "w1_scale": e8m0_shuffle(w1_scale),
        "sorted_token_ids": ids.to(device),
        "sorted_expert_ids": expert_ids.to(device),
        "num_valid_ids": valid.to(device),
        "m_indices": (ids & 0xFFFFFF).to(device),
        "topk_ids": topk_ids,
    }
    if tokens_of(shape) == "fp4":
        # the tokens quantized under the inline variant's rule, token-major, and their scales sorted by route, as
        # production's fused_dynamic_mxfp4_quant_moe_sort hands them to the GEMM
        codes, scale = inline_quant(hidden)
        inputs.update(a_quant=codes, a_scale_tokens=scale,
                      a_scale_sorted=sorted_token_scales(scale.cpu(), ids, valid, tokens, block).to(device))
        return inputs
    # aiter's `_mxfp4_a4w4_stage1_fw` allocates the packed-token buffer the inline variant never reads.
    inputs.update(hidden_states=hidden, a_quant=torch.empty((tokens, model // 2), dtype=torch.uint8, device=device))
    return inputs


# ---- reference ---------------------------------------------------------------------------------------------------


def _expert_w1(inputs, shape, expert, dtype):
    """Dequantized W1[expert] [2N, K] (gate rows, then up rows) from the shuffled codes and scales."""
    _, _, _, model, inter, _ = dims(shape)
    rows = 2 * inter
    codes = unshuffle_weight(inputs["w1"][expert : expert + 1])[0]
    scale = untile_scales(inputs["w1_scale"][expert * rows : (expert + 1) * rows])[:, : model // 32]
    return (fp4_values(codes, dtype).view(rows, model // 32, 32) * e8m0_value(scale, dtype)[..., None]).view(rows, model)


def _tokens(inputs, shape, dtype):
    """The tokens as the kernel reads them, dequantized: its own quantization of the bf16 tokens (`inline_quant`), or
    the fp4 tokens' codes and scales."""
    tokens, _, _, model, _, _ = dims(shape)
    if tokens_of(shape) == "fp4":
        codes, scale = inputs["a_quant"], inputs["a_scale_tokens"]
    else:
        codes, scale = inline_quant(inputs["hidden_states"])
    a = fp4_values(codes, dtype).view(tokens, model // 32, 32)
    return (a * e8m0_value(scale, dtype)[..., None]).view(tokens, model)


def activation(g, u, act):
    if act == 1:
        return F.silu(g) * u
    return SITU_BETA * torch.tanh(g / SITU_BETA) * torch.sigmoid(g) * (SITU_LINEAR_BETA * torch.tanh(u / SITU_LINEAR_BETA))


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


def _route_rows(inputs, shape):
    """Each sorted row's route `token * topk + slot`, -1 where the row is padding."""
    tokens, _, topk, _, _, _ = dims(shape)
    ids = inputs["sorted_token_ids"].long()
    token, slot = ids & 0xFFFFFF, ids >> 24
    valid = (token < tokens) & (torch.arange(ids.numel(), device=ids.device) < int(inputs["num_valid_ids"][0]))
    return torch.where(valid, token * topk + slot, torch.full_like(ids, -1))


#: The fp64 expert weights the reference dequantizes at once, in bytes, and the streams its per-expert products run on
#: at once (as the a4w4 and a8w4 stage tasks: kimi:build's fp4-token shapes route 262,144 rows over 896 experts, and a
#: host sync and some launches per expert were most of a timed call's check). The same products on the same operands
#: as one expert after another: the values are bit-identical.
REFERENCE_BYTES = 1 << 30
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
    """Dequantized W1 [len(chosen), 2N, K] of experts `chosen` (gate rows, then up rows), as `_expert_w1` gives each."""
    _, _, _, model, inter, _ = dims(shape)
    rows, count = 2 * inter, len(chosen)
    index = torch.tensor(chosen, dtype=torch.long, device=inputs["w1"].device)
    codes = unshuffle_weight(inputs["w1"].index_select(0, index))
    scale_rows = (index[:, None] * rows + torch.arange(rows, device=index.device)).flatten()
    scale = untile_scales(inputs["w1_scale"].index_select(0, scale_rows))[:, : model // 32]
    values = fp4_values(codes, dtype).view(count, rows, model // 32, 32)
    return (values * e8m0_value(scale, dtype).view(count, rows, model // 32, 1)).view(count, rows, model)


def _gemm1(inputs, shape, dtype, scales=False):
    """Values by sorted row [rows, N], NaN at padding rows; with `scales`, each element's error scale beside them. Per
    expert, ascending, the products `a[token] @ W1[expert].T` of its routes in sorted-row order (one host sync, the
    counts; experts dequantized in groups of `REFERENCE_BYTES`, their products on `REFERENCE_STREAMS` streams); the
    activation and its slopes run on a group's rows at once, element by element, the same values."""
    tokens, _, topk, model, inter, act = dims(shape)
    a = _tokens(inputs, shape, dtype)
    rows = _route_rows(inputs, shape)
    ids = inputs["topk_ids"].long().reshape(-1)
    out = torch.full((rows.numel(), inter), float("nan"), dtype=dtype, device=a.device)
    spread = torch.full_like(out, float("nan")) if scales else None
    keep = rows >= 0
    where = torch.nonzero(keep).flatten()
    route = rows[keep]
    expert = ids.to(route.device)[route]
    order = torch.argsort(expert, stable=True)
    at_all, token_all = where[order], (route // topk)[order]
    groups, start = [], 0
    for e, count in enumerate(torch.bincount(expert).tolist()):
        if count:
            groups.append((e, start, count))
            start += count
    per = max(1, REFERENCE_BYTES // (2 * inter * model * a.element_size()))
    for first in range(0, len(groups), per):
        group = groups[first : first + per]
        w = _experts_w1(inputs, shape, [e for e, _, _ in group], dtype)
        ww = w * w if scales else None
        lo, hi = group[0][1], group[-1][1] + group[-1][2]
        at, token = at_all[lo:hi], token_all[lo:hi]
        rows_a = a[token]
        squares = rows_a * rows_a if scales else None
        y = torch.empty((hi - lo, 2 * inter), dtype=dtype, device=a.device)
        r = torch.empty_like(y) if scales else None
        calls = []
        for index, (_, begin, count) in enumerate(group):
            part = slice(begin - lo, begin - lo + count)
            calls.append(lambda part=part, index=index: torch.matmul(rows_a[part], w[index].T, out=y[part]))
            if scales:
                calls.append(lambda part=part, index=index: torch.matmul(squares[part], ww[index].T, out=r[part]))
        _concurrently(calls, a.device)
        g, u = y[:, :inter], y[:, inter:]
        out[at] = activation(g, u, act)
        if scales:
            rms = r.sqrt()
            dg, du = _activation_slopes(g, u, act)
            spread[at] = ((dg * rms[:, :inter]) ** 2 + (du * rms[:, inter:]) ** 2).sqrt()
    return (out, spread) if scales else out


#: The last reference's error scales, keyed by its inputs: the oracle asks for `bound` right after `reference`.
_SPREAD = {}


def reference(inputs, shape):
    out, spread = _gemm1(inputs, shape, torch.float64, scales=True)
    _SPREAD.clear()
    _SPREAD[id(inputs["w1"])] = spread
    return {"out": out}


def scale(name, ref, inputs, shape):
    """Each output element's error scale: the RMS sizes sqrt(sum_k (a_k w_k)^2) of its gate and up dot products,
    carried through the activation's slopes; what an fp32 accumulation's error grows with."""
    spread = _SPREAD.get(id(inputs["w1"]))
    return spread if spread is not None else _gemm1(inputs, shape, torch.float64, scales=True)[1]


#: The error scale's weight beside |out| in the bound.
SCALE_WEIGHT = 2.0 ** -5.3


def _group_amax(values):
    """Each element's 32-value group's largest magnitude (NaN as 0), the size an MX scale is made from."""
    inter = values.shape[-1]
    amax = values.abs().nan_to_num(0.0).reshape(-1, inter // 32, 32).amax(-1, keepdim=True)
    return amax.expand(-1, -1, 32).reshape(values.shape)


def bound(name, ref, tolerance, inputs, shape):
    """t (|out| + SCALE_WEIGHT scale) + 2^-24 RMS(out) + q (QUANT_REL |out| + QUANT_ABS group maximum): t the
    accumulation's share, q the MX fp4 output rounding's (half an e2m1 step under a scale of at most a third of the
    group maximum), `tolerance` {"t", "q"} as task.json states (set from production's kernels). 1 at padding rows (NaN in the
    reference, and in the decoded output whatever the kernel wrote there)."""
    t, q = float(tolerance["t"]), float(tolerance["q"])
    owned = ~torch.isnan(ref)
    floor = 2.0 ** -24 * float(ref[owned].square().mean().sqrt()) if bool(owned.any()) else 0.0
    limit = t * (ref.abs() + SCALE_WEIGHT * scale(name, ref, inputs, shape).nan_to_num(0.0)) + floor
    limit = limit + q * (QUANT_REL * ref.abs() + QUANT_ABS * _group_amax(ref))
    return torch.where(owned, limit, torch.ones_like(limit))


# ---- the MX fp4 output -----------------------------------------------------------------------------------------


#: The outputs `decode` turns into values, and the scales it reads beside them (dumped whole even when the codes are
#: sampled).
DECODED_OUTPUTS = ("out",)
WHOLE_OUTPUTS = ("out_scale",)


def _row_scales(scales, rows, inter):
    """The e8m0 code of each (row, group) of `rows` from the native layout, -1 where its two bytes differ."""
    flat = scales.reshape(-1).to(torch.int32)
    groups = torch.arange(inter // 32, device=rows.device)
    first, second = native_scale_bytes(rows[:, None], groups[None, :], inter)
    a, b = flat[first], flat[second]
    return torch.where(a == b, a, torch.full_like(a, -1))


def _row_scales_tiled(scales, rows, inter):
    """The e8m0 code of each (row, group) of `rows` from the routed-row tile layout (the fp4-token variant's)."""
    flat = scales.reshape(-1).to(torch.int32)
    groups = torch.arange(inter // 32, device=rows.device)
    return flat[tile_scale_byte(rows[:, None], groups[None, :], inter)]


def decode(name, stored, index, outputs, inputs, shape):
    """The values the kernel wrote: each e2m1 code (two a byte, the low nibble first) times the e8m0 scale of its
    sorted row and 32-value group, in the native BM16 layout for bf16 tokens (both copies of a scale must agree: GEMM2
    reads either) or the routed-row tile layout for fp4 tokens, whole (`index` None, `[rows, N]`) or at the sampled
    flat byte positions, two values each. A padding row decodes to NaN, as the reference states it."""
    _, _, _, _, inter, _ = dims(shape)
    device = inputs["sorted_token_ids"].device
    scales = outputs.get("out_scale")
    if scales is None or isinstance(scales, dict):
        raise ValueError("the scales are missing or were sampled")
    scales = scales.to(device).view(torch.uint8)
    has = _route_rows(inputs, shape) >= 0
    nan = torch.tensor(float("nan"), dtype=torch.float64, device=device)
    raw = stored.to(device).view(torch.uint8)
    native = tokens_of(shape) == "bf16"
    if index is None:
        raw = raw.reshape(-1, inter // 2)
        rows = torch.arange(raw.shape[0], device=device)
        code = _row_scales(scales, rows, inter) if native else _row_scales_tiled(scales, rows, inter)
        value = e8m0_value(code.clamp(min=0))
        value = torch.where(code >= 0, value, nan)
        values = (fp4_values(raw).view(-1, inter // 32, 32) * value[..., None]).view(-1, inter)
        return torch.where(has[:, None], values, nan), None
    flat = index.to(device).long()
    row, byte = flat // (inter // 2), flat % (inter // 2)
    group = (2 * byte) // 32
    if native:
        first, second = native_scale_bytes(row, group, inter)
        a, b = scales.reshape(-1)[first].to(torch.int32), scales.reshape(-1)[second].to(torch.int32)
        value = torch.where(a == b, e8m0_value(a), nan)
    else:
        value = e8m0_value(scales.reshape(-1)[tile_scale_byte(row, group, inter)].to(torch.int32))
    values = fp4_values(raw).view(-1, 2) * value[:, None]
    values = torch.where(has[row][:, None], values, nan)
    at = torch.stack((2 * flat, 2 * flat + 1), dim=1)
    return values.flatten(), at.flatten()


def torch_eager(inputs, outputs, shape):
    """The kernel's computation in torch: the quantized tokens, fp32 GEMMs per expert, the activation, then the MX fp4
    output by sorted row with the kernel's scale rule, the scales written twice in the native layout."""
    _, _, _, _, inter, _ = dims(shape)
    got = _gemm1(inputs, shape, torch.float32)
    has = _route_rows(inputs, shape) >= 0
    blocks = got.nan_to_num(0.0).reshape(-1, inter // 32, 32)
    code = e8m0_roundup(blocks.abs().amax(-1))
    q = fp4_codes((blocks / e8m0_value(code, torch.float32)[..., None]).reshape(-1, inter))
    packed = q[:, 0::2] | (q[:, 1::2] << 4)
    outputs["out"][has] = packed[has]
    rows = torch.nonzero(has).flatten()
    groups = torch.arange(inter // 32, device=rows.device)
    flat = outputs["out_scale"].view(-1)
    if tokens_of(shape) == "fp4":
        flat[tile_scale_byte(rows[:, None], groups[None, :], inter).reshape(-1)] = code[rows].reshape(-1)
        return
    first, second = native_scale_bytes(rows[:, None], groups[None, :], inter)
    flat[first.reshape(-1)] = code[rows].reshape(-1)
    flat[second.reshape(-1)] = code[rows].reshape(-1)


# ---- adapter -----------------------------------------------------------------------------------------------------


#: The launch keywords a production baseline may set per token format: BM 16, the inline quantization and the
#: non-temporal B loads are the bf16 variant itself; the fp4-token variant's BM is its routing block, and it takes no
#: hidden prefetch (which reads the bf16 tokens).
LAUNCH_KEYS = {"bf16": ("BN", "prefetch_hidden", "xcd_swizzle"), "fp4": ("BN", "use_nt", "xcd_swizzle")}


#: Where the stock's entry is: aiter's file ported into FlyDSL's tree (stock patch aiter-flydsl-7a8a0a37), and where
#: production's own copy is in an external environment at a configuration's pin (the own-pin external).
STOCK, PRODUCTION = "kernels.aiter", "aiter.ops.flydsl"


def prepare(shape, inputs, outputs, launch=None, package=STOCK):
    """The stock entry (`package`'s: the tree's, or production's own for the own-pin external) with production's
    launch at the shape (`launch`), or with a production baseline's `launch` (its keys in the token format's
    LAUNCH_KEYS; `block_m`, when given, must be the routing block the inputs are sorted in)."""
    flydsl_mxfp4_gemm1 = importlib.import_module(f"{package}.mxfp4_gemm1_kernels").flydsl_mxfp4_gemm1

    _, experts, topk, model, inter, act = dims(shape)
    fmt = tokens_of(shape)
    cfg = launch_for(shape)
    override = dict(launch or {})
    if override.pop("block_m", cfg["block_m"]) != cfg["block_m"]:
        raise ValueError(f"a launch's block_m must be the routing block the inputs are sorted in ({cfg['block_m']})")
    unknown = sorted(set(override) - set(LAUNCH_KEYS[fmt]))
    if unknown:
        raise ValueError(f"unknown launch keys {unknown}")
    cfg.update(override)
    inline = fmt == "bf16"
    kwargs = {
        "BM": cfg["block_m"], "use_nt": bool(cfg["use_nt"]), "inline_quant": inline,
        "prefetch_hidden": bool(cfg["prefetch_hidden"]), "NE": experts, "D_HIDDEN": model, "D_INTER": inter,
        "topk": topk, "BN": int(cfg["BN"]), "BK": 256, "interleave": False, "xcd_swizzle": int(cfg["xcd_swizzle"]),
        "native_scale_layout": inline, "a_dtype": "fp4", "out_dtype": "fp4", "act": ACTS[act],
        "swiglu_limit": float("inf"), "bias": None, "num_waves": 4, "k_wave": 1,
    }
    if act == 2:
        kwargs.update(situ_beta=SITU_BETA, situ_linear_beta=SITU_LINEAR_BETA)
    return flydsl_mxfp4_gemm1, kwargs


def run(launch_, inputs, outputs, shape):
    """One call, as aiter's `_mxfp4_a4w4_stage1` makes it: for an inline-quant row with the bf16 tokens (the packed
    and scale buffers unread), for an fp4-token row with the packed tokens and their route-sorted scales (the bf16
    tokens unread: the packed buffer stands in for their pointer)."""
    entry, kwargs = launch_
    if kwargs["inline_quant"]:
        scales, hidden = inputs["a_quant"][:0].view(-1), inputs["hidden_states"]
    else:
        scales, hidden = inputs["a_scale_sorted"], inputs["a_quant"]
    entry(
        a_quant=inputs["a_quant"], a_scale_sorted_shuffled=scales,
        w1_u8=inputs["w1"], w1_scale_u8=inputs["w1_scale"], sorted_expert_ids=inputs["sorted_expert_ids"],
        cumsum_tensor=inputs["num_valid_ids"], m_indices=inputs["m_indices"], inter_sorted_quant=outputs["out"],
        inter_sorted_shuffled_scale=outputs["out_scale"], hidden_states=hidden,
        n_tokens=inputs["a_quant"].shape[0], **kwargs,
    )


# ---- external: production's own kernel at the configuration's pin -----------------------------------------------


def external_aiter_own_pin(shape, inputs, outputs, launch=None):
    """What production runs where it runs this task's kernel: aiter's `flydsl_mxfp4_gemm1` as the configuration's own
    image carries it (the external environment's aiter and FlyDSL, at the configuration's pin; the stock is aiter
    7a8a0a37's copy on the pinned FlyDSL release), through this task's own entry on the same inputs and outputs, with
    production's launch (`launch`, as `prepare` takes it: a dict or its JSON; none: the task's launch table, which
    is production's where the task says so)."""
    launch = json.loads(launch) if isinstance(launch, str) else (launch or None)
    made = prepare(shape, inputs, outputs, launch=launch, package=PRODUCTION)
    return lambda staged, outs: run(made, staged, outs, shape)
