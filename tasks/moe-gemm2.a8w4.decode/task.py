"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): MXFP4 MoE stage 2, MX fp8 routed rows x MX fp4 down experts.

`out[t, :] = sum_s w[t, s] * dequant(a2[t, s]) @ dequant(W2[e])^T`, `e = topk_ids[t, s]`, accumulated into
the token's row.

The stock is aiter's `aiter/ops/flydsl/kernels/mxmoe_dispatcher.py::mxfp4_moe_gemm2` (kernel
`kernels/mxmoe_gemm_v2.py`), in FlyDSL's tree as `kernels/aiter/kernels/mxmoe_dispatcher.py` (stock patch
aiter-flydsl-7a8a0a37), which DeepSeek-V4.1-Flash serves stage 2 of every MoE layer with up to 4095 tokens
(capture: 271,979 calls; prefill chunks of 4096 and more run `flydsl_moe_stage2`) and Kimi serves its prefill
stage 2 with (its decode stage 2 runs aiter's opus a8w4 kernel). Inputs are made in the layouts it reads, in plain
torch: the routed rows are MX fp8 (e4m3, one e8m0 scale per 32 values, RCEIL), stored in sorted-row order with
their scales in the routed-row tile layout the stage-1 epilogue writes; experts are MX fp4 (e2m1) preshuffled as
`shuffle_weight_a16w4(w2, 16, gate_up=False)` and `shuffle_scale_a16w4(scale, E, gate_up=False)`; routes are
sorted in `moe_sorting`'s format with their weights. The reference dequantizes exactly those codes and scales and
computes in fp64.

The epilog is production's at the shape, its `dtype`: `bf16`, the `atomic` epilog, each route adding its weighted
row into a zeroed bf16 output, so the order of the additions is free and each addition rounds (nondeterministic in the
last bits; the bound's atol covers it; the adapter zeroes the output inside the call, where production's sort kernel
zeroes it); `bf16-reduce`, the `reduce` epilog production's tuned rows name for DeepSeek-V4-Pro's verify steps
(`dsv4_fp8fp4_tuned_fmoe.csv`, `flydsl_moe2_layout_..._reduce_*`) and DeepSeek-V4.1-Flash's prefill at TP4 and TP8
under vLLM: each route writes its weighted row to a per-route buffer `[M, topk, K]` the call allocates, as aiter's
`_flydsl_v2_stage2_wrapper` does, and aiter's FlyDSL reduction (`moe_kernels._run_moe_reduction`) sums a token's
routes into the output, both kernels in the call.

Trusted task layer: shapes and inputs, the fp64 reference, the PyTorch-eager baseline, the adapter that calls
the entry point of the tree under test and the element-wise bound. Loaded by path by the worker and the oracle.

Shape keys (the layer's, as the stage-1 task states them): `M` tokens, `E` experts (with E odd, expert E-1 is
a fused shared expert in every token's last slot), `topk`, `K` model dim (the output width; a multiple of 128,
at most 8192), `N` inter dim (the reduction; a multiple of 128), `dtype` (the bf16 output and the epilog: `bf16` atomic,
`bf16-reduce`), and optionally `routing`, the
measured serving step whose per-expert loads the routing follows (`served_routing`); without it the routing is
`routing`'s.

This task layer adds two optional shape keys:

- `block_m`, the routing block production sorts the routes in at this shape (its kernel's sort block, SBM: the
  `_sbm<n>` of `flydsl_moe2_layout_afp8_wfp4_bf16_t64x128x128_atomic_sbm128`, else its tile M): the inputs are sorted
  in it and `launch` takes it before the token rule, which picks the block only where the shape states none. The M
  tile (BM) is a launch parameter (`tile_m`, default the block): production's layout kernels run BM 64 on routes
  sorted in 128, which the stock entry takes as `BM` and `SBM`.
- `value_transform` (`x3`, `x0.1` or `neg`): the routed rows' values scaled by 3 or 0.1, or negated, before their MX
  fp8 quantization (the generality gate's value-distribution probe on a hidden shape; no public shape states one).

The inter dim stays padded to 128 (`dims`): production pads the checkpoint's intermediate to a multiple of 128 when it
loads the experts (DeepSeek-V4.1-Flash's 576 a rank at TP4 runs 640-wide: SGLang's AMD FP4 expert path, `fp4_k_align =
128`; vLLM's TP4 capture feeds stage 2 640-wide rows), so a shape's `N` 576 is the 640-wide kernel production runs.
"""

import importlib
import json
import math
from pathlib import Path

import torch

SERVED = Path(__file__).with_name("served-routing.json")
OUT = {"bf16": torch.bfloat16, "bf16-reduce": torch.bfloat16}
#: Each `dtype`'s epilog (production's at the shape).
EPILOGS = {"bf16": "atomic", "bf16-reduce": "reduce"}
FP8 = torch.float8_e4m3fn
#: Bytes of fp4 expert weights a drawn shape may hold (E x K x N / 2); a drawn shape past it runs with fewer experts.
WEIGHT_BYTES_MAX = 4_000_000_000
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_RMS = math.sqrt(sum(v * v for v in _FP4_VALUES) / 16)


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def dims(shape):
    """(M, E, topk, K, N) as the kernel runs them."""
    model = min(8192, max(128, _up(shape["K"], 128)))
    inter = max(128, _up(shape["N"], 128))
    topk = max(1, min(int(shape["topk"]), int(shape["E"])))
    experts = max(int(shape["E"]), topk)
    while experts > topk and experts * model * inter // 2 > WEIGHT_BYTES_MAX:
        experts -= 1
    return int(shape["M"]), experts, topk, model, inter


#: The routing blocks a shape may state (`block_m`, the sort block SBM) and the M tiles a launch may name (`tile_m`).
BLOCKS = (16, 32, 64, 128)


def launch(shape):
    """Production's launch parameters at this size (the captures' mxfp4_moe_gemm2 calls): `block_m` (SBM, the
    routing block, which fixes the sorted layout: the shape's where it states one, else the token rule's), `tile_m`
    (BM, the block unless a launch names another), BN, BK, use_nt. The adapter's launch; the routing block fixes the
    sorted layout."""
    tokens = dims(shape)[0]
    block = 32 if tokens <= 1024 else 64 if tokens < 2048 else 128
    if shape.get("block_m") is not None:
        block = int(shape["block_m"])
        if block not in BLOCKS:
            raise ValueError(f"block_m {block} is not one of {BLOCKS}")
    model = dims(shape)[3]
    return {"block_m": block, "tile_m": block, "BN": 128 if tokens == 1 or model % 256 else 256, "BK": 128,
            "use_nt": True}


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


def route_rows(tokens, topk, inter, distribution, generator, device):
    """The stage-2 input: one row of the intermediate per route (t, s), MX fp8, from `_values` (zero-mean,
    `signed_spread` rows up to 64x apart)."""
    return quantize_mxfp8(_values((tokens * topk, inter), distribution, generator, device))


#: A shape's optional `value_transform`: the routed rows' factor before quantization (a hidden-shape probe of the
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


def output_specs(shape):
    tokens, _, _, model, _ = dims(shape)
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
    tokens, experts, topk, model, inter = dims(shape)
    block = launch(shape)["block_m"]
    generator = torch.Generator(device=device).manual_seed(seed)
    if shape.get("routing"):
        topk_ids, topk_weights = served_routing(shape["routing"], tokens, experts, topk, generator, device)
    else:
        topk_ids, topk_weights = routing(tokens, experts, topk, distribution, generator, device)
    a2, a2_scale = quantize_mxfp8(transformed(_values((tokens * topk, inter), distribution, generator, device), shape))
    w2, w2_scale = experts_mxfp4(experts, model, inter, generator, device)
    # The sort and every gather by route run on the host, as the a4w4 tasks do: torch picks its GPU index kernel by
    # index size, so a shape's input build could launch a kernel no build before the evaluator's fence ran. Same values.
    ids, weights, expert_ids, valid = sort_routes(topk_ids.cpu(), topk_weights.cpu(), experts, block)
    rows = max(ids.numel(), expert_ids.numel() * block)
    used = int(valid[0])
    info = ids[:used].long()
    token, slot = info & 0xFFFFFF, info >> 24
    keep = token < tokens
    sorted_a2 = torch.zeros((rows, inter), dtype=torch.uint8)
    sorted_a2[torch.arange(used)[keep]] = a2.view(torch.uint8).cpu()[token[keep] * topk + slot[keep]]
    tiled = sorted_scales(a2_scale.cpu(), ids, valid, tokens, topk)
    scale_rows = _up(rows, 256)
    padded = torch.zeros((scale_rows, tiled.shape[1]), dtype=torch.uint8)
    padded.view(-1)[: tiled.numel()] = tiled.view(-1)
    return {
        "inter_sorted_quant": sorted_a2.to(device),
        "inter_sorted_shuffled_scale": padded.to(device),
        "w2": shuffle_weight(w2, gate_up=False),
        "w2_scale": shuffle_scale(w2_scale, experts, gate_up=False),
        "sorted_token_ids": ids.to(device),
        "sorted_weights": weights.to(device),
        "sorted_expert_ids": expert_ids.to(device),
        "num_valid_ids": valid.to(device),
        "a2": a2,
        "a2_scale": a2_scale,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
    }


# ---- reference ---------------------------------------------------------------------------------------------------


def _routes(inputs, shape, dtype):
    tokens, _, topk, _, inter = dims(shape)
    a2 = inputs["a2"].to(torch.float32).to(dtype).view(tokens * topk, inter // 32, 32)
    return (a2 * e8m0_value(inputs["a2_scale"], dtype)[..., None]).view(tokens, topk, inter)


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


def _experts_w2(inputs, shape, chosen, dtype):
    """Dequantized W2 [len(chosen), K, N] of experts `chosen`, from the shuffled codes and scales."""
    _, _, _, model, inter = dims(shape)
    count = len(chosen)
    index = torch.tensor(chosen, dtype=torch.long, device=inputs["w2"].device)
    codes = unshuffle_weight(inputs["w2"].index_select(0, index), gate_up=False)
    scale_rows = (index[:, None] * model + torch.arange(model, device=index.device)).flatten()
    scale = unshuffle_scale(inputs["w2_scale"].index_select(0, scale_rows), count, gate_up=False)[:, : inter // 32]
    values = fp4_values(codes, dtype).view(count, model, inter // 32, 32)
    return (values * e8m0_value(scale, dtype).view(count, model, inter // 32, 1)).view(count, model, inter)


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


def _stage2(inputs, shape, dtype, scales=False):
    """Per routed expert, ascending, its routes' products with W2[expert] added into their tokens' rows, in that
    order (and with `scales` their RMS sizes)."""
    tokens, _, _, model, inter = dims(shape)
    a2 = _routes(inputs, shape, dtype)
    groups, token, slot = _by_expert(inputs["topk_ids"].long())
    w = inputs["topk_weights"].to(dtype)
    out = torch.zeros((tokens, model), dtype=dtype, device=a2.device)
    spread = torch.zeros_like(out) if scales else None
    per = max(1, REFERENCE_BYTES // (model * inter * a2.element_size()))
    for at in range(0, len(groups), per):
        group = groups[at : at + per]
        weights = _experts_w2(inputs, shape, [expert for expert, _, _ in group], dtype)
        lo, hi = group[0][1], group[-1][1] + group[-1][2]
        t, s = token[lo:hi], slot[lo:hi]
        rows, routed = a2[t, s], w[t, s, None]
        parts = [slice(start - lo, start - lo + count) for _, start, count in group]
        products = torch.empty((hi - lo, model), dtype=dtype, device=a2.device)
        _concurrently([lambda index=index, part=part: torch.matmul(rows[part], weights[index].T, out=products[part])
                       for index, part in enumerate(parts)], a2.device)
        products.mul_(routed)
        for part in parts:
            out.index_add_(0, t[part], products[part])
        if scales:
            squares, rows = weights * weights, rows * rows
            _concurrently([lambda index=index, part=part: torch.matmul(rows[part], squares[index].T, out=products[part])
                           for index, part in enumerate(parts)], a2.device)
            products.mul_(routed ** 2)
            for part in parts:
                spread.index_add_(0, t[part], products[part])
    return (out, spread.sqrt()) if scales else out


#: The last reference's error scales, keyed by its inputs: the oracle asks for `bound` right after `reference`.
_SPREAD = {}


def reference(inputs, shape):
    out, spread = _stage2(inputs, shape, torch.float64, scales=True)
    _SPREAD.clear()
    _SPREAD[id(inputs["a2"])] = spread
    return {"out": out}


def scale(name, ref, inputs, shape):
    """Each output element's error scale sqrt(sum_s w_s^2 sum_k (a_sk W_k)^2) over its routes: the size of the sum
    for zero-mean operands, and what its accumulation's error grows with, in fp32 or in the output's atomics."""
    spread = _SPREAD.get(id(inputs["a2"]))
    return spread if spread is not None else _stage2(inputs, shape, torch.float64, scales=True)[1]


#: The error scale's weight beside |out| in the bound: the bf16 atomics round partial sums at the scale of the routes'
#: products, about 7.7 times an output ulp of 2^-7 (the stock's calibrated ratio).
SCALE_WEIGHT = 7.68


def bound(name, ref, tolerance, inputs, shape):
    """t (|out| + SCALE_WEIGHT scale) + the output dtype's smallest subnormal, t the production-set task.json
    `tolerance`, which covers the bf16 atomics' rounding of the partial sums."""
    out = torch.finfo(output_specs(shape)[name][1])
    return float(tolerance) * (ref.abs() + SCALE_WEIGHT * scale(name, ref, inputs, shape)) + out.tiny * out.eps


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(_stage2(inputs, shape, torch.float32))


# ---- adapter -----------------------------------------------------------------------------------------------------


#: The launch keywords a production baseline may set: every launch keyword but the routing
#: block, which fixes the sorted layout the inputs are made in, plus the persistent grid.
LAUNCH_KEYS = ("tile_m", "BN", "BK", "use_nt", "persist", "g2_bf16_lds")


#: Where the stock's entry is: aiter's file ported into FlyDSL's tree (stock patch aiter-flydsl-7a8a0a37), and where
#: production's own copy is in an external environment at a configuration's pin (the own-pin external).
STOCK, PRODUCTION = "kernels.aiter", "aiter.ops.flydsl"


def prepare(shape, inputs, outputs, launch=None, package=STOCK):
    """The stock entry (`package`'s: the tree's, or production's own for the own-pin external) with the launch
    `launch(shape)` picks, or with a production baseline's `launch` (its keys in LAUNCH_KEYS; `block_m`, when given,
    must be the stock's, since the inputs are sorted in it)."""
    mxfp4_moe_gemm2 = importlib.import_module(f"{package}.kernels.mxmoe_dispatcher").mxfp4_moe_gemm2
    _run_moe_reduction = importlib.import_module(f"{package}.moe_kernels")._run_moe_reduction

    tokens, experts, topk, model, inter = dims(shape)
    cfg = launch_for(shape)
    override = dict(launch or {})
    if override.pop("block_m", cfg["block_m"]) != cfg["block_m"]:
        raise ValueError(f"a launch's block_m must be the routing block the inputs are sorted in ({cfg['block_m']})")
    unknown = sorted(set(override) - set(LAUNCH_KEYS))
    if unknown:
        raise ValueError(f"unknown launch keys {unknown}")
    if int(override.get("tile_m", cfg["tile_m"])) not in BLOCKS:
        raise ValueError(f"tile_m {override['tile_m']} is not one of {BLOCKS}")
    if cfg["block_m"] % int(override.get("tile_m", cfg["tile_m"])):
        # a launch's M tile must divide the routing block the inputs are sorted in (SBM a multiple of BM): a timed
        # entry's launch a hidden shape inherits at another block runs at that block's tile
        override["tile_m"] = cfg["block_m"]
    persist = bool(override.pop("persist", False))
    extra = {"g2_bf16_lds": override.pop("g2_bf16_lds")} if override.get("g2_bf16_lds") is not None else {}
    cfg.update(override)
    kwargs = {
        "M_logical": tokens, "NE": experts, "D_HIDDEN": model, "D_INTER": inter, "topk": topk, "BM": int(cfg["tile_m"]),
        "SBM": cfg["block_m"], "BN": cfg["BN"], "BK": cfg["BK"], "use_nt": cfg["use_nt"], "a_dtype": "fp8",
        "b_dtype": "fp4", "epilog": EPILOGS[shape["dtype"]], "persist": persist, "out_dtype": "bf16", **extra,
    }
    return mxfp4_moe_gemm2, _run_moe_reduction, kwargs


def run(launch_, inputs, outputs, shape):
    """One call: `atomic` zeroes the output (production's sort kernel does) and adds every route into it; `reduce`
    writes each route's row to a per-route buffer, allocated here as production's wrapper does, and sums them with
    aiter's FlyDSL reduction."""
    entry, reduction, kwargs = launch_
    out = outputs["out"]
    tokens, topk, model = kwargs["M_logical"], kwargs["topk"], kwargs["D_HIDDEN"]
    if kwargs["epilog"] == "reduce":
        target = torch.empty((tokens, topk, model), dtype=out.dtype, device=out.device)
    else:
        target = out
        out.zero_()
    entry(
        inter_sorted_quant=inputs["inter_sorted_quant"],
        inter_sorted_shuffled_scale=inputs["inter_sorted_shuffled_scale"],
        w2_u8=inputs["w2"], w2_scale_u8=inputs["w2_scale"], sorted_expert_ids=inputs["sorted_expert_ids"],
        cumsum_tensor=inputs["num_valid_ids"], sorted_token_ids=inputs["sorted_token_ids"],
        sorted_weights=inputs["sorted_weights"], out=target, max_sorted=inputs["inter_sorted_quant"].shape[0],
        **kwargs,
    )
    if kwargs["epilog"] == "reduce":
        reduction(target, out, tokens, topk, model)


# ---- external: production's opus stage 2 ------------------------------------------------------------------------


def _sorted_rows(inputs, shape, block):
    """The task's routed rows sorted in `block`: (sorted fp8 rows, their scales in the routed-row tile layout with
    rows padded to 256, sorted ids, weights, expert ids, num_valid), as `make_inputs` builds them for its own block."""
    tokens, experts, topk, _, inter = dims(shape)
    ids, weights, expert_ids, valid = sort_routes(inputs["topk_ids"], inputs["topk_weights"], experts, block)
    rows = max(ids.numel(), expert_ids.numel() * block)
    used = int(valid[0])
    info = ids[:used].long()
    token, slot = info & 0xFFFFFF, info >> 24
    keep = token < tokens
    device = ids.device
    sorted_a2 = torch.zeros((rows, inter), dtype=torch.uint8, device=device)
    sorted_a2[torch.arange(used, device=device)[keep]] = inputs["a2"].view(torch.uint8)[token[keep] * topk + slot[keep]]
    tiled = sorted_scales(inputs["a2_scale"], ids, valid, tokens, topk)
    padded = torch.zeros((_up(rows, 256), tiled.shape[1]), dtype=torch.uint8, device=device)
    padded.view(-1)[: tiled.numel()] = tiled.view(-1)
    return sorted_a2, padded, ids, weights, expert_ids, valid


def external_aiter_opus_stage2(shape, inputs, outputs, kernel):
    """What production runs for stage 2 where the configuration's tuned row names an opus a8w4 kernel (`kernel`, the
    row's kernelName2): aiter's `opus_moe_stage2_a8w4_fwd` with that row's launch plan (its sort block, direct atomic
    output or MX fp8 per-route output reduced by `opus_moe_stage2_reduce_token_slot_route_output_fwd`), on the routed
    MX fp8 rows in sorted order with their routed-row tile scales, as the stage-1 epilogue or aiter's fp8 quant-sort
    writes them for a stage 2 (both kernels of the row read these and the same MX fp4 experts and scales), sorted in
    the kernel's block outside the window. The aiter is the external environment's, at the configuration's pin."""
    from aiter.ops.opus import moe_stage2_a8w4 as opus

    tokens, _, topk, _, _ = dims(shape)
    instance = opus.opus_a8w4_stage2_instance_from_name(kernel)
    if instance is None:
        raise ValueError(f"no opus a8w4 stage-2 kernel {kernel!r} at this aiter")
    plan = opus.stage2_launch_config(instance.kid)
    import aiter

    fp4, e8m0 = getattr(aiter.dtypes, "fp4x2", torch.uint8), getattr(aiter.dtypes, "fp8_e8m0", torch.uint8)

    def stage(inputs):
        a2, scale, ids, weights, expert_ids, valid = _sorted_rows(inputs, shape, plan.sort_block_m)
        return {"a2": a2.view(FP8), "scale": scale.view(e8m0), "w2": inputs["w2"].view(fp4),
                "w2_scale": inputs["w2_scale"].view(e8m0), "ids": ids, "weights": weights, "expert_ids": expert_ids,
                "valid": valid}

    def call(staged, outputs):
        outputs["out"].zero_()
        opus.opus_moe_stage2_a8w4_fwd(
            staged["a2"], staged["w2"], staged["scale"], staged["w2_scale"], staged["ids"], staged["weights"],
            staged["expert_ids"], staged["valid"], launch=plan, inter_dim_pad=0, out=outputs["out"],
            token_num=tokens, topk=topk, route_out_dtype="fp8" if plan.route_out_fp8 else None)

    return stage, call


def external_aiter_flydsl_stage2(shape, inputs, outputs, kernel):
    """What production runs for stage 2 where its tables have no row for the layer and aiter's untuned default picks
    aiter's FlyDSL `flydsl_moe_stage2` (`kernel`, e.g. `flydsl_moe2_afp8_wfp4_bf16_t32x128x128_atomic_bnt2`):
    fused_moe's own `_flydsl_stage2_wrapper` with that name, on the routed MX fp8 rows in token order [M, topk, N]
    with their scales in the routed-row tile layout (sorted rows, padded to 256), the same MX fp4 experts and scales,
    sorted in the kernel's block outside the window. aiter, and the FlyDSL that compiles its kernel, are the external
    environment's (the configuration's image's)."""
    import aiter
    from aiter import fused_moe
    from aiter.ops.flydsl import moe_kernels

    tokens, _, topk, _, inter = dims(shape)
    parsed = moe_kernels.get_flydsl_kernel_params(kernel)
    if parsed is None:
        raise ValueError(f"no FlyDSL stage-2 kernel {kernel!r} at this aiter")
    block = parsed.get("sort_block_m", 0) or parsed["tile_m"]
    fp4, e8m0 = getattr(aiter.dtypes, "fp4x2", torch.uint8), getattr(aiter.dtypes, "fp8_e8m0", torch.uint8)

    def stage(inputs):
        _, scale, ids, weights, expert_ids, valid = _sorted_rows(inputs, shape, block)
        return {"a2": inputs["a2"].view(tokens, topk, inter), "scale": scale.view(e8m0), "w2": inputs["w2"].view(fp4),
                "w2_scale": inputs["w2_scale"].view(e8m0), "ids": ids, "weights": weights, "expert_ids": expert_ids,
                "valid": valid}

    def call(staged, outputs):
        outputs["out"].zero_()
        fused_moe._flydsl_stage2_wrapper(
            staged["a2"], None, staged["w2"], staged["ids"], staged["expert_ids"], staged["valid"], outputs["out"],
            topk, kernelName=kernel, w2_scale=staged["w2_scale"], a2_scale=staged["scale"],
            sorted_weights=staged["weights"], block_m=block)

    return stage, call


# ---- external: production's own kernel at the configuration's pin -----------------------------------------------


def external_aiter_own_pin(shape, inputs, outputs, launch=None):
    """What production runs where it runs this task's kernel: aiter's `mxfp4_moe_gemm2` (and its FlyDSL reduction)
    as the configuration's own image carries it (the external environment's aiter and FlyDSL, at the configuration's
    pin; the stock is aiter 7a8a0a37's copy on the pinned FlyDSL release), through this task's own entry on the same
    inputs and outputs, with production's launch (`launch`, as `prepare` takes it: a dict or its JSON; none: the
    task's launch table, which is production's where the task says so)."""
    launch = json.loads(launch) if isinstance(launch, str) else (launch or None)
    made = prepare(shape, inputs, outputs, launch=launch, package=PRODUCTION)
    return lambda staged, outs: run(made, staged, outs, shape)
