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
computes in fp32.

The epilog is production's at the shape, its `dtype`: `bf16`, the `atomic` epilog, each route adding its weighted
row into a zeroed bf16 output, so the order of the additions is free and each addition rounds (nondeterministic in the
last bits; the bound's atol covers it; the adapter zeroes the output inside the call, where production's sort kernel
zeroes it); `bf16-reduce`, the `reduce` epilog production's tuned rows name for DeepSeek-V4-Pro's verify steps
(`dsv4_fp8fp4_tuned_fmoe.csv`, `flydsl_moe2_layout_..._reduce_*`) and DeepSeek-V4.1-Flash's prefill at TP4 and TP8
under vLLM: each route writes its weighted row to a per-route buffer `[M, topk, K]` the call allocates, as aiter's
`_flydsl_v2_stage2_wrapper` does, and aiter's FlyDSL reduction (`moe_kernels._run_moe_reduction`) sums a token's
routes into the output, both kernels in the call.

Trusted task layer: shapes and inputs, the reference, the PyTorch-eager baseline, the adapter that calls
the entry point of the tree under test and the element-wise bound. Loaded by path by the worker and the oracle.

Shape keys (the layer's, as the stage-1 task states them): `M` tokens, `E` experts (with E odd, expert E-1 is
a fused shared expert in every token's last slot), `topk`, `K` model dim (the output width; a multiple of 128,
at most 8192), `N` inter dim (the reduction; a multiple of 128), `dtype` (the bf16 output and the epilog: `bf16` atomic,
`bf16-reduce`). D11: the routes are the top-k of standard-normal router logits, never a recorded serving profile.

This task layer adds two optional shape keys:

- `block_m`, the routing block production sorts the routes in at this shape (its kernel's sort block, SBM: the
  `_sbm<n>` of `flydsl_moe2_layout_afp8_wfp4_bf16_t64x128x128_atomic_sbm128`, else its tile M): the inputs are sorted
  in it and `launch` takes it before the token rule, which picks the block only where the shape states none. The M
  tile (BM) is a launch parameter (`tile_m`, default the block): production's layout kernels run BM 64 on routes
  sorted in 128, which the stock entry takes as `BM` and `SBM`. At block 16 the routed rows' scales come in the
  native BM16 layout (`native_scales`): aiter main's tuned rows run `flydsl_moe2_layout_afp8_wfp4_bf16_t16x*_sbm16`
  behind the MXMOE gemm1's BM16 fp8-out variant (`flydsl_mxmoe_g1_a8w4_16x*_fp8out`, aiter 607b8779
  `configs/model_configs/dsv4_fp8fp4_tuned_fmoe.csv` and `kimik3_a8w4_tuned_fmoe.csv`), which writes that layout for
  a 16-row block (607b8779 `aiter/ops/flydsl/mxfp4_kname.py:45` `native_scale_layout_for`, the buffer as
  `aiter/moev2/segments/mxmoe.py:271` sizes it), and the kernel reads it at BM 16, SBM 16 (one padded chunk per
  16-row block: `kernels/mxmoe_gemm_v2.py:399`, the same at aiter 7a8a0a37 and 607b8779).

The inter dim stays padded to 128 (`dims`): production pads the checkpoint's intermediate to a multiple of 128 when it
loads the experts (DeepSeek-V4.1-Flash's 576 a rank at TP4 runs 640-wide: SGLang's AMD FP4 expert path, `fp4_k_align =
128`; vLLM's TP4 capture feeds stage 2 640-wide rows), so a shape's `N` 576 is the 640-wide kernel production runs.
"""

import importlib
import json
import math

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

OUT = {"bf16": torch.bfloat16, "bf16-reduce": torch.bfloat16}
#: Each `dtype`'s epilog (production's at the shape).
EPILOGS = {"bf16": "atomic", "bf16-reduce": "reduce"}
FP8 = torch.float8_e4m3fn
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


def e8m0_value(code, dtype=None):
    dtype = REF if dtype is None else dtype
    """2^(code - 127) of e8m0 bytes (code 255, NaN, is never made here). The exponent arithmetic runs in fp32/fp64;
    a float8 output dtype is cast at the end (exp2 on float8 is not implemented on the ROCm build)."""
    compute = torch.float64 if dtype == torch.float64 else torch.float32
    return torch.exp2(code.to(torch.int32).to(compute) - 127.0).to(dtype)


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


def fp4_values(packed, dtype=None):
    dtype = REF if dtype is None else dtype
    """e2m1 codes, two per byte (low nibble first), as values: [..., C / 2] -> [..., C].

    The codes are decoded arithmetically: a float table lookup through `torch.stack(...).flatten` built two int64
    index tensors per element (16 bytes of index for one byte of code) and dominated the reference's time and memory
    on the prefill shapes. The values are identical (e2m1: exp (c >> 1) & 3, mant c & 1, sign c & 8)."""
    compute = torch.float64 if dtype == torch.float64 else torch.float32
    def e2m1(code):
        exp, mant = (code >> 1) & 3, code & 1
        value = torch.where(exp == 0, mant.to(compute) * 0.5,
                            (1.0 + 0.5 * mant.to(compute)) * torch.pow(2.0, exp.to(compute) - 1.0))
        return torch.where((code & 8) != 0, -value, value).to(dtype)
    return torch.stack((e2m1(packed & 0xF), e2m1(packed >> 4)), dim=-1).flatten(-2)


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


def chunk_dwords(inter):
    """Dwords of one 16-row chunk of the native BM16 scale layout: the N / 32 groups padded to 8, 64 per 8."""
    return _up(inter // 32, 8) // 8 * 64


def native_scales(per_row, ids, valid, tokens, topk_rows, inter):
    """The e8m0 scales of each valid sorted row in the native BM16 layout aiter's MXMOE gemm1 writes for a 16-row
    routing block (its fp8-out variant as its fp4-out one; aiter 607b8779 `aiter/ops/flydsl/kernels/mxfp4_gemm1.py`
    `store_scales`) and gemm2 reads at SBM 16: row `r`, group `c` at dword `(r // 16) * chunk_dwords + (c // 8) * 64
    + (c % 4) * 16 + r % 16`, bytes `2 * ((c // 4) % 2)` and the next (each scale twice, one per gemm2 MFMA selector),
    in the buffer aiter's MXMOE stage 1 allocates: [rows, N / 32], its bytes max(sorted rows x max(64, N / 16), one
    chunk per 16 rows), rows rounded up to 32. The same layout as the a4w4 task's."""
    rows, cols = ids.numel(), inter // 32
    size = max(rows * max(64, cols * 2), -(-rows // 16) * chunk_dwords(inter) * 4)
    out = torch.zeros((_up(-(-size // cols), 32), cols), dtype=torch.uint8, device=per_row.device)
    used = int(valid[0])
    info = ids[:used].long()
    token, slot = info & 0xFFFFFF, info >> 24
    keep = token < tokens
    row = torch.arange(used, device=ids.device)[keep]
    src = token[keep] * topk_rows + slot[keep] if topk_rows > 1 else token[keep]
    group = torch.arange(cols, device=ids.device)
    dword = (row[:, None] // 16) * chunk_dwords(inter) + (group // 8) * 64 + (group % 4) * 16 + row[:, None] % 16
    first = dword * 4 + 2 * ((group // 4) % 2)
    flat = out.view(-1)
    flat[first.reshape(-1)] = per_row[src][:, :cols].reshape(-1)
    flat[(first + 1).reshape(-1)] = per_row[src][:, :cols].reshape(-1)
    return out


# ---- inputs -----------------------------------------------------------------------------------------------------


def _values(size, generator, device):
    """Token activations: one standard-normal draw (D11)."""
    return torch.randn(size, generator=generator, device=device, dtype=torch.float32)


def routing(tokens, experts, topk, generator, device):
    """Top-k experts per token: distinct, the top-k of standard-normal router logits; with E odd and topk > 1 the
    last slot is the fused shared expert E-1 with weight 1. Weights of the routed slots are positive and sum to 1. A
    stable sort, not torch.topk: the worker and the oracle draw the inputs in separate processes, and topk on the GPU
    orders tied scores differently from call to call (D11: randn router logits, no recorded profile)."""
    shared = experts % 2 == 1 and topk > 1
    routed, pick = experts - shared, topk - shared
    score = torch.randn((tokens, routed), generator=generator, device=device)
    ids = torch.sort(score, dim=1, descending=True, stable=True).indices[:, :pick].contiguous()
    weights = torch.softmax(torch.rand((tokens, pick), generator=generator, device=device), dim=1)
    if shared:
        ids = torch.cat((ids, torch.full((tokens, 1), experts - 1, dtype=ids.dtype, device=device)), dim=1)
        weights = torch.cat((weights, torch.ones((tokens, 1), device=device)), dim=1)
    return ids.to(torch.int32), weights.float()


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


def route_rows(tokens, topk, inter, generator, device):
    """The stage-2 input: one row of the intermediate per route (t, s), MX fp8, from `_values` (zero-mean,
    `signed_spread` rows up to 64x apart)."""
    return quantize_mxfp8(_values((tokens * topk, inter), generator, device))




def output_specs(shape):
    tokens, _, _, model, _ = dims(shape)
    return {"out": ((tokens, model), OUT[shape["dtype"]])}


#: The host threads make_inputs runs its route sort and gathers on: the process's default (one per core, 128 on
#: MI355X's hosts) spends more on the thread pool than on these small CPU ops (a 16,384-token route sort took 0.45 s,
#: 0.04 s on 8 threads, the same values), and every timed call builds its inputs twice (the worker and the oracle).
HOST_THREADS = 8


def make_inputs(shape, seed, device):
    """`_make_inputs` on at most `HOST_THREADS` host threads, the process's count restored after."""
    held = torch.get_num_threads()
    torch.set_num_threads(min(held, HOST_THREADS))
    try:
        return _make_inputs(shape, seed, device)
    finally:
        torch.set_num_threads(held)


def _make_inputs(shape, seed, device):
    tokens, experts, topk, model, inter = dims(shape)
    block = launch(shape)["block_m"]
    generator = torch.Generator(device=device).manual_seed(seed)
    topk_ids, topk_weights = routing(tokens, experts, topk, generator, device)
    a2, a2_scale = quantize_mxfp8(_values((tokens * topk, inter), generator, device))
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
    if block == 16:  # behind the MXMOE gemm1's BM16 fp8-out variant: its native BM16 scale layout
        padded = native_scales(a2_scale.cpu(), ids, valid, tokens, topk, inter)
    else:
        tiled = sorted_scales(a2_scale.cpu(), ids, valid, tokens, topk)
        padded = torch.zeros((_up(rows, 256), tiled.shape[1]), dtype=torch.uint8)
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



def _concurrently(calls, device):
    """Run `calls` one after another on the current stream (each writes its own output, so the values are unchanged).

    The reference once queued them on eight CUDA streams. On this MI355X/ROCm 7.2 stack that path did
    not complete inside the oracle's 60 s reply deadline for a 16,384-token shape (a 96-matmul reference), while the
    same calls on the current stream took 1.2 s and produce the same tensors: rocBLAS on eight streams serialises
    and the stream waits add to it. Sequential is both faster here and one GPU kernel at a time."""
    for call in calls:
        call()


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


def _stage2(inputs, shape, dtype, scales=False, operands=None):
    """Per routed expert, ascending, its routes' products with W2[expert] added into their tokens' rows, in that
    order (and with `scales` their RMS sizes). `operands` is the dtype of the exact fp4 codes and e8m0 scales (bf16:
    the matmul accumulates in fp32, Reference precision); `dtype` is the accumulator."""
    operands = dtype if operands is None else operands
    tokens, _, _, model, inter = dims(shape)
    a2 = _routes(inputs, shape, operands)
    groups, token, slot = _by_expert(inputs["topk_ids"].long())
    w = inputs["topk_weights"].to(dtype)
    out = torch.zeros((tokens, model), dtype=dtype, device=a2.device)
    spread = torch.zeros_like(out) if scales else None
    per = max(1, REFERENCE_BYTES // (model * inter * a2.element_size()))
    for at in range(0, len(groups), per):
        group = groups[at : at + per]
        weights = _experts_w2(inputs, shape, [expert for expert, _, _ in group], operands)
        lo, hi = group[0][1], group[-1][1] + group[-1][2]
        t, s = token[lo:hi], slot[lo:hi]
        rows, routed = a2[t, s], w[t, s, None]
        parts = [slice(start - lo, start - lo + count) for _, start, count in group]
        products = torch.empty((hi - lo, model), dtype=dtype, device=a2.device)
        for index, part in enumerate(parts):
            products[part] = torch.matmul(rows[part], weights[index].T).to(dtype)
        products.mul_(routed)
        for part in parts:
            out.index_add_(0, t[part], products[part])
        if scales:
            squares, rows = weights * weights, rows * rows
            for index, part in enumerate(parts):
                products[part] = torch.matmul(rows[part], squares[index].T).to(dtype)
            products.mul_(routed ** 2)
            for part in parts:
                spread.index_add_(0, t[part], products[part])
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
    out, spread = _stage2(inputs, shape, REF, scales=True, operands=torch.bfloat16)
    _SPREAD.clear()
    _SPREAD["last"] = (inputs["a2"], spread)
    return {"out": out}


def scale(name, ref, inputs, shape):
    """Each output element's error scale sqrt(sum_s w_s^2 sum_k (a_sk W_k)^2) over its routes: the size of the sum
    for zero-mean operands, and what its accumulation's error grows with, in fp32 or in the output's atomics."""
    spread = _held(_SPREAD, inputs["a2"])
    return spread if spread is not None else _stage2(inputs, shape, REF, scales=True, operands=torch.bfloat16)[1]



def bound(name, ref, tolerance, inputs, shape):
    """The task-layer form at the family value (F9): t (|ref| + S), S the form's magnitude scale (the sum over routes
    of w^2 sum_k (a W)^2), t = 5e-2 from task.json. No other constant."""
    return float(tolerance) * (ref.float().abs() + scale(name, ref, inputs, shape))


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
