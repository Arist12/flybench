"""FlyDSL bench task: the fp8 128-block-scale MoE layer (stage 1 + SiLU + stage 2) from bf16 tokens, bf16 out.

`out[t] = sum_s w[t, s] * (silu(g) * u) @ W2[e]^T` with `[g | u] = x[t] @ W1[e]^T`, `e` the expert of route
`(t, s)`: DeepSeek-style fp8 checkpoints (GLM-5.3, GLM-5.3-Flash, Qwen3.8 FP8) keep each expert's W1 [2N, K] (gate
rows, then up rows) and W2 [K, N] in fp8 (E4M3) with one f32 scale per 128x128 block, and the engines hand the MoE
bf16 tokens. On MI355X production runs aiter's `fused_moe` with `QuantType.per_1x128` (SGLang's and vLLM's aiter
path): it quantizes the tokens per token and 128-wide block, then runs aiter's asm 1-stage kernel
(`fmoe_fp8_blockscale_g1u1`, stage 1, SiLU, the intermediate's quantization and stage 2 in one kernel) or CK's two
stages (`ck_moe_stage1`, a per-1x128 quantization of the intermediate, `ck_moe_stage2`), by the gfx950 tuned row
at the engine image's aiter pin (else above 32 tokens the asm kernel, at or below CK). No FlyDSL kernel runs this
format in production: the stock is FlyDSL's 2-stage fp8 MoE (`kernels/moe/moe_gemm_2stage`) with
128-block scales (a stock patch adds `compile_moe_blockscale`, a FlyDSL 1x128 quant and
both stages folding each 128-deep K-tile with its two scales), correct but not tuned; production's own kernels are
the bar (`external_aiter_fmoe_b128`).

Inputs are production's: bf16 tokens [M, K]; W1 and W2 fp8 in aiter's `shuffle_weight(w, (16, 16))` layout (the
stock's preshuffle: 16x16 MFMA tiles, 16-byte K packs), scales `w1_scale` [E, 2N / 128, K / 128] and `w2_scale`
[E, K / 128, N / 128] f32 as SGLang and vLLM load them; routes sorted in moe_sorting's format into blocks of
`block_m(shape)` rows (on the host, so no GPU index kernel varies with the seed). The output is every token's row,
written whole: zero where a token has no route on this rank.

A fused shared expert (`shared` 1, SGLang's and vLLM's fusion on ROCm: GLM-5.3 257 experts top 9, GLM-5.3-Flash 289
top 9, Qwen3.8-Flash-Next 513 top 11) is the last expert and every token's last slot, weight 1; with `shared` 0 the
engine runs it apart and every slot is routed (GLM-5.3-Flash FP8 TP4 EP4 under SGLang: 72 local experts, top 8).
EP (`ep` > 1): the shape is one rank's view, as in the aiter a4w4 tasks. Each token picks its routed experts among
the whole model's (`(E - shared) * ep`); this rank (rank 0) holds routed experts `0 .. E - shared - 1` (and the shared
expert as its expert `E - 1`) and runs only the routes that land on them.

The reference computes in fp64 from the exact bf16 tokens and the dequantized weights; production and the stock
quantize the tokens and the intermediate to fp8 per 1x128 block, so the bound (`bound`) is `rtol |out| + atol S`
with `S` each output element's error scale (the root sum of squares of its products, through stage 1's SiLU and
the routed weights), atol set from production's kernels.

Shape keys: `M` tokens, `E` this rank's experts (the shared expert, the last, included), `topk` slots a token routes
(the shared slot, the last, included), `ep` EP ranks (1: every expert is local), `K` model dim (a multiple of 256),
`N` inter dim per rank (a multiple of 128, aiter's padding of the TP shard), `shared` (1: the last expert and slot
are a fused shared expert; default 1), `dtype` (the output, `bf16`). A timed shape may name a served routing profile
(`routing` in `served-routing.json`: `<capture>/prefill/<index>`, the entry whose token bucket holds the shape's
tokens, or `<capture>.w<rows>/decode/<requests>`): its routed loads are then the profile's.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

#: Served routing profiles fitted to production's captures' MoE load:
#: a prefill step's or a decode step's mean expert-row count by rank, busiest first, over the mean expert's.
SERVED = Path(__file__).with_name("served-routing.json")

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
#: Bytes of fp8 expert weights a drawn shape may hold (E x 3N x K); a drawn shape past it runs with fewer experts.
#: W1 (two thirds of it) stays under 2^31 bytes, the largest buffer both the stock's and aiter's kernels address with
#: 32-bit offsets. The served layers stay below it (Qwen3.8-Flash-Next TP8: 513 x 384 x 2560 = 0.5e9; GLM-5.3-Flash
#: TP4 EP4: 72 x 6144 x 4096 = 1.8e9; GLM-5.3 TP4: 257 x 1536 x 6144 = 2.4e9).
WEIGHT_BYTES_MAX = 3_000_000_000
#: The f32 values `experts_fp8` holds at once while it quantizes a group of experts.
EXPERT_GROUP_BYTES = 512_000_000


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def dims(shape):
    """(M, E, topk, ep, K, N) as the kernels run them."""
    model = max(256, _up(shape["K"], 256))
    inter = max(128, _up(shape["N"], 128))
    ep = max(1, int(shape.get("ep", 1)))
    shared = shared_of(shape)
    experts = max(2, int(shape["E"]))
    while experts > 2 and experts * 3 * inter * model > WEIGHT_BYTES_MAX:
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
    """The routing block the inputs are sorted in (the stock's tile_m): 16 rows up to 64 tokens, 64 above."""
    return 16 if int(shape["M"]) <= 64 else 64


# ---- routing -----------------------------------------------------------------------------------------------------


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
    """bf16 tokens: zero-mean normal values, each row scaled by 2^U(-3, 3) and, for `signed_spread`, each 128-wide
    block of a row by 2^U(-2, 2) more, so rows and the 1x128 quantization blocks differ by up to 64x and 16x."""
    tokens, model = size
    values = torch.randn(size, generator=generator, device=device, dtype=torch.float32)
    values = values * torch.exp2(torch.rand((tokens, 1), generator=generator, device=device) * 6 - 3)
    if distribution == "signed_spread":
        block = torch.exp2(torch.rand((tokens, model // 128), generator=generator, device=device) * 4 - 2)
        values = values * block.repeat_interleave(128, dim=1)
    elif distribution != "structured":
        raise ValueError(f"unknown distribution {distribution!r}")
    return values.to(torch.bfloat16)


def experts_fp8(experts, rows, cols, generator, device):
    """fp8 expert weights [E, rows, cols] and their [E, rows / 128, cols / 128] f32 block scales, as a checkpoint
    quantizes them: normal values, a block's largest at the fp8 maximum, block scales 2^U(-2, 2) around the size that
    makes a row's dot product with unit tokens about 1 (blocks differ up to 16x). Never whole in f32 (a served layer's
    f32 copy would not fit): drawn expert by expert in one order (its normal values, then its block spreads), and
    quantized `EXPERT_GROUP_BYTES` of f32 at a time: the same values bit for bit as one expert at a time, in a sixth of
    the GPU launches (8,773 -> 1,363 for one GLM-5.3 TP4 layer's inputs; a worker's profiler trace holds every launch of
    every input it draws, and the evaluator reads them all)."""
    q = torch.empty((experts, rows, cols), dtype=FP8, device=device)
    scale = torch.empty((experts, rows // 128, cols // 128), dtype=torch.float32, device=device)
    group = max(1, min(experts, EXPERT_GROUP_BYTES // (rows * cols * 4)))
    values = torch.empty((group, rows, cols), dtype=torch.float32, device=device)
    spread = torch.empty((group, rows // 128, cols // 128), dtype=torch.float32, device=device)
    for first in range(0, experts, group):
        count = min(group, experts - first)
        for index in range(count):
            torch.randn((rows, cols), generator=generator, device=device, dtype=torch.float32, out=values[index])
            torch.rand((rows // 128, cols // 128), generator=generator, device=device, out=spread[index])
        blocks = values[:count].view(count, rows // 128, 128, cols // 128, 128)
        amax = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-12)
        q[first:first + count] = (blocks * (FP8_MAX / amax)[:, :, None, :, None]).view(count, rows, cols).to(FP8)
        scale[first:first + count] = amax / FP8_MAX * torch.exp2(spread[:count] * 4 - 2) / cols**0.5
    return q, scale


def shuffle_weight(w):
    """aiter's `shuffle_weight(w, (16, 16))` of [E, N, K] fp8, the layout the stock and aiter's CK and asm MoE read:
    16x16 MFMA tiles, 16-byte K packs."""
    experts, rows, cols = w.shape
    packed = w.view(torch.uint8).view(experts, rows // 16, 16, cols // 32, 2, 16)
    return packed.permute(0, 1, 3, 4, 2, 5).contiguous().view(experts, rows, cols).view(FP8)


def unshuffle_weight(w):
    experts, rows, cols = w.shape
    packed = w.view(torch.uint8).view(experts, rows // 16, cols // 32, 2, 16, 16)
    return packed.permute(0, 1, 4, 2, 3, 5).contiguous().view(experts, rows, cols).view(FP8)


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
    w1, w1_scale = experts_fp8(experts, 2 * inter, model, generator, device)
    w2, w2_scale = experts_fp8(experts, model, inter, generator, device)
    ids, weights, expert_ids, valid = sort_routes(topk_ids.cpu(), topk_weights.cpu(), experts, ep, block_m(shape),
                                                  shared)
    return {
        "x": x,
        "w1": shuffle_weight(w1),
        "w1_scale": w1_scale,
        "w2": shuffle_weight(w2),
        "w2_scale": w2_scale,
        "sorted_token_ids": ids.to(device),
        "sorted_weights": weights.to(device),
        "sorted_expert_ids": expert_ids.to(device),
        "num_valid_ids": valid.to(device),
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
    }


# ---- reference ---------------------------------------------------------------------------------------------------


def _dequant(w, scale, expert, dtype):
    """W[expert] [rows, cols] in `dtype` from the shuffled fp8 codes and the 128x128 block scales."""
    q = unshuffle_weight(w[expert : expert + 1])[0]
    rows, cols = q.shape
    blocks = q.to(dtype).view(rows // 128, 128, cols // 128, 128) * scale[expert].to(dtype)[:, None, :, None]
    return blocks.view(rows, cols)


def _quant_1x128(x):
    """Production's per-1x128 quantization (aiter's per_1x128 group quant): scale = amax / 448, fp8 = x / scale; the
    dequantized values in x's dtype."""
    rows, cols = x.shape
    groups = x.float().view(rows, cols // 128, 128)
    scale = (groups.abs().amax(-1, keepdim=True) / FP8_MAX).clamp(min=1e-30)
    return ((groups / scale).to(FP8).float() * scale).view(rows, cols).to(x.dtype)


def _layer(inputs, shape, dtype, spread=False, quantized=False):
    """The layer in `dtype`: the exact one (spread: with each output element's error scale), or production's
    numerics (`quantized`: the tokens and the bf16 intermediate quantized per 1x128 block)."""
    tokens, experts, topk, ep, model, inter = dims(shape)
    x = inputs["x"].to(dtype)
    if quantized:
        x = _quant_1x128(inputs["x"]).to(dtype)
    local = local_experts(inputs["topk_ids"], experts, ep, shared_of(shape))
    weights = inputs["topk_weights"].to(dtype)
    out = torch.zeros((tokens, model), dtype=dtype, device=x.device)
    square = torch.zeros_like(out) if spread else None
    for expert in torch.unique(local[local >= 0]).tolist():
        token, slot = torch.where(local == expert)
        w1 = _dequant(inputs["w1"], inputs["w1_scale"], expert, dtype)
        y = x[token] @ w1.T
        g, u = y[:, :inter], y[:, inter:]
        h = F.silu(g) * u
        if quantized:
            h = _quant_1x128(h.to(torch.bfloat16)).to(dtype)
        w2 = _dequant(inputs["w2"], inputs["w2_scale"], expert, dtype)
        route = weights[token, slot][:, None]
        out.index_add_(0, token, route * (h @ w2.T))
        if spread:
            rms = ((x[token] * x[token]) @ (w1 * w1).T).sqrt()
            sig = torch.sigmoid(g)
            dg, du = (sig * (1 + g * (1 - sig)) * u).abs(), F.silu(g).abs()
            sigma = (dg * rms[:, :inter]) ** 2 + (du * rms[:, inter:]) ** 2
            square.index_add_(0, token, route**2 * ((h * h + sigma) @ (w2 * w2).T))
    return (out, square.sqrt()) if spread else out


#: The last reference's error scales, keyed by its inputs: the oracle asks for `bound` right after `reference`.
_SPREAD = {}


def reference(inputs, shape):
    out, spread = _layer(inputs, shape, torch.float64, spread=True)
    _SPREAD.clear()
    _SPREAD[id(inputs["x"])] = spread
    return {"out": out}


def scale(name, ref, inputs, shape):
    """Each output element's error scale S: sqrt(sum_s w_s^2 sum_n (h_n^2 + sigma_n^2) W2[k, n]^2) over its routes,
    h the exact intermediate and sigma its own error scale (the RMS sizes of the gate and up dot products carried
    through SiLU's slopes). A quantization of the tokens or of the intermediate to fp8 moves each product by a
    fraction of its size, so the output by a fraction of S, as an fp32 accumulation does."""
    spread = _SPREAD.get(id(inputs["x"]))
    return spread if spread is not None else _layer(inputs, shape, torch.float64, spread=True)[1]


def bound(name, ref, tolerance, inputs, shape):
    """rtol |out| + atol S + the bf16 smallest subnormal: rtol and atol the production-set task.json `tolerance`
    (atol a fraction of `scale`)."""
    out = torch.finfo(torch.bfloat16)
    return (float(tolerance["rtol"]) * ref.abs() + float(tolerance["atol"]) * scale(name, ref, inputs, shape)
            + out.tiny * out.eps)


def torch_eager(inputs, outputs, shape):
    """PyTorch in fp32 with production's numerics: the tokens and the bf16 intermediate quantized per 1x128."""
    outputs["out"].copy_(_layer(inputs, shape, torch.float32, quantized=True))


# ---- adapter -----------------------------------------------------------------------------------------------------


#: The launch keywords a baseline may set: the two stages' tile_n (the routing block is the inputs').
LAUNCH_KEYS = ("tile_n1", "tile_n2")


def launch(shape):
    """The stock's tiles: tile_m the routing block, stage 1's tile_n 128 above 64 tokens, stage 2's 128."""
    tokens, _, _, _, _, inter = dims(shape)
    return {"tile_n1": 128 if tokens > 64 and inter % 128 == 0 else 64, "tile_n2": 128}


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry (`compile_moe_blockscale`) for the shape, with the stock's tiles or a baseline's (LAUNCH_KEYS)."""
    from kernels.moe.moe_gemm_2stage import compile_moe_blockscale

    _, experts, topk, _, model, inter = dims(shape)
    tiles = dict(globals()["launch"](shape))
    override = dict(launch or {})
    unknown = sorted(set(override) - set(LAUNCH_KEYS))
    if unknown:
        raise ValueError(f"unknown launch keys {unknown}")
    tiles.update(override)
    return compile_moe_blockscale(model_dim=model, inter_dim=inter, experts=experts, topk=topk, block_m=block_m(shape),
                                  tile_n1=int(tiles["tile_n1"]), tile_n2=int(tiles["tile_n2"]))


def run(launch_, inputs, outputs, shape):
    tokens = dims(shape)[0]
    launch_(outputs["out"], inputs["x"], inputs["w1"], inputs["w1_scale"], inputs["w2"], inputs["w2_scale"],
            inputs["sorted_token_ids"], inputs["sorted_weights"], inputs["sorted_expert_ids"], inputs["num_valid_ids"],
            tokens, stream=torch.cuda.current_stream())


# ---- production's kernels ----------------------------------------------------------------------------------------


def external_aiter_fmoe_b128(shape, inputs, outputs, path=None, kernel1=None, block_m=None):
    """What SGLang and vLLM run for a fp8 128-block MoE layer on gfx950: aiter's `fused_moe` with
    `QuantType.per_1x128`, past its routing sort (`moe_sorting` at the kernel's routing block, staged outside the
    window, as both stocks sort apart). aiter's own dispatch (`get_2stage_cfgs`: the gfx950 tuned row at the
    environment's aiter pin, else its default) picks the asm 1-stage kernel (`fused_moe_1stage` ->
    `fmoe_fp8_blockscale_g1u1`, the tokens' per-1x128 quantization before it) or CK's two stages
    (`fused_moe_2stages`: quantization, `ck_moe_stage1`, the intermediate's quantization, `ck_moe_stage2`).
    `path` (`asm 1-stage` or `CK 2-stage`), `kernel1` and `block_m`, when the baseline names them, must be what that
    dispatch picks: the environment is the pin the baseline's production kernel was read at. The call zeroes the output (production's sort zeroes its buffer) and
    accumulates into it, as the stock does."""
    import inspect

    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_moe_2stages, get_2stage_cfgs, get_padded_M, moe_sorting

    tokens, experts, topk, ep, model, inter = dims(shape)
    shared = shared_of(shape)
    whole = model_experts(experts, ep, shared)
    metadata = get_2stage_cfgs(get_padded_M(tokens), model, inter, experts, topk, dtypes.bf16, dtypes.fp8, dtypes.fp8,
                               QuantType.per_1x128, True, ActivationType.Silu, False, 0, 0, True, is_ep=ep > 1)
    picked = str((getattr(metadata.stage1, "keywords", None) or {}).get("kernelName") or "")
    if path is not None and (path == "asm 1-stage") != bool(metadata.run_1stage):
        raise ValueError(f"aiter runs the {'asm 1-stage' if metadata.run_1stage else 'CK 2-stage'} path here, the "
                         f"baseline names {path}")
    if block_m is not None and int(block_m) != int(metadata.block_m):
        raise ValueError(f"aiter picks block_m {metadata.block_m} here, the baseline names {block_m}")
    if kernel1 is not None and kernel1 not in picked:
        raise ValueError(f"aiter picks {picked!r} here, the baseline names {kernel1!r}")

    def accepted(function, keywords):
        """The keywords `function` takes at the environment's pin, as production's own call passes them there: an
        older aiter (amd-aiter v0.1.19) takes no `_metadata_transform` or `routing_num_experts` (it looks the same
        row up again) and the 1-stage `expert_mask` only from v0.1.29 on."""
        names = inspect.signature(function).parameters
        return {name: value for name, value in keywords.items() if name in names}

    def stage(inputs):
        w1, w2 = inputs["w1"], inputs["w2"]
        w1.is_shuffled = True
        w2.is_shuffled = True
        mask = None
        if ep > 1:  # the experts this rank holds, in the model's numbering (aiter's expert_mask)
            mask = torch.zeros(whole, dtype=torch.int32, device=w1.device)
            mask[: experts - shared] = 1
            if shared:
                mask[whole - 1] = 1
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
            inputs["topk_ids"], inputs["topk_weights"], whole, model, dtypes.bf16, int(metadata.block_m), mask)
        first = {"q_dtype_a": dtypes.fp8, "q_dtype_w": dtypes.fp8, "w1_scale": inputs["w1_scale"],
                 "w2_scale": inputs["w2_scale"], "a1_scale": None, "a2_scale": None, "num_local_tokens": None,
                 "M": tokens, "device": w1.device, "doweight_stage1": False,
                 **accepted(metadata.stage1, {"expert_mask": mask})} if metadata.run_1stage else {}
        return {**inputs, "w1": w1, "w2": w2, "mask": mask, "first": first,
                "sorted": (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids)}

    later = accepted(fused_moe_2stages, {"_metadata_transform": lambda _: metadata, "routing_num_experts": whole})

    def call(staged, outputs):
        out = outputs["out"]
        out.zero_()
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids = staged["sorted"]
        if metadata.run_1stage:
            metadata.stage1(staged["x"], staged["w1"], staged["w2"], topk, sorted_ids, sorted_weights,
                            sorted_expert_ids, num_valid_ids, out, True, int(metadata.block_m), **staged["first"])
        else:
            fused_moe_2stages(staged["x"], staged["w1"], staged["w2"], topk, sorted_ids, sorted_weights,
                              sorted_expert_ids, num_valid_ids, out, True, int(metadata.block_m),
                              activation=ActivationType.Silu, quant_type=QuantType.per_1x128, doweight_stage1=False,
                              q_dtype_a=dtypes.fp8, q_dtype_w=dtypes.fp8, w1_scale=staged["w1_scale"],
                              w2_scale=staged["w2_scale"], topk_ids=staged["topk_ids"],
                              topk_weights=staged["topk_weights"], expert_mask=staged["mask"], **later)

    return stage, call
