"""FlyDSL bench task: the fp8 MoE layer with 32x32-block weight scales (stage 1 + SiLU + stage 2) from bf16 tokens.

`out[t] = sum_s w[t, s] * (silu(g) * u) @ W2[e]^T` with `[g | u] = x[t] @ W1[e]^T`, `e` the expert of route `(t, s)`.
An fp8 (E4M3) checkpoint stores each expert's W1 [2N, K] (gate rows, then up rows) and W2 [K, N] with one f32 scale per
128x128 block. Where the TP shard splits a block (Qwen3.8-Flash-Next FP8 at TP4: 640 / 4 = 160 intermediate rows a
rank), vLLM refines the scales to 32x32 blocks, a lossless repeat of each 128x128 scale (vllm main
fused_moe/oracle/fp8.py `refine_fp8_moe_block_shape`: gcd(128, 128, 160, 2560) = 32), keeps the weights row-major
`[E, N, K]`, and, as the recipe sets `VLLM_ROCM_USE_AITER_MOE=0`, runs vLLM's Triton `fused_moe`: the tokens and the
intermediate quantized to fp8 per 1x32 group (`per_token_group_quant_fp8`), `fused_moe_kernel` with BLOCK_SIZE_K 32
(each K step scaled by its token group's and its weight block's scale), `silu_and_mul`, `moe_sum`. No FlyDSL kernel
reads this format: the stock is FlyDSL's a16wmix 2-stage MoE (`kernels/moe/moe_2stage_a16wmix`)
taught fp8 row-major weights with 32x32-block scales (a stock patch adds `compile_moe_fp8_b32`, each
weight's code times its block's scale rounded once to bf16 in the kernel, bf16 tokens, fp32 accumulation), correct but
not tuned; production's own layer is the bar where it is faster (`external_vllm_fused_moe`: vLLM 8586ccbcf's
fused MoE as the recipe's nightly image runs it, in environment vllm-0dba2518-fused-moe).

Inputs are production's: bf16 tokens [M, K]; W1 and W2 fp8 row-major [E, 2N, K] and [E, K, N]; scales `w1_scale`
[E, 2N / 32, K / 32] and `w2_scale` [E, K / 32, N / 32] f32. The scales vary per 32x32 block here (a refined
checkpoint repeats each 128x128 block's over its sub-blocks, a special case of the format). Routes are sorted in
aiter's moe_sorting format into blocks of `block_m(shape)` rows (on the host, so no GPU index kernel varies with the
seed), the form FlyDSL's MoE stages read; vLLM's own `moe_align_block_size` writes the same routes in its own order.
The output is every token's row, written whole: zero where a token has no route on this rank.

vLLM keeps Qwen3.8-Flash-Next's shared expert apart (its own dense GEMMs), so `shared` defaults to 0: every slot is
routed. With `shared` 1 the last expert and every token's last slot are a fused shared expert, weight 1. EP (`ep` > 1)
as in moe.fp8-blockscale: one rank's view, routes to other ranks' experts dropped.

The reference computes in fp64 from the exact bf16 tokens and the dequantized weights; production quantizes the
tokens and the intermediate to fp8 per 1x32 group and the stock rounds each dequantized weight and the intermediate to
bf16, so the bound (`bound`) is `rtol |out| + atol S` with `S` each output element's error scale (the root sum of
squares of its products, through stage 1's SiLU and the routed weights), atol set from
production's numerics (`torch_eager`: tokens and intermediate quantized per 1x32).

Shape keys: `M` tokens, `E` this rank's experts, `topk` slots a token routes, `ep` EP ranks (1: every expert is
local), `K` model dim (a multiple of 512), `N` inter dim per rank (a multiple of 32: vLLM's TP shard, not padded),
`shared` (default 0), `dtype` (the output, `bf16`). A timed shape may name a served routing profile (`routing` in
`served-routing.json`: `<capture>/prefill/<index>` or `<capture>.w<rows>/decode/<requests>`): its routed loads are
then the profile's.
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
#: The weight scales' block (32x32) and the tokens' and intermediate's quantization group in production (1x32).
BLOCK = 32
#: Bytes of fp8 expert weights a drawn shape may hold (E x 3N x K); a drawn shape past it runs with fewer experts.
#: W1 (two thirds of it) stays under 2^31 bytes. The served layer is well below it (Qwen3.8-Flash-Next vLLM TP4:
#: 512 x 480 x 2560 = 0.63e9).
WEIGHT_BYTES_MAX = 3_000_000_000
#: The f32 values `experts_fp8` holds at once while it quantizes a group of experts.
EXPERT_GROUP_BYTES = 512_000_000


def _up(value, multiple):
    return -(-int(value) // multiple) * multiple


def dims(shape):
    """(M, E, topk, ep, K, N) as the kernels run them."""
    model = max(512, _up(shape["K"], 512))
    inter = max(32, _up(shape["N"], 32))
    ep = max(1, int(shape.get("ep", 1)))
    shared = shared_of(shape)
    experts = max(2, int(shape["E"]))
    while experts > 2 and experts * 3 * inter * model > WEIGHT_BYTES_MAX:
        experts -= 1
    topk = max(1 + shared, min(int(shape["topk"]), (experts - shared) * ep + shared))
    return int(shape["M"]), experts, topk, ep, model, inter


def shared_of(shape):
    """1 where the last expert and every token's last slot are a fused shared expert, else 0 (the default: vLLM runs
    Qwen3.8-Flash-Next's shared expert apart)."""
    return 1 if int(shape.get("shared", 0)) else 0


def model_experts(experts, ep, shared):
    """The whole model's expert count as the routing numbers it: the routed experts of every rank, then the shared."""
    return (experts - shared) * ep + shared


def block_m(shape):
    """The routing block the inputs are sorted in (the stock's tile_m): 16 rows up to 64 tokens, 64 above, the
    thresholds of vLLM's default fp8 block-quantized fused_moe config (BLOCK_SIZE_M)."""
    return 16 if int(shape["M"]) <= 64 else 64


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
    group of a row by 2^U(-2, 2) more, so rows and production's 1x32 quantization groups differ by up to 64x and 16x."""
    tokens, model = size
    values = torch.randn(size, generator=generator, device=device, dtype=torch.float32)
    values = values * torch.exp2(torch.rand((tokens, 1), generator=generator, device=device) * 6 - 3)
    if distribution == "signed_spread":
        group = torch.exp2(torch.rand((tokens, model // BLOCK), generator=generator, device=device) * 4 - 2)
        values = values * group.repeat_interleave(BLOCK, dim=1)
    elif distribution != "structured":
        raise ValueError(f"unknown distribution {distribution!r}")
    return values.to(torch.bfloat16)


def experts_fp8(experts, rows, cols, generator, device):
    """fp8 expert weights [E, rows, cols] row-major and their [E, rows / 32, cols / 32] f32 block scales: normal
    values, a block's largest at the fp8 maximum, block scales 2^U(-2, 2) around the size that makes a row's dot
    product with unit tokens about 1 (blocks differ up to 16x). Quantized `EXPERT_GROUP_BYTES` of f32 at a time (never
    whole in f32), each group's values and spreads drawn in one call each: a worker's profiler trace holds every launch
    of every input it draws, so 512 experts drawn one by one (two calls each per tensor) cost the evaluator more than
    the layer does (a calibration of the timed shapes measured up to 1,823 s of A/A when experts were drawn one by
    one)."""
    q = torch.empty((experts, rows, cols), dtype=FP8, device=device)
    scale = torch.empty((experts, rows // BLOCK, cols // BLOCK), dtype=torch.float32, device=device)
    group = max(1, min(experts, EXPERT_GROUP_BYTES // (rows * cols * 4)))
    values = torch.empty((group, rows, cols), dtype=torch.float32, device=device)
    spread = torch.empty((group, rows // BLOCK, cols // BLOCK), dtype=torch.float32, device=device)
    for first in range(0, experts, group):
        count = min(group, experts - first)
        torch.randn((count, rows, cols), generator=generator, device=device, dtype=torch.float32,
                    out=values[:count])
        torch.rand((count, rows // BLOCK, cols // BLOCK), generator=generator, device=device, out=spread[:count])
        blocks = values[:count].view(count, rows // BLOCK, BLOCK, cols // BLOCK, BLOCK)
        amax = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-12)
        q[first:first + count] = (blocks * (FP8_MAX / amax)[:, :, None, :, None]).view(count, rows, cols).to(FP8)
        scale[first:first + count] = amax / FP8_MAX * torch.exp2(spread[:count] * 4 - 2) / cols**0.5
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
    w1, w1_scale = experts_fp8(experts, 2 * inter, model, generator, device)
    w2, w2_scale = experts_fp8(experts, model, inter, generator, device)
    ids, weights, expert_ids, valid = sort_routes(topk_ids.cpu(), topk_weights.cpu(), experts, ep, block_m(shape),
                                                  shared)
    return {
        "x": x,
        "w1": w1,
        "w1_scale": w1_scale,
        "w2": w2,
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
    """W[expert] [rows, cols] in `dtype` from the fp8 codes and the 32x32 block scales."""
    q = w[expert]
    rows, cols = q.shape
    blocks = q.to(dtype).view(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK) * scale[expert].to(dtype)[:, None, :, None]
    return blocks.view(rows, cols)


def _quant_1x32(x):
    """Production's per-1x32 group quantization (vLLM's per_token_group_quant_fp8 at group 32): scale = max(amax,
    1e-10) / 448, fp8 = x / scale clamped to +-448; the dequantized values in fp32."""
    rows, cols = x.shape
    groups = x.float().view(rows, cols // BLOCK, BLOCK)
    scale = groups.abs().amax(-1, keepdim=True).clamp(min=1e-10) / FP8_MAX
    return ((groups / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8).float() * scale).view(rows, cols)


def _layer(inputs, shape, dtype, spread=False, quantized=False):
    """The layer in `dtype`: the exact one (spread: with each output element's error scale), or production's
    numerics (`quantized`: the tokens and the bf16 intermediate quantized per 1x32 group, each route's output rounded
    to bf16, as vLLM's fused_moe_kernel writes it)."""
    tokens, experts, topk, ep, model, inter = dims(shape)
    x = inputs["x"].to(dtype)
    if quantized:
        x = _quant_1x32(inputs["x"]).to(dtype)
    local = local_experts(inputs["topk_ids"], experts, ep, shared_of(shape))
    weights = inputs["topk_weights"].to(dtype)
    out = torch.zeros((tokens, model), dtype=dtype, device=x.device)
    square = torch.zeros_like(out) if spread else None
    for expert in torch.unique(local[local >= 0]).tolist():
        token, slot = torch.where(local == expert)
        w1 = _dequant(inputs["w1"], inputs["w1_scale"], expert, dtype)
        y = x[token] @ w1.T
        if quantized:
            y = y.to(torch.bfloat16).to(dtype)
        g, u = y[:, :inter], y[:, inter:]
        h = F.silu(g) * u
        if quantized:
            h = _quant_1x32(h.to(torch.bfloat16)).to(dtype)
        w2 = _dequant(inputs["w2"], inputs["w2_scale"], expert, dtype)
        route = weights[token, slot][:, None]
        part = route * (h @ w2.T)
        if quantized:
            part = part.to(torch.bfloat16).to(dtype)
        out.index_add_(0, token, part)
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
    through SiLU's slopes). A rounding of the weights, the tokens or the intermediate moves each product by a
    fraction of its size, so the output by a fraction of S."""
    spread = _SPREAD.get(id(inputs["x"]))
    return spread if spread is not None else _layer(inputs, shape, torch.float64, spread=True)[1]


def bound(name, ref, tolerance, inputs, shape):
    """rtol |out| + atol S + the bf16 smallest subnormal: rtol and atol the calibrated task.json `tolerance`
    (atol a fraction of `scale`)."""
    out = torch.finfo(torch.bfloat16)
    return (float(tolerance["rtol"]) * ref.abs() + float(tolerance["atol"]) * scale(name, ref, inputs, shape)
            + out.tiny * out.eps)


def torch_eager(inputs, outputs, shape):
    """PyTorch in fp32 with production's numerics: the tokens and the bf16 intermediate quantized per 1x32 group."""
    outputs["out"].copy_(_layer(inputs, shape, torch.float32, quantized=True))


# ---- adapter -----------------------------------------------------------------------------------------------------


#: The launch keywords a baseline may set: none yet (the stock's tiles follow the layer: `compile_moe_fp8_b32`).
LAUNCH_KEYS = ()


def launch(shape):
    """The stock's launch: tile_m the routing block; the tiles `compile_moe_fp8_b32` derives from the layer."""
    return {}


def prepare(shape, inputs, outputs, launch=None):
    """The stock entry (`compile_moe_fp8_b32`) for the shape."""
    from kernels.moe.moe_2stage_a16wmix.fp8_b32 import compile_moe_fp8_b32

    _, experts, topk, _, model, inter = dims(shape)
    unknown = sorted(set(dict(launch or {})) - set(LAUNCH_KEYS))
    if unknown:
        raise ValueError(f"unknown launch keys {unknown}")
    return compile_moe_fp8_b32(model_dim=model, inter_dim=inter, experts=experts, topk=topk, block_m=block_m(shape))


def run(launch_, inputs, outputs, shape):
    tokens = dims(shape)[0]
    launch_(outputs["out"], inputs["x"], inputs["w1"], inputs["w1_scale"], inputs["w2"], inputs["w2_scale"],
            inputs["sorted_token_ids"], inputs["sorted_weights"], inputs["sorted_expert_ids"], inputs["num_valid_ids"],
            tokens, stream=torch.cuda.current_stream())


# ---- production's kernels ----------------------------------------------------------------------------------------


#: vLLM 8586ccbcf's functions the layer runs, by the file at the pin that holds them (`_vllm_fused_moe`): their source is
#: the file's, byte for byte, executed with stand-ins for the vLLM modules they reach.
VLLM_FILES = {
    "vllm/model_executor/layers/fused_moe/fused_moe.py": (
        "write_zeros_to_output", "fused_moe_kernel", "invoke_fused_moe_triton_kernel", "get_config_file_name",
        "get_moe_configs", "get_default_config", "_moe_config_shape", "_get_configured_moe_config",
        "try_get_optimal_moe_config"),
    "vllm/model_executor/layers/fused_moe/utils.py": ("enable_swap_ab",),
    "vllm/model_executor/layers/quantization/utils/fp8_utils.py": ("per_token_group_quant_fp8",),
    "vllm/model_executor/layers/fused_moe/moe_align_block_size.py": ("moe_align_block_size",),
}
#: The image's prebuilt stable-ABI op libraries the environment carries, and the shim that loads them on torch 2.10.
VLLM_LIBRARIES = ("_C_stable_libtorch.abi3.so", "_moe_C_stable_libtorch.abi3.so")
VLLM_SHIM = "libvllm_stable_shim.so"
#: The environment's vendored tree (a namespace package on its path).
VLLM_VENDOR = "vllm_8586ccbcf"
_VLLM = {}


def _functions(source, names):
    """The file's text with only the named top-level functions (decorators included) kept and every other line blank,
    so each keeps its line numbers: Triton reads a kernel's source back from the file by them."""
    import ast

    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    keep = [False] * len(lines)
    found = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            start = min([item.lineno for item in node.decorator_list] + [node.lineno]) - 1
            keep[start:node.end_lineno] = [True] * (node.end_lineno - start)
            found.add(node.name)
    if set(names) - found:
        raise ValueError(f"not in the file: {sorted(set(names) - found)}")
    return "".join(line if kept else "\n" for line, kept in zip(lines, keep))


class _VllmRocm:
    """vllm.platforms.current_platform on ROCm gfx950 (MI355X), as far as the layer's functions ask."""

    def is_rocm(self):
        return True

    def is_cuda(self):
        return False

    def is_cuda_alike(self):
        return True  # per_token_group_quant_fp8 takes vLLM's C op, as on ROCm

    def is_xpu(self):
        return False

    def is_device_capability(self, *_):
        return False

    def is_device_capability_family(self, *_):
        return False

    def has_device_capability(self, *_):
        return False

    def fp8_dtype(self):
        return FP8


def _vllm_fused_moe():
    """What vLLM 8586ccbcf's fused_experts runs for this layer, as callables: `config`, `align`, `quant`, `invoke`,
    `silu_and_mul`, `moe_sum`. vLLM's own where it is installed (its image), else the external environment's copy
    (`vllm_8586ccbcf/`: vLLM's files and the image's op libraries, byte for byte; the functions `VLLM_FILES` names
    executed from those files, with stand-ins for the vLLM modules they reach, on the environment's Triton)."""
    if "layer" in _VLLM:
        return _VLLM["layer"]
    import types

    try:
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation, apply_moe_activation
        from vllm.model_executor.layers.fused_moe.fused_moe import (invoke_fused_moe_triton_kernel,
                                                                    try_get_optimal_moe_config)
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
        from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
        from vllm.platforms import current_platform

        fp8 = current_platform.fp8_dtype()
        layer = types.SimpleNamespace(
            where="vllm", config=try_get_optimal_moe_config, invoke=invoke_fused_moe_triton_kernel,
            align=lambda ids, block, experts: moe_align_block_size(ids, block, experts, None,
                                                                   ignore_invalid_experts=True),
            quant=lambda a: moe_kernel_quantize_input(a, None, fp8, False, [BLOCK, BLOCK]),
            silu_and_mul=lambda out, x: apply_moe_activation(MoEActivation.SILU, out, x),
            moe_sum=lambda partial, out: ops.moe_sum(partial, out))
    except ImportError:
        import ctypes
        import functools
        import importlib.util
        import json as json_
        import os
        import sys
        import typing

        import triton
        import triton.language as tl

        spec = importlib.util.find_spec(VLLM_VENDOR)
        if spec is None or not spec.submodule_search_locations:
            raise ImportError(f"{VLLM_VENDOR} (environment vllm-0dba2518-fused-moe) is not on the path")
        root = Path(list(spec.submodule_search_locations)[0])
        ctypes.CDLL(str(root / VLLM_SHIM), mode=ctypes.RTLD_GLOBAL)
        for name in VLLM_LIBRARIES:
            torch.ops.load_library(str(root / name))
        package = types.ModuleType("vllm.model_executor.layers.fused_moe")
        package.get_config = lambda: None  # no override config: the tuned files, else the default
        for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules.setdefault("vllm.model_executor.layers.fused_moe", package)

        class _Quiet:
            def __getattr__(self, name):
                return lambda *args, **kwargs: None

        namespace = {
            "__name__": "vllm_8586ccbcf_fused_moe",  # Triton reads a called kernel's module name
            "torch": torch, "triton": triton, "tl": tl, "functools": functools, "json": json_, "os": os,
            "Any": object, "Literal": typing.Literal, "overload": typing.overload,
            "envs": types.SimpleNamespace(VLLM_BATCH_INVARIANT=False, VLLM_TUNED_CONFIG_FOLDER=None,
                                          VLLM_TRITON_USE_TD=None),
            "current_platform": _VllmRocm(), "logger": _Quiet(),
            "get_device_name_as_file_name": lambda: "AMD_Instinct_MI355X", "next_power_of_2": triton.next_power_of_2,
            "warn_if_moe_use_td_ineffective": lambda *args, **kwargs: None, "resolve_moe_use_td": lambda: False,
            "set_triton_allocator": lambda *args, **kwargs: None, "is_deep_gemm_e8m0_used": lambda: False,
            "get_fp8_min_max": lambda: (-FP8_MAX, FP8_MAX), "round_up": lambda x, y: (x + y - 1) // y * y,
            "ops": types.SimpleNamespace(moe_align_block_size=torch.ops._moe_C.moe_align_block_size)}
        for relative, names in VLLM_FILES.items():
            path = root / relative
            exec(compile(_functions(path.read_text(), names), str(path), "exec"), namespace)
            if relative.endswith("fused_moe/fused_moe.py"):
                namespace["__file__"] = str(path)  # get_moe_configs reads configs/ beside the file
        layer = types.SimpleNamespace(
            where=str(root), config=namespace["try_get_optimal_moe_config"],
            invoke=namespace["invoke_fused_moe_triton_kernel"],
            align=lambda ids, block, experts: namespace["moe_align_block_size"](ids, block, experts, None,
                                                                                ignore_invalid_experts=True),
            quant=lambda a: namespace["per_token_group_quant_fp8"](a, BLOCK, column_major_scales=False),
            silu_and_mul=lambda out, x: torch.ops._C.silu_and_mul(out, x),
            moe_sum=lambda partial, out: torch.ops._moe_C.moe_sum(partial, out, None, None))
    _VLLM["layer"] = layer
    return layer


def external_vllm_fused_moe(shape, inputs, outputs):
    """What vLLM 8586ccbcf runs for this layer on ROCm with VLLM_ROCM_USE_AITER_MOE=0 (Qwen3.8-Flash-Next FP8's recipe):
    fused_experts_impl's sequence on the task's operands (bf16 tokens, fp8 row-major experts with 32x32 block scales,
    the routes): the tokens quantized per 1x32 group (`per_token_group_fp8_quant`), `fused_moe_kernel` with the config
    `try_get_optimal_moe_config` picks (no MI355X file for this layer at the pin: `get_default_config`'s ROCm branch),
    `silu_and_mul`, the intermediate quantized, `fused_moe_kernel` with the routed weights, `moe_sum` into the output.
    The routing sort (`moe_align_block_size`, or the naive block assignment `_prepare_expert_assignment` takes where
    M * topk * 4 <= E) and the layer's buffers are staged outside the window, as the stock's sort is."""
    tokens, experts, topk, ep, model, _ = dims(shape)
    if ep != 1 or shared_of(shape):
        raise ValueError("vLLM runs this layer as one rank's whole expert set with no fused shared expert")
    layer = _vllm_fused_moe()
    import triton.language as tl

    def stage(inputs):
        w1, w2 = inputs["w1"], inputs["w2"]
        ids = inputs["topk_ids"].to(torch.int32).contiguous()
        config = layer.config(w1.size(), w2.size(), topk, "fp8_w8a8", tokens, block_shape=[BLOCK, BLOCK])
        if tokens * topk * 4 <= experts:
            sorted_ids, expert_ids = None, ids.view(-1)
            padded = torch.full((1,), ids.numel() * config["BLOCK_SIZE_M"], dtype=torch.int32, device=ids.device)
        else:
            sorted_ids, expert_ids, padded = layer.align(ids, config["BLOCK_SIZE_M"], experts)
        two_n = w1.size(1)
        cache13 = torch.empty(tokens * topk * max(two_n, model), dtype=inputs["x"].dtype, device=ids.device)
        return {**inputs, "config": config, "sorted": (sorted_ids, expert_ids, padded),
                "weights": inputs["topk_weights"].contiguous(), "two_n": two_n,
                "cache1": cache13[: tokens * topk * two_n].view(tokens, topk, two_n),
                "cache3": cache13[: tokens * topk * model].view(tokens, topk, model),
                "cache2": torch.empty((tokens * topk, two_n // 2), dtype=inputs["x"].dtype, device=ids.device)}

    def call(staged, outputs):
        sorted_ids, expert_ids, padded = staged["sorted"]
        a1, a1_scale = layer.quant(staged["x"])
        layer.invoke(a1, staged["w1"], staged["cache1"], a1_scale, staged["w1_scale"], staged["weights"], sorted_ids,
                     expert_ids, padded, False, topk, staged["config"], tl.bfloat16, True, False, False, False, False,
                     [BLOCK, BLOCK])
        layer.silu_and_mul(staged["cache2"], staged["cache1"].view(-1, staged["two_n"]))
        a2, a2_scale = layer.quant(staged["cache2"])
        layer.invoke(a2, staged["w2"], staged["cache3"], a2_scale, staged["w2_scale"], staged["weights"], sorted_ids,
                     expert_ids, padded, True, 1, staged["config"], tl.bfloat16, True, False, False, False, False,
                     [BLOCK, BLOCK])
        layer.moe_sum(staged["cache3"], outputs["out"])

    return stage, call


# ---- external: vLLM's tuned config as the bar -------------------------------------------------------------------
# vLLM picks a fused MoE config from a per-device JSON file (`try_get_optimal_moe_config`); at the pin it has none for
# these layers and falls back to `get_default_config`. The config its own tuner (benchmarks/kernels/benchmark_moe.py)
# writes for the layer is production's cheapest fix, so the bar runs it: the baseline entry passes it as `config`
# (`production_tunable` in the baseline file, measured).

_external_vllm_fused_moe_default = external_vllm_fused_moe


def external_vllm_fused_moe(shape, inputs, outputs, **config):
    """vLLM's fused MoE as `_external_vllm_fused_moe_default` runs it, where the baseline entry states a config (its
    keys as keywords: vLLM's tuned config for the layer) at that config in place of the one
    `try_get_optimal_moe_config` picks: the routing sort's block and both Triton launches read it."""
    stage, call = _external_vllm_fused_moe_default(shape, inputs, outputs)
    if not config:
        return stage, call
    layer = _vllm_fused_moe()

    def tuned_stage(inputs):
        picked = layer.config
        layer.config = lambda *args, **kwargs: dict(config)
        try:
            return stage(inputs)
        finally:
            layer.config = picked

    return tuned_stage, call
