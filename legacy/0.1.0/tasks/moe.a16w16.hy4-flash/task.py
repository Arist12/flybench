"""Flybench task: Hy4-flash's routed-expert MoE layer on one MI355X (gfx950), bf16 tokens x bf16 experts.

The deployment (vLLM 0.34.1rc1.dev100, image 1dd7481d, TP8) calls
`FusedMoEKernel.apply` -> `AiterExperts.apply` -> aiter `fused_moe` on the per-rank slice:
`x` [M, 1536] bf16, every expert's `w1` [E, 2 * 192, 1536] bf16 (gate rows then up rows), `w2`
[E, 1536, 192] bf16, top-16 routes whose weights are sigmoid scores renormalised to sum 1 and
scaled by 3.998, activation SiLU.  `out[t] = sum_s weight[t, s] * (silu(g) * u) @ W2[e]^T`
with `[g | u] = x[t] @ W1[e]^T`, `e` the route's expert; the output is [M, 1536] (the TP rank's
partial down projection, all-reduced and projected by the separate `routed_expert_down_proj`).

The pinned aiter 0.1.29.post1 preshuffles the bf16 experts with `shuffle_weight(w, (16, 16))`
and tags them `is_shuffled=True`; it then runs the CK 2-stage b16xb16 preshuffle-on SiLU pair
(`moe_ck2stages_gemm1` + `moe_ck2stages_gemm2`).  Its block-M is 32 for this layer.  The model's
`swiglu_limit=10.0` is passed by vLLM but this CK path ignores it (a 2026-12-07 nightly refuses
the recipe at init instead); this task's reference follows the kernel's unclamped SiLU.

Starter: FlyDSL v0.5.5's own a16w16 MoE port, `kernels.moe.moe_2stage_a16wmix` (the same
`gemm1_a16w4_port` / `gemm2_a16w4_port` builders with `w_dtype="bf16"`), stage 1 into a bf16
intermediate and stage 2 with routed weights and bf16 atomics.  The kernel's N tile needs the
intermediate to be a multiple of 128, so the task pads the 192-wide per-rank expert to 256 with
zero rows/columns; the padded columns contribute nothing.  The launch is the plain default (one
grid per tile), no tuning table.
"""

import torch


#: The dtype the task layer's float math names: fp32 reference on the exact bf16 operands.
REF = torch.float32
#: Per-rank routed-expert constants of Hy4-flash at TP8 (config.json text_config: hidden 3072,
#: moe_intermediate_size 1536, routed_expert_hidden_size 1536, 512 experts, top-16, 3.998).
MODEL_DIM = 1536
INTER_PER_RANK = 192
EXPERTS = 512
TOPK = 16
ROUTED_SCALE = 3.998
SWIGLU_LIMIT = 10.0
#: The FlyDSL stage1 N tile requirement (2 * inter % 256 == 0): pad 192 -> 256.
INTER_PAD = 256
BLOCK_M = 32


def dims(shape):
    """(M, E, TOPK, K, N): tokens, experts, routes per token, routed hidden, per-rank inter."""
    return int(shape["M"]), int(shape.get("E", EXPERTS)), int(shape.get("TOPK", TOPK)), \
        int(shape.get("K", MODEL_DIM)), int(shape.get("N", INTER_PER_RANK))


def pad_inter(shape):
    return int(shape.get("N_PAD", INTER_PAD))


def block_m(shape):
    return int(shape.get("block_m", BLOCK_M))


# ---- inputs -------------------------------------------------------------------------------------------------------


def shuffle_weight(x, layout=(16, 16)):
    """aiter's `shuffle_weight(x, layout=(16, 16))` for a 3-D bf16/fp16 weight: the N-major
    16x16 preshuffle the FlyDSL a16w16 stages (and production's CK b16xb16 kernels) consume."""
    in_lane, k_pack = layout
    bk = k_pack * 2
    k = 16 // x.element_size()
    bn = in_lane
    x_ = x.view(-1, x.shape[-2] // bn, bn, x.shape[-1] // bk, bk // k, k)
    x_ = x_.permute(0, 1, 3, 4, 2, 5).contiguous()
    return x_.view(*x.shape)


def sort_routes(ids, weights, experts, block):
    """aiter's `moe_sorting` buffers, on the host: rows of each local expert in token order,
    padded to whole blocks; `slot << 24 | token` (padding `topk << 24 | tokens`), one expert id
    per block (-1 past the used blocks), `num_valid_ids = [rows in used blocks, tokens]`."""
    tokens, topk = ids.shape
    ids_c, weights_c = ids.cpu(), weights.cpu()
    local = ids_c.reshape(-1).long()
    token = torch.arange(tokens).repeat_interleave(topk)
    slot = torch.arange(topk).repeat(tokens)
    counts = torch.bincount(local, minlength=experts)
    padded = (counts + block - 1) // block * block
    start = torch.cumsum(padded, 0) - padded
    order = torch.argsort(local * tokens + token)
    expert = local[order]
    dest = start[expert] + torch.arange(expert.numel()) - (torch.cumsum(counts, 0) - counts)[expert]
    size = -(-(tokens * topk + experts * block - topk) // block) * block
    out_ids = torch.full((size,), (topk << 24) | tokens, dtype=torch.int32)
    out_ids[dest] = ((slot[order] << 24) | token[order]).to(torch.int32)
    out_weights = torch.zeros(size, dtype=torch.float32)
    out_weights[dest] = weights_c.reshape(-1)[order].float()
    expert_ids = torch.full((size // block,), -1, dtype=torch.int32)
    owners = torch.repeat_interleave(torch.arange(experts), padded // block)
    expert_ids[: owners.numel()] = owners.to(torch.int32)
    valid = torch.tensor([int(padded.sum()), tokens], dtype=torch.int32)
    return out_ids, out_weights, expert_ids, valid


def select_routes(choice, topk):
    """Each token's `topk` experts by `choice`, ranked by (-choice, expert index): a stable descending
    sort, so two experts whose `choice` is bitwise equal at the k-th boundary are always separated the
    same way (the lower expert index ranks first).

    Not `torch.topk`: the oracle draws the inputs again from the seed in its own process (RULES D11,
    flybench/oracle.py), and torch.topk orders a tie at the k-th boundary differently from process to
    process. A float32 tie there (sigmoid(randn) + randn, 512 experts: measured 1 in ~10-15k calls at
    M 12-24) gave the worker and the oracle different routing tables, so a correct output failed the
    whole-output check on one token's row (F331: 3/25 official results on moe.a16w16.hy4-flash
    `incorrect` with 3-6% of elements 6-14x the 5% bound, and the production bar side failing too).
    The other MoE tasks' `routing` already use this stable sort."""
    return torch.sort(choice, dim=-1, descending=True, stable=True).indices[:, :topk].contiguous()


def routing(tokens, experts, topk, generator, device):
    """Each token's top-k experts by sigmoid(randn logits) + randn bias, weights from the sigmoid
    scores renormalised to sum 1 and scaled by 3.998 (the model's biased grouped top-k)."""
    logits = torch.randn((tokens, experts), generator=generator, device=device, dtype=torch.float32)
    bias = torch.randn((experts,), generator=generator, device=device, dtype=torch.float32)
    scores = torch.sigmoid(logits)
    choice = scores + bias
    ids = select_routes(choice, topk).to(torch.int32)
    weights = scores.gather(1, ids.long())
    weights = weights / weights.sum(dim=-1, keepdim=True) * ROUTED_SCALE
    return ids, weights


def output_specs(shape):
    tokens, _, _, model_dim, _ = dims(shape)
    return {"out": ((tokens, model_dim), torch.bfloat16)}


def make_inputs(shape, seed, device):
    tokens, experts, topk, model_dim, inter = dims(shape)
    pad = pad_inter(shape)
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((tokens, model_dim), generator=generator, device=device,
                    dtype=torch.float32).to(torch.bfloat16)
    w1_raw = torch.randn((experts, 2 * inter, model_dim), generator=generator, device=device,
                         dtype=torch.float32).to(torch.bfloat16)
    w2_raw = torch.randn((experts, model_dim, inter), generator=generator, device=device,
                         dtype=torch.float32).to(torch.bfloat16)
    ids, weights = routing(tokens, experts, topk, generator, device)
    # Zero-pad the per-rank intermediate to the kernel's N tile (192 -> 256): the extra
    # gate/up rows and down columns are zero, so the padded kernel computes the same op.
    w1_pad = torch.zeros((experts, 2 * pad, model_dim), dtype=torch.bfloat16, device=device)
    w1_pad[:, :inter] = w1_raw[:, :inter]
    w1_pad[:, pad:pad + inter] = w1_raw[:, inter:]
    w2_pad = torch.zeros((experts, model_dim, pad), dtype=torch.bfloat16, device=device)
    w2_pad[:, :, :inter] = w2_raw
    sids, sw, eids, valid = sort_routes(ids, weights, experts, block_m(shape))
    return {
        "x": x,
        "w1": shuffle_weight(w1_pad),
        "w2": shuffle_weight(w2_pad),
        "w1_raw": w1_raw,
        "w2_raw": w2_raw,
        "topk_ids": ids,
        "topk_weights": weights,
        "sorted_token_ids": sids.to(device),
        "sorted_weights": sw.to(device),
        "sorted_expert_ids": eids.to(device),
        "num_valid_ids": valid.to(device),
    }


# ---- reference ----------------------------------------------------------------------------------------------------


def _layer(inputs, shape, dtype, spread=False):
    """The exact layer in `dtype` on the raw bf16 operands; `spread` also returns each output
    element's error scale S (the root sum of squares of its products through SiLU's slopes and
    the routed weights)."""
    tokens, experts, topk, model_dim, inter = dims(shape)
    x = inputs["x"].to(dtype)
    w1 = inputs["w1_raw"].to(dtype)
    w2 = inputs["w2_raw"].to(dtype)
    ids = inputs["topk_ids"].long()
    weights = inputs["topk_weights"].to(dtype)
    out = torch.zeros((tokens, model_dim), dtype=dtype, device=x.device)
    square = torch.zeros_like(out) if spread else None
    for expert in torch.unique(ids).tolist():
        token, slot = torch.where(ids == expert)
        y = x[token] @ w1[expert].T
        g, u = y[:, :inter], y[:, inter:]
        h = torch.nn.functional.silu(g) * u
        route = weights[token, slot][:, None]
        out.index_add_(0, token, route * (h @ w2[expert].T))
        if spread:
            rms = ((x[token] * x[token]) @ (w1[expert] * w1[expert]).T).sqrt()
            sig = torch.sigmoid(g)
            dg = (sig * (1 + g * (1 - sig)) * u).abs()
            du = torch.nn.functional.silu(g).abs()
            sigma = (dg * rms[:, :inter]) ** 2 + (du * rms[:, inter:]) ** 2
            square.index_add_(0, token, route ** 2 * ((h * h + sigma) @ (w2[expert] * w2[expert]).T))
    return (out, square.sqrt()) if spread else (out,)


#: The last reference's error scales, held with the token tensor they were computed for.
_SPREAD = {}


def _kept(inputs, shape):
    kept = _SPREAD.get("last")
    if kept is None or kept[0] is not inputs["x"]:
        out, spread = _layer(inputs, shape, REF, spread=True)
        kept = _SPREAD["last"] = (inputs["x"], spread)
    return kept[1]


def reference(inputs, shape):
    out, spread = _layer(inputs, shape, REF, spread=True)
    _SPREAD["last"] = (inputs["x"], spread)
    return {"out": out.to(torch.bfloat16)}


def scale(name, ref, inputs, shape):
    """S, each output element's error scale: sqrt(sum_s w_s^2 sum_n (h_n^2 + sigma_n^2) W2[k, n]^2)."""
    return _kept(inputs, shape)


def bound(name, ref, tolerance, inputs, shape):
    """The task-layer form at the family value (F9): t (|ref| + S), t = the family value."""
    t = float(tolerance)
    return t * (ref.abs().to(torch.float32) + scale(name, ref, inputs, shape))


def torch_eager(inputs, outputs, shape):
    out, = _layer(inputs, shape, torch.float32)
    outputs["out"].copy_(out.to(outputs["out"].dtype))


# ---- starter adapter ----------------------------------------------------------------------------------------------


def prepare(shape, inputs, outputs, launch=None):
    """Build FlyDSL v0.5.5's a16w16 two-stage MoE at its plain default tiles."""
    from kernels.common.tensor_shim import _run_compiled
    from kernels.moe.moe_2stage_a16wmix.gemm1 import compile_gemm1_a16w4_port, gemm1_a16w4_grid
    from kernels.moe.moe_2stage_a16wmix.gemm2 import compile_gemm2_a16w4_port, gemm2_a16w4_grid
    from kernels.moe.moe_2stage_a16wmix.utils import a16wmix_resolve_arch

    tokens, experts, topk, model_dim, _ = dims(shape)
    pad = pad_inter(shape)
    bm = block_m(shape)
    tile_n1, tile_k1 = 128, 256
    tile_n2, tile_k2 = 128, 256
    arch = a16wmix_resolve_arch()
    gemm1 = compile_gemm1_a16w4_port(BM=bm, D_HIDDEN=model_dim, D_INTER=pad, NE=experts, TOPK=topk,
                                     TILE_N=tile_n1, TILE_K=tile_k1, act="silu", b_cache_mod=2, xcd_swizzle=0,
                                     waves_per_eu=None, w_dtype="bf16", w_layout="standard", k_wave=1,
                                     rocm_arch=arch)
    gemm2 = compile_gemm2_a16w4_port(BM=bm, NE=experts, N_OUT=model_dim, D_INTER=pad, TILE_N=tile_n2,
                                     TILE_K=tile_k2, xcd_swizzle=0, b_cache_mod=2, waves_per_eu=None, w_dtype="bf16",
                                     persist=False, rocm_arch=arch, epilog="atomic", topk=1)
    dummy_scale = torch.zeros(1, dtype=torch.uint8, device=inputs["x"].device)
    max_m_blocks = int(inputs["sorted_expert_ids"].numel())
    grid1 = gemm1_a16w4_grid(bm, INTER=pad, TILE_N=tile_n1, max_m_blocks=max_m_blocks)
    grid2 = gemm2_a16w4_grid(bm, N_OUT=model_dim, TILE_N=tile_n2, max_m_blocks=max_m_blocks, persist=False)

    def launch(inputs, outputs):
        stream = torch.cuda.current_stream()
        rows = int(inputs["sorted_token_ids"].numel())
        inter = torch.zeros((rows, pad), dtype=torch.bfloat16, device=inputs["x"].device)
        outputs["out"].zero_()
        _run_compiled(gemm1, inputs["x"].data_ptr(), inputs["w1"].data_ptr(), dummy_scale.data_ptr(),
                      inputs["sorted_expert_ids"].data_ptr(), inputs["num_valid_ids"].data_ptr(),
                      inputs["sorted_token_ids"].data_ptr(), int(tokens), int(grid1), 1.0, 1.0, 1.0, 1.0,
                      float("inf"), inter.data_ptr(), stream)
        _run_compiled(gemm2, inter.data_ptr(), inputs["w2"].data_ptr(), dummy_scale.data_ptr(),
                      inputs["sorted_expert_ids"].data_ptr(), inputs["num_valid_ids"].data_ptr(),
                      inputs["sorted_token_ids"].data_ptr(), inputs["sorted_weights"].data_ptr(), int(tokens),
                      int(max_m_blocks), int(grid2), outputs["out"].data_ptr(), stream)
        return outputs["out"]

    return launch


def run(prepared, inputs, outputs, shape):
    prepared(inputs, outputs)


# ---- production adapter (vLLM FusedMoEKernel -> aiter fused_moe at image 1dd7481d) --------------------------------


def external_aiter_fused_moe(shape, inputs, outputs):
    """What the pinned vLLM image runs: aiter's `fused_moe` (0.1.29.post1) on the preshuffled
    bf16 experts, QuantType.No, SiLU, swiglu_limit 10.0 (the CK b16xb16 path ignores the limit)."""
    import torch
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.shuffle import shuffle_weight

    def stage(inputs):
        w1 = shuffle_weight(inputs["w1_raw"], layout=(16, 16))
        w1.is_shuffled = True
        w2 = shuffle_weight(inputs["w2_raw"], layout=(16, 16))
        w2.is_shuffled = True
        inputs["w1_prod"] = w1
        inputs["w2_prod"] = w2
        return inputs

    def call(inputs, outputs):
        fused_moe(inputs["x"], inputs["w1_prod"], inputs["w2_prod"], inputs["topk_weights"],
                  inputs["topk_ids"], activation=ActivationType.Silu, quant_type=QuantType.No,
                  swiglu_limit=SWIGLU_LIMIT, dtype=torch.bfloat16, output=outputs["out"])

    return stage, call
