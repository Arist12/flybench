"""FlyDSL bench task: Hy4-flash's MoE router top-k — grouped and bias-corrected — over fp32 logits.

Starting code: aiter's FlyDSL per-row top-k (`kernels/aiter/`: `aiter-flydsl-topk-7a8a0a37.patch`'s
`topk_per_row.py` and the one-block radix kernel behind it), adapted to the operator production calls
(`aiter-flydsl-topk-grouped-7a8a0a37.patch`'s `topk_grouped.py`): a flydsl elementwise pass computes each expert's
sigmoid score and the score plus the routing correction bias, the radix selection keeps the top-k of that biased
score, and a second pass gathers the selected experts' unbiased scores, renormalizes them over the row and scales
them by the routed scaling factor.

Production is `rocm_aiter_biased_grouped_topk` as vLLM's ROCm fused-MoE router calls it (`aiter`'s
`biased_grouped_topk`, an asm/CK kernel), in the environment built from the vLLM nightly the Hy4-flash recipe
pins (`vllm-cfd29639-fmoe-asm`, aiter v0.1.29.post1 = cfd29639, the version the Hy4-flash image reports).

Shape keys:
- `M` rows of the call (tokens), `E` experts, `K` the top-k, `G` expert groups and `TG` groups selected
  (`topk_group`), `renorm` whether the gate weights are renormalized over the row and `scale` the routed scaling
  factor. The served call is E 512, K 16, G 1, TG 1, renorm true, scale 3.998: with one group the group scores do
  not narrow the field, so the call is the bias-corrected top-k of the sigmoid scores.
- The task holds the operator's answer, not one order of it: `topk_ids` `[M, K]` int32 and `topk_weights` `[M, K]`
  fp32, the weight of the expert at the same position — in any order. The check puts each row's routes in expert-id
  order first (`canonical`).
"""

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64


def problem(shape):
    rows = max(1, int(shape["M"]))
    experts = max(1, int(shape["E"]))
    k = max(1, int(shape["K"]))
    groups = max(1, int(shape.get("G", 1)))
    return {"rows": rows, "experts": experts, "k": k, "groups": groups,
            "topk_group": max(1, min(int(shape.get("TG", groups)), groups)),
            "renorm": bool(shape.get("renorm", True)), "scale": float(shape.get("scale", 1.0))}


def output_specs(shape):
    p = problem(shape)
    return {"topk_ids": ((p["rows"], p["k"]), torch.int32),
            "topk_weights": ((p["rows"], p["k"]), torch.float32)}


def make_inputs(shape, seed, device):
    """Router logits `[M, E]` fp32 and the correction bias `[E]` fp32: one GPU MODE-style draw (D11, F2), standard
    normal, no planted routing; every timed call draws its own fresh inputs."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn(p["rows"], p["experts"], generator=gen, device=device, dtype=torch.float32)
    bias = torch.randn(p["experts"], generator=gen, device=device, dtype=torch.float32)
    return {"logits": logits, "bias": bias}


def _scores_choice(inputs, p):
    """The operator's two fp32 score tensors: the unbiased sigmoid score each expert is weighted by, and that score
    plus the correction bias, which is what the selection ranks (aiter's `biased_grouped_topk_torch`)."""
    scores = torch.sigmoid(inputs["logits"].float())
    return scores, scores + inputs["bias"].float()[None, :]


def _selected_group_scores(choice, p):
    """`choice` with every expert outside the row's `topk_group` best groups zeroed, as the operator masks it."""
    if p["groups"] == 1:
        return choice
    rows, groups = p["rows"], p["groups"]
    grouped = choice.view(rows, groups, -1)
    group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
    keep = group_scores.topk(p["topk_group"], dim=-1, sorted=False).indices
    mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, keep, True)
    mask = mask.unsqueeze(-1).expand(rows, groups, p["experts"] // groups).reshape(rows, p["experts"])
    return choice.masked_fill(~mask, 0.0)


@torch.no_grad()
def reference(inputs, shape):
    """Each row's top-k experts by biased fp32 score and their gate weights: the unbiased scores of those experts,
    renormalized over the row when `renorm`, times `scale` (aiter's reference for the operator). The ids come back in
    the reference's own order; the task's `canonical` puts every side's routes in expert-id order before the check."""
    p = problem(shape)
    scores, choice = _scores_choice(inputs, p)
    choice = _selected_group_scores(choice, p)
    top = choice.topk(p["k"], dim=-1, sorted=True)
    weights = scores.gather(1, top.indices)
    if p["renorm"]:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights * p["scale"]
    return {"topk_ids": top.indices.to(torch.int32), "topk_weights": weights.to(torch.float32)}


def canonical(outputs, shape):
    """Each row's routes in expert-id order, `topk_weights` following its ids: the operator fixes which experts are
    selected, not the order a kernel writes them in."""
    ids, weights = outputs.get("topk_ids"), outputs.get("topk_weights")
    if ids is None or weights is None:
        return outputs
    order = ids.argsort(dim=1, stable=True)
    return {**outputs, "topk_ids": torch.gather(ids, 1, order),
            "topk_weights": torch.gather(weights, 1, order)}


def _fail(reason):
    return {"ok": False, "reason": reason, "worst": float("inf")}


def _gate_weights(scores, ids, p):
    """The gate weights the operator writes for these ids, from the reference's fp32 scores: the selected experts'
    unbiased scores, renormalized over the row when `renorm` and scaled."""
    weights = torch.gather(scores.double(), 1, ids.long())
    if p["renorm"]:
        weights = weights / weights.sum(dim=1, keepdim=True)
    return weights * p["scale"]


#: `topk_weights` is read against the ids the same call wrote (`decode`): a tie at the K-th biased score may pick a
#: different expert, whose unbiased score - and so whose weight - is the operator's answer for that selection.
DECODED_OUTPUTS = ("topk_weights",)


def decode(name, stored, index, outputs, inputs, shape):
    """The written gate weight over the weight its call's own ids imply: one where the two agree. The ids are the
    side's (canonical: expert-id order), so a row that met a tie at the K-th score is read against the experts it
    selected, not against the reference's tie-break. `None` for the positions: the whole output is compared."""
    p = problem(shape)
    device = inputs["logits"].device
    ids = outputs["topk_ids"].to(device).long()
    scores = torch.sigmoid(inputs["logits"].float())
    want = _gate_weights(scores, ids, p)
    got = stored.to(device).double()
    tiny = torch.finfo(torch.float64).tiny
    return got / want.clamp_min(tiny), None


def check(name, got, ref, tolerance, inputs, shape):
    """`topk_ids`: an exact set with the operator's tie handling. Every row must hold K distinct expert ids, and the
    biased fp32 scores at the selected ids, sorted, must equal the reference's top-k scores. Two experts whose scores
    differ by no more than one unit in the last place of the fp32 score are a tie: the operator's fp32 sigmoid rounds,
    so a selection that swaps such a pair is the same selection. `topk_weights` (decoded: the written weight over the
    weight the call's own ids imply) must be one to the task's relative level `t` (D11)."""
    p = problem(shape)
    device = inputs["logits"].device
    scores, choice = _scores_choice(inputs, p)
    t = float(tolerance)
    if name == "topk_ids":
        idx = got.to(device).long()
        if tuple(idx.shape) != (p["rows"], p["k"]):
            return _fail(f"ids are {tuple(idx.shape)}, want {(p['rows'], p['k'])}")
        if bool(((idx < 0) | (idx >= p["experts"])).any()):
            return _fail(f"an id outside [0, {p['experts']})")
        ordered = idx.sort(dim=1).values
        if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
            r = int((ordered[:, 1:] == ordered[:, :-1]).any(dim=1).nonzero()[0])
            return _fail(f"row {r}: an expert selected twice")
        have = torch.gather(choice.double(), 1, idx).sort(dim=1, descending=True).values
        want = torch.gather(choice.double(), 1, ref.to(device).long()).sort(dim=1, descending=True).values
        ulp = torch.finfo(torch.float32).eps * want.abs().clamp_min(1.0)
        off = (have - want).abs()
        bad = off > ulp
        if bool(bad.any()):
            row = int(bad.any(dim=1).nonzero()[0])
            rank = int(bad[row].nonzero()[0])
            return _fail(f"row {row}: rank {rank} selected {float(have[row, rank])!r}, the top-{p['k']} has "
                         f"{float(want[row, rank])!r} (more than one fp32 ulp apart)")
        return {"ok": True, "reason": "", "worst": float((off / ulp).max()) if off.numel() else 0.0}
    have = got.to(device).double()
    off = (have - 1.0).abs()
    over = off > t
    if bool(over.any()):
        row = int(over.any(dim=1).nonzero()[0])
        rank = int(over[row].nonzero()[0])
        return _fail(f"row {row}: weight is {float(have[row, rank])!r} times the weight its own id implies, over "
                     f"the level {t:g}")
    return {"ok": True, "reason": "", "worst": float((off / t).max()) if off.numel() else 0.0}


def prepare(shape, inputs, outputs, launch=None):
    """No launch space: the task's one entry is the adapted FlyDSL operator at its default dispatch. The call's
    scratch tensors are allocated here, outside every call window, so the timed call only launches kernels."""
    if launch is not None:
        raise ValueError("this task's bars name no launch")
    from kernels.aiter.topk.topk_grouped import workspace

    p = problem(shape)
    return workspace(p["rows"], p["experts"], inputs["logits"].device)


def run(prepared, inputs, outputs, shape):
    """The starting code: aiter's FlyDSL top-k adapted to the operator's grouped, bias-corrected form."""
    from kernels.aiter.topk.topk_grouped import grouped_topk_bias

    p = problem(shape)
    grouped_topk_bias(inputs["logits"], inputs["bias"], outputs["topk_weights"], outputs["topk_ids"],
                      p["groups"], p["topk_group"], p["renorm"], p["scale"], scratch=prepared)


# ---- external: production's own kernel (environment vllm-cfd29639-fmoe) -------------------------------------------

def external_aiter_biased_grouped_topk(shape, inputs, outputs):
    """Hy4-flash's vLLM router: `rocm_aiter_biased_grouped_topk` -> `aiter.ops.topk.biased_grouped_topk` at the
    image's pin (aiter v0.1.29.post1, cfd29639), an asm/CK kernel. The capture shows the call as
    `gating_output [M,512] f32, correction_bias [512] f32, topk_weights [M,16] f32, topk_ids [M,16] i32,
    num_expert_group 1, topk_group 1, need_renorm true, routed_scaling_factor 3.998`."""
    from aiter.ops.topk import biased_grouped_topk

    p = problem(shape)

    def call(inputs, outputs):
        biased_grouped_topk(inputs["logits"], inputs["bias"], outputs["topk_weights"], outputs["topk_ids"],
                            p["groups"], p["topk_group"], p["renorm"], p["scale"])

    return call
