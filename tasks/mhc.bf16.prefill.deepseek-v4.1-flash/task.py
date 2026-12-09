"""flybench task mhc.bf16.prefill: DeepSeek-V4.1's delayed mHC seam (one sub-layer boundary of the manifold
hyper-connection), bf16 streams, MI355X (gfx950).

For M tokens, 4 residual streams of width H and the previous sub-layer's output y, one call computes

    R'_j  = post_j * y + sum_h comb[h][j] * R_h                       (new residual, bf16)
    m     = flatten(R') @ fn^T,  rstd = (mean(R'^2) + rms_eps)^-1/2   (24 mixes per token)
    pre'  = sigmoid(m[0:4]  rstd s0 + b[0:4]) + hc_pre_eps
    post' = sigmoid(m[4:8]  rstd s1 + b[4:8]) * hc_post_mult
    comb' = Sinkhorn(m[8:24] rstd s2 + b[8:24])                         (row softmax, then 20 col/row rounds)
    x1    = sum_j pre_j * R'_j                                          (collapse with the CARRIED pre gate)
    out   = x1 (mean(x1^2) + norm_eps)^-1/2 * w                         (the next sub-layer's input, bf16)
    
with post_j, comb[h][j], pre_j produced by the previous seam (inputs) and pre', post', comb' consumed by the next.
"Delayed": the collapse uses the pre gate carried from the previous seam, not the one this seam computes
(DeepSeek-V4.1, `hc_pre_from_prev_sublayer`); DeepSeek-V4-Pro and GLM-5.3-Flash run the undelayed mHC instead,
another contract.

Starter: aiter's FlyDSL `flydsl_mega_mhc` (aiter commit 7a8a0a37 `aiter/ops/flydsl/mega_mhc_kernels.py` and
`kernels/mega_mhc.py`, in FlyDSL's tree under `kernels/aiter/`, stock patch aiter-flydsl-mega-mhc-7a8a0a37 on top of
aiter-flydsl-7a8a0a37). Production on MI355X: vLLM's aiter Triton seam (`mhc_fused_post_pre_delayed_rmsnorm`,
`external_aiter_triton_mhc`) and ATOM's aiter HIP Mega-mHC (`external_aiter_hip_mega_mhc`).

D11 (clean 0.1.0): one GPU MODE-style `torch.randn` generator for the activations, no distribution choice; the bound
is the family's element-wise `|out - ref| <= atol + rtol |ref|` at 1e-2 (F10).

Shape keys: `M` tokens of the step (the seam's rows), `H` hidden size (5120: DeepSeek-V4.1-Flash), `P` 1 when the
seam applies the previous sub-layer's post (every seam but the first of the stack), 2 when it has none (the stack's
first seam: R' = R), `dtype` bf16 (the streams). Any member of the task's family is accepted: M from 1 to 32768,
P 1 or 2.

Weights (fn, hc_scale, hc_base, the norm weight) are a layer's: drawn once per (H, seam kind) and the same tensors
for every call of a process, as a served layer's are, so a tree may keep a derived copy of fn per weight tensor (the
stock packs it into its MFMA operand order once, at the first call on that tensor; `prepare` makes that first call in
the build, on zero activations). The activations are drawn per seed.
"""

import math

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

HC = 4
MIX = (2 + HC) * HC  # 24
#: DeepSeek-V4.1-Flash's constants (config.json: rms_norm_eps 1e-20, hc_eps 1e-6, hc_sinkhorn_iters 20; post mult 2)
RMS_EPS = 1e-20
HC_PRE_EPS = 1e-6
HC_SINKHORN_EPS = 1e-6
POST_MULT = 2.0
ITERS = 20
NORM_EPS = 1e-20

#: The layer's weights: the same tensor objects on every call of a process (`_weights`). An evaluator that writes
#: the inputs into fresh buffers before a timed call must leave these as they are: a tree keys its derived copy of fn
#: on the tensor (the stock's pack, `_prepack_fn`), and a new fn object would put the pack inside the timed call.
WEIGHTS = ("fn", "hc_scale", "hc_base", "norm_w")
#: The MXFP8 encoding of the layer input (`q` codes, `scale` exponent bytes; Q 2) is a raw-byte output pair that the
#: element-wise bound does not cover; no timed shape of this task emits it (every timed shape is Q 1).


def problem(shape):
    return {"T": max(int(shape["M"]), 1), "H": int(shape.get("H", 5120)), "post": int(shape.get("P", 1)) == 1,
            "mx": int(shape.get("Q", 1)) == 2}


def output_specs(shape):
    p = problem(shape)
    T, H = p["T"], p["H"]
    specs = {"post": ((T, HC), torch.float32), "comb": ((T, HC, HC), torch.float32), "pre": ((T, HC), torch.float32),
             "out": ((T, H), torch.bfloat16)}
    if p["post"]:
        specs["residual"] = ((T, HC, H), torch.bfloat16)
    if p["mx"]:
        specs["q"] = ((T, H), torch.uint8)            # float8_e4m3fn codes, as bytes
        specs["scale"] = ((T, H // 32), torch.uint8)  # ue8m0 exponent per 32 values
    return specs


# ---- inputs --------------------------------------------------------------------------------------------------------

_WEIGHTS = {}


def _weights(H, kind, device):
    """A layer's seam weights, one set per (H, seam kind) and device, the same tensors on every call: one GPU
    MODE-style standard-normal draw (D11, F2)."""
    key = (H, kind, str(device))
    if key in _WEIGHTS:
        return _WEIGHTS[key]
    gen = torch.Generator(device=device).manual_seed(0x6D6863 + 7919 * H + (1 if kind == "attn" else 2) * 104729)
    fn = torch.randn(MIX, HC * H, generator=gen, device=device, dtype=torch.float32) * (HC * H) ** -0.5
    scale = torch.randn(3, generator=gen, device=device, dtype=torch.float32)
    base = torch.randn(MIX, generator=gen, device=device, dtype=torch.float32)
    w = torch.randn(H, generator=gen, device=device, dtype=torch.float32)
    made = {"fn": fn.contiguous(), "hc_scale": scale.contiguous(), "hc_base": base.contiguous(),
            "norm_w": w.to(torch.bfloat16).contiguous()}
    _WEIGHTS[key] = made
    return made


def make_inputs(shape, seed, device):
    """The seam's activations for one call and the layer's weights (`_weights`), one GPU MODE-style standard-normal
    draw (D11, F2): streams, y, the carried post gate (2 sigmoid), comb (row softmax) and pre gate (sigmoid)."""
    p = problem(shape)
    T, H = p["T"], p["H"]
    gen = torch.Generator(device=device).manual_seed(int(seed))

    def randn(*size):
        return torch.randn(*size, generator=gen, device=device, dtype=torch.float32)

    residual = randn(T, HC, H)
    y = randn(T, H)
    post = 2 * torch.sigmoid(randn(T, HC))
    comb = torch.softmax(randn(T, HC, HC), -1)
    pre = torch.sigmoid(randn(T, HC)) + 1e-6
    inputs = {"residual": residual.to(torch.bfloat16).contiguous(), "pre_in": pre.contiguous()}
    if p["post"]:
        inputs.update(y=y.to(torch.bfloat16).contiguous(), post_in=post.contiguous(), comb_in=comb.contiguous())
    inputs.update(_weights(H, "attn" if p["mx"] else "ffn", device))
    return inputs


# ---- reference -------------------------------------------------------------------------------------------------------


def _streams(inputs, shape):
    """R' in float32 from the bf16 inputs (the residual as given when the seam has no post)."""
    R = inputs["residual"].to(REF)
    if not problem(shape)["post"]:
        return R
    mixed = torch.einsum("thj,thk->tjk", inputs["comb_in"].to(REF), R)
    return mixed + inputs["post_in"].to(REF)[:, :, None] * inputs["y"].to(REF)[:, None, :]


def _mixes(Rp, inputs):
    x = Rp.flatten(1)
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + RMS_EPS)
    return x @ inputs["fn"].to(REF).t(), rstd, x


def _sinkhorn(a):
    c = torch.softmax(a, dim=-1) + HC_SINKHORN_EPS
    c = c / (c.sum(dim=-2, keepdim=True) + HC_SINKHORN_EPS)
    for _ in range(ITERS - 1):
        c = c / (c.sum(dim=-1, keepdim=True) + HC_SINKHORN_EPS)
        c = c / (c.sum(dim=-2, keepdim=True) + HC_SINKHORN_EPS)
    return c


def _gates(m, rstd, inputs):
    s, b = inputs["hc_scale"].to(REF), inputs["hc_base"].to(REF)
    pre = torch.sigmoid(m[:, 0:HC] * rstd * s[0] + b[0:HC]) + HC_PRE_EPS
    post = torch.sigmoid(m[:, HC:2 * HC] * rstd * s[1] + b[HC:2 * HC]) * POST_MULT
    comb = _sinkhorn((m[:, 2 * HC:] * rstd * s[2] + b[2 * HC:]).view(-1, HC, HC))
    return pre, post, comb


def _fp32_reference(fn):
    """Run the reference math in fp32 (RULES D11); the oracle casts the result to the output dtype."""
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
    p = problem(shape)
    Rp = _streams(inputs, shape)
    m, rstd, _ = _mixes(Rp, inputs)
    pre, post, comb = _gates(m, rstd, inputs)
    x1 = (inputs["pre_in"].to(REF)[:, :, None] * Rp).sum(1)
    out = x1 * torch.rsqrt(x1.square().mean(-1, keepdim=True) + NORM_EPS) * inputs["norm_w"].to(REF)
    ref = {"post": post, "comb": comb, "pre": pre, "out": out}
    if p["post"]:
        ref["residual"] = Rp
    return ref


def torch_eager(inputs, outputs, shape):
    """PyTorch fp32, the seam's formulas with the production rounding points (R' and x1 to bf16)."""
    p = problem(shape)
    R = inputs["residual"].float()
    if p["post"]:
        R = (torch.einsum("thj,thk->tjk", inputs["comb_in"], R)
             + inputs["post_in"][:, :, None] * inputs["y"].float()[:, None, :]).to(torch.bfloat16).float()
    x = R.flatten(1)
    m = x @ inputs["fn"].t()
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + RMS_EPS)
    s, b = inputs["hc_scale"], inputs["hc_base"]
    outputs["pre"].copy_(torch.sigmoid(m[:, :HC] * rstd * s[0] + b[:HC]) + HC_PRE_EPS)
    outputs["post"].copy_(torch.sigmoid(m[:, HC:2 * HC] * rstd * s[1] + b[HC:2 * HC]) * POST_MULT)
    outputs["comb"].copy_(_sinkhorn((m[:, 2 * HC:] * rstd * s[2] + b[2 * HC:]).view(-1, HC, HC)))
    x1 = (inputs["pre_in"][:, :, None] * R).sum(1).to(torch.bfloat16).float()
    out = (x1 * torch.rsqrt(x1.square().mean(-1, keepdim=True) + NORM_EPS) * inputs["norm_w"].float())
    outputs["out"].copy_(out.to(torch.bfloat16))
    if p["post"]:
        outputs["residual"].copy_(R.view_as(outputs["residual"]).to(torch.bfloat16))


# ---- the tree's entry point ----------------------------------------------------------------------------------------


def prepare(shape, inputs, outputs, launch=None):
    """The tree's `flydsl_mega_mhc` and its launch: its own policy (`get_mega_mhc_config`), or a knob set (`launch`,
    the config dict a bar names, e.g. the stock's best point of its own launch space).

    Serving derives what a tree keeps per weight (the stock packs fn into its MFMA operand order) at load or on the
    warm-up step, never inside a step. This shape's weight set gets its first call here, in the build, on all-zero
    activations and scratch outputs, the same for every side that runs the tree's entry; the worker's own build call
    follows."""
    from kernels.aiter.mega_mhc_kernels import flydsl_mega_mhc

    prepared = {"entry": flydsl_mega_mhc, "config": dict(launch) if launch else None}
    p = problem(shape)
    kind, device = ("attn" if p["mx"] else "ffn"), str(inputs["fn"].device)
    zeros = {name: torch.zeros_like(value) for name, value in inputs.items() if name not in WEIGHTS}
    for (H, seam, place), weights in list(_WEIGHTS.items()):
        if (H, seam, place) == (p["H"], kind, device):
            run(prepared, {**zeros, **weights}, {name: torch.empty_like(value) for name, value in outputs.items()},
                shape)
    torch.cuda.synchronize()
    return prepared


def run(prepared, inputs, outputs, shape):
    """One call of the entry. It allocates its outputs (all but residual_out, which the bench passes), as aiter's and
    production's seams do; the adapter hands those tensors over as the call's outputs rather than copying them, so
    the timed window holds the call alone."""
    p = problem(shape)
    post = p["post"]
    res, post_o, comb_o, layer_input, pre_o = prepared["entry"](
        inputs["residual"], inputs["fn"], inputs["hc_scale"], inputs["hc_base"], RMS_EPS, HC_PRE_EPS,
        HC_SINKHORN_EPS, POST_MULT, ITERS, inputs["pre_in"],
        sublayer_out=inputs["y"] if post else None,
        post_layer_mix=inputs["post_in"] if post else None,
        comb_res_mix=inputs["comb_in"] if post else None,
        norm_weight=inputs["norm_w"], norm_eps=NORM_EPS,
        residual_out=outputs["residual"] if post else None,
        out_dtype="bf16", config=prepared["config"])
    outputs["post"] = post_o.view(p["T"], HC)
    outputs["comb"] = comb_o
    outputs["pre"] = pre_o
    if post:
        outputs["residual"] = res
    outputs["out"] = layer_input


# ---- production's kernels (external sides) ----------------------------------------------------------------------


def external_aiter_triton_mhc(shape, inputs, outputs):
    """vLLM's seam (`rocm_aiter_ops.mhc_fused_post_pre_delayed_rms_norm` in the vLLM build of InferenceX's
    DeepSeek-V4.1-Flash recipe): aiter's Triton `mhc_fused_post_pre_delayed_rmsnorm` (main + reduce kernels, launch
    from aiter's gfx950 DEFAULT.json by M), from the environment's aiter. The wrapper, the kernel and the table are the
    same git blobs in the vLLM image's aiter (0.1.28.post1) and at aiter 285579b6, cfd29639 and 7a8a0a37. bf16 layer
    input only (Q 1: vLLM quantizes outside the seam). Like the starter, it allocates its outputs (residual_out
    aside), which the adapter hands over as the call's outputs."""
    from aiter.ops.triton.fusions.mhc_fused_post_pre_delayed_rmsnorm import mhc_fused_post_pre_delayed_rmsnorm

    p = problem(shape)
    if p["mx"]:
        raise ValueError("vLLM's seam emits no MXFP8 layer input")

    def call(staged, outputs):
        post = p["post"]
        res, post_o, comb_o, layer_input, pre_o = mhc_fused_post_pre_delayed_rmsnorm(
            staged["residual"], staged["fn"], staged["hc_scale"], staged["hc_base"], RMS_EPS, HC_PRE_EPS,
            HC_SINKHORN_EPS, POST_MULT, ITERS, staged["pre_in"],
            sublayer_out=staged["y"] if post else None, post_layer_mix=staged["post_in"] if post else None,
            comb_res_mix=staged["comb_in"] if post else None, norm_weight=staged["norm_w"], norm_eps=NORM_EPS,
            residual_out=outputs["residual"] if post else None)
        outputs.update(post=post_o.view(p["T"], HC), comb=comb_o, pre=pre_o, out=layer_input)
        if post:
            outputs["residual"] = res

    return None, call


_PACKED = {}


def external_aiter_hip_mega_mhc(shape, inputs, outputs):
    """ATOM's seam on gfx950 (ATOM `atom/model_ops/deepseek_v41/mhc_pre_delayed.py`, backend auto): aiter's HIP
    Mega-mHC `aiter.ops.mega_mhc.mega_mhc` on fn packed once after loading (`mega_mhc_shuffle_fn`, done in `stage`,
    outside the timed call), `w_preshuffle_bf16=True`, fused MXFP8 at the attention seam (Q 2), from the
    environment's aiter (module_mega_mhc_stream_h5120). It is the ATOM deployment's production alternative to the vLLM
    deployment's Triton seam (`production_alternatives`)."""
    from aiter.ops.mega_mhc import mega_mhc, mega_mhc_shuffle_fn

    p = problem(shape)

    def stage(inputs):
        fn = inputs["fn"]
        held = _PACKED.get("last")   # held with fn itself and its version, never keyed by an address
        if held is None or held[0] is not fn or held[1] != fn._version:
            held = _PACKED["last"] = (fn, fn._version, mega_mhc_shuffle_fn(fn))
        return {**inputs, "fn_packed": held[2]}

    def call(staged, outputs):
        post = p["post"]
        res, post_o, comb_o, layer_input, pre_o = mega_mhc(
            staged["residual"], staged["fn_packed"], staged["hc_scale"], staged["hc_base"], RMS_EPS, HC_PRE_EPS,
            HC_SINKHORN_EPS, POST_MULT, ITERS, staged["pre_in"],
            sublayer_out=staged["y"] if post else None, post_layer_mix=staged["post_in"] if post else None,
            comb_res_mix=staged["comb_in"] if post else None, norm_weight=staged["norm_w"], norm_eps=NORM_EPS,
            w_preshuffle_bf16=True, out_dtype="mxfp8" if p["mx"] else "bf16")
        outputs.update(post=post_o.reshape(p["T"], HC), comb=comb_o.reshape(p["T"], HC, HC),
                       pre=pre_o.reshape(p["T"], HC))
        if p["mx"]:
            norm, q, e = layer_input
            outputs.update(out=norm, q=q.view(torch.uint8), scale=e.view(torch.uint8))
        else:
            outputs["out"] = layer_input
        if post:
            outputs["residual"] = res

    return stage, call
