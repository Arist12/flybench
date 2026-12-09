"""FlyDSL bench task: RMSNorm followed by per-group FP8 (e4m3) quantization.

For each row of ``x`` ``[M, N]`` and each group of ``GROUP`` consecutive columns::

    y     = x / sqrt(mean(x^2) + eps) * weight          (fp32)
    scale = max(max(|y|), 1e-10) / 448                  (fp32)
    out   = clamp(y / scale, -448, 448)                 (fp8 e4m3fn)

The op is what vLLM's ``rocm_aiter_rmsnorm_fp8_group_quant`` runs on
MiMo-V2.6-Flash: ``fused_rms_fp8_group_quant`` (imported by vLLM through the deprecated
``aiter.ops.triton.fused_fp8_quant`` alias of ``aiter.ops.triton.quant.fused_fp8_quant``)
with ``group_size=128`` and an fp8 e4m3 output.

Outputs are the fp8 bytes (``x_quant``, ``torch.uint8``) and one fp32 scale per
group (``x_scale``). ``decode`` reinterprets the bytes as e4m3fn and multiplies
each group by its scale; the reference is the unquantized fp32 norm, so the
task-layer bound adds the format's own one-code step (D11's q = 1).
"""

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

DTYPES = {"bf16": torch.bfloat16}
GROUP = 128
EPS = 1e-6
FP8_MAX = 448.0


def problem(shape):
    rows, cols = int(shape["M"]), int(shape["N"])
    group = int(shape.get("GROUP", GROUP))
    if cols % group:
        raise ValueError(f"N={cols} is not a multiple of GROUP={group}")
    return {"rows": rows, "cols": cols, "group": group,
            "eps": float(shape.get("eps", EPS)), "dtype": DTYPES[shape["dtype"]]}


def output_specs(shape):
    p = problem(shape)
    return {"x_quant": ((p["rows"], p["cols"]), torch.uint8),
            "x_scale": ((p["rows"], p["cols"] // p["group"]), torch.float32)}


def make_inputs(shape, seed, device):
    """One GPU MODE-style draw: standard-normal ``x`` and ``weight`` in bf16 (D11, F2)."""
    p = problem(shape)
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((p["rows"], p["cols"]), generator=gen, device=device, dtype=torch.float32).to(p["dtype"])
    weight = torch.randn((p["cols"],), generator=gen, device=device, dtype=torch.float32).to(p["dtype"])
    return {"x": x.contiguous(), "weight": weight.contiguous()}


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


def _groups(values, group):
    return values.reshape(-1, values.shape[-1] // group, group)


def _group_scale(values, group):
    return _groups(values, group).abs().amax(-1).clamp_min(1e-10) / FP8_MAX


@_fp32_reference
def reference(inputs, shape):
    p = problem(shape)
    x = inputs["x"].to(REF)
    weight = inputs["weight"].to(REF)
    y = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + p["eps"]) * weight
    return {"x_quant": y, "x_scale": _group_scale(y, p["group"])}


DECODED_OUTPUTS = ("x_quant",)
WHOLE_OUTPUTS = ("x_scale",)


def decode(name, stored, index, outputs, inputs, shape):
    """The fp8 bytes as values: each e4m3 code times its group's fp32 scale."""
    p = problem(shape)
    scales = outputs.get("x_scale")
    if scales is None or isinstance(scales, dict):
        raise ValueError("the scales are missing or were sampled")
    values = stored.view(torch.float8_e4m3fn).to(torch.float32)
    scales = scales.to(torch.float32).repeat_interleave(p["group"], dim=-1)
    if index is None:
        return values * scales, None
    index = index.to(values.device)
    return (values.flatten() * scales.flatten()[index]), index


def _fp8_step(values):
    """One e4m3fn code step at each value (three mantissa bits, subnormal below 2^-6)."""
    magnitude = values.abs()
    exponent = torch.floor(torch.log2(magnitude.clamp_min(2.0 ** -6)))
    normal = torch.pow(torch.tensor(2.0, dtype=values.dtype, device=values.device), exponent - 3)
    return torch.where(magnitude < 2.0 ** -6,
                       torch.full_like(magnitude, 2.0 ** -9), normal)


def bound(name, ref, tolerance, inputs, shape):
    """D11's scale-aware form: t (|ref| + S) plus one fp8 code step and half a step for the final rounding.

    The reference is the unquantized fp32 norm; the output is its group-quantized
    value, so the comparison must allow the format's own rounding (q = 1).
    """
    t = float(tolerance)
    ref = ref.to(torch.float32)
    limit = t * (ref.abs() + ref.abs())
    if name == "x_quant":
        limit = limit + 1.5 * _fp8_step(ref)
    return limit


def _quantize(values, group):
    scale = _group_scale(values, group)
    q = (_groups(values, group) / scale[..., None]).clamp(-FP8_MAX, FP8_MAX)
    return q.reshape(values.shape).to(torch.float8_e4m3fn), scale


def torch_eager(inputs, outputs, shape):
    p = problem(shape)
    x = inputs["x"].to(torch.float32)
    weight = inputs["weight"].to(torch.float32)
    y = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + p["eps"]) * weight
    q, scale = _quantize(y, p["group"])
    outputs["x_quant"].view(torch.float8_e4m3fn).copy_(q)
    outputs["x_scale"].copy_(scale)


def prepare(shape, inputs, outputs):
    from kernels.norm.rmsnorm_fp8_group_quant import build_rmsnorm_fp8_group_quant_module

    p = problem(shape)
    return build_rmsnorm_fp8_group_quant_module(p["cols"], p["group"], shape["dtype"], eps=p["eps"])


def run(prepared, inputs, outputs, shape):
    prepared(inputs["x"], inputs["weight"], outputs["x_quant"].view(torch.float8_e4m3fn),
             outputs["x_scale"], shape["M"], stream=torch.cuda.current_stream())


# ---- external: production's kernel -------------------------------------------------------------------------------


def external_aiter_rmsnorm_fp8_group_quant(shape, inputs, outputs):
    """vLLM's ``rocm_aiter_rmsnorm_fp8_group_quant``: aiter's Triton
    ``fused_rms_fp8_group_quant(x, weight, eps, group_size=128, dtype_quant=fp8)``
    as vllm/model_executor/layers/layernorm.py calls it at the deployment's pin.
    The op allocates its own outputs; they are handed to the evaluator as they are."""
    from aiter.ops.triton.fused_fp8_quant import fused_rms_fp8_group_quant

    p = problem(shape)

    def call(inputs, outputs):
        (quant, scales), _, _, _ = fused_rms_fp8_group_quant(
            inputs["x"], inputs["weight"], p["eps"], None, None, None,
            group_size=p["group"], dtype_quant=torch.float8_e4m3fn, res1=None)
        outputs["x_quant"] = quant.view(torch.uint8)
        outputs["x_scale"] = scales

    return call
