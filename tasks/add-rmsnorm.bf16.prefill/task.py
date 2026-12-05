"""FlyDSL bench task: fused residual add + RMSNorm forward.

`residual_out = x + residual` in the input dtype, then
`out = residual_out / sqrt(mean(residual_out^2) + eps) * gamma` per row.

Trusted task layer: shapes and inputs, the fp64 reference (FlyDSL's
tests/kernels/test_rmsnorm.py::_reference_fused_add_rmsnorm), the
PyTorch-eager baseline and the adapter that calls the FlyDSL entry point of
the tree under test. Loaded by path by the worker and the oracle.
"""

import torch

DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}
EPS = 1e-5


def _draw(size, distribution, generator, device):
    if distribution != "normal":
        raise ValueError(f"unknown distribution {distribution!r}")
    return torch.randn(size, generator=generator, device=device, dtype=torch.float32)


def output_specs(shape):
    dims, dtype = (shape["M"], shape["N"]), DTYPES[shape["dtype"]]
    return {"out": (dims, dtype), "residual_out": (dims, dtype)}


def make_inputs(shape, distribution, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    dtype = DTYPES[shape["dtype"]]
    size = (shape["M"], shape["N"])
    x = _draw(size, distribution, generator, device)
    residual = _draw(size, distribution, generator, device)
    gamma = torch.rand((shape["N"],), generator=generator, device=device, dtype=torch.float32)
    return {
        "x": x.to(dtype).contiguous(),
        "residual": residual.to(dtype).contiguous(),
        "gamma": gamma.to(dtype).contiguous(),
    }


def reference(inputs, shape):
    added = (inputs["x"] + inputs["residual"]).to(torch.float64)
    gamma = inputs["gamma"].to(torch.float64)
    out = added * torch.rsqrt(added.square().mean(dim=-1, keepdim=True) + EPS) * gamma
    return {"out": out, "residual_out": added}


def torch_eager(inputs, outputs, shape):
    added = inputs["x"] + inputs["residual"]
    outputs["residual_out"].copy_(added)
    a = added.to(torch.float32)
    gamma = inputs["gamma"].to(torch.float32)
    outputs["out"].copy_(a * torch.rsqrt(a.square().mean(dim=-1, keepdim=True) + EPS) * gamma)


def prepare(shape, inputs, outputs):
    from kernels.norm.rmsnorm_kernel import build_fused_add_rmsnorm_module

    return build_fused_add_rmsnorm_module(shape["N"], shape["dtype"])


def run(launch, inputs, outputs, shape):
    launch(
        inputs["x"],
        inputs["residual"],
        inputs["gamma"],
        outputs["out"],
        outputs["residual_out"],
        shape["M"],
        stream=torch.cuda.current_stream(),
    )


# ---- external: production's kernel -------------------------------------------------------------------------------


def external_aiter_add_rmsnorm(shape, inputs, outputs):
    """What production runs for the layer's residual add + RMSNorm where it is a kernel of its own:
    aiter's `rmsnorm2d_fwd_with_add(out, input, residual_in, residual_out, weight, epsilon)`, as SGLang's
    RMSNorm.forward_aiter and vLLM's vllm_aiter::fused_add_rms_norm call it, which for a bf16 2-D input of at most
    8,192 columns runs the HIP `add_rmsnorm` of module_rmsnorm_quant (aiter's `_use_hip_common`). The aiter is the
    external environment's (production's code at the configuration's pin, its module built), first on the external
    worker's path; the operands are the stock's, at the task's epsilon."""
    import aiter

    def call(inputs, outputs):
        aiter.rmsnorm2d_fwd_with_add(outputs["out"], inputs["x"], inputs["residual"], outputs["residual_out"],
                                     inputs["gamma"], EPS)

    return call
