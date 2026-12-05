"""FlyDSL bench task: RMSNorm forward, `y = x / sqrt(mean(x^2) + eps) * gamma` per row.

Trusted task layer: shapes and inputs, the fp64 reference, the PyTorch-eager baseline, the adapter that calls the
FlyDSL entry point of the tree under test, and production's kernels as external baselines. Loaded by path by the
worker and the oracle.

The task states two constants of production's call per shape (calibrated 2026-12-02):

- `S`, the input's row stride (default `N`: contiguous), and `O`, the column its slice starts at (default 0). An MLA
  model's q_a / kv_a norms read column slices of the fused q_a/kv_a projection's output, `[M, S]` with
  S = q_lora + kv_lora + rope (GLM-5.3 2,624; Kimi-K3.1-Pro and GLM-5.3-Flash 2,112): q_a is `[:, 0:N]`, kv_a
  `[:, q_lora:q_lora + N]`. vLLM hands aiter's rmsnorm that strided view; SGLang's RMSNorm.forward_aiter copies it
  contiguous first (x.contiguous(), then rmsnorm2d_fwd: two kernels). The input here is that view of an `[M, S]`
  buffer; the output is a new contiguous `[M, N]` tensor, as production's.
- `eps` (default 1e-5): DeepSeek-V4.1-Flash's model.norm runs at 1e-6.
"""

import torch

DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}
EPS = 1e-5


def problem(shape):
    """The call's constants: rows, columns, the input's row stride and first column, epsilon."""
    rows, cols = int(shape["M"]), int(shape["N"])
    offset = max(0, int(shape.get("O", 0)))
    stride = max(int(shape.get("S", cols)), offset + cols)
    return {"rows": rows, "cols": cols, "stride": stride, "offset": offset, "eps": float(shape.get("eps", EPS)),
            "dtype": DTYPES[shape["dtype"]]}


def _draw(size, distribution, generator, device):
    if distribution != "normal":
        raise ValueError(f"unknown distribution {distribution!r}")
    return torch.randn(size, generator=generator, device=device, dtype=torch.float32)


def output_specs(shape):
    return {"out": ((shape["M"], shape["N"]), DTYPES[shape["dtype"]])}


def make_inputs(shape, distribution, seed, device):
    """x: the `[M, N]` columns `O .. O + N` of an `[M, S]` buffer drawn whole (the other columns are the projection's
    other outputs; nothing reads them), so a kernel that walks rows at N instead of S reads the wrong values."""
    p = problem(shape)
    generator = torch.Generator(device=device).manual_seed(seed)
    buffer = _draw((p["rows"], p["stride"]), distribution, generator, device).to(p["dtype"])
    gamma = torch.rand((p["cols"],), generator=generator, device=device, dtype=torch.float32)
    x = buffer[:, p["offset"]:p["offset"] + p["cols"]]
    return {"x": x if p["stride"] != p["cols"] else x.contiguous(), "gamma": gamma.to(p["dtype"]).contiguous()}


def reference(inputs, shape):
    eps = problem(shape)["eps"]
    x = inputs["x"].to(torch.float64)
    gamma = inputs["gamma"].to(torch.float64)
    return {"out": x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * gamma}


def torch_eager(inputs, outputs, shape):
    eps = problem(shape)["eps"]
    x = inputs["x"].to(torch.float32)
    y = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * inputs["gamma"].to(torch.float32)
    outputs["out"].copy_(y)


def prepare(shape, inputs, outputs):
    from kernels.norm.rmsnorm_kernel import build_rmsnorm_module

    return build_rmsnorm_module(shape["N"], shape["dtype"], eps=problem(shape)["eps"])


def run(launch, inputs, outputs, shape):
    # x is passed as the strided view it is: the launcher reads its layout (row stride S) from the tensor
    launch(inputs["x"], inputs["gamma"], outputs["out"], shape["M"], stream=torch.cuda.current_stream())


# ---- external: production's kernel -------------------------------------------------------------------------------


def external_aiter_rms_norm(shape, inputs, outputs):
    """What production runs for an RMSNorm without residual where it is a kernel of its own and reads its input as it
    is (vLLM's vllm_aiter::rms_norm, and SGLang's where the input is contiguous): aiter's `rms_norm(input, weight,
    epsilon)`, which for a bf16 2-D input of at most 8,192 columns runs the HIP `rmsnorm` of module_rmsnorm_quant into a
    tensor it allocates (on a strided view it reads the rows at their stride); the output is the tensor the call
    returns, as in the engine. The aiter is the external environment's (production's code at the configuration's pin,
    its module built); the operands are the stock's, at the shape's epsilon."""
    import aiter

    eps = problem(shape)["eps"]

    def call(inputs, outputs):
        outputs["out"] = aiter.rms_norm(inputs["x"], inputs["gamma"], eps)

    return call


def external_aiter_rms_norm_contiguous(shape, inputs, outputs):
    """SGLang's RMSNorm.forward_aiter on a strided view (an MLA model's q_a / kv_a norm, sglang 1305b183
    layernorm.py:763-777): `x.contiguous()` (a copy kernel), then aiter's rms_norm on the copy; both kernels are the
    call, as production runs them."""
    import aiter

    eps = problem(shape)["eps"]

    def call(inputs, outputs):
        outputs["out"] = aiter.rms_norm(inputs["x"].contiguous(), inputs["gamma"], eps)

    return call
