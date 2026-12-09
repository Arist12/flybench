"""FlyDSL bench task: RMSNorm forward, `y = x / sqrt(mean(x^2) + eps) * gamma` per row.

Trusted task layer: shapes and inputs, the fp32 reference, the PyTorch-eager baseline, the adapter that calls the
FlyDSL entry point of the tree under test, and production's kernels as external baselines. Loaded by path by the
worker and the oracle.

The task states two constants of production's call per shape: `S`, the input's row stride (default `N`: contiguous),
and `O`, the column its slice starts at (default 0). An MLA model's q_a / kv_a norms read column slices of the
fused q_a/kv_a projection's output, `[M, S]`; the input here is that view. The output is a new contiguous `[M, N]`
tensor, as production's. `eps` (default 1e-5): DeepSeek-V4.1-Flash's model.norm runs at 1e-6.

D11 (clean 0.1.0): one GPU MODE-style `torch.randn` generator, no distribution choice; the bound is the family's
element-wise `|out - ref| <= atol + rtol |ref|` at 1e-2 (F10), no fixed ulps and no f_res.
"""

import torch


#: The dtype the task layer's float math names: the reference runs with it set to fp32 (D11).
REF = torch.float64

DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}
EPS = 1e-5


def problem(shape):
    """The call's constants: rows, columns, the input's row stride and first column, epsilon."""
    rows, cols = int(shape["M"]), int(shape["N"])
    offset = max(0, int(shape.get("O", 0)))
    stride = max(int(shape.get("S", cols)), offset + cols)
    return {"rows": rows, "cols": cols, "stride": stride, "offset": offset, "eps": float(shape.get("eps", EPS)),
            "dtype": DTYPES[shape["dtype"]]}


def output_specs(shape):
    return {"out": ((shape["M"], shape["N"]), DTYPES[shape["dtype"]])}


def make_inputs(shape, seed, device):
    """One GPU MODE-style draw: `x` is the `[M, N]` column slice `O .. O + N` of an `[M, S]` standard-normal
    buffer (the other columns are the projection's other outputs and nothing reads them), gamma standard normal.
    The buffer keeps the row stride S, so a kernel that walks rows at N instead of S reads the wrong values."""
    p = problem(shape)
    generator = torch.Generator(device=device).manual_seed(seed)
    buffer = torch.randn((p["rows"], p["stride"]), generator=generator, device=device, dtype=torch.float32)
    buffer = buffer.to(p["dtype"])
    gamma = torch.randn((p["cols"],), generator=generator, device=device, dtype=torch.float32)
    x = buffer[:, p["offset"]:p["offset"] + p["cols"]]
    return {"x": x if p["stride"] != p["cols"] else x.contiguous(), "gamma": gamma.to(p["dtype"]).contiguous()}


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
    eps = problem(shape)["eps"]
    x = inputs["x"].to(REF)
    gamma = inputs["gamma"].to(REF)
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
    """vLLM's vllm_aiter::rms_norm, and SGLang's where the input is contiguous: aiter's `rms_norm(input, weight,
    epsilon)` on the input as it is; the output is the tensor the call returns."""
    import aiter

    eps = problem(shape)["eps"]

    def call(inputs, outputs):
        outputs["out"] = aiter.rms_norm(inputs["x"], inputs["gamma"], eps)

    return call


def external_aiter_rms_norm_contiguous(shape, inputs, outputs):
    """SGLang's RMSNorm.forward_aiter on a strided view: `x.contiguous()` (a copy kernel), then aiter's rms_norm
    on the copy; both kernels are the call, as production runs them."""
    import aiter

    eps = problem(shape)["eps"]

    def call(inputs, outputs):
        outputs["out"] = aiter.rms_norm(inputs["x"].contiguous(), inputs["gamma"], eps)

    return call
