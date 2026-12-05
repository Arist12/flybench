"""FlyDSL bench task (aiter's kernel in FlyDSL's tree): MoE top-k reduction, `Y[t, :] = sum_k X[t, k, :]`.

The stock is aiter's own copy of the kernel production runs, `aiter/ops/flydsl/kernels/moe_reduce.py::
compile_moe_reduction` at aiter main 7a8a0a37, in FlyDSL's tree as `kernels/aiter/kernels/moe_reduce.py` (stock patch
aiter-flydsl-7a8a0a37): production's MXFP4 stage 2 runs it after its `reduce` epilog through
`moe_kernels._run_moe_reduction(target, out, token_num, topk, model_dim)` (the own-pin external below). Its launcher
takes the route weights' pointer beside the mask's (`launch(X, Y, expert_mask, topk_ids, topk_weights, i32_m_tokens,
stream)`); the scored launcher reads neither (`use_mask=False`, `use_weight=False`), so the adapter passes a
one-element placeholder for each, as production's wrapper passes empty ones. The dense f16, bf16 and f32 path the task
scores is the one production's pins run (285579b6, cfd29639, ad0554a9: the same blocks of 256 to 1024 threads and the
same arithmetic; aiter main adds the fp4 route rows, the dropped-route skip and the AOT cache decorator, off in this
tree).

Trusted task layer: shapes and inputs, the fp64 reference, the PyTorch-eager
baseline, the adapter that calls the FlyDSL entry point of the tree under test
and the element-wise bound. Loaded by path by the worker and the oracle.

Shape keys: `M` tokens, `N` model_dim, `K` topk. Drawn sizes are rounded up to
the granularity the contract requires (model_dim to a multiple of 8).
"""

import torch

DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}
VECTOR = 8


def model_dim(shape):
    return -(-shape["N"] // VECTOR) * VECTOR


def _draw(size, distribution, generator, device):
    """torch.randn, the only input FlyDSL's reduce test draws."""
    if distribution != "normal":
        raise ValueError(f"unknown distribution {distribution!r}")
    return torch.randn(size, generator=generator, device=device, dtype=torch.float32)


def output_specs(shape):
    return {"out": ((shape["M"], model_dim(shape)), DTYPES[shape["dtype"]])}


def make_inputs(shape, distribution, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    x = _draw((shape["M"], shape["K"], model_dim(shape)), distribution, generator, device)
    unused = torch.zeros(1, dtype=torch.int32, device=device)
    return {"x": x.to(DTYPES[shape["dtype"]]).contiguous(), "topk_ids": unused, "expert_mask": unused.clone()}


def reference(inputs, shape):
    return {"out": inputs["x"].to(torch.float64).sum(dim=1)}


def scale(name, ref, inputs, shape):
    """Each output element's RMS scale, sqrt(sum_k x_k^2): the size of the sum for zero-mean inputs, and what its
    accumulation's error grows with."""
    x = inputs["x"].to(torch.float64)
    return (x * x).sum(dim=1).sqrt()


def bound(name, ref, tolerance, inputs, shape):
    """rtol * |out| + atol * scale + the output dtype's smallest subnormal: rtol is one ulp of the output
    dtype (twice its rounding), atol the production-set fraction of each element's RMS scale (task.json
    `tolerance`)."""
    out = torch.finfo(output_specs(shape)[name][1])
    return tolerance["rtol"] * ref.abs() + tolerance["atol"] * scale(name, ref, inputs, shape) + out.tiny * out.eps


def torch_eager(inputs, outputs, shape):
    outputs["out"].copy_(inputs["x"].to(torch.float32).sum(dim=1))


def prepare(shape, inputs, outputs):
    """The scored launcher (no mask, no route weights, the input dtype out) and the route weights' placeholder its
    launch takes (never read: `use_weight=False`)."""
    from kernels.aiter.kernels.moe_reduce import compile_moe_reduction

    launch = compile_moe_reduction(topk=shape["K"], model_dim=model_dim(shape), dtype_str=shape["dtype"])
    return launch, torch.zeros(1, dtype=torch.float32, device=outputs["out"].device)


def run(prepared, inputs, outputs, shape):
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    launch, unused_weights = prepared

    def pointer(tensor):
        return flyc.from_c_void_p(fx.Uint8, tensor.data_ptr())

    launch(
        pointer(inputs["x"]),
        pointer(outputs["out"]),
        pointer(inputs["expert_mask"]),
        pointer(inputs["topk_ids"]),
        pointer(unused_weights),
        shape["M"],
        stream=torch.cuda.current_stream(),
    )


# ---- external: production's own copy at the configuration's pin ---------------------------------------------------


def external_aiter_own_pin(shape, inputs, outputs):
    """What production runs here: aiter's own copy of this kernel, `compile_moe_reduction` in
    aiter/ops/flydsl/kernels/moe_reduce.py, through `_run_moe_reduction(target, out, token_num, topk, model_dim)` as
    aiter's MXFP4 stage 2 calls it after its reduce epilog on a TP rank (no expert mask, no route weights: stage 2
    applied them), from the external environment's aiter at the configuration's pin on that image's FlyDSL release
    (the stock is aiter 7a8a0a37's copy of the same file on the pinned FlyDSL release)."""
    from aiter.ops.flydsl.moe_kernels import _run_moe_reduction

    def call(inputs, outputs):
        _run_moe_reduction(inputs["x"], outputs["out"], shape["M"], shape["K"], model_dim(shape))

    return call
